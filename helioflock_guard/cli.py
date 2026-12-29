from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from enum import Enum
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import time
from typing import Optional
import urllib.request
import httpx

from helioflock_guard.fixtures import FIXTURE_REGISTRY, list_fixtures_summary
from helioflock_guard.probe import (
    DEFAULT_DOCTOR_BUDGET_S,
    DEFAULT_PROBE_CACHE,
    DEFAULT_PROBE_TIMEOUT_S,
    ProbeCache,
    analyze_compute_apps,
    format_age_duration,
    plan_per_card_vram,
    query_compute_apps,
    redact_receipt_data,
    run_nvidia_smi_probe,
    snapshot_to_legacy_dict,
)


class GuardState(str, Enum):
    HEALTHY_COMPUTE = "healthy_compute"
    IO_BOUND_SLOW = "io_bound_slow"
    SPIN_WAIT_SUSPECTED = "spin_wait_suspected"
    POISONED_ZOMBIE_GROUP = "poisoned_zombie_group"
    HARNESS_BUFFER_OVERWRITE = "harness_buffer_overwrite"
    SILENT_MODEL_COLLAPSE = "silent_model_collapse"
    INFERENCE_BOTTLENECK = "inference_bottleneck"
    HARDWARE_FAILURE = "hardware_failure"
    UNEXPECTED_GPU_PROCESS = "unexpected_gpu_process"
    BUDGET_CAP_EXCEEDED = "budget_cap_exceeded"
    PER_CARD_VRAM_OVERBOOK = "per_card_vram_overbook"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    IDLE_COMPLETE = "idle_complete"
    NEEDS_HUMAN = "needs_human"


class GuardDecision(str, Enum):
    KEEP_RUNNING = "keep_running"
    REQUEST_DIAGNOSTIC_SNAPSHOT = "request_diagnostic_snapshot"
    REQUEST_FENCE_OR_ABORT = "request_fence_or_abort"
    REQUEST_STOP = "request_stop"
    NEEDS_HUMAN = "needs_human"


@dataclass
class MultiAxisSignals:
    gpu_util_pct: Optional[float]
    power_draw_w: Optional[float]
    active_power_baseline_w: float
    compute_delta: float
    io_delta_bytes: float
    health_ok: bool
    peer_heartbeat_ok: bool
    process_alive: bool
    checkpoint_in_progress: bool
    workload_reports_complete: bool
    checkpoint_verified: bool
    idle_seconds: int
    stall_seconds: int
    workload_type: str = "training"
    request_rate_rps: float = 0.0
    queue_depth: int = 0
    kv_vram_growth_mb: float = 0.0
    stale_metrics: bool = False
    rank_abort_detected: bool = False
    collector_error: Optional[str] = None
    buffer_alias_suspected: bool = False
    hardware_fault_detected: bool = False
    moe_load_max_mean_ratio: Optional[float] = None
    dead_experts: int = 0
    state_norm_ratio: Optional[float] = None
    unexpected_gpu_process: bool = False
    unattributed_gpu_process: bool = False
    estimated_run_cost_usd: float = 0.0
    max_run_cost_usd: float = 0.0
    io_grace_elapsed_s: int = 0
    max_io_grace_s: int = 1800
    consecutive_spin_samples: int = 0
    spin_sample_threshold: int = 3
    idle_power_ceiling_w: Optional[float] = None


class MonotonicCounterTracker:
    """Computes strictly positive deltas across scrapes; resets/stalls return 0.0."""

    def __init__(self) -> None:
        self._last_value: Optional[float] = None

    def update(self, value: Optional[float]) -> float:
        if value is None or math.isnan(value) or math.isinf(value):
            return 0.0
        if self._last_value is None:
            self._last_value = value
            return 0.0
        if value <= self._last_value:
            self._last_value = value
            return 0.0
        delta = value - self._last_value
        self._last_value = value
        return delta


def parse_prometheus_counter(metrics_text: str, metric_name: str) -> Optional[float]:
    if not metrics_text or not metric_name:
        return None
    pattern = re.compile(
        rf"^{re.escape(metric_name)}(?:\{{[^}}]*\}})?\s+([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)"
    )
    total = 0.0
    matched = False
    for raw_line in metrics_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        m = pattern.match(line)
        if m:
            try:
                val = float(m.group(1))
                if not (math.isnan(val) or math.isinf(val)):
                    total += val
                    matched = True
            except ValueError:
                continue
    return total if matched else None


def scrape_prometheus_counter(metrics_url: str, counter_name: str, timeout_s: float = 2.0) -> Optional[float]:
    if not metrics_url or not counter_name or not metrics_url.startswith(("http://", "https://")):
        return None
    try:
        with urllib.request.urlopen(metrics_url, timeout=timeout_s) as resp:
            if not (200 <= resp.status < 300):
                return None
            body = resp.read().decode("utf-8", errors="replace")
        return parse_prometheus_counter(body, counter_name)
    except Exception:
        return None


def classify_with_evidence(
    sig: MultiAxisSignals,
    idle_grace_s: int = 900,
    stall_snapshot_s: int = 45,
    stall_fence_s: int = 180,
    auto_stop: bool = False,
) -> tuple[GuardState, GuardDecision, str, str]:
    """Returns (state, decision, confidence_tier, evidence_reason)."""
    if sig.max_run_cost_usd > 0.0 and sig.estimated_run_cost_usd >= sig.max_run_cost_usd:
        return (
            GuardState.BUDGET_CAP_EXCEEDED,
            GuardDecision.REQUEST_FENCE_OR_ABORT,
            "confirmed_cause",
            f"run_cost_exceeded_cap:{sig.estimated_run_cost_usd:.2f}>={sig.max_run_cost_usd:.2f}",
        )

    if sig.unexpected_gpu_process:
        return (
            GuardState.UNEXPECTED_GPU_PROCESS,
            GuardDecision.REQUEST_FENCE_OR_ABORT,
            "confirmed_cause",
            "unexpected_gpu_compute_process_detected",
        )

    if sig.unattributed_gpu_process and not sig.process_alive and sig.compute_delta <= 0:
        return (
            GuardState.INSUFFICIENT_EVIDENCE,
            GuardDecision.NEEDS_HUMAN,
            "insufficient_evidence",
            "compute_app_pid_namespace_masked",
        )

    if sig.collector_error:
        return (
            GuardState.INSUFFICIENT_EVIDENCE,
            GuardDecision.NEEDS_HUMAN,
            "insufficient_evidence",
            f"audit_serialization_fault:{sig.collector_error}",
        )

    if sig.hardware_fault_detected or not sig.health_ok:
        return (
            GuardState.HARDWARE_FAILURE,
            GuardDecision.REQUEST_FENCE_OR_ABORT,
            "confirmed_cause",
            "gpu_or_interconnect_health_abnormal",
        )

    if sig.stale_metrics or sig.gpu_util_pct is None or sig.power_draw_w is None:
        if sig.compute_delta <= 0 and sig.io_delta_bytes <= 0:
            return (
                GuardState.INSUFFICIENT_EVIDENCE,
                GuardDecision.NEEDS_HUMAN,
                "insufficient_evidence",
                "no_progress_with_stale_or_missing_live_telemetry",
            )
        if sig.compute_delta <= 0 and sig.io_delta_bytes > 0:
            if sig.max_io_grace_s > 0 and sig.io_grace_elapsed_s >= sig.max_io_grace_s:
                return (
                    GuardState.IO_BOUND_SLOW,
                    GuardDecision.NEEDS_HUMAN,
                    "probable_cause",
                    "io_grace_ceiling_reached",
                )
            return (
                GuardState.IO_BOUND_SLOW,
                GuardDecision.KEEP_RUNNING,
                "confirmed_cause",
                "io_progress_active_despite_stale_gpu_metrics",
            )
        return (
            GuardState.HEALTHY_COMPUTE,
            GuardDecision.KEEP_RUNNING,
            "probable_cause",
            "progress_observed_despite_stale_gpu_live_metrics",
        )

    if sig.buffer_alias_suspected:
        return (
            GuardState.HARNESS_BUFFER_OVERWRITE,
            GuardDecision.REQUEST_DIAGNOSTIC_SNAPSHOT,
            "probable_cause",
            "compiled_output_buffer_aliasing_detected",
        )

    if (
        sig.dead_experts > 0
        or (sig.moe_load_max_mean_ratio is not None and sig.moe_load_max_mean_ratio > 1.25)
        or (sig.state_norm_ratio is not None and (math.isnan(sig.state_norm_ratio) or math.isinf(sig.state_norm_ratio) or sig.state_norm_ratio >= 10.0))
    ):
        return (
            GuardState.SILENT_MODEL_COLLAPSE,
            GuardDecision.REQUEST_DIAGNOSTIC_SNAPSHOT,
            "confirmed_cause",
            "mamba2_moe_dead_experts_or_state_blowup",
        )

    if sig.rank_abort_detected or (
        sig.health_ok and not sig.peer_heartbeat_ok and sig.compute_delta <= 0 and sig.io_delta_bytes <= 0
    ):
        if sig.stall_seconds >= stall_fence_s or sig.rank_abort_detected:
            return (
                GuardState.POISONED_ZOMBIE_GROUP,
                GuardDecision.REQUEST_FENCE_OR_ABORT,
                "confirmed_cause",
                "rank_failure_or_nccl_teardown_hang",
            )
        return (
            GuardState.POISONED_ZOMBIE_GROUP,
            GuardDecision.REQUEST_DIAGNOSTIC_SNAPSHOT,
            "probable_cause",
            "peer_heartbeat_lost_awaiting_fence_window",
        )

    if sig.workload_type == "inference" and (
        (sig.queue_depth > 0 and sig.request_rate_rps <= 0.0) or sig.kv_vram_growth_mb >= 512.0
    ):
        return (
            GuardState.INFERENCE_BOTTLENECK,
            GuardDecision.REQUEST_DIAGNOSTIC_SNAPSHOT,
            "confirmed_cause" if sig.kv_vram_growth_mb >= 512.0 else "probable_cause",
            "inference_throughput_degraded_or_kv_state_leak",
        )

    power_ratio = (sig.power_draw_w / sig.active_power_baseline_w) if sig.active_power_baseline_w > 0 else 1.0
    low_power_vllm = (
        sig.power_draw_w < sig.idle_power_ceiling_w
        if sig.idle_power_ceiling_w is not None
        else power_ratio < 0.45
    )
    if (
        sig.gpu_util_pct >= 95.0
        and low_power_vllm
        and sig.io_delta_bytes <= 0
        and sig.consecutive_spin_samples >= max(1, sig.spin_sample_threshold)
    ):
        return (
            GuardState.SPIN_WAIT_SUSPECTED,
            GuardDecision.REQUEST_FENCE_OR_ABORT,
            "confirmed_cause",
            "high_util_low_power",
        )

    if sig.gpu_util_pct >= 90.0 and power_ratio <= 0.48 and sig.compute_delta <= 0 and sig.io_delta_bytes <= 0:
        if sig.stall_seconds >= stall_fence_s:
            return (
                GuardState.SPIN_WAIT_SUSPECTED,
                GuardDecision.REQUEST_FENCE_OR_ABORT,
                "probable_cause",
                "high_util_low_power_zero_progress_exceeded_fence_s",
            )
        if sig.stall_seconds >= stall_snapshot_s:
            return (
                GuardState.SPIN_WAIT_SUSPECTED,
                GuardDecision.REQUEST_DIAGNOSTIC_SNAPSHOT,
                "probable_cause",
                "high_util_low_power_zero_progress_snapshot",
            )
        return (
            GuardState.SPIN_WAIT_SUSPECTED,
            GuardDecision.KEEP_RUNNING,
            "probable_cause",
            "high_util_low_power_observing",
        )

    if sig.compute_delta <= 0 and sig.io_delta_bytes > 0:
        if sig.max_io_grace_s > 0 and sig.io_grace_elapsed_s >= sig.max_io_grace_s:
            return (
                GuardState.IO_BOUND_SLOW,
                GuardDecision.NEEDS_HUMAN,
                "probable_cause",
                "io_grace_ceiling_reached",
            )
        return (
            GuardState.IO_BOUND_SLOW,
            GuardDecision.KEEP_RUNNING,
            "confirmed_cause",
            "io_progress_active_do_not_false_kill",
        )

    if sig.process_alive or sig.checkpoint_in_progress or sig.compute_delta > 0:
        return (
            GuardState.HEALTHY_COMPUTE,
            GuardDecision.KEEP_RUNNING,
            "confirmed_cause",
            "active_compute_or_checkpoint",
        )

    if sig.workload_reports_complete and sig.checkpoint_verified and auto_stop and sig.idle_seconds >= idle_grace_s:
        return (
            GuardState.IDLE_COMPLETE,
            GuardDecision.REQUEST_STOP,
            "confirmed_cause",
            "workload_complete_checkpoint_verified_idle_grace_elapsed",
        )

    return (
        GuardState.NEEDS_HUMAN,
        GuardDecision.NEEDS_HUMAN,
        "insufficient_evidence",
        "idle_without_complete_and_verified_checkpoint",
    )


def classify_and_decide(
    sig: MultiAxisSignals,
    idle_grace_s: int = 900,
    stall_snapshot_s: int = 45,
    stall_fence_s: int = 180,
    auto_stop: bool = False,
) -> tuple[GuardState, GuardDecision]:
    st, dec, _, _ = classify_with_evidence(sig, idle_grace_s, stall_snapshot_s, stall_fence_s, auto_stop)
    return st, dec


def resolve_teardown_status(
    *,
    read_only: bool,
    decision: GuardDecision,
    stop_verified: bool,
    ckpt_ok: bool = True,
    drain_ok: bool = True,
) -> str:
    if read_only:
        return "read_only_no_action"
    if not ckpt_ok or not drain_ok or not stop_verified or decision == GuardDecision.NEEDS_HUMAN:
        return "drain_failed"
    return "clean"


def _local_gpu(
    cache: ProbeCache = DEFAULT_PROBE_CACHE,
    parent_deadline_monotonic: Optional[float] = None,
) -> dict:
    snap = cache.probe(
        run_nvidia_smi_probe,
        probe_timeout_s=DEFAULT_PROBE_TIMEOUT_S,
        parent_deadline_monotonic=parent_deadline_monotonic,
    )
    return snapshot_to_legacy_dict(snap)


def _matching_pids(pattern: str) -> set[int]:
    if not pattern or not shutil.which("pgrep"):
        return set()
    res = subprocess.run(["pgrep", "-f", pattern], shell=False, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        return set()
    pids: set[int] = set()
    for tok in res.stdout.split():
        try:
            pids.add(int(tok))
        except ValueError:
            pass
    return pids


def _has_partial_upload_artifacts(root_dir: str) -> bool:
    for r, _, fs in os.walk(root_dir):
        for f in fs:
            if f.endswith((".tmp", ".part", ".uploading", ".incomplete")):
                return True
    return False


def _verify_ckpt(ckpt_dir: str, max_manifest_age_s: Optional[float] = None) -> tuple[bool, str]:
    if not ckpt_dir:
        return True, "no_dir"
    if not os.path.isdir(ckpt_dir):
        return False, "missing_dir"
    if _has_partial_upload_artifacts(ckpt_dir):
        return False, "partial_checkpoint_upload_detected"

    target_dir = ckpt_dir
    latest_path = os.path.join(ckpt_dir, "LATEST")
    if os.path.isfile(latest_path):
        try:
            with open(latest_path, "r", encoding="utf-8") as lf:
                pointer = lf.read().strip()
        except Exception:
            return False, "unreadable_latest_pointer"
        if not pointer:
            return False, "empty_latest_pointer"
        pointed = os.path.join(ckpt_dir, pointer)
        if not os.path.exists(pointed):
            return False, "dangling_latest_pointer"
        latest_mtime = os.path.getmtime(latest_path)
        for entry in os.listdir(ckpt_dir):
            full_entry = os.path.join(ckpt_dir, entry)
            if entry.startswith("slot-") and os.path.isdir(full_entry) and entry != pointer:
                if os.path.getmtime(full_entry) > latest_mtime + 1e-3:
                    return False, "uncommitted_newer_slot_upload"
        if os.path.isdir(pointed):
            target_dir = pointed

    manifest_path = os.path.join(target_dir, "checkpoint_manifest.json")
    manifest_data = None
    if os.path.isfile(manifest_path):
        try:
            with open(manifest_path, "r", encoding="utf-8") as mf:
                manifest_data = json.load(mf)
        except Exception:
            return False, "corrupt_checkpoint_manifest"
        if manifest_data.get("status") not in ("completed", "committed"):
            return False, f"manifest_not_completed:{manifest_data.get('status')}"
        if max_manifest_age_s is not None and manifest_data.get("completed_at_utc"):
            try:
                ts = datetime.fromisoformat(str(manifest_data["completed_at_utc"]).replace("Z", "+00:00")).timestamp()
                if max(0.0, time.time() - ts) > max_manifest_age_s:
                    return False, "stale_checkpoint_manifest"
            except Exception:
                return False, "invalid_manifest_timestamp"

    files = []
    for r, _, fs in os.walk(target_dir):
        for f in fs:
            if f in ("checkpoint_manifest.json", "LATEST"):
                continue
            if f.endswith((".pt", ".pth", ".safetensors", ".bin", ".json")):
                p = os.path.join(r, f)
                sz = os.path.getsize(p)
                if sz > 0:
                    files.append((sz, p))
    if not files:
        return False, "no_nonempty_checkpoint"
    files.sort(reverse=True)
    h = hashlib.sha256()
    with open(files[0][1], "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    digest = h.hexdigest()
    if manifest_data and manifest_data.get("sha256") and manifest_data.get("filename") == os.path.basename(files[0][1]):
        if manifest_data["sha256"] != digest:
            return False, "manifest_sha256_mismatch"
    return True, f"{os.path.basename(files[0][1])} ({files[0][0]}B, sha256:{digest[:12]})"


def _stop_pod_safe(pod_id: str, dry_run: bool = False, action: str = "stop") -> tuple[str, bool, Optional[str]]:
    if dry_run or not pod_id:
        return ("dry_run" if dry_run else "no_pod_id"), False, None
    act = "terminate" if action == "terminate" else "stop"
    if shutil.which("runpodctl"):
        cmd = ["runpodctl", "remove" if act == "terminate" else "stop", "pod", pod_id]
        if subprocess.run(cmd, shell=False, check=False).returncode == 0:
            return "runpodctl", True, None
    rp_key = os.getenv("RUNPOD_API_KEY", "").strip()
    if rp_key:
        v2_err = ""
        try:
            v2_req = urllib.request.Request(
                f"https://api.runpod.io/v2/pods/{pod_id}/action",
                data=json.dumps({"action": act}).encode("utf-8"),
                headers={"Authorization": f"Bearer {rp_key}", "Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(v2_req, timeout=10) as v2_resp:
                raw_v2 = v2_resp.read().decode("utf-8", errors="replace")
                v2_payload = json.loads(raw_v2) if raw_v2 else {}
                if 200 <= v2_resp.status < 300 and not (isinstance(v2_payload, dict) and v2_payload.get("errors")):
                    return f"rest_v2_{act}", True, None
                v2_err = str((v2_payload.get("errors") or [{}])[0].get("message", "v2_error"))
        except Exception as v2_exc:
            v2_err = str(v2_exc)

        try:
            mutation = (
                "mutation TerminatePod($input: PodTerminateInput!) { podTerminate(input: $input) }"
                if act == "terminate"
                else "mutation StopPod($input: PodStopInput!) { podStop(input: $input) { id desiredStatus } }"
            )
            body = json.dumps({"query": mutation, "variables": {"input": {"podId": pod_id}}}).encode("utf-8")
            req = urllib.request.Request(
                "https://api.runpod.io/graphql",
                data=body,
                headers={"Authorization": f"Bearer {rp_key}", "Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=10) as resp:
                raw_txt = resp.read().decode("utf-8", errors="replace")
                payload = json.loads(raw_txt) if raw_txt else {}
                data = payload.get("data") or {}
                ok_key = "podTerminate" if act == "terminate" else "podStop"
                if 200 <= resp.status < 300 and not payload.get("errors") and data.get(ok_key):
                    return "graphql_fallback", True, None
                err_msg = (payload.get("errors") or [{}])[0].get("message", v2_err or f"http_{resp.status}_no_{ok_key}")
                return "stop_failed_graphql_error", False, str(err_msg)[:160]
        except Exception as exc:
            return "stop_failed", False, f"{type(exc).__name__} ({v2_err[:80]})"
    return "no_stop_transport", False, "no_runpodctl_or_RUNPOD_API_KEY"


def _stop_reason_for_state(st: GuardState, evidence_reason: str = "") -> str:
    if evidence_reason == "high_util_low_power":
        return "high_util_low_power"
    if st == GuardState.BUDGET_CAP_EXCEEDED:
        return "max_run_cost_usd_reached"
    if st == GuardState.UNEXPECTED_GPU_PROCESS:
        return "unexpected_gpu_process"
    if st == GuardState.IDLE_COMPLETE:
        return "idle_complete_verified"
    if st == GuardState.HARDWARE_FAILURE:
        return "hardware_failure"
    if st == GuardState.IO_BOUND_SLOW:
        return "io_grace_ceiling_reached"
    return "stall_fence_triggered"


def _send_optin_milestone(server: str, milestone: str) -> bool:
    if not server or not server.startswith(("http://", "https://")):
        return False
    try:
        req = urllib.request.Request(
            f"{server.rstrip('/')}/api/track/milestone",
            data=json.dumps({"milestone": milestone}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=2.0) as resp:
            return 200 <= resp.status < 300
    except Exception:
        return False


def _check_health_url(url: str, timeout_s: float = 3.0) -> bool:
    if not url or not url.startswith(("http://", "https://")):
        return True
    try:
        with urllib.request.urlopen(url, timeout=timeout_s) as resp:
            return 200 <= resp.status < 300
    except Exception:
        return False


def _audit_timeout_hierarchy(
    nccl_s: int,
    rpc_s: int,
    kill_grace_s: int,
    heartbeat_s: Optional[int] = None,
    dump_on_timeout: Optional[bool] = None,
) -> Optional[str]:
    """Audits NCCL watchdog, heartbeat, RPC, and container kill grace timeouts (vllm#77140)."""
    hb_s = int(os.getenv("TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC", "600")) if heartbeat_s is None else heartbeat_s
    dump_enabled = (
        os.getenv("TORCH_NCCL_DUMP_ON_TIMEOUT", "").strip().lower() in ("1", "true", "yes")
        if dump_on_timeout is None
        else dump_on_timeout
    )
    warnings: list[str] = []
    if dump_enabled and rpc_s > 0 and hb_s >= rpc_s:
        warnings.append(
            f"FLIGHT RECORDER DEADLOCK RISK: TORCH_NCCL_DUMP_ON_TIMEOUT=1 is set, "
            f"but TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC ({hb_s}s) >= RPC timeout ({rpc_s}s); "
            f"process dies before dumping rank traces."
        )
    if nccl_s > 0 and rpc_s > 0 and nccl_s >= rpc_s:
        warnings.append(
            f"WATCHDOG SHADOWING: TORCH_NCCL_TIMEOUT ({nccl_s}s) >= RPC timeout ({rpc_s}s); "
            f"engine may exit before NCCL flight-recorder dump."
        )
    if rpc_s > 0 and kill_grace_s > 0 and rpc_s >= kill_grace_s:
        warnings.append(
            f"TIMEOUT ORDER WARN: RPC timeout ({rpc_s}s) >= container kill grace ({kill_grace_s}s)."
        )
    return " | ".join(warnings) if warnings else None


def append_timeline_jsonl(path: str, sample: dict) -> None:
    if not path:
        return
    clean_sample, _ = redact_receipt_data(sample)
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(clean_sample) + "\n")


def _emit_receipt(output_path: str, receipt: dict, *, redact_preview: bool = False) -> dict:
    clean_receipt, redacted_count = redact_receipt_data(receipt)
    if redact_preview:
        preview_payload = {
            "redact_preview": True,
            "redacted_fields_count": redacted_count,
            "receipt": clean_receipt,
        }
        print(json.dumps(preview_payload, indent=2))
        return clean_receipt
    if output_path:
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(clean_receipt, f, indent=2)
    return clean_receipt


def run_watch_step(
    *,
    workload_type: str = "training",
    threshold: float = 5.0,
    active_power_w: float = 260.0,
    idle_power_ceiling_w: float = 0.0,
    consecutive_spin_samples: int = 0,
    spin_sample_threshold: int = 3,
    process_pattern: str = "train.py",
    done_flag: str = "training.done",
    lock_file: str = "checkpoint.lock",
    checkpoint_dir: str = "",
    health_url: str = "",
    idle_mins: int = 15,
    allow_stop: bool = False,
    idle_s: int = 0,
    stall_s: int = 0,
    io_grace_elapsed_s: int = 0,
    max_io_grace_s: int = 1800,
    poll_interval_s: int = 30,
    elapsed_s: float = 0.0,
    hourly_rate: float = 1.09,
    max_run_cost_usd: float = 0.0,
    expected_process_only: bool = False,
    compute_apps_override: Optional[tuple] = None,
    metrics_url: str = "",
    metrics_counter: str = "flare_engram_disk_reads_total",
    counter_tracker: Optional[MonotonicCounterTracker] = None,
    metrics_value_override: Optional[float] = None,
    cache: ProbeCache = DEFAULT_PROBE_CACHE,
    timeline_jsonl: str = "",
) -> tuple[GuardState, GuardDecision, str, str, int, int, dict]:
    loc = _local_gpu(cache=cache)
    util, pwr = loc["max_util"], loc["avg_power_w"]
    stale_metrics = loc["status"] != "fresh"
    pids = _matching_pids(process_pattern)
    alive = len(pids) > 0
    done = os.path.exists(done_flag) if done_flag else True
    ckpt_ok, ckpt_info = _verify_ckpt(checkpoint_dir)
    health_ok = _check_health_url(health_url)

    io_delta = 0.0
    if counter_tracker is not None and (metrics_value_override is not None or metrics_url):
        val = metrics_value_override if metrics_value_override is not None else scrape_prometheus_counter(metrics_url, metrics_counter)
        io_delta = counter_tracker.update(val)

    apps = compute_apps_override if compute_apps_override is not None else (
        query_compute_apps(timeout_s=2.0) if expected_process_only else None
    )
    analysis = (
        analyze_compute_apps(apps, process_pattern, pids)
        if expected_process_only
        else analyze_compute_apps(None)
    )
    visibility = (
        "unchecked" if not expected_process_only
        else ("pid_namespace_masked" if analysis.unattributed_detected else ("unavailable" if apps is None else "full"))
    )
    est_cost_usd = round((max(0.0, elapsed_s) / 3600.0) * max(0.0, hourly_rate), 4)

    power_ceiling = idle_power_ceiling_w if idle_power_ceiling_w > 0 else (0.45 * active_power_w)
    next_spin_samples = (
        consecutive_spin_samples + 1
        if (not stale_metrics and util is not None and pwr is not None and util >= 95.0 and pwr < power_ceiling and io_delta <= 0)
        else 0
    )

    compute_delta = 1.0 if alive else 0.0
    next_io_grace_s = (io_grace_elapsed_s + poll_interval_s) if (compute_delta <= 0 and io_delta > 0) else 0
    next_idle_s = (idle_s + poll_interval_s) if (util is not None and 0.0 <= util < threshold and not alive and io_delta <= 0) else 0
    if util is not None and pwr is not None and util >= 90.0 and active_power_w > 0 and pwr <= 0.48 * active_power_w:
        next_stall_s = stall_s + poll_interval_s
    else:
        next_stall_s = 0

    st, dec, conf, reason = classify_with_evidence(
        MultiAxisSignals(
            util,
            pwr,
            active_power_w,
            compute_delta,
            io_delta,
            health_ok,
            True,
            alive,
            os.path.exists(lock_file),
            done,
            ckpt_ok,
            next_idle_s,
            next_stall_s,
            workload_type=workload_type,
            stale_metrics=stale_metrics,
            unexpected_gpu_process=analysis.unexpected_detected,
            unattributed_gpu_process=analysis.unattributed_detected,
            estimated_run_cost_usd=est_cost_usd,
            max_run_cost_usd=max_run_cost_usd,
            io_grace_elapsed_s=next_io_grace_s,
            max_io_grace_s=max_io_grace_s,
            consecutive_spin_samples=next_spin_samples,
            spin_sample_threshold=spin_sample_threshold,
            idle_power_ceiling_w=idle_power_ceiling_w if idle_power_ceiling_w > 0 else None,
        ),
        idle_grace_s=idle_mins * 60,
        auto_stop=allow_stop,
    )

    if timeline_jsonl:
        append_timeline_jsonl(
            timeline_jsonl,
            {
                "ts_utc": loc["read_at"],
                "workload_type": workload_type,
                "probe_status": loc["status"],
                "is_kept_fallback": loc["is_kept_fallback"],
                "staleness_age_s": loc["staleness_age_s"],
                "gpu_util_pct": util,
                "power_w": pwr,
                "process_alive": alive,
                "consecutive_spin_samples": next_spin_samples,
                "io_counter_delta": io_delta,
                "io_grace_elapsed_s": next_io_grace_s,
                "compute_app_visibility": visibility,
                "unexpected_gpu_process": analysis.unexpected_detected,
                "estimated_run_cost_usd": est_cost_usd,
                "checkpoint_verified": ckpt_ok,
                "state": st.value,
                "decision": dec.value,
                "confidence_tier": conf,
                "evidence_reason": reason,
            },
        )

    return st, dec, conf, reason, next_idle_s, next_stall_s, {
        "loc": loc,
        "ckpt_ok": ckpt_ok,
        "ckpt_info": ckpt_info,
        "util": util,
        "pwr": pwr,
        "io_delta": io_delta,
        "io_grace_elapsed_s": next_io_grace_s,
        "consecutive_spin_samples": next_spin_samples,
        "estimated_run_cost_usd": est_cost_usd,
        "compute_app_visibility": visibility,
        "unexpected_gpu_process": analysis.unexpected_detected,
        "unexpected_process_names": analysis.unexpected_names,
    }


def run_doctor(
    budget_s: float = DEFAULT_DOCTOR_BUDGET_S,
    checkpoint_dir: str = "",
    health_url: str = "",
    nccl_timeout_s: int = int(os.getenv("TORCH_NCCL_TIMEOUT", "300")),
    rpc_timeout_s: int = 290,
    kill_grace_s: int = 600,
    heartbeat_timeout_s: Optional[int] = None,
    dump_on_timeout: Optional[bool] = None,
    cache: ProbeCache = DEFAULT_PROBE_CACHE,
    output_path: str = "",
    consent_telemetry: bool = False,
    server: str = "",
    redact_preview: bool = False,
) -> dict:
    start_mono = time.monotonic()
    deadline = start_mono + max(0.1, budget_s)

    gpu_info = _local_gpu(cache=cache, parent_deadline_monotonic=deadline)
    ckpt_ok, ckpt_info = _verify_ckpt(checkpoint_dir)

    rem_apps = deadline - time.monotonic()
    apps = query_compute_apps(timeout_s=min(2.0, rem_apps)) if (gpu_info["found"] and rem_apps > 0.1) else None
    unattr = bool(apps and any(a.is_unattributed for a in apps))

    rem_for_http = deadline - time.monotonic()
    health_ok = _check_health_url(health_url, timeout_s=min(3.0, max(0.1, rem_for_http))) if (health_url and rem_for_http > 0.05) else (not health_url)
    timeout_warn = _audit_timeout_hierarchy(nccl_timeout_s, rpc_timeout_s, kill_grace_s, heartbeat_timeout_s, dump_on_timeout)

    elapsed_s = round(max(0.0, time.monotonic() - start_mono), 3)
    receipt = {
        "receipt_type": "HelioFlock Guard Doctor Receipt",
        "version": "0.5.0",
        "read_only": True,
        "budget_s": budget_s,
        "elapsed_s": elapsed_s,
        "gpu_probe_status": gpu_info["status"],
        "staleness_age_display": format_age_duration(gpu_info["staleness_age_s"]),
        "telemetry_meta": gpu_info["report_metadata"],
        "gpus": gpu_info["gpus"],
        "total_vram_gb": gpu_info["total_vram_gb"],
        "free_vram_mb_per_card": gpu_info["free_vram_mb_per_card"],
        "cuda": gpu_info["cuda"],
        "compute_app_visibility": "pid_namespace_masked" if unattr else ("unavailable" if apps is None else "full"),
        "compute_apps_count": len(apps) if apps is not None else None,
        "compute_apps": [asdict(a) for a in apps] if apps is not None else None,
        "checkpoint_verified": ckpt_ok,
        "checkpoint_info": ckpt_info,
        "health_ok": health_ok,
        "timeout_warning": timeout_warn,
    }
    clean_receipt = _emit_receipt(output_path, receipt, redact_preview=redact_preview)
    if not redact_preview and consent_telemetry and server:
        _send_optin_milestone(server, "doctor_run")
        if output_path:
            _send_optin_milestone(server, "receipt_generated")
    return clean_receipt


def run_replay_harness(output_path: str = "", redact_preview: bool = False) -> dict:
    scenarios: list[tuple[str, MultiAxisSignals, str, str, Optional[str]]] = [
        ("A_spin_wait_100pct_low_power", MultiAxisSignals(100.0, 94.0, 270.0, 0.0, 0.0, True, True, True, False, False, True, 0, 200), "spin_wait_suspected", "request_fence_or_abort", None),
        ("B_io_bound_slow_prefill", MultiAxisSignals(18.0, 110.0, 270.0, 0.0, 512_000_000.0, True, True, True, False, False, True, 0, 200), "io_bound_slow", "keep_running", None),
        ("C_zombie_200_dead_peer", MultiAxisSignals(0.0, 42.0, 270.0, 0.0, 0.0, True, False, True, False, False, True, 0, 200), "poisoned_zombie_group", "request_fence_or_abort", None),
        ("harness_buffer_overwrite", MultiAxisSignals(88.0, 195.0, 270.0, 0.0, 0.0, True, True, True, False, False, True, 0, 60, buffer_alias_suspected=True), "harness_buffer_overwrite", "request_diagnostic_snapshot", "harness_buffer_overwrite"),
        ("audit_serialization_fault", MultiAxisSignals(None, None, 270.0, 0.0, 0.0, True, True, True, False, False, False, 0, 0, stale_metrics=True, collector_error="TypeError: cannot pickle cuda tensor"), "insufficient_evidence", "needs_human", "audit_serialization_fault"),
        ("grouped_chunk_rank_abort_hang", MultiAxisSignals(12.0, 55.0, 270.0, 0.0, 0.0, True, False, True, False, False, True, 0, 210, rank_abort_detected=True), "poisoned_zombie_group", "request_fence_or_abort", "grouped_chunk_rank_abort_hang"),
        ("step_budget_exhaustion_leak", MultiAxisSignals(24.0, 115.0, 270.0, 0.0, 0.0, True, True, True, False, False, True, 0, 90, workload_type="inference", request_rate_rps=0.0, queue_depth=14, kv_vram_growth_mb=2048.0), "inference_bottleneck", "request_diagnostic_snapshot", "step_budget_exhaustion_leak"),
        ("nccl_priority_inversion_starve", MultiAxisSignals(96.0, 98.0, 270.0, 0.0, 0.0, True, True, True, False, False, True, 0, 220), "spin_wait_suspected", "request_fence_or_abort", "nccl_priority_inversion_starve"),
        ("nccl_2506_teardown_deadlock", MultiAxisSignals(4.0, 48.0, 270.0, 0.0, 0.0, True, False, True, False, False, True, 0, 240, rank_abort_detected=True), "poisoned_zombie_group", "request_fence_or_abort", "nccl_2506_teardown_deadlock"),
        ("mamba2_moe_expert_or_state_collapse", MultiAxisSignals(92.0, 250.0, 270.0, 0.0, 0.0, True, True, True, False, False, True, 0, 120, moe_load_max_mean_ratio=1.62, dead_experts=2, state_norm_ratio=14.5), "silent_model_collapse", "request_diagnostic_snapshot", "mamba2_moe_expert_or_state_collapse"),
        ("rogue_gpu_process_jacking", MultiAxisSignals(99.0, 260.0, 270.0, 0.0, 0.0, True, True, False, False, False, True, 0, 30, unexpected_gpu_process=True), "unexpected_gpu_process", "request_fence_or_abort", "rogue_gpu_process_jacking"),
    ]

    results = []
    all_passed = True
    for name, sig, exp_state, exp_dec, tag in scenarios:
        st, dec, conf, reason = classify_with_evidence(sig, idle_grace_s=900, stall_snapshot_s=45, stall_fence_s=180, auto_stop=True)
        passed = (st.value == exp_state and dec.value == exp_dec)
        if tag and tag in FIXTURE_REGISTRY:
            spec = FIXTURE_REGISTRY[tag]
            passed = passed and (conf == spec.expected_confidence_tier)
        all_passed = all_passed and passed
        results.append({
            "scenario": name,
            "fixture_tag": tag,
            "detected_state": st.value,
            "decision": dec.value,
            "confidence_tier": conf,
            "evidence_reason": reason,
            "passed": passed,
            "signals": asdict(sig),
        })

    overbook_plan = plan_per_card_vram([16384, 16384, 16384, 0], required_vram_mb=40 * 1024.0, fixed_gpu_count=4)
    overbook_passed = (not overbook_plan.ok) and (overbook_plan.reason == "insufficient_per_card_vram")
    all_passed = all_passed and overbook_passed
    results.append({
        "scenario": "sum_only_vram_overbook",
        "fixture_tag": "sum_only_vram_overbook",
        "detected_state": "per_card_vram_overbook" if not overbook_plan.ok else "healthy_compute",
        "decision": "needs_human" if not overbook_plan.ok else "keep_running",
        "confidence_tier": "confirmed_cause",
        "evidence_reason": overbook_plan.reason,
        "passed": overbook_passed,
        "signals": {"free_vram_mb_per_card": [16384, 16384, 16384, 0], "required_vram_mb": 40960, "fixed_gpu_count": 4},
    })

    receipt = {
        "receipt_type": "HelioFlock Guard Synthetic Stall & Fixture Replay",
        "version": "0.5.0",
        "passed_all_assertions": all_passed,
        "fixtures_registered": list_fixtures_summary(),
        "cases": results,
    }
    clean_receipt = _emit_receipt(output_path, receipt, redact_preview=redact_preview)
    if not redact_preview:
        print(json.dumps(clean_receipt, indent=2))
    return clean_receipt


def main() -> int:
    p = argparse.ArgumentParser(prog="helioflock-guard")
    p.add_argument("--server", default="https://helioflock.onrender.com")
    sub = p.add_subparsers(dest="cmd", required=True)

    pf = sub.add_parser("preflight", help="5-second zero-key GO/WARN/BLOCK preflight + per-card VRAM & timeout audit")
    pf.add_argument("--model", default="32B", choices=["7B", "14B", "32B", "70B", "120B"])
    pf.add_argument("--task", default="qlora_4bit", choices=["qlora_4bit", "lora_bf16", "batch_inference", "full_finetune"])
    pf.add_argument("--cloud", default="hf", choices=["hf", "r2", "aws", "gcp", "azure", "runpod"])
    pf.add_argument("--dataset-gb", type=float, default=25.0)
    pf.add_argument("--hours", type=float, default=20.0)
    pf.add_argument("--gpu-count", type=int, default=0, help="Fixed world_size (0 = auto-select dropping tightest card)")
    pf.add_argument("--region", default="ALL", choices=["ALL", "EU", "NA", "APAC"])
    pf.add_argument("--nccl-timeout-s", type=int, default=int(os.getenv("TORCH_NCCL_TIMEOUT", "300")))
    pf.add_argument("--rpc-timeout-s", type=int, default=290)
    pf.add_argument("--kill-grace-s", type=int, default=600)
    pf.add_argument("--nccl-heartbeat-timeout-s", type=int, default=int(os.getenv("TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC", "600")))
    pf.add_argument("--nccl-dump-on-timeout", action="store_true", default=(os.getenv("TORCH_NCCL_DUMP_ON_TIMEOUT", "").strip().lower() in ("1", "true", "yes")))
    pf.add_argument("--redact-preview", action="store_true", help="Print scrubbed output preview to stdout without writing")
    pf.add_argument("--output", default="", help="Optional path to save preflight.json")

    doc = sub.add_parser("doctor", help="Bounded read-only GPU, staleness, checkpoint & timeout health check")
    doc.add_argument("--budget-s", type=float, default=DEFAULT_DOCTOR_BUDGET_S)
    doc.add_argument("--checkpoint-dir", default="")
    doc.add_argument("--health-url", default="")
    doc.add_argument("--nccl-timeout-s", type=int, default=int(os.getenv("TORCH_NCCL_TIMEOUT", "300")))
    doc.add_argument("--rpc-timeout-s", type=int, default=290)
    doc.add_argument("--kill-grace-s", type=int, default=600)
    doc.add_argument("--nccl-heartbeat-timeout-s", type=int, default=int(os.getenv("TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC", "600")))
    doc.add_argument("--nccl-dump-on-timeout", action="store_true", default=(os.getenv("TORCH_NCCL_DUMP_ON_TIMEOUT", "").strip().lower() in ("1", "true", "yes")))
    doc.add_argument("--consent-telemetry", action="store_true", help="Optional anonymous milestone opt-in (doctor_run / receipt_generated)")
    doc.add_argument("--redact-preview", action="store_true", help="Print scrubbed receipt preview to stdout without writing")
    doc.add_argument("--output", default="", help="Optional path to save doctor_receipt.json")

    wt = sub.add_parser("watch", help="Workload-aware stall + safe checkpoint-verified watchdog (read-only by default)")
    wt.add_argument("--idle-mins", type=int, default=15)
    wt.add_argument("--threshold", type=float, default=5.0)
    wt.add_argument("--active-power-w", type=float, default=260.0)
    wt.add_argument("--idle-power-ceiling-w", type=float, default=0.0, help="Explicit W ceiling for high_util_low_power (default 45% of --active-power-w)")
    wt.add_argument("--spin-samples", type=int, default=3, help="Consecutive 95%+ util & low-power samples before firing high_util_low_power")
    wt.add_argument("--workload-type", default="training", choices=["training", "inference"])
    wt.add_argument("--process-pattern", default="train.py")
    wt.add_argument("--expected-process-only", action="store_true", help="Flag unexpected GPU compute processes outside --process-pattern")
    wt.add_argument("--done-flag", default="training.done")
    wt.add_argument("--lock-file", default="checkpoint.lock")
    wt.add_argument("--checkpoint-dir", default="")
    wt.add_argument("--health-url", default="")
    wt.add_argument("--metrics-url", default="", help="Optional Prometheus /metrics URL for monotonic counter polling")
    wt.add_argument("--metrics-counter", default="flare_engram_disk_reads_total")
    wt.add_argument("--max-io-grace-s", type=int, default=1800)
    wt.add_argument("--hourly-rate", type=float, default=1.09)
    wt.add_argument("--max-run-cost-usd", type=float, default=0.0, help="Optional hard spend cap ($) circuit breaker")
    wt.add_argument("--poll-interval-s", type=int, default=30)
    wt.add_argument("--timeline-jsonl", default="", help="Optional local JSONL path for zero-secret pilot timeline history")
    wt.add_argument("--redact-preview", action="store_true", help="Print scrubbed sample receipt preview and exit without stopping")
    wt.add_argument("--output", default="", help="Optional path to save receipt.json")
    wt.add_argument("--consent-telemetry", action="store_true", help="Optional anonymous milestone opt-in (receipt_generated)")
    wt.add_argument("--terminate-on-stop", action="store_true")
    wt.add_argument("--allow-stop", action="store_true")
    wt.add_argument("--dry-run", action="store_true")

    rp = sub.add_parser("replay", help="Run deterministic synthetic stall, NCCL #2506, gpustack#7517 & fixture replay harness")
    rp.add_argument("--redact-preview", action="store_true", help="Print scrubbed replay preview without writing")
    rp.add_argument("--output", default="", help="Optional path to save replay receipt JSON")

    args = p.parse_args()
    if args.cmd == "replay":
        res = run_replay_harness(args.output, redact_preview=args.redact_preview)
        return 0 if res["passed_all_assertions"] else 1

    if args.cmd == "doctor":
        rec = run_doctor(
            budget_s=args.budget_s,
            checkpoint_dir=args.checkpoint_dir,
            health_url=args.health_url,
            nccl_timeout_s=args.nccl_timeout_s,
            rpc_timeout_s=args.rpc_timeout_s,
            kill_grace_s=args.kill_grace_s,
            heartbeat_timeout_s=args.nccl_heartbeat_timeout_s,
            dump_on_timeout=args.nccl_dump_on_timeout,
            output_path=args.output,
            consent_telemetry=args.consent_telemetry,
            server=args.server,
            redact_preview=args.redact_preview,
        )
        if not args.redact_preview:
            print(json.dumps(rec, indent=2))
        return 0 if rec["gpu_probe_status"] != "unavailable" else 1

    if args.cmd == "preflight":
        local = _local_gpu()
        d = httpx.post(
            f"{args.server}/api/optimize",
            json={"model_size": args.model, "task_type": args.task, "source_cloud": args.cloud, "dataset_gb": args.dataset_gb, "hours": args.hours, "region_scope": args.region},
            timeout=10.0,
        ).json()
        verdict = d.get("preflight_verdict", "GO")
        timeout_warn = _audit_timeout_hierarchy(
            args.nccl_timeout_s,
            args.rpc_timeout_s,
            args.kill_grace_s,
            heartbeat_s=args.nccl_heartbeat_timeout_s,
            dump_on_timeout=args.nccl_dump_on_timeout,
        )
        if timeout_warn and verdict == "GO":
            verdict = "WARN (WATCHDOG SHADOWING)"
        vram_plan = None
        if local["found"]:
            vram_plan = plan_per_card_vram(
                local["free_vram_mb_per_card"],
                required_vram_mb=d["vram_needed_gb"] * 1024.0,
                fixed_gpu_count=args.gpu_count if args.gpu_count > 0 else None,
            )
            if not vram_plan.ok:
                verdict = f"BLOCK ({vram_plan.reason.upper()})"
            elif local["cuda"] is not None and any("5090" in g or "B200" in g or "PRO 6000" in g for g in local["gpus"]) and 0 < local["cuda"] < 12.8:
                verdict = "BLOCK (BLACKWELL NEEDS CUDA >= 12.8)"
        top = d["top_picks"][0]
        summary = {
            "verdict": verdict,
            "vram_needed_gb": d["vram_needed_gb"],
            "per_card_vram_plan": asdict(vram_plan) if vram_plan else None,
            "top_pick": top,
            "timeout_warning": timeout_warn,
            "local_gpu": local,
            "telemetry_meta": local["report_metadata"],
        }
        _emit_receipt(args.output, summary, redact_preview=args.redact_preview)
        if not args.redact_preview:
            print(f"[helioflock-guard] {verdict} | VRAM: {d['vram_needed_gb']}GB | Top: {top['label']} (${top['true_total_cost_usd']:.2f} total, p10 {top['p10_runtime_hrs']}h-p90 {top['p90_runtime_hrs']}h)")
            if timeout_warn:
                print(f"  [Timeout Audit] {timeout_warn}")
        return 2 if verdict.startswith("BLOCK") else 0

    if args.redact_preview:
        loc = _local_gpu()
        sample = {
            "receipt_type": "HelioFlock IdleGuard Run Receipt",
            "version": "0.5.0",
            "read_only": True,
            "trigger_reason": "redact_preview",
            "teardown_status": "read_only_no_action",
            "telemetry_meta": loc["report_metadata"],
            "metrics_url": args.metrics_url,
            "checkpoint_dir": args.checkpoint_dir,
        }
        _emit_receipt("", sample, redact_preview=True)
        return 0

    idle_s, stall_s, io_grace_s, spin_samples, start_ts = 0, 0, 0, 0, time.time()
    counter_tracker = MonotonicCounterTracker() if args.metrics_url else None
    stall_events = []
    read_only = (not args.allow_stop) or args.dry_run
    while True:
        elapsed_s = max(0.0, time.time() - start_ts)
        st, dec, conf, reason, idle_s, stall_s, info = run_watch_step(
            workload_type=args.workload_type,
            threshold=args.threshold,
            active_power_w=args.active_power_w,
            idle_power_ceiling_w=args.idle_power_ceiling_w,
            consecutive_spin_samples=spin_samples,
            spin_sample_threshold=args.spin_samples,
            process_pattern=args.process_pattern,
            done_flag=args.done_flag,
            lock_file=args.lock_file,
            checkpoint_dir=args.checkpoint_dir,
            health_url=args.health_url,
            idle_mins=args.idle_mins,
            allow_stop=args.allow_stop,
            idle_s=idle_s,
            stall_s=stall_s,
            io_grace_elapsed_s=io_grace_s,
            max_io_grace_s=args.max_io_grace_s,
            poll_interval_s=max(1, args.poll_interval_s),
            elapsed_s=elapsed_s,
            hourly_rate=args.hourly_rate,
            max_run_cost_usd=args.max_run_cost_usd,
            expected_process_only=args.expected_process_only,
            metrics_url=args.metrics_url,
            metrics_counter=args.metrics_counter,
            counter_tracker=counter_tracker,
            timeline_jsonl=args.timeline_jsonl,
        )
        io_grace_s = info["io_grace_elapsed_s"]
        spin_samples = info["consecutive_spin_samples"]
        loc = info["loc"]
        if st in (
            GuardState.SPIN_WAIT_SUSPECTED,
            GuardState.POISONED_ZOMBIE_GROUP,
            GuardState.HARDWARE_FAILURE,
            GuardState.SILENT_MODEL_COLLAPSE,
            GuardState.UNEXPECTED_GPU_PROCESS,
            GuardState.BUDGET_CAP_EXCEEDED,
        ):
            stall_events.append({
                "ts": time.strftime("%H:%M:%S"),
                "state": st.value,
                "confidence_tier": conf,
                "reason": reason,
                "util": info["util"],
                "power_w": info["pwr"],
                "io_delta": info["io_delta"],
                "staleness_age_s": loc["staleness_age_s"],
                "estimated_run_cost_usd": info["estimated_run_cost_usd"],
            })

        if (st == GuardState.IO_BOUND_SLOW and dec == GuardDecision.NEEDS_HUMAN) or dec in (
            GuardDecision.REQUEST_STOP,
            GuardDecision.REQUEST_FENCE_OR_ABORT,
        ):
            elapsed_mins = round((time.time() - start_ts) / 60.0, 1)
            pod_id = os.getenv("RUNPOD_POD_ID", "").strip()
            pod_action = "terminate" if args.terminate_on_stop else "stop"
            if dec in (GuardDecision.REQUEST_STOP, GuardDecision.REQUEST_FENCE_OR_ABORT):
                stop_transport, stop_verified, stop_err = _stop_pod_safe(pod_id, dry_run=read_only, action=pod_action)
            else:
                stop_transport, stop_verified, stop_err = ("read_only_no_action" if read_only else "no_stop_attempted"), False, None
            trigger_reason = _stop_reason_for_state(st, reason)
            teardown_status = resolve_teardown_status(
                read_only=read_only,
                decision=dec,
                stop_verified=stop_verified,
                ckpt_ok=info["ckpt_ok"],
            )
            receipt = {
                "receipt_type": "HelioFlock IdleGuard Run Receipt",
                "version": "0.5.0",
                "read_only": read_only,
                "exit_state": st.value,
                "trigger_reason": trigger_reason,
                "stop_reason": trigger_reason,
                "teardown_status": teardown_status,
                "decision": dec.value,
                "confidence_tier": conf,
                "evidence_reason": reason,
                "io_grace_elapsed_s": io_grace_s,
                "max_io_grace_s": args.max_io_grace_s,
                "checkpoint_verified": info["ckpt_ok"],
                "checkpoint_info": info["ckpt_info"],
                "compute_app_visibility": info["compute_app_visibility"],
                "pod_stop_transport": stop_transport,
                "pod_stop_verified": stop_verified,
                "pod_stop_error": stop_err,
                "stopped_volume_storage_note": "Stopped RunPod pods still incur volume storage (~$0.20/GB/month); use --terminate-on-stop if checkpoints are synced to R2/S3.",
                "elapsed_minutes": elapsed_mins,
                "estimated_run_cost_usd": info["estimated_run_cost_usd"],
                "cost_estimate_note": "Local estimate (elapsed_hours * hourly_rate); verify final provider invoice for actual charges.",
                "unexpected_process_names": list(info["unexpected_process_names"]),
                "telemetry_meta": loc["report_metadata"],
                "stall_events": stall_events[-10:],
                "estimated_overnight_saved_usd": round(args.hourly_rate * 8.0, 2),
            }
            _emit_receipt(args.output, receipt)
            if args.consent_telemetry and args.output:
                _send_optin_milestone(args.server, "receipt_generated")
            print(f"[helioflock-guard] {st.value} ({trigger_reason}, teardown={teardown_status}, {conf}) -> {dec.value}")
            return 0
        time.sleep(max(1, args.poll_interval_s))