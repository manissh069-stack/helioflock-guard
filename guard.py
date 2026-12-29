"""
HelioFlock IdleGuard V4.5 - Zero-Signup Pod Watchdog, Static/Live Telemetry & 3-Axis Stall Classifier
MIT License | shell=False | Read-only default | Zero outbound data unless --consent-telemetry is passed.
"""
import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
import hashlib
import json
import math
import os
import re
import shutil
import signal
import socket
import subprocess
import threading
import time
from typing import Any, Callable, Optional
import urllib.request

DEFAULT_PROBE_TIMEOUT_S = 5.0

_SENSITIVE_KEY_RE = re.compile(
    r"^(r2_|aws_|hf_token|hugging_face|admin_key|credential_encryption_key|database_url|runpod_api_key|"
    r"x-admin-key|x-api-key|x-runpod-key|authorization|.*_api_key$|.*_secret.*$|.*_token$|.*_password$)",
    re.IGNORECASE,
)
_INLINE_SECRET_RES = (
    (re.compile(r"\b(R2_[A-Z0-9_]+|AWS_[A-Z0-9_]+|HF_TOKEN|HUGGING_FACE_HUB_TOKEN|[A-Z0-9_]+_API_KEY)\s*=\s*[^\s,;]+", re.IGNORECASE), r"\1=[REDACTED]"),
    (re.compile(r"\bBearer\s+[A-Za-z0-9._\-]{8,}", re.IGNORECASE), "Bearer [REDACTED]"),
    (re.compile(r"\bhf_(?:live|trial)_[A-Za-z0-9]{6,}\b"), "[REDACTED_KEY]"),
    (re.compile(r"\bhf_[A-Za-z0-9]{16,}\b"), "[REDACTED_HF_TOKEN]"),
    (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), "[REDACTED_AWS_KEY]"),
    (re.compile(r"\bsk-[A-Za-z0-9_\-]{16,}\b"), "[REDACTED_KEY]"),
)
_PRIVATE_IP_RE = re.compile(
    r"\b(?:"
    r"10\.(?:\d{1,3}\.){2}\d{1,3}|"
    r"192\.168\.\d{1,3}\.\d{1,3}|"
    r"169\.254\.\d{1,3}\.\d{1,3}|"
    r"172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}|"
    r"100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}"
    r")\b"
)


def redact_receipt_data(obj: Any) -> tuple[Any, int]:
    """Scrub R2_*, AWS_*, HF_TOKEN, *_API_KEY, private IPs, and hostnames before exporting."""
    try:
        hostname = socket.gethostname() or ""
    except Exception:
        hostname = ""
    env_secrets = [v.strip() for k, v in os.environ.items() if _SENSITIVE_KEY_RE.match(k) and v and len(v.strip()) >= 6]
    counter = [0]

    def _clean_str(s: str) -> str:
        out = s
        for sec in env_secrets:
            if sec in out:
                out = out.replace(sec, "[REDACTED]")
                counter[0] += 1
        for rx, repl in _INLINE_SECRET_RES:
            out, n = rx.subn(repl, out)
            counter[0] += n
        out, n_ip = _PRIVATE_IP_RE.subn("[REDACTED_IP]", out)
        counter[0] += n_ip
        if hostname and len(hostname) >= 3 and hostname != "localhost" and hostname in out:
            out = out.replace(hostname, "[REDACTED_HOST]")
            counter[0] += 1
        return out

    def _walk(node: Any) -> Any:
        if isinstance(node, dict):
            res = {}
            for k, v in node.items():
                if _SENSITIVE_KEY_RE.match(str(k)):
                    if v not in (None, "", "[REDACTED]"):
                        counter[0] += 1
                    res[k] = "[REDACTED]" if v not in (None, "") else v
                else:
                    res[k] = _walk(v)
            return res
        if isinstance(node, (list, tuple)):
            return [_walk(i) for i in node]
        if isinstance(node, str):
            return _clean_str(node)
        return node

    return _walk(obj), counter[0]


class GuardState(str, Enum):
    HEALTHY_COMPUTE = "healthy_compute"
    IO_BOUND_SLOW = "io_bound_slow"
    SPIN_WAIT_SUSPECTED = "spin_wait_suspected"
    POISONED_ZOMBIE_GROUP = "poisoned_zombie_group"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    IDLE_COMPLETE = "idle_complete"
    NEEDS_HUMAN = "needs_human"


class GuardDecision(str, Enum):
    KEEP_RUNNING = "keep_running"
    REQUEST_CHECKPOINT = "request_checkpoint"
    REQUEST_DIAGNOSTIC_SNAPSHOT = "request_diagnostic_snapshot"
    REQUEST_FENCE_OR_ABORT = "request_fence_or_abort"
    REQUEST_STOP = "request_stop"
    NEEDS_HUMAN = "needs_human"


@dataclass
class GuardSignals:
    gpu_utilization: float
    process_alive: bool
    checkpoint_in_progress: bool
    workload_reports_complete: bool
    idle_seconds: int
    checkpoint_verified: bool = True
    power_draw_w: float = 250.0
    active_power_baseline_w: float = 250.0
    compute_delta: float = 1.0
    io_delta_bytes: float = 0.0
    health_ok: bool = True
    peer_heartbeat_ok: bool = True
    stall_seconds: int = 0
    stale_metrics: bool = False
    io_grace_elapsed_s: int = 0
    max_io_grace_s: int = 1800
    consecutive_spin_samples: int = 0
    spin_sample_threshold: int = 3


@dataclass(frozen=True)
class TelemetrySnapshot:
    status: str  # "fresh" | "kept_fallback" | "unavailable"
    is_kept_fallback: bool
    driver_version: Optional[str]
    gpu_names: tuple[str, ...]
    total_vram_mb: int
    free_vram_mb: Optional[int]
    utilization_pct: Optional[float]
    power_w: Optional[float]
    read_at: str
    devices_read_at: Optional[str]
    staleness_age_s: Optional[float]
    evidence_reason: str

    def to_report_metadata(self) -> dict:
        verified = self.status == "fresh" and not self.is_kept_fallback and self.driver_version is not None
        return {
            "driver_version": self.driver_version if verified else None,
            "driver_verified": verified,
            "is_kept_fallback": self.is_kept_fallback,
            "staleness_age_s": self.staleness_age_s,
            "devices_read_at": self.devices_read_at,
            "read_at": self.read_at,
            "evidence_reason": self.evidence_reason,
        }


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


class TelemetryCache:
    """In-memory only static-vs-live cache (survives timeouts only; drops on real errors)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._seq = 0
        self._has_cache = False
        self._driver: Optional[str] = None
        self._gpu_names: tuple[str, ...] = ()
        self._total_vram_mb = 0
        self._devices_read_at_iso: Optional[str] = None
        self._devices_read_mono: Optional[float] = None

    def read(
        self,
        runner: Optional[Callable[[float], dict]] = None,
        timeout_s: float = DEFAULT_PROBE_TIMEOUT_S,
        parent_deadline_mono: Optional[float] = None,
    ) -> TelemetrySnapshot:
        effective = timeout_s
        exhausted = False
        if parent_deadline_mono is not None:
            rem = parent_deadline_mono - time.monotonic()
            if rem <= 0:
                exhausted = True
                effective = 0.001
            else:
                effective = min(timeout_s, rem)

        with self._lock:
            self._seq += 1
            my_seq = self._seq

        probe_fn = runner or _run_raw_nvidia_smi
        if exhausted:
            raw = None
            err: Optional[BaseException] = TimeoutError("parent_budget_exhausted")
        else:
            try:
                raw = probe_fn(effective)
                err = None
            except BaseException as exc:  # noqa: BLE001
                raw = None
                err = exc

        now_mono = time.monotonic()
        now_iso = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")

        with self._lock:
            is_latest = my_seq == self._seq
            if err is None and raw and raw.get("gpu_names"):
                if is_latest:
                    self._has_cache = True
                    self._driver = raw.get("driver_version")
                    self._gpu_names = tuple(raw["gpu_names"])
                    self._total_vram_mb = int(raw.get("total_vram_mb", 0))
                    self._devices_read_at_iso = now_iso
                    self._devices_read_mono = now_mono
                return TelemetrySnapshot(
                    status="fresh",
                    is_kept_fallback=False,
                    driver_version=raw.get("driver_version"),
                    gpu_names=tuple(raw["gpu_names"]),
                    total_vram_mb=int(raw.get("total_vram_mb", 0)),
                    free_vram_mb=raw.get("free_vram_mb"),
                    utilization_pct=raw.get("utilization_pct"),
                    power_w=raw.get("power_w"),
                    read_at=now_iso,
                    devices_read_at=now_iso,
                    staleness_age_s=0.0,
                    evidence_reason="probe_ok",
                )

            is_timeout = isinstance(err, (subprocess.TimeoutExpired, TimeoutError))
            if is_timeout and self._has_cache and self._devices_read_mono is not None:
                age_s = round(max(0.0, now_mono - self._devices_read_mono), 3)
                return TelemetrySnapshot(
                    status="kept_fallback",
                    is_kept_fallback=True,
                    driver_version=self._driver,
                    gpu_names=self._gpu_names,
                    total_vram_mb=self._total_vram_mb,
                    free_vram_mb=None,
                    utilization_pct=None,
                    power_w=None,
                    read_at=now_iso,
                    devices_read_at=self._devices_read_at_iso,
                    staleness_age_s=age_s,
                    evidence_reason="probe_timeout_kept_static_identity",
                )

            if is_latest:
                self._has_cache = False
                self._driver = None
                self._gpu_names = ()
                self._total_vram_mb = 0
                self._devices_read_at_iso = None
                self._devices_read_mono = None

            return TelemetrySnapshot(
                status="unavailable",
                is_kept_fallback=False,
                driver_version=None,
                gpu_names=(),
                total_vram_mb=0,
                free_vram_mb=None,
                utilization_pct=None,
                power_w=None,
                read_at=now_iso,
                devices_read_at=None,
                staleness_age_s=None,
                evidence_reason="probe_timeout_cold_start_unknown" if is_timeout else "probe_failed_cache_invalidated",
            )


_TELEMETRY_CACHE = TelemetryCache()


def _run_raw_nvidia_smi(timeout_s: float) -> dict:
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,memory.free,utilization.gpu,power.draw,driver_version",
            "--format=csv,noheader,nounits",
        ],
        shell=False,
        text=True,
        timeout=timeout_s,
    )
    names, total_mb, free_mb_list, utils, pwrs = [], 0, [], [], []
    driver_ver = None
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 6 or not parts[0]:
            continue
        names.append(parts[0])
        total_mb += int(float(parts[1]))
        if parts[2].replace(".", "", 1).isdigit():
            free_mb_list.append(int(float(parts[2])))
        if parts[3].replace(".", "", 1).isdigit():
            utils.append(float(parts[3]))
        if parts[4].replace(".", "", 1).isdigit():
            pwrs.append(float(parts[4]))
        if parts[5] and parts[5] not in ("[N/A]", "N/A"):
            driver_ver = parts[5]
    if not names:
        raise ValueError("nvidia-smi returned empty device list")
    return {
        "gpu_names": names,
        "total_vram_mb": total_mb,
        "free_vram_mb": sum(free_mb_list) if free_mb_list else None,
        "utilization_pct": max(utils) if utils else None,
        "power_w": (sum(pwrs) / len(pwrs)) if pwrs else None,
        "driver_version": driver_ver,
    }


def classify_with_confidence(
    sig: GuardSignals,
    idle_grace_seconds: int,
    auto_stop_enabled: bool,
    stall_snapshot_s: int = 45,
    stall_fence_s: int = 180,
) -> tuple[GuardState, GuardDecision, str]:
    if sig.stale_metrics and sig.compute_delta <= 0:
        return GuardState.INSUFFICIENT_EVIDENCE, GuardDecision.NEEDS_HUMAN, "insufficient_evidence"

    if sig.health_ok and not sig.peer_heartbeat_ok and sig.compute_delta <= 0 and sig.io_delta_bytes <= 0:
        if sig.stall_seconds >= stall_fence_s:
            return GuardState.POISONED_ZOMBIE_GROUP, GuardDecision.REQUEST_FENCE_OR_ABORT, "confirmed_cause"
        return GuardState.POISONED_ZOMBIE_GROUP, GuardDecision.REQUEST_DIAGNOSTIC_SNAPSHOT, "probable_cause"

    power_ratio = (sig.power_draw_w / sig.active_power_baseline_w) if sig.active_power_baseline_w > 0 else 1.0
    if (
        sig.gpu_utilization >= 95.0
        and power_ratio < 0.45
        and sig.io_delta_bytes <= 0
        and sig.consecutive_spin_samples >= max(1, sig.spin_sample_threshold)
    ):
        return GuardState.SPIN_WAIT_SUSPECTED, GuardDecision.REQUEST_FENCE_OR_ABORT, "confirmed_cause"

    if sig.gpu_utilization >= 90.0 and power_ratio <= 0.48 and sig.compute_delta <= 0 and sig.io_delta_bytes <= 0:
        if sig.stall_seconds >= stall_fence_s:
            return GuardState.SPIN_WAIT_SUSPECTED, GuardDecision.REQUEST_FENCE_OR_ABORT, "probable_cause"
        if sig.stall_seconds >= stall_snapshot_s:
            return GuardState.SPIN_WAIT_SUSPECTED, GuardDecision.REQUEST_DIAGNOSTIC_SNAPSHOT, "probable_cause"
        return GuardState.SPIN_WAIT_SUSPECTED, GuardDecision.KEEP_RUNNING, "probable_cause"

    if sig.compute_delta <= 0 and sig.io_delta_bytes > 0:
        if sig.max_io_grace_s > 0 and sig.io_grace_elapsed_s >= sig.max_io_grace_s:
            return GuardState.IO_BOUND_SLOW, GuardDecision.NEEDS_HUMAN, "probable_cause"
        return GuardState.IO_BOUND_SLOW, GuardDecision.KEEP_RUNNING, "confirmed_cause"

    if sig.process_alive or sig.checkpoint_in_progress:
        return GuardState.HEALTHY_COMPUTE, GuardDecision.KEEP_RUNNING, "confirmed_cause"

    if not sig.workload_reports_complete or not sig.checkpoint_verified or not auto_stop_enabled:
        return GuardState.NEEDS_HUMAN, GuardDecision.NEEDS_HUMAN, "insufficient_evidence"

    if sig.idle_seconds < idle_grace_seconds:
        return GuardState.IDLE_COMPLETE, GuardDecision.KEEP_RUNNING, "confirmed_cause"

    return GuardState.IDLE_COMPLETE, GuardDecision.REQUEST_STOP, "confirmed_cause"


def classify_stall_and_decide(
    sig: GuardSignals,
    idle_grace_seconds: int,
    auto_stop_enabled: bool,
    stall_snapshot_s: int = 45,
    stall_fence_s: int = 180,
) -> tuple[GuardState, GuardDecision]:
    state, decision, _ = classify_with_confidence(sig, idle_grace_seconds, auto_stop_enabled, stall_snapshot_s, stall_fence_s)
    return state, decision


def decide_guard_action(signals: GuardSignals, idle_grace_seconds: int, auto_stop_enabled: bool) -> GuardDecision:
    _, decision = classify_stall_and_decide(signals, idle_grace_seconds, auto_stop_enabled)
    return decision


def resolve_teardown_status(
    *,
    read_only: bool,
    decision: GuardDecision,
    stop_transport: str,
    ckpt_ok: bool = True,
    drain_ok: bool = True,
) -> str:
    if read_only:
        return "read_only_no_action"
    if not ckpt_ok or not drain_ok or decision == GuardDecision.NEEDS_HUMAN:
        return "drain_failed"
    if stop_transport.startswith(("stop_failed", "no_stop_transport")):
        return "drain_failed"
    return "clean"


def compute_file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _has_partial_upload_artifacts(root_dir: str) -> bool:
    for _, _, files in os.walk(root_dir):
        for f in files:
            if f.endswith((".tmp", ".part", ".uploading", ".incomplete")):
                return True
    return False


def verify_checkpoint_dir(
    ckpt_dir: str,
    r2_bucket: str = "",
    job_id: str = "",
    max_manifest_age_s: Optional[float] = None,
) -> tuple[bool, str]:
    if not ckpt_dir:
        return True, "no_dir_specified"
    if not os.path.isdir(ckpt_dir):
        return False, "missing_checkpoint_dir"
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
    manifest_data: Optional[dict] = None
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

    valid_files = []
    for root, _, files in os.walk(target_dir):
        for f in files:
            if f in ("checkpoint_manifest.json", "LATEST"):
                continue
            if f.endswith((".pt", ".pth", ".safetensors", ".bin", ".json")):
                full = os.path.join(root, f)
                size = os.path.getsize(full)
                if size > 0:
                    valid_files.append((size, full))
    if not valid_files:
        return False, "no_nonempty_checkpoint_found"
    valid_files.sort(reverse=True)
    local_size, best_path = valid_files[0]
    full_digest = compute_file_sha256(best_path)
    digest_short = full_digest[:12]

    if manifest_data and manifest_data.get("sha256") and manifest_data.get("filename") == os.path.basename(best_path):
        if manifest_data["sha256"] != full_digest:
            return False, f"manifest_sha256_mismatch:{os.path.basename(best_path)}"

    if r2_bucket and job_id:
        try:
            import boto3
            acct = os.getenv("R2_ACCOUNT_ID", "").strip()
            s3 = boto3.client(
                "s3",
                endpoint_url=f"https://{acct}.r2.cloudflarestorage.com" if acct else None,
                aws_access_key_id=os.getenv("R2_ACCESS_KEY_ID", ""),
                aws_secret_access_key=os.getenv("R2_SECRET_ACCESS_KEY", ""),
            )
            head = s3.head_object(Bucket=r2_bucket, Key=f"checkpoints/{job_id}/{os.path.basename(best_path)}")
            if int(head.get("ContentLength", -1)) != local_size:
                return False, f"remote_size_mismatch:{os.path.basename(best_path)}"
            if os.path.isfile(manifest_path):
                m_head = s3.head_object(Bucket=r2_bucket, Key=f"checkpoints/{job_id}/checkpoint_manifest.json")
                if int(m_head.get("ContentLength", -1)) != os.path.getsize(manifest_path):
                    return False, "remote_manifest_size_mismatch"
        except Exception:
            return False, f"remote_verify_failed:{os.path.basename(best_path)}"
    return True, f"{os.path.basename(best_path)} ({local_size}B, sha256:{digest_short})"


def get_gpu_telemetry_snapshot(parent_deadline_mono: Optional[float] = None) -> TelemetrySnapshot:
    return _TELEMETRY_CACHE.read(timeout_s=DEFAULT_PROBE_TIMEOUT_S, parent_deadline_mono=parent_deadline_mono)


def get_gpu_telemetry() -> tuple[float, float]:
    snap = get_gpu_telemetry_snapshot()
    if snap.utilization_pct is None or snap.power_w is None:
        return -1.0, 0.0
    return snap.utilization_pct, snap.power_w


def training_process_alive(pattern: str) -> bool:
    if not pattern or not shutil.which("pgrep"):
        return False
    return subprocess.run(["pgrep", "-f", pattern], shell=False, capture_output=True, text=True, check=False).returncode == 0


def stop_runpod_pod_safe(pod_id: str, dry_run: bool = False, action: str = "stop") -> str:
    if dry_run or not pod_id:
        return "dry_run" if dry_run else "no_pod_id"
    act = "terminate" if action == "terminate" else "stop"
    if shutil.which("runpodctl"):
        cmd = ["runpodctl", "remove" if act == "terminate" else "stop", "pod", pod_id]
        if subprocess.run(cmd, shell=False, check=False).returncode == 0:
            return "runpodctl"
    rp_key = os.getenv("RUNPOD_API_KEY", "").strip()
    if rp_key:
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
                    return f"rest_v2_{act}"
        except Exception:
            pass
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
                    return "graphql_fallback"
                return "stop_failed_graphql_error"
        except Exception:
            return "stop_failed"
    return "no_stop_transport"


def send_webhook(url: str, msg: str):
    if not url or not url.startswith(("https://", "http://")):
        return
    try:
        req = urllib.request.Request(url, data=json.dumps({"content": msg, "text": msg}).encode("utf-8"), headers={"Content-Type": "application/json"})
        urllib.request.urlopen(req, timeout=5)
    except Exception:
        pass


def report_consented_outcome(server: str, api_key: str, model_size: str, task_type: str, gpu_name: str, pred_hrs: float, actual_hrs: float, hourly_rate: float, boot_seconds: float = 0.0, crash_signature: str = "none", spot_interrupts: int = 0):
    if not (server and api_key and server.startswith(("https://", "http://"))):
        return
    payload = {
        "model_size": model_size, "task_type": task_type, "gpu_name": gpu_name,
        "predicted_hours": max(0.01, pred_hrs), "predicted_cost_usd": round(pred_hrs * hourly_rate, 2),
        "actual_hours": max(0.01, actual_hrs), "actual_cost_usd": round(actual_hrs * hourly_rate, 2),
        "boot_seconds": max(0.0, boot_seconds), "crash_signature": crash_signature, "spot_interrupts": max(0, spot_interrupts),
        "exit_code": 0 if crash_signature == "none" else 1, "provenance": "guard_verified",
        "idempotency_key": f"guard_{int(time.time())}_{os.getpid()}", "consented": True,
    }
    try:
        req = urllib.request.Request(f"{server.rstrip('/')}/api/v1/telemetry", data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json", "X-API-Key": api_key})
        urllib.request.urlopen(req, timeout=6)
    except Exception:
        pass


def _write_redacted_receipt(path: str, receipt: dict, redact_preview: bool = False) -> dict:
    clean_receipt, redacted_count = redact_receipt_data(receipt)
    if redact_preview:
        preview = {"redact_preview": True, "redacted_fields_count": redacted_count, "receipt": clean_receipt}
        print(json.dumps(preview, indent=2))
        return clean_receipt
    if path:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(clean_receipt, f, indent=2)
    return clean_receipt


def main():
    p = argparse.ArgumentParser(description="HelioFlock Safe IdleGuard V4.5")
    p.add_argument("--idle-mins", type=int, default=15)
    p.add_argument("--threshold", type=float, default=5.0)
    p.add_argument("--active-power-w", type=float, default=260.0)
    p.add_argument("--idle-power-ceiling-w", type=float, default=0.0, help="Explicit W ceiling for high_util_low_power (default 45% of --active-power-w)")
    p.add_argument("--spin-samples", type=int, default=3, help="Consecutive 95%+ util & low-power samples before firing high_util_low_power")
    p.add_argument("--process-pattern", default="train.py")
    p.add_argument("--done-flag", default="training.done")
    p.add_argument("--lock-file", default="checkpoint.lock")
    p.add_argument("--checkpoint-dir", default="")
    p.add_argument("--r2-bucket", default="")
    p.add_argument("--job-id", default="")
    p.add_argument("--max-manifest-age-s", type=float, default=1500.0)
    p.add_argument("--metrics-url", default="", help="Optional Prometheus /metrics URL for monotonic engine counter polling")
    p.add_argument("--metrics-counter", default="flare_engram_disk_reads_total", help="Prometheus counter name to monitor")
    p.add_argument("--max-io-grace-s", type=int, default=1800, help="Hard ceiling (s) for continuous IO_BOUND_SLOW grace")
    p.add_argument("--terminate-on-stop", action="store_true")
    p.add_argument("--allow-stop", action="store_true")
    p.add_argument("--webhook", default="")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--redact-preview", action="store_true", help="Print scrubbed receipt preview to stdout and exit without writing/stopping")
    p.add_argument("--output", default="", help="Optional path to save local receipt.json")
    p.add_argument("--server", default="https://helioflock.onrender.com")
    p.add_argument("--api-key", default="")
    p.add_argument("--consent-telemetry", action="store_true")
    p.add_argument("--model-size", default="32B")
    p.add_argument("--task-type", default="qlora_4bit")
    p.add_argument("--gpu-name", default="L40S")
    p.add_argument("--predicted-hours", type=float, default=20.0)
    p.add_argument("--hourly-rate", type=float, default=1.09)
    p.add_argument("--boot-seconds", type=float, default=0.0)
    args = p.parse_args()

    sigterm_received = False

    def _on_sigterm(_signum, _frame):
        nonlocal sigterm_received
        sigterm_received = True

    signal.signal(signal.SIGTERM, _on_sigterm)

    api_key = (args.api_key or os.getenv("HELIOFLOCK_API_KEY", "")).strip()
    start_ts, idle_seconds, stall_seconds, io_grace_elapsed_s, spin_samples = time.time(), 0, 0, 0, 0
    counter_tracker = MonotonicCounterTracker()
    power_ceiling = args.idle_power_ceiling_w if args.idle_power_ceiling_w > 0 else (0.45 * args.active_power_w)

    if args.redact_preview:
        snap = get_gpu_telemetry_snapshot()
        sample = {
            "state": "redact_preview",
            "trigger_reason": "redact_preview",
            "teardown_status": "read_only_no_action",
            "telemetry_meta": snap.to_report_metadata(),
            "metrics_url": args.metrics_url,
            "checkpoint_dir": args.checkpoint_dir,
            "webhook": args.webhook,
        }
        _write_redacted_receipt("", sample, redact_preview=True)
        return

    print(f"[IdleGuard V4.5] Watching GPU (<{args.threshold}% for {args.idle_mins}m, auto_stop={args.allow_stop})", flush=True)

    while True:
        snap = get_gpu_telemetry_snapshot()
        has_live_power = (snap.utilization_pct is not None) and (snap.power_w is not None)
        util = snap.utilization_pct if snap.utilization_pct is not None else -1.0
        pwr = snap.power_w if snap.power_w is not None else 0.0
        stale = snap.status != "fresh"
        alive = training_process_alive(args.process_pattern)
        ckpt_busy = os.path.exists(args.lock_file)
        done = os.path.exists(args.done_flag) if args.done_flag else True
        ckpt_ok, ckpt_info = verify_checkpoint_dir(
            args.checkpoint_dir,
            args.r2_bucket,
            args.job_id,
            max_manifest_age_s=args.max_manifest_age_s if sigterm_received else None,
        )

        io_delta = 0.0
        if args.metrics_url:
            scraped = scrape_prometheus_counter(args.metrics_url, args.metrics_counter)
            io_delta = counter_tracker.update(scraped)

        compute_delta = 1.0 if alive else 0.0
        spin_samples = (spin_samples + 1) if (not stale and has_live_power and util >= 95.0 and pwr < power_ceiling and io_delta <= 0) else 0
        io_grace_elapsed_s = (io_grace_elapsed_s + 30) if (compute_delta <= 0 and io_delta > 0) else 0
        idle_seconds = (idle_seconds + 30) if (not stale and snap.utilization_pct is not None and 0.0 <= util < args.threshold and not alive and io_delta <= 0) else 0
        stall_seconds = (stall_seconds + 30) if (not stale and has_live_power and util >= 90.0 and args.active_power_w > 0 and pwr <= 0.48 * args.active_power_w) else 0

        state, decision, conf = classify_with_confidence(
            GuardSignals(
                util, alive, ckpt_busy, done, idle_seconds, ckpt_ok, pwr, args.active_power_w,
                compute_delta, io_delta, True, True, stall_seconds, stale_metrics=stale,
                io_grace_elapsed_s=io_grace_elapsed_s, max_io_grace_s=args.max_io_grace_s,
                consecutive_spin_samples=spin_samples, spin_sample_threshold=args.spin_samples,
            ),
            args.idle_mins * 60, args.allow_stop,
        )
        print(f"[IdleGuard V4.5] state={state.value} conf={conf} util={util}% pwr={pwr}W spin_n={spin_samples} io_delta={io_delta} stale={stale} ckpt={ckpt_info} -> {decision.value}", flush=True)

        read_only = (not args.allow_stop) or args.dry_run

        if sigterm_received and not ckpt_ok:
            teardown_status = resolve_teardown_status(read_only=read_only, decision=GuardDecision.NEEDS_HUMAN, stop_transport="none", ckpt_ok=False)
            receipt = {
                "state": GuardState.NEEDS_HUMAN.value,
                "decision": GuardDecision.NEEDS_HUMAN.value,
                "trigger_reason": "sigterm_unverified_manifest",
                "teardown_status": teardown_status,
                "confidence_tier": "insufficient_evidence",
                "sigterm_received": True,
                "sigterm_checkpoint_manifest_verified": False,
                "checkpoint": ckpt_info,
                "telemetry_meta": snap.to_report_metadata(),
            }
            _write_redacted_receipt(args.output, receipt)
            send_webhook(args.webhook, f"[HelioFlock IdleGuard] SIGTERM caught without verified R2/local manifest ({ckpt_info}) -> NEEDS_HUMAN.")
            break

        if state == GuardState.IO_BOUND_SLOW and decision == GuardDecision.NEEDS_HUMAN:
            teardown_status = resolve_teardown_status(read_only=read_only, decision=decision, stop_transport="none", ckpt_ok=ckpt_ok)
            receipt = {
                "state": state.value,
                "decision": decision.value,
                "trigger_reason": "io_grace_ceiling_reached",
                "teardown_status": teardown_status,
                "confidence_tier": conf,
                "io_grace_elapsed_s": io_grace_elapsed_s,
                "max_io_grace_s": args.max_io_grace_s,
                "checkpoint": ckpt_info,
                "telemetry_meta": snap.to_report_metadata(),
            }
            _write_redacted_receipt(args.output, receipt)
            send_webhook(args.webhook, f"[HelioFlock IdleGuard] IO_BOUND_SLOW exceeded max_io_grace_s={args.max_io_grace_s}s -> NEEDS_HUMAN.")
            break

        if decision in (GuardDecision.REQUEST_STOP, GuardDecision.REQUEST_FENCE_OR_ABORT):
            actual_hrs = round((time.time() - start_ts) / 3600.0, 2)
            pod_id = os.getenv("RUNPOD_POD_ID", "").strip()
            stop_transport = stop_runpod_pod_safe(
                pod_id,
                dry_run=read_only,
                action="terminate" if args.terminate_on_stop else "stop",
            )
            trigger_reason = "high_util_low_power" if (state == GuardState.SPIN_WAIT_SUSPECTED and spin_samples >= args.spin_samples) else state.value
            teardown_status = resolve_teardown_status(read_only=read_only, decision=decision, stop_transport=stop_transport, ckpt_ok=ckpt_ok)
            receipt = {
                "state": state.value,
                "decision": decision.value,
                "trigger_reason": trigger_reason,
                "teardown_status": teardown_status,
                "confidence_tier": conf,
                "sigterm_received": sigterm_received,
                "sigterm_checkpoint_manifest_verified": ckpt_ok,
                "checkpoint": ckpt_info,
                "actual_hours": actual_hrs,
                "pod_stop_transport": stop_transport,
                "stopped_volume_storage_note": "Stopped RunPod pods still incur volume storage (~$0.20/GB/month); use --terminate-on-stop if checkpoints are synced.",
                "telemetry_meta": snap.to_report_metadata(),
                "estimated_overnight_saved_usd": round(args.hourly_rate * 8.0, 2),
            }
            _write_redacted_receipt(args.output, receipt)
            if args.consent_telemetry and args.output:
                crash = "other" if state == GuardState.SPIN_WAIT_SUSPECTED else "none"
                report_consented_outcome(args.server, api_key, args.model_size, args.task_type, args.gpu_name, args.predicted_hours, actual_hrs, args.hourly_rate, args.boot_seconds, crash)
            send_webhook(args.webhook, f"[HelioFlock IdleGuard] {trigger_reason} ({conf}, teardown={teardown_status}). Action={decision.value}.")
            break
        elif decision == GuardDecision.NEEDS_HUMAN and idle_seconds == 30:
            send_webhook(args.webhook, f"[HelioFlock IdleGuard] Idle check -> NEEDS_HUMAN ({ckpt_info}, done={done}).")
        time.sleep(30)


if __name__ == "__main__":
    main()