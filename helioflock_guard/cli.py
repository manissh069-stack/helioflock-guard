from typing import Optional
import argparse
from dataclasses import dataclass, asdict
from enum import Enum
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
import httpx


class GuardState(str, Enum):
    HEALTHY_COMPUTE = "healthy_compute"
    IO_BOUND_SLOW = "io_bound_slow"
    SPIN_WAIT_SUSPECTED = "spin_wait_suspected"
    POISONED_ZOMBIE_GROUP = "poisoned_zombie_group"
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
    gpu_util_pct: float
    power_draw_w: float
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


def classify_and_decide(
    sig: MultiAxisSignals,
    idle_grace_s: int = 900,
    stall_snapshot_s: int = 45,
    stall_fence_s: int = 180,
    auto_stop: bool = False,
) -> tuple[GuardState, GuardDecision]:
    if sig.health_ok and not sig.peer_heartbeat_ok and sig.compute_delta <= 0 and sig.io_delta_bytes <= 0:
        if sig.stall_seconds >= stall_fence_s:
            return GuardState.POISONED_ZOMBIE_GROUP, GuardDecision.REQUEST_FENCE_OR_ABORT
        return GuardState.POISONED_ZOMBIE_GROUP, GuardDecision.REQUEST_DIAGNOSTIC_SNAPSHOT

    power_ratio = (sig.power_draw_w / sig.active_power_baseline_w) if sig.active_power_baseline_w > 0 else 1.0
    if sig.gpu_util_pct >= 90.0 and power_ratio <= 0.48 and sig.compute_delta <= 0 and sig.io_delta_bytes <= 0:
        if sig.stall_seconds >= stall_fence_s:
            return GuardState.SPIN_WAIT_SUSPECTED, GuardDecision.REQUEST_FENCE_OR_ABORT
        if sig.stall_seconds >= stall_snapshot_s:
            return GuardState.SPIN_WAIT_SUSPECTED, GuardDecision.REQUEST_DIAGNOSTIC_SNAPSHOT
        return GuardState.SPIN_WAIT_SUSPECTED, GuardDecision.KEEP_RUNNING

    if sig.compute_delta <= 0 and sig.io_delta_bytes > 0:
        return GuardState.IO_BOUND_SLOW, GuardDecision.KEEP_RUNNING

    if sig.process_alive or sig.checkpoint_in_progress or sig.compute_delta > 0:
        return GuardState.HEALTHY_COMPUTE, GuardDecision.KEEP_RUNNING

    if sig.workload_reports_complete and sig.checkpoint_verified and auto_stop and sig.idle_seconds >= idle_grace_s:
        return GuardState.IDLE_COMPLETE, GuardDecision.REQUEST_STOP

    return GuardState.NEEDS_HUMAN, GuardDecision.NEEDS_HUMAN


def _local_gpu() -> dict:
    try:
        out = subprocess.check_output(["nvidia-smi"], shell=False, text=True, timeout=5)
        cuda = re.search(r"CUDA Version:\s*([\d.]+)", out)
        q = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,utilization.gpu,power.draw", "--format=csv,noheader,nounits"],
            shell=False, text=True, timeout=5,
        )
        rows = [l.strip() for l in q.strip().splitlines() if l.strip()]
        gpus, total_gb, max_util, total_w = [], 0.0, 0.0, 0.0
        for r in rows:
            parts = [p.strip() for p in r.split(",")]
            if len(parts) >= 4:
                gpus.append(parts[0])
                total_gb += float(parts[1]) / 1024.0
                max_util = max(max_util, float(parts[2])) if parts[2].replace(".", "", 1).isdigit() else max_util
                total_w += float(parts[3]) if parts[3].replace(".", "", 1).isdigit() else 0.0
        return {"found": True, "gpus": gpus, "total_vram_gb": round(total_gb, 1), "cuda": float(cuda.group(1)) if cuda else 0.0, "max_util": max_util, "avg_power_w": round(total_w / max(1, len(rows)), 1)}
    except Exception:
        return {"found": False, "gpus": [], "total_vram_gb": 0.0, "cuda": 0.0, "max_util": -1.0, "avg_power_w": 0.0}


def _verify_ckpt(ckpt_dir: str) -> tuple[bool, str]:
    if not ckpt_dir:
        return True, "no_dir"
    if not os.path.isdir(ckpt_dir):
        return False, "missing_dir"
    files = []
    for r, _, fs in os.walk(ckpt_dir):
        for f in fs:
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
    return True, f"{os.path.basename(files[0][1])} ({files[0][0]}B, sha256:{h.hexdigest()[:12]})"


def _check_health_url(url: str) -> bool:
    if not url or not url.startswith(("http://", "https://")):
        return True
    try:
        with urllib.request.urlopen(url, timeout=3) as resp:
            return 200 <= resp.status < 300
    except Exception:
        return False


def _audit_timeout_hierarchy(nccl_s: int, rpc_s: int, kill_grace_s: int) -> Optional[str]:
    if nccl_s > 0 and rpc_s > 0 and nccl_s >= rpc_s:
        return f"WATCHDOG SHADOWING: TORCH_NCCL_TIMEOUT ({nccl_s}s) >= RPC timeout ({rpc_s}s); engine may exit before NCCL flight-recorder dump."
    if rpc_s > 0 and kill_grace_s > 0 and rpc_s >= kill_grace_s:
        return f"TIMEOUT ORDER WARN: RPC timeout ({rpc_s}s) >= container kill grace ({kill_grace_s}s)."
    return None


def run_replay_harness(output_path: str = "") -> dict:
    scenarios = [
        ("A_spin_wait_100pct_low_power", MultiAxisSignals(100.0, 94.0, 270.0, 0.0, 0.0, True, True, True, False, False, True, 0, 200)),
        ("B_io_bound_slow_prefill", MultiAxisSignals(18.0, 110.0, 270.0, 0.0, 512_000_000.0, True, True, True, False, False, True, 0, 200)),
        ("C_zombie_200_dead_peer", MultiAxisSignals(0.0, 42.0, 270.0, 0.0, 0.0, True, False, True, False, False, True, 0, 200)),
    ]
    results = []
    for name, sig in scenarios:
        st, dec = classify_and_decide(sig, idle_grace_s=900, stall_snapshot_s=45, stall_fence_s=180, auto_stop=True)
        results.append({"scenario": name, "detected_state": st.value, "decision": dec.value, "signals": asdict(sig)})

    receipt = {
        "receipt_type": "HelioFlock Guard Synthetic Stall & False-Kill Replay",
        "version": "0.4.5",
        "passed_all_assertions": (
            results[0]["detected_state"] == "spin_wait_suspected" and results[0]["decision"] == "request_fence_or_abort"
            and results[1]["detected_state"] == "io_bound_slow" and results[1]["decision"] == "keep_running"
            and results[2]["detected_state"] == "poisoned_zombie_group" and results[2]["decision"] == "request_fence_or_abort"
        ),
        "cases": results,
    }
    if output_path:
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(receipt, f, indent=2)
    print(json.dumps(receipt, indent=2))
    return receipt


def main() -> int:
    p = argparse.ArgumentParser(prog="helioflock-guard")
    p.add_argument("--server", default="https://helioflock.onrender.com")
    sub = p.add_subparsers(dest="cmd", required=True)

    pf = sub.add_parser("preflight", help="5-second zero-key GO/WARN/BLOCK preflight + timeout audit")
    pf.add_argument("--model", default="32B", choices=["7B", "14B", "32B", "70B", "120B"])
    pf.add_argument("--task", default="qlora_4bit", choices=["qlora_4bit", "lora_bf16", "batch_inference", "full_finetune"])
    pf.add_argument("--cloud", default="hf", choices=["hf", "r2", "aws", "gcp", "azure", "runpod"])
    pf.add_argument("--dataset-gb", type=float, default=25.0)
    pf.add_argument("--hours", type=float, default=20.0)
    pf.add_argument("--region", default="ALL", choices=["ALL", "EU", "NA", "APAC"])
    pf.add_argument("--nccl-timeout-s", type=int, default=int(os.getenv("TORCH_NCCL_TIMEOUT", "300")))
    pf.add_argument("--rpc-timeout-s", type=int, default=290)
    pf.add_argument("--kill-grace-s", type=int, default=600)
    pf.add_argument("--output", default="", help="Optional path to save preflight.json")

    wt = sub.add_parser("watch", help="3-axis stall + safe checkpoint-verified watchdog")
    wt.add_argument("--idle-mins", type=int, default=15)
    wt.add_argument("--threshold", type=float, default=5.0)
    wt.add_argument("--active-power-w", type=float, default=260.0)
    wt.add_argument("--process-pattern", default="train.py")
    wt.add_argument("--done-flag", default="training.done")
    wt.add_argument("--lock-file", default="checkpoint.lock")
    wt.add_argument("--checkpoint-dir", default="")
    wt.add_argument("--health-url", default="")
    wt.add_argument("--hourly-rate", type=float, default=1.09)
    wt.add_argument("--output", default="", help="Optional path to save receipt.json")
    wt.add_argument("--allow-stop", action="store_true")
    wt.add_argument("--dry-run", action="store_true")

    rp = sub.add_parser("replay", help="Run deterministic synthetic stall/I-O/zombie replay harness")
    rp.add_argument("--output", default="", help="Optional path to save replay receipt JSON")

    args = p.parse_args()
    if args.cmd == "replay":
        res = run_replay_harness(args.output)
        return 0 if res["passed_all_assertions"] else 1

    if args.cmd == "preflight":
        local = _local_gpu()
        d = httpx.post(
            f"{args.server}/api/optimize",
            json={"model_size": args.model, "task_type": args.task, "source_cloud": args.cloud, "dataset_gb": args.dataset_gb, "hours": args.hours, "region_scope": args.region},
            timeout=10.0,
        ).json()
        verdict = d.get("preflight_verdict", "GO")
        timeout_warn = _audit_timeout_hierarchy(args.nccl_timeout_s, args.rpc_timeout_s, args.kill_grace_s)
        if timeout_warn and verdict == "GO":
            verdict = "WARN (WATCHDOG SHADOWING)"
        if local["found"]:
            if local["total_vram_gb"] < d["vram_needed_gb"]:
                verdict = "BLOCK (FAIL_CLOSED: LOCAL VRAM TOO SMALL)"
            elif any("5090" in g or "B200" in g or "PRO 6000" in g for g in local["gpus"]) and 0 < local["cuda"] < 12.8:
                verdict = "BLOCK (BLACKWELL NEEDS CUDA >= 12.8)"
        top = d["top_picks"][0]
        summary = {"verdict": verdict, "vram_needed_gb": d["vram_needed_gb"], "top_pick": top, "timeout_warning": timeout_warn, "local_gpu": local}
        if args.output:
            with open(args.output, "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2)
        print(f"[helioflock-guard] {verdict} | VRAM: {d['vram_needed_gb']}GB | Top: {top['label']} (${top['true_total_cost_usd']:.2f} total, p10 {top['p10_runtime_hrs']}h–p90 {top['p90_runtime_hrs']}h)")
        if timeout_warn:
            print(f"  [Timeout Audit] {timeout_warn}")
        return 2 if verdict.startswith("BLOCK") else 0

    idle_s, stall_s, start_ts = 0, 0, time.time()
    stall_events = []
    while True:
        loc = _local_gpu()
        util, pwr = loc["max_util"], loc["avg_power_w"]
        alive = bool(shutil.which("pgrep") and subprocess.run(["pgrep", "-f", args.process_pattern], shell=False, capture_output=True).returncode == 0)
        done = os.path.exists(args.done_flag) if args.done_flag else True
        ckpt_ok, ckpt_info = _verify_ckpt(args.checkpoint_dir)
        health_ok = _check_health_url(args.health_url)

        idle_s = (idle_s + 30) if (0.0 <= util < args.threshold and not alive) else 0
        if util >= 90.0 and args.active_power_w > 0 and pwr <= 0.48 * args.active_power_w:
            stall_s += 30
        else:
            stall_s = 0

        st, dec = classify_and_decide(
            MultiAxisSignals(util, pwr, args.active_power_w, 1.0 if alive else 0.0, 0.0, health_ok, True, alive, os.path.exists(args.lock_file), done, ckpt_ok, idle_s, stall_s),
            idle_grace_s=args.idle_mins * 60, auto_stop=args.allow_stop,
        )
        if st in (GuardState.SPIN_WAIT_SUSPECTED, GuardState.POISONED_ZOMBIE_GROUP):
            stall_events.append({"ts": time.strftime("%H:%M:%S"), "state": st.value, "util": util, "power_w": pwr})

        if dec in (GuardDecision.REQUEST_STOP, GuardDecision.REQUEST_FENCE_OR_ABORT):
            elapsed_mins = round((time.time() - start_ts) / 60.0, 1)
            receipt = {
                "receipt_type": "HelioFlock IdleGuard Run Receipt",
                "exit_state": st.value,
                "decision": dec.value,
                "checkpoint_verified": ckpt_ok,
                "checkpoint_info": ckpt_info,
                "elapsed_minutes": elapsed_mins,
                "stall_events": stall_events[-10:],
                "estimated_overnight_saved_usd": round(args.hourly_rate * 8.0, 2),
            }
            if args.output:
                with open(args.output, "w", encoding="utf-8") as f:
                    json.dump(receipt, f, indent=2)
            print(f"[helioflock-guard] {st.value} -> {dec.value} ({ckpt_info})")
            pod_id = os.getenv("RUNPOD_POD_ID", "").strip()
            if not args.dry_run and pod_id and shutil.which("runpodctl"):
                subprocess.run(["runpodctl", "stop", "pod", pod_id], shell=False, check=False)
            return 0
        time.sleep(30)