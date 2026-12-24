
### 3. Replace Root `guard.py` (Synced With V4.5 3-Axis Classifier + SHA-256)

"""
HelioFlock IdleGuard V4.5 — Zero-Signup Pod Watchdog & 3-Axis Stall Classifier
MIT License | shell=False | Zero outbound data unless --consent-telemetry is passed.
"""
import argparse
from dataclasses import dataclass
from enum import Enum
import hashlib
import json
import os
import shutil
import subprocess
import time
import urllib.request


class GuardState(str, Enum):
    HEALTHY_COMPUTE = "healthy_compute"
    IO_BOUND_SLOW = "io_bound_slow"
    SPIN_WAIT_SUSPECTED = "spin_wait_suspected"
    POISONED_ZOMBIE_GROUP = "poisoned_zombie_group"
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


def classify_stall_and_decide(
    sig: GuardSignals,
    idle_grace_seconds: int,
    auto_stop_enabled: bool,
    stall_snapshot_s: int = 45,
    stall_fence_s: int = 180,
) -> tuple[GuardState, GuardDecision]:
    if sig.health_ok and not sig.peer_heartbeat_ok and sig.compute_delta <= 0 and sig.io_delta_bytes <= 0:
        if sig.stall_seconds >= stall_fence_s:
            return GuardState.POISONED_ZOMBIE_GROUP, GuardDecision.REQUEST_FENCE_OR_ABORT
        return GuardState.POISONED_ZOMBIE_GROUP, GuardDecision.REQUEST_DIAGNOSTIC_SNAPSHOT

    power_ratio = (sig.power_draw_w / sig.active_power_baseline_w) if sig.active_power_baseline_w > 0 else 1.0
    if sig.gpu_utilization >= 90.0 and power_ratio <= 0.48 and sig.compute_delta <= 0 and sig.io_delta_bytes <= 0:
        if sig.stall_seconds >= stall_fence_s:
            return GuardState.SPIN_WAIT_SUSPECTED, GuardDecision.REQUEST_FENCE_OR_ABORT
        if sig.stall_seconds >= stall_snapshot_s:
            return GuardState.SPIN_WAIT_SUSPECTED, GuardDecision.REQUEST_DIAGNOSTIC_SNAPSHOT
        return GuardState.SPIN_WAIT_SUSPECTED, GuardDecision.KEEP_RUNNING

    if sig.compute_delta <= 0 and sig.io_delta_bytes > 0:
        return GuardState.IO_BOUND_SLOW, GuardDecision.KEEP_RUNNING

    if sig.process_alive or sig.checkpoint_in_progress:
        return GuardState.HEALTHY_COMPUTE, GuardDecision.KEEP_RUNNING

    if not sig.workload_reports_complete or not sig.checkpoint_verified or not auto_stop_enabled:
        return GuardState.NEEDS_HUMAN, GuardDecision.NEEDS_HUMAN

    if sig.idle_seconds < idle_grace_seconds:
        return GuardState.IDLE_COMPLETE, GuardDecision.KEEP_RUNNING

    return GuardState.IDLE_COMPLETE, GuardDecision.REQUEST_STOP


def decide_guard_action(signals: GuardSignals, idle_grace_seconds: int, auto_stop_enabled: bool) -> GuardDecision:
    _, decision = classify_stall_and_decide(signals, idle_grace_seconds, auto_stop_enabled)
    return decision


def compute_file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_checkpoint_dir(ckpt_dir: str, r2_bucket: str = "", job_id: str = "") -> tuple[bool, str]:
    if not ckpt_dir:
        return True, "no_dir_specified"
    if not os.path.isdir(ckpt_dir):
        return False, "missing_checkpoint_dir"
    valid_files = []
    for root, _, files in os.walk(ckpt_dir):
        for f in files:
            if f.endswith((".pt", ".pth", ".safetensors", ".bin", ".json")):
                full = os.path.join(root, f)
                size = os.path.getsize(full)
                if size > 0:
                    valid_files.append((size, full))
    if not valid_files:
        return False, "no_nonempty_checkpoint_found"
    valid_files.sort(reverse=True)
    local_size, best_path = valid_files[0]
    digest_short = compute_file_sha256(best_path)[:12]
    if r2_bucket and job_id:
        try:
            import boto3
            acct = os.getenv("R2_ACCOUNT_ID", "").strip()
            s3 = boto3.client("s3", endpoint_url=f"https://{acct}.r2.cloudflarestorage.com" if acct else None, aws_access_key_id=os.getenv("R2_ACCESS_KEY_ID", ""), aws_secret_access_key=os.getenv("R2_SECRET_ACCESS_KEY", ""))
            head = s3.head_object(Bucket=r2_bucket, Key=f"checkpoints/{job_id}/{os.path.basename(best_path)}")
            if int(head.get("ContentLength", -1)) != local_size:
                return False, f"remote_size_mismatch:{os.path.basename(best_path)}"
        except Exception:
            return False, f"remote_verify_failed:{os.path.basename(best_path)}"
    return True, f"{os.path.basename(best_path)} ({local_size}B, sha256:{digest_short})"


def get_gpu_telemetry() -> tuple[float, float]:
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=utilization.gpu,power.draw", "--format=csv,noheader,nounits"], shell=False, text=True, timeout=5)
        utils, pwrs = [], []
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 2:
                if parts[0].replace(".", "", 1).isdigit():
                    utils.append(float(parts[0]))
                if parts[1].replace(".", "", 1).isdigit():
                    pwrs.append(float(parts[1]))
        return (max(utils) if utils else 0.0), (sum(pwrs) / len(pwrs) if pwrs else 0.0)
    except Exception:
        return -1.0, 0.0


def training_process_alive(pattern: str) -> bool:
    if not pattern or not shutil.which("pgrep"):
        return False
    return subprocess.run(["pgrep", "-f", pattern], shell=False, capture_output=True, text=True, check=False).returncode == 0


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


def main():
    p = argparse.ArgumentParser(description="HelioFlock Safe IdleGuard V4.5")
    p.add_argument("--idle-mins", type=int, default=15)
    p.add_argument("--threshold", type=float, default=5.0)
    p.add_argument("--active-power-w", type=float, default=260.0)
    p.add_argument("--process-pattern", default="train.py")
    p.add_argument("--done-flag", default="training.done")
    p.add_argument("--lock-file", default="checkpoint.lock")
    p.add_argument("--checkpoint-dir", default="")
    p.add_argument("--r2-bucket", default="")
    p.add_argument("--job-id", default="")
    p.add_argument("--allow-stop", action="store_true")
    p.add_argument("--webhook", default="")
    p.add_argument("--dry-run", action="store_true")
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

    api_key = (args.api_key or os.getenv("HELIOFLOCK_API_KEY", "")).strip()
    start_ts, idle_seconds, stall_seconds = time.time(), 0, 0
    print(f"[IdleGuard V4.5] Watching GPU (<{args.threshold}% for {args.idle_mins}m, auto_stop={args.allow_stop})", flush=True)

    while True:
        util, pwr = get_gpu_telemetry()
        alive = training_process_alive(args.process_pattern)
        ckpt_busy = os.path.exists(args.lock_file)
        done = os.path.exists(args.done_flag) if args.done_flag else True
        ckpt_ok, ckpt_info = verify_checkpoint_dir(args.checkpoint_dir, args.r2_bucket, args.job_id)

        idle_seconds = (idle_seconds + 30) if (0.0 <= util < args.threshold and not alive) else 0
        stall_seconds = (stall_seconds + 30) if (util >= 90.0 and args.active_power_w > 0 and pwr <= 0.48 * args.active_power_w) else 0

        state, decision = classify_stall_and_decide(
            GuardSignals(util, alive, ckpt_busy, done, idle_seconds, ckpt_ok, pwr, args.active_power_w, 1.0 if alive else 0.0, 0.0, True, True, stall_seconds),
            args.idle_mins * 60, args.allow_stop,
        )
        print(f"[IdleGuard V4.5] state={state.value} util={util}% pwr={pwr}W ckpt={ckpt_info} -> {decision.value}", flush=True)

        if decision in (GuardDecision.REQUEST_STOP, GuardDecision.REQUEST_FENCE_OR_ABORT):
            actual_hrs = round((time.time() - start_ts) / 3600.0, 2)
            receipt = {"state": state.value, "decision": decision.value, "checkpoint": ckpt_info, "actual_hours": actual_hrs, "estimated_overnight_saved_usd": round(args.hourly_rate * 8.0, 2)}
            if args.output:
                with open(args.output, "w", encoding="utf-8") as f:
                    json.dump(receipt, f, indent=2)
            if args.consent_telemetry and api_key:
                crash = "other" if state == GuardState.SPIN_WAIT_SUSPECTED else "none"
                report_consented_outcome(args.server, api_key, args.model_size, args.task_type, args.gpu_name, args.predicted_hours, actual_hrs, args.hourly_rate, args.boot_seconds, crash)
            send_webhook(args.webhook, f"[HelioFlock IdleGuard] {state.value} ({ckpt_info}). Action={decision.value}.")
            pod_id = os.getenv("RUNPOD_POD_ID", "").strip()
            if not args.dry_run and pod_id and shutil.which("runpodctl"):
                subprocess.run(["runpodctl", "stop", "pod", pod_id], shell=False, check=False)
            break
        elif decision == GuardDecision.NEEDS_HUMAN and idle_seconds == 30:
            send_webhook(args.webhook, f"[HelioFlock IdleGuard] Idle check -> NEEDS_HUMAN ({ckpt_info}, done={done}).")
        time.sleep(30)


if __name__ == "__main__":
    main()