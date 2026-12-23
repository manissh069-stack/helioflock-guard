"""HelioFlock IdleGuard V4 — Safe, zero-signup GPU watchdog."""
import argparse
from dataclasses import dataclass
from enum import Enum
import json
import os
import shutil
import subprocess
import time
import urllib.request


class GuardDecision(str, Enum):
    KEEP_RUNNING = "keep_running"
    REQUEST_CHECKPOINT = "request_checkpoint"
    REQUEST_STOP = "request_stop"
    NEEDS_HUMAN = "needs_human"


@dataclass
class GuardSignals:
    gpu_utilization: float
    process_alive: bool
    checkpoint_in_progress: bool
    workload_reports_complete: bool
    idle_seconds: int


def decide_guard_action(signals: GuardSignals, idle_grace_seconds: int, auto_stop_enabled: bool) -> GuardDecision:
    if signals.process_alive or signals.checkpoint_in_progress:
        return GuardDecision.KEEP_RUNNING
    if not signals.workload_reports_complete or not auto_stop_enabled:
        return GuardDecision.NEEDS_HUMAN
    if signals.idle_seconds < idle_grace_seconds:
        return GuardDecision.KEEP_RUNNING
    return GuardDecision.REQUEST_STOP


def get_max_gpu_util() -> float:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
            shell=False, text=True, timeout=5,
        )
        vals = [float(line.strip()) for line in out.strip().splitlines() if line.strip().replace(".", "", 1).isdigit()]
        return max(vals) if vals else 0.0
    except Exception:
        return -1.0


def training_process_alive(pattern: str) -> bool:
    if not pattern or not shutil.which("pgrep"):
        return False
    res = subprocess.run(["pgrep", "-f", pattern], shell=False, capture_output=True, text=True, check=False)
    return res.returncode == 0


def send_webhook(url: str, msg: str):
    if not url or not url.startswith(("https://", "http://")):
        return
    try:
        data = json.dumps({"content": msg, "text": msg}).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
        urllib.request.urlopen(req, timeout=5)
    except Exception:
        pass


def main():
    p = argparse.ArgumentParser(description="HelioFlock Safe IdleGuard V4")
    p.add_argument("--idle-mins", type=int, default=15)
    p.add_argument("--threshold", type=float, default=5.0)
    p.add_argument("--process-pattern", default="train.py", help="Active training script pattern")
    p.add_argument("--done-flag", default="training.done", help="File created when job finishes cleanly")
    p.add_argument("--lock-file", default="checkpoint.lock", help="Lock file during checkpoint write")
    p.add_argument("--allow-stop", action="store_true", help="Required to permit runpodctl pod stop")
    p.add_argument("--webhook", default="")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    print(f"[IdleGuard V4] Watching GPU (<{args.threshold}% for {args.idle_mins}m, auto_stop={args.allow_stop})", flush=True)
    idle_seconds = 0
    while True:
        util = get_max_gpu_util()
        alive = training_process_alive(args.process_pattern)
        ckpt_busy = os.path.exists(args.lock_file)
        done = os.path.exists(args.done_flag) if args.done_flag else True

        if 0.0 <= util < args.threshold and not alive:
            idle_seconds += 30
        else:
            idle_seconds = 0

        decision = decide_guard_action(
            GuardSignals(util, alive, ckpt_busy, done, idle_seconds),
            args.idle_mins * 60,
            args.allow_stop,
        )
        print(f"[IdleGuard V4] util={util}% alive={alive} done={done} -> {decision.value}", flush=True)

        if decision == GuardDecision.REQUEST_STOP:
            send_webhook(args.webhook, "[HelioFlock IdleGuard V4] Confirmed idle + complete. Stopping RunPod pod safely.")
            pod_id = os.getenv("RUNPOD_POD_ID", "").strip()
            if not args.dry_run and pod_id and shutil.which("runpodctl"):
                subprocess.run(["runpodctl", "stop", "pod", pod_id], shell=False, check=False)
            break
        elif decision == GuardDecision.NEEDS_HUMAN and idle_seconds == 30:
            send_webhook(args.webhook, "[HelioFlock IdleGuard V4] GPU idle without done-flag/auto-stop. Human check advised.")
        time.sleep(30)


if __name__ == "__main__":
    main()