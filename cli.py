"""
HelioFlock Customer CLI v4.3
Supports HELIOFLOCK_API_KEY env var (recommended so keys don't appear in process lists).
"""
import argparse
import os
import subprocess
import sys
import time
import httpx

from cloud_vault import sync_checkpoint


def _latest_checkpoint_file(ckpt_dir: str) -> str:
    if not ckpt_dir or not os.path.isdir(ckpt_dir):
        return ""
    candidates = []
    for root, _, files in os.walk(ckpt_dir):
        for f in files:
            if f.endswith((".pt", ".pth", ".safetensors", ".bin", ".json")):
                full = os.path.join(root, f)
                candidates.append((os.path.getmtime(full), full))
    if not candidates:
        return ""
    candidates.sort(reverse=True)
    return candidates[0][1]


def main():
    parser = argparse.ArgumentParser(description="HelioFlock Customer Runner CLI v4.3")
    parser.add_argument("--server", default="https://helioflock.onrender.com", help="HelioFlock Control Plane URL")
    parser.add_argument("--key", default="", help="Customer API Key (or set HELIOFLOCK_API_KEY env var)")

    sub = parser.add_subparsers(dest="cmd", required=True)
    run_p = sub.add_parser("run", help="Route, checkpoint-sync & monitor a training command")
    run_p.add_argument("--name", required=True)
    run_p.add_argument("--gpus", type=int, default=8)
    run_p.add_argument("--steps", type=int, default=20)
    run_p.add_argument("--region", default="ALL", choices=["ALL", "EU", "NA", "APAC"])
    run_p.add_argument("--checkpoint-dir", default="", help="Folder where model saves checkpoints")
    run_p.add_argument("--auto-stop-on-migrate", action="store_true", help="Write pause.flag when migration triggers")
    run_p.add_argument("command", nargs=argparse.REMAINDER)

    args = parser.parse_args()
    api_key = (args.key or os.getenv("HELIOFLOCK_API_KEY", "")).strip()
    if not api_key:
        print("Error: Provide --key or set HELIOFLOCK_API_KEY environment variable.")
        sys.exit(1)

    if args.cmd == "run":
        cmd = args.command[1:] if args.command and args.command[0] == "--" else args.command
        if not cmd:
            print("Error: Provide a command after --, e.g. -- python train.py")
            sys.exit(1)

        with httpx.Client(timeout=10.0) as client:
            res = client.post(
                f"{args.server}/api/external/register",
                headers={"X-API-Key": api_key},
                json={"name": args.name, "gpus": args.gpus, "total_steps": args.steps, "region_scope": args.region},
            )
            res.raise_for_status()
            data = res.json()
            job_id = data["job"]["job_id"]
            hub = data["target_hub"]

        print(f"[HelioFlock] Job #{job_id} [{args.region}] -> {hub['name']} (${hub['gpu_price_usd_hr']}/hr | {hub['temp_c']}°C)")
        proc = subprocess.Popen(cmd, shell=False)

        step = 0
        last_synced_mtime = 0.0
        while proc.poll() is None:
            time.sleep(3)
            step = min(args.steps, step + 1)
            log_msg = f"External worker step {step}/{args.steps}"

            latest = _latest_checkpoint_file(args.checkpoint_dir)
            if latest:
                mtime = os.path.getmtime(latest)
                if mtime > last_synced_mtime:
                    dest = sync_checkpoint(job_id, latest)
                    last_synced_mtime = mtime
                    log_msg = f"Step {step}/{args.steps} | Synced {os.path.basename(latest)} -> {dest}"

            try:
                with httpx.Client(timeout=5.0) as client:
                    hb = client.post(
                        f"{args.server}/api/external/{job_id}/heartbeat",
                        headers={"X-API-Key": api_key},
                        json={"current_step": step, "log": log_msg},
                    ).json()
                    if hb.get("migrate_to"):
                        new_hub = hb["migrate_to"]
                        print(f"[HelioFlock] MIGRATION TRIGGERED -> {new_hub['name']} (Score {new_hub['flock_score']})")
                        if args.auto_stop_on_migrate and args.checkpoint_dir:
                            with open(os.path.join(args.checkpoint_dir, "pause.flag"), "w") as f:
                                f.write("migrate")
            except Exception:
                pass

        latest = _latest_checkpoint_file(args.checkpoint_dir)
        if latest:
            sync_checkpoint(job_id, latest)

        with httpx.Client(timeout=5.0) as client:
            client.post(f"{args.server}/api/external/{job_id}/complete", headers={"X-API-Key": api_key})
        print(f"[HelioFlock] Finished (exit {proc.returncode}).")
        sys.exit(int(proc.returncode or 0))


if __name__ == "__main__":
    main()