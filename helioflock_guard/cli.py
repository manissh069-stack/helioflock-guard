import argparse
import hashlib
import os
import re
import shutil
import subprocess
import sys
import time
import httpx


def _local_gpu() -> dict:
    try:
        out = subprocess.check_output(["nvidia-smi"], shell=False, text=True, timeout=5)
        cuda = re.search(r"CUDA Version:\s*([\d.]+)", out)
        vram = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            shell=False, text=True, timeout=5,
        )
        gpus = [line.strip() for line in vram.strip().splitlines() if line.strip()]
        gb = sum(int(g.split(",")[-1].strip()) for g in gpus) / 1024.0 if gpus else 0.0
        return {"found": True, "gpus": gpus, "total_vram_gb": round(gb, 1), "cuda": float(cuda.group(1)) if cuda else 0.0}
    except Exception:
        return {"found": False, "gpus": [], "total_vram_gb": 0.0, "cuda": 0.0}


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


def main() -> int:
    p = argparse.ArgumentParser(prog="helioflock-guard")
    p.add_argument("--server", default="https://helioflock.onrender.com")
    sub = p.add_subparsers(dest="cmd", required=True)

    pf = sub.add_parser("preflight")
    pf.add_argument("--model", default="32B", choices=["7B", "14B", "32B", "70B", "120B"])
    pf.add_argument("--task", default="qlora_4bit", choices=["qlora_4bit", "lora_bf16", "batch_inference", "full_finetune"])
    pf.add_argument("--cloud", default="hf", choices=["hf", "r2", "aws", "gcp", "azure", "runpod"])
    pf.add_argument("--dataset-gb", type=float, default=25.0)
    pf.add_argument("--hours", type=float, default=20.0)
    pf.add_argument("--region", default="ALL", choices=["ALL", "EU", "NA", "APAC"])

    wt = sub.add_parser("watch")
    wt.add_argument("--idle-mins", type=int, default=15)
    wt.add_argument("--threshold", type=float, default=5.0)
    wt.add_argument("--process-pattern", default="train.py")
    wt.add_argument("--done-flag", default="training.done")
    wt.add_argument("--lock-file", default="checkpoint.lock")
    wt.add_argument("--checkpoint-dir", default="")
    wt.add_argument("--allow-stop", action="store_true")
    wt.add_argument("--dry-run", action="store_true")

    args = p.parse_args()
    if args.cmd == "preflight":
        local = _local_gpu()
        d = httpx.post(
            f"{args.server}/api/optimize",
            json={
                "model_size": args.model, "task_type": args.task, "source_cloud": args.cloud,
                "dataset_gb": args.dataset_gb, "hours": args.hours, "region_scope": args.region,
            },
            timeout=10.0,
        ).json()
        verdict = d.get("preflight_verdict", "GO")
        if local["found"]:
            if local["total_vram_gb"] < d["vram_needed_gb"]:
                verdict = "BLOCK (LOCAL VRAM TOO SMALL)"
            elif any("5090" in g or "B200" in g or "PRO 6000" in g for g in local["gpus"]) and 0 < local["cuda"] < 12.8:
                verdict = "BLOCK (BLACKWELL NEEDS CUDA >= 12.8)"
        top = d["top_picks"][0]
        print(f"[helioflock-guard] {verdict} | VRAM: {d['vram_needed_gb']}GB | Top: {top['label']} (${top['true_total_cost_usd']:.2f} total, p10 {top['p10_runtime_hrs']}h–p90 {top['p90_runtime_hrs']}h)")
        return 2 if verdict.startswith("BLOCK") else 0

    idle_s = 0
    while True:
        try:
            out = subprocess.check_output(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"], shell=False, text=True, timeout=5)
            vals = [float(x.strip()) for x in out.splitlines() if x.strip().replace(".", "", 1).isdigit()]
            util = max(vals) if vals else 0.0
        except Exception:
            util = -1.0

        alive = bool(shutil.which("pgrep") and subprocess.run(["pgrep", "-f", args.process_pattern], shell=False, capture_output=True).returncode == 0)
        done = os.path.exists(args.done_flag) if args.done_flag else True
        ckpt_ok, ckpt_info = _verify_ckpt(args.checkpoint_dir)
        idle_s = (idle_s + 30) if (0.0 <= util < args.threshold and not alive) else 0

        if not alive and not os.path.exists(args.lock_file) and done and ckpt_ok and args.allow_stop and idle_s >= args.idle_mins * 60:
            print(f"[helioflock-guard] Verified {ckpt_info}. Stopping pod.")
            pod_id = os.getenv("RUNPOD_POD_ID", "").strip()
            if not args.dry_run and pod_id and shutil.which("runpodctl"):
                subprocess.run(["runpodctl", "stop", "pod", pod_id], shell=False, check=False)
            return 0
        time.sleep(30)


if __name__ == "__main__":
    sys.exit(main())