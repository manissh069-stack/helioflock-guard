import argparse
import json
import math
import os
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-dir", required=True)
    parser.add_argument("--total-steps", type=int, default=24)
    parser.add_argument("--hub", default="unknown")
    args = parser.parse_args()

    os.makedirs(args.checkpoint_dir, exist_ok=True)
    ckpt_path = os.path.join(args.checkpoint_dir, "checkpoint.json")
    pause_flag = os.path.join(args.checkpoint_dir, "pause.flag")

    step = 0
    loss = 2.5000
    if os.path.exists(ckpt_path):
        with open(ckpt_path, "r") as f:
            state = json.load(f)
            step = int(state.get("step", 0))
            loss = float(state.get("loss", 2.5))
        print(f"[RESUME] Loaded checkpoint at step {step}/{args.total_steps} (loss={loss:.4f}) on {args.hub}", flush=True)
    else:
        print(f"[START] Initializing new training run ({args.total_steps} steps) on {args.hub}", flush=True)

    while step < args.total_steps:
        if os.path.exists(pause_flag):
            print(f"[PAUSE] Migration signal detected at step {step}. Exiting cleanly to migrate!", flush=True)
            return

        # Simulate GPU training step
        time.sleep(1.5)
        step += 1
        loss = max(0.05, loss * 0.90 + 0.01 * math.sin(step))

        # Atomic checkpoint save
        tmp_path = ckpt_path + ".tmp"
        with open(tmp_path, "w") as f:
            json.dump({"step": step, "total_steps": args.total_steps, "loss": round(loss, 4), "hub": args.hub}, f)
        os.replace(tmp_path, ckpt_path)

        print(f"[{args.hub}] Step {step}/{args.total_steps} | Loss: {loss:.4f} | Checkpoint saved", flush=True)

    print(f"[COMPLETE] Training finished! Final loss={loss:.4f} on {args.hub}", flush=True)


if __name__ == "__main__":
    main()