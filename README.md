# helioflock-guard (MIT)

Zero-signup GPU preflight gate (`GO / WARN / BLOCK`), 3-axis stall detector, and safe idle-pod watchdog (`shell=False`, zero hidden telemetry).

## Why Not a Basic Idle Script?
RunPod's official `Runpod-Idle-Pod-Monitor` was archived (Oct 13, 2026) and only checked raw GPU utilization. `helioflock-guard` adds:
1. **3-Axis Stall Detection:** Catches silent `100% util / ~94W` spin-wait hangs and avoids false-killing slow disk/KV-offload prefills (`IO_BOUND_SLOW`).
2. **Checkpoint SHA-256 Verification:** Refuses pod teardown unless `training.done` and a non-empty checkpoint hash are verified.
3. **Timeout-Order & VRAM Preflight:** Warns on `TORCH_NCCL_TIMEOUT >= RPC_TIMEOUT` shadowing and Blackwell SM120 (`CUDA >= 12.8`) mismatches before billing starts.

## Quick Install
```bash
pip install "git+https://github.com/manissh069-stack/helioflock-guard.git"

# 1. Verify the 3-axis stall & false-kill detector locally in 1 second (no GPU required)
helioflock-guard replay --output replay_receipt.json

# 2. Zero-key 5-second preflight before launching
helioflock-guard preflight --model 32B --task qlora_4bit --cloud hf --output preflight.json

# 3. Safe IdleGuard inside your pod
helioflock-guard watch --idle-mins 15 --checkpoint-dir ./checkpoints --output receipt.json --allow-stop