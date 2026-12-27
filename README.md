# helioflock-guard (MIT)

## Protect Your Cost Per Completed Run

**Idle time is the silent line item.**

Stop paying for silent idle time. Cheap GPU hours don't matter if a pod hangs at 3 AM—`helioflock-guard` protects your **cost per completed run** by catching silent stalls, per-card VRAM overbooking, and billing drift before cash burns.

*A cheap GPU hour you do not use is still expensive.*

---

## Why helioflock-guard
Most GPU scripts only poll raw utilization or collapse per-GPU reality into aggregate node averages. `helioflock-guard` is a local-first, read-only-by-default MIT diagnostic CLI (`shell=False`, zero hidden telemetry):

1. **Static vs. Live Telemetry Semantics:** Keeps the `5 s` `nvidia-smi` timeout (RTX Spark profiling across `170` runs peaked at `353 ms`). On timeout, retains in-memory static GPU identity (`name`, `total_vram_mb`, `driver_version`, `devices_read_at`) and sets live fields (`free_vram_mb`, `utilization_pct`, `power_w`) to `null`/`unknown`. Clears cached devices immediately on real errors (missing binary, non-zero exit, empty list), starts `unknown` on cold start, and omits unverified `driver_version` (`driver_verified=false` + `staleness_age_s`) from permanent reports (`#560`, `#699`).
2. **Per-Card VRAM Admission (`gpustack#7517`):** `preflight` validates `free_vram_mb[i] >= share_per_gpu` on every card instead of trusting aggregate `sum(free_vram)`. Auto-select drops tightest card(s) and recalculates the even split; fixed `--gpu-count` fails fast with `insufficient_per_card_vram` instead of silently shrinking `world_size`.
3. **Bounded `doctor` & RunPod REST v2 Awareness:** Enforces `10 s` `doctor` budgets, parses `CUDA Version` & `CUDA UMD Version`, flags `[Not Found]` container PID masking as `insufficient_evidence`, supports RunPod REST API v2 (`/v2/pods/{id}/action`, noting RunPod v2 removed native spot pods and stopped volumes still bill `~$0.20/GB/mo`), and adds an opt-in `--max-run-cost-usd` spend cap.
4. **9 Reproducible Failure Fixtures:** Deterministic `replay` suite covering `harness_buffer_overwrite`, `audit_serialization_fault`, `grouped_chunk_rank_abort_hang`, `step_budget_exhaustion_leak`, `nccl_priority_inversion_starve`, `nccl_2506_teardown_deadlock` (**NVIDIA NCCL #2506**), `mamba2_moe_expert_or_state_collapse`, `rogue_gpu_process_jacking`, and `sum_only_vram_overbook` (**gpustack#7517**).
5. **Checkpoint-Aware Pointer-Last Verification (`#573`):** Rejects partial `.tmp`/`.part` uploads and uncommitted `slot-*` directories newer than `LATEST`, verifying the latest completed SHA-256 checkpoint manifest before teardown (`--allow-stop` opt-in).

## Quick Install
```bash
pip install "git+https://github.com/manissh069-stack/helioflock-guard.git"

# 1. Verify all 9 failure fixtures locally in 1 second (no GPU required)
helioflock-guard replay --output replay_receipt.json

# 2. Run bounded 10s read-only GPU, staleness, compute-app & checkpoint health check
helioflock-guard doctor --checkpoint-dir ./checkpoints --output doctor.json

# 3. Zero-key 5-second per-card preflight before launching
helioflock-guard preflight --model 32B --task qlora_4bit --cloud hf --gpu-count 4 --output preflight.json

# 4. Safe IdleGuard inside your pod (read-only unless --allow-stop is explicitly passed)
helioflock-guard watch --dry-run --checkpoint-dir ./checkpoints --hourly-rate 2.89 --max-run-cost-usd 250 --timeline-jsonl pilot_timeline.jsonl --output receipt.json

## Verified Hardware Receipt (2× NVIDIA T4 — Kaggle)
- **Host GPUs:** 2× Tesla T4 (`15360 MiB` total / `14912 MiB` free each, driver `580.178.04`)
- **CLI / Replay:** `helioflock-guard` `v0.5.0` — `passed_all_assertions: true` (12/12 scenarios & fixtures)
- **Artifacts:** [`receipts/kaggle-2x-t4-smoke-test.txt`](receipts/kaggle-2x-t4-smoke-test.txt), [`receipts/kaggle-2x-t4-doctor.txt`](receipts/kaggle-2x-t4-doctor.txt), [`receipts/kaggle-2x-t4-replay.json`](receipts/kaggle-2x-t4-replay.json)
- **Scope note:** `eval/run_hw_bench.py` is not yet in the repo, so replay assertions reflect fixture/synthetic signals alongside real 2× T4 host telemetry rather than an end-to-end GPU training run.
