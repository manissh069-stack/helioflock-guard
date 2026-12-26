# helioflock-guard (MIT)

## Protect Your Cost Per Completed Run

**Idle time is the silent line item.**

Stop paying for silent idle time. Cheap GPU hours don't matter if a pod hangs at 3 AM—`helioflock-guard` protects your **cost per completed run** by catching silent stalls and billing drift before cash burns.

*A cheap GPU hour you do not use is still expensive.*

---

## Why helioflock-guard
Most GPU scripts only poll raw utilization or guess when `nvidia-smi` hiccups. `helioflock-guard` is a local-first, read-only-by-default MIT diagnostic CLI (`shell=False`, zero hidden telemetry):

1. **Static vs. Live Telemetry Semantics:** Keeps the `5 s` `nvidia-smi` timeout (RTX Spark profiling across `170` runs peaked at `353 ms`). On timeout, retains in-memory static GPU identity (`name`, `total_vram_mb`, `driver_version`, `devices_read_at`) and sets live fields (`free_vram_mb`, `utilization_pct`, `power_w`) to `null`/`unknown`. Clears cached devices immediately on real errors (missing binary, non-zero exit, empty list), starts `unknown` on cold start, and omits unverified `driver_version` (`driver_verified=false` + `staleness_age_s`) from permanent reports (`#560`, `#699`).
2. **Bounded `doctor` Checks:** Enforces parent latency budgets (`10 s` `doctor` pass), parses both `CUDA Version` and `CUDA UMD Version`, and clamps negative age durations from overlapping probes.
3. **Workload-Aware Detection & Confidence Tiers:** Separates training vs. inference progress signals and labels every receipt as `confirmed_cause`, `probable_cause`, or `insufficient_evidence`.
4. **Reproducible Failure Fixtures:** Deterministic `replay` suite covering `harness_buffer_overwrite`, `audit_serialization_fault`, `grouped_chunk_rank_abort_hang`, `step_budget_exhaustion_leak`, `nccl_priority_inversion_starve`, `nccl_2506_teardown_deadlock` (**NVIDIA NCCL #2506**), and `mamba2_moe_expert_or_state_collapse` (`[Mamba-2 + MoE]` FP8 dead experts / state blowup).
5. **Checkpoint-Aware Recovery (No Mid-Hang Snapshotting):** Restarts from the latest completed SHA-256 checkpoint manifest (never claiming universal snapshotting of a deadlocked CUDA process), and refuses automated teardown unless `training.done` and a completed checkpoint manifest are verified (`--allow-stop` opt-in).

## Quick Install
```bash
pip install "git+https://github.com/manissh069-stack/helioflock-guard.git"

# 1. Verify the 3-axis stall, NCCL #2506, Mamba-2+MoE, and 7-fixture suite locally (no GPU required)
helioflock-guard replay --output replay_receipt.json

# 2. Run bounded 10s read-only GPU, staleness, checkpoint & timeout health check
helioflock-guard doctor --checkpoint-dir ./checkpoints --output doctor.json

# 3. Zero-key 5-second preflight before launching
helioflock-guard preflight --model 32B --task qlora_4bit --cloud hf --output preflight.json

# 4. Safe IdleGuard inside your pod (read-only unless --allow-stop is explicitly passed)
helioflock-guard watch --idle-mins 15 --checkpoint-dir ./checkpoints --output receipt.json
