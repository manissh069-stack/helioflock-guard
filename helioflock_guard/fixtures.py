from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Optional


@dataclass(frozen=True)
class FixtureSpec:
    tag: str
    category: str
    detector_must_establish: str
    expected_confidence_tier: str  # "confirmed_cause" | "probable_cause" | "insufficient_evidence"
    expected_state: str
    expected_decision: str
    summary: str
    source_ref: Optional[str] = None


FIXTURE_CATEGORY_CONTRACTS: dict[str, str] = {
    "nccl_collective_hang": "Establish progress stopped despite active processes.",
    "rank_failure": "Establish distributed workload cannot complete.",
    "gpu_spin_wait": "Establish GPU activity does not translate into useful progress.",
    "idle_gpu_allocation": "Establish compute is being billed without useful work.",
    "inference_bottleneck": "Establish request throughput stopped or degraded.",
    "hardware_failure": "Establish GPU or interconnect reports abnormal health.",
    "telemetry_integrity": "Establish telemetry/audit integrity failed; emit insufficient_evidence instead of guessing.",
    "unauthorized_compute": "Establish an unexpected compute process or runaway spend cap exceeded policy.",
    "preflight_admission": "Establish per-card free VRAM fails even-share admission despite sufficient aggregate node VRAM.",
}


FIXTURE_REGISTRY: dict[str, FixtureSpec] = {
    "harness_buffer_overwrite": FixtureSpec(
        tag="harness_buffer_overwrite",
        category="gpu_spin_wait",
        detector_must_establish="Compiled/reused output buffer aliasing under reduce-overhead/max-autotune invalidates useful progress.",
        expected_confidence_tier="probable_cause",
        expected_state="harness_buffer_overwrite",
        expected_decision="request_diagnostic_snapshot",
        summary="Compiled/reused output buffer aliasing under reduce-overhead / max-autotune.",
    ),
    "audit_serialization_fault": FixtureSpec(
        tag="audit_serialization_fault",
        category="telemetry_integrity",
        detector_must_establish="Telemetry/audit collector crashed before replay (unpicklable/device-mismatched artifacts); do not fabricate root cause.",
        expected_confidence_tier="insufficient_evidence",
        expected_state="insufficient_evidence",
        expected_decision="needs_human",
        summary="Telemetry/audit collector crashing before replay due to unpicklable/device-mismatched artifacts.",
    ),
    "grouped_chunk_rank_abort_hang": FixtureSpec(
        tag="grouped_chunk_rank_abort_hang",
        category="rank_failure",
        detector_must_establish="One rank exited locally while surviving peers block on next collective/watchdog; workload cannot complete.",
        expected_confidence_tier="confirmed_cause",
        expected_state="poisoned_zombie_group",
        expected_decision="request_fence_or_abort",
        summary="Rank exits locally; peers block on next collective/watchdog.",
    ),
    "step_budget_exhaustion_leak": FixtureSpec(
        tag="step_budget_exhaustion_leak",
        category="inference_bottleneck",
        detector_must_establish="Retirement bypassed release hooks, leaking input_batch/KV state and degrading inference throughput.",
        expected_confidence_tier="confirmed_cause",
        expected_state="inference_bottleneck",
        expected_decision="request_diagnostic_snapshot",
        summary="Retirement bypasses release hooks and leaves input_batch/KV state behind.",
    ),
    "nccl_priority_inversion_starve": FixtureSpec(
        tag="nccl_priority_inversion_starve",
        category="gpu_spin_wait",
        detector_must_establish="Ranks remain alive/spinning under mixed stream priorities & tight SM slices without useful step progress.",
        expected_confidence_tier="probable_cause",
        expected_state="spin_wait_suspected",
        expected_decision="request_fence_or_abort",
        summary="Ranks remain alive/spinning under mixed stream priorities and tight SM slices.",
    ),
    "nccl_2506_teardown_deadlock": FixtureSpec(
        tag="nccl_2506_teardown_deadlock",
        category="nccl_collective_hang",
        detector_must_establish="A rank died/failed to reach teardown while surviving ranks block in communicator finalization.",
        expected_confidence_tier="confirmed_cause",
        expected_state="poisoned_zombie_group",
        expected_decision="request_fence_or_abort",
        summary="Rank dies or fails to reach teardown; surviving ranks block in communicator finalization.",
        source_ref="NVIDIA NCCL #2506 (opened Oct 22, 2026)",
    ),
    "mamba2_moe_expert_or_state_collapse": FixtureSpec(
        tag="mamba2_moe_expert_or_state_collapse",
        category="gpu_spin_wait",
        detector_must_establish="GPU util appears active under [Mamba-2 + MoE] FP8, yet dead experts (>0), MoE load imbalance (>1.25), or state norm blowup ruins useful work.",
        expected_confidence_tier="confirmed_cause",
        expected_state="silent_model_collapse",
        expected_decision="request_diagnostic_snapshot",
        summary="Hybrid [Mamba-2 + MoE] FP8 dead experts, load ratio > 1.25, or unbounded state norm across 8k->32k->64k.",
    ),
    "rogue_gpu_process_jacking": FixtureSpec(
        tag="rogue_gpu_process_jacking",
        category="unauthorized_compute",
        detector_must_establish="Unexpected compute process running outside expected workload pattern; catch GPU-jacking/shadow compute without leaking paths.",
        expected_confidence_tier="confirmed_cause",
        expected_state="unexpected_gpu_process",
        expected_decision="request_fence_or_abort",
        summary="Unauthorized or rogue compute process detected on GPU outside expected workload pattern.",
    ),
    "sum_only_vram_overbook": FixtureSpec(
        tag="sum_only_vram_overbook",
        category="preflight_admission",
        detector_must_establish="Reject pre-launch admission when aggregate node VRAM fits (48 GiB >= 40 GiB) yet one card has 0 GiB free; fail fast on fixed world_size.",
        expected_confidence_tier="confirmed_cause",
        expected_state="per_card_vram_overbook",
        expected_decision="needs_human",
        summary="Aggregate sum(free_vram) passes 40 GiB on 4x16 GiB worker even when card 3 has 0 GiB free, causing OOM.",
        source_ref="gpustack/gpustack#7517",
    ),
}


def list_fixtures_summary() -> list[dict]:
    return [asdict(spec) for spec in FIXTURE_REGISTRY.values()]