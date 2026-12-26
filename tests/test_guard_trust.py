import hashlib
import json
import subprocess
import time

from guard import GuardDecision, GuardSignals, GuardState, classify_stall_and_decide, verify_checkpoint_dir
from helioflock_guard.cli import run_doctor, run_replay_harness
from helioflock_guard.probe import (
    GPUDevice,
    LiveMetrics,
    ProbeCache,
    RawProbeResult,
    build_persistent_report_metadata,
    clamp_age_seconds,
)


def test_probe_cache_timeout_vs_error_and_metadata_guard():
    cache = ProbeCache()

    def timeout_runner(_timeout_s: float):
        raise subprocess.TimeoutExpired(cmd="nvidia-smi", timeout=5.0)

    def ok_runner(_timeout_s: float):
        return RawProbeResult(
            driver_version="570.86.15",
            cuda_version=12.8,
            devices=(
                GPUDevice(
                    index=0,
                    name="NVIDIA RTX Spark",
                    total_vram_mb=24576,
                    live=LiveMetrics(free_vram_mb=20000, utilization_pct=84.0, power_w=240.0),
                ),
            ),
        )

    def missing_bin_runner(_timeout_s: float):
        raise FileNotFoundError("nvidia-smi missing")

    cold = cache.probe(timeout_runner)
    assert cold.status == "unavailable" and cold.devices == () and cold.driver_version is None

    fresh = cache.probe(ok_runner)
    assert build_persistent_report_metadata(fresh).driver_verified is True

    kept = cache.probe(timeout_runner)
    assert kept.status == "kept_fallback" and kept.is_kept_fallback is True
    assert kept.devices[0].name == "NVIDIA RTX Spark"
    assert kept.devices[0].live == LiveMetrics(free_vram_mb=None, utilization_pct=None, power_w=None)
    assert kept.staleness_age_s is not None and kept.staleness_age_s >= 0.0

    meta = build_persistent_report_metadata(kept)
    assert meta.driver_verified is False and meta.driver_version is None and meta.is_kept_fallback is True

    assert cache.probe(missing_bin_runner).status == "unavailable"
    assert cache.probe(timeout_runner).status == "unavailable"

    assert clamp_age_seconds(100.0, 105.0) == 0.0
    observed = []
    cache.probe(lambda t: observed.append(t) or ok_runner(t), parent_deadline_monotonic=time.monotonic() + 0.25)
    assert observed[0] <= 0.25

    doc = run_doctor(budget_s=10.0, cache=cache)
    assert doc["read_only"] is True and doc["budget_s"] == 10.0


def test_replay_7_fixtures_and_atomic_manifest_guard(tmp_path):
    replay = run_replay_harness()
    assert replay["passed_all_assertions"] is True
    tags = {c["fixture_tag"] for c in replay["cases"] if c["fixture_tag"]}
    assert tags == {
        "harness_buffer_overwrite",
        "audit_serialization_fault",
        "grouped_chunk_rank_abort_hang",
        "step_budget_exhaustion_leak",
        "nccl_priority_inversion_starve",
        "nccl_2506_teardown_deadlock",
        "mamba2_moe_expert_or_state_collapse",
    }

    st, dec = classify_stall_and_decide(
        GuardSignals(18.0, True, False, False, 0, True, 110.0, 270.0, 0.0, 5e8, True, True, 200),
        900,
        True,
    )
    assert st == GuardState.IO_BOUND_SLOW and dec == GuardDecision.KEEP_RUNNING

    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    assert verify_checkpoint_dir(str(ckpt))[0] is False
    payload = b"ok"
    (ckpt / "model.safetensors").write_bytes(payload)
    manifest = ckpt / "checkpoint_manifest.json"
    manifest.write_text(json.dumps({"status": "in_progress"}), encoding="utf-8")
    assert verify_checkpoint_dir(str(ckpt))[0] is False

    manifest.write_text(
        json.dumps({"status": "completed", "filename": "model.safetensors", "sha256": hashlib.sha256(payload).hexdigest()}),
        encoding="utf-8",
    )
    ok, info = verify_checkpoint_dir(str(ckpt))
    assert ok is True and "sha256:" in info


def test_watch_timeline_jsonl_records_sanitized_samples(tmp_path):
    from helioflock_guard.cli import run_watch_step

    cache = ProbeCache()
    cache.probe(
        lambda _t: RawProbeResult(
            driver_version="617.71",
            cuda_version=13.4,
            devices=(GPUDevice(index=0, name="NVIDIA L40S", total_vram_mb=49152, live=LiveMetrics(40000, 82.0, 235.0)),),
        )
    )
    tl_path = tmp_path / "pilot_timeline.jsonl"
    # Test directly with subprocess mocked via timeout -> kept_fallback telemetry still writes sanitized JSONL
    st, dec, conf, reason, _, _, _ = run_watch_step(
        process_pattern="secret_model_name_should_not_leak.py",
        timeline_jsonl=str(tl_path),
        cache=cache,
    )
    lines = tl_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    row = json.loads(lines[0])
    assert "secret_model_name_should_not_leak" not in lines[0]
    assert row["state"] == st.value and row["decision"] == dec.value and row["confidence_tier"] == conf