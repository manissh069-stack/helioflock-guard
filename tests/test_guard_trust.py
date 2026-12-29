import hashlib
import json
import socket
import subprocess
import time
import urllib.error

from guard import (
    GuardDecision,
    GuardSignals,
    GuardState,
    MonotonicCounterTracker as GuardCounterTracker,
    classify_stall_and_decide,
    parse_prometheus_counter as guard_parse_prom,
    redact_receipt_data as guard_redact,
    resolve_teardown_status as guard_resolve_teardown,
    stop_runpod_pod_safe,
    verify_checkpoint_dir,
)
from helioflock_guard.cli import (
    GuardDecision as CliGuardDecision,
    GuardState as CliGuardState,
    MonotonicCounterTracker,
    _audit_timeout_hierarchy,
    _stop_pod_safe,
    _stop_reason_for_state,
    _verify_ckpt,
    parse_prometheus_counter,
    resolve_teardown_status,
    run_doctor,
    run_replay_harness,
    run_watch_step,
)
from helioflock_guard.probe import (
    ComputeApp,
    GPUDevice,
    LiveMetrics,
    ProbeCache,
    RawProbeResult,
    analyze_compute_apps,
    build_persistent_report_metadata,
    clamp_age_seconds,
    detect_unexpected_compute_apps,
    plan_per_card_vram,
    redact_receipt_data,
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


def test_replay_9_fixtures_and_atomic_manifest_guard(tmp_path):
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
        "rogue_gpu_process_jacking",
        "sum_only_vram_overbook",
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
    cache = ProbeCache()
    cache.probe(
        lambda _t: RawProbeResult(
            driver_version="617.71",
            cuda_version=13.4,
            devices=(GPUDevice(index=0, name="NVIDIA L40S", total_vram_mb=49152, live=LiveMetrics(40000, 82.0, 235.0)),),
        )
    )
    tl_path = tmp_path / "pilot_timeline.jsonl"
    st, dec, conf, _, _, _, _ = run_watch_step(
        process_pattern="secret_model_name_should_not_leak.py",
        timeline_jsonl=str(tl_path),
        cache=cache,
    )
    lines = tl_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    row = json.loads(lines[0])
    assert "secret_model_name_should_not_leak" not in lines[0]
    assert row["state"] == st.value and row["decision"] == dec.value and row["confidence_tier"] == conf


def test_unexpected_gpu_process_and_budget_cap_guard(tmp_path):
    apps = (ComputeApp(pid=9999, process_name="xmrig", used_vram_mb=12000),)
    bad, names = detect_unexpected_compute_apps(apps, expected_pattern="train.py")
    assert bad is True and names == ("xmrig",)

    cache = ProbeCache()
    tl = tmp_path / "sec_timeline.jsonl"
    st, dec, conf, _, _, _, _ = run_watch_step(
        process_pattern="train.py",
        expected_process_only=True,
        compute_apps_override=apps,
        timeline_jsonl=str(tl),
        cache=cache,
    )
    assert st == CliGuardState.UNEXPECTED_GPU_PROCESS and dec == CliGuardDecision.REQUEST_FENCE_OR_ABORT and conf == "confirmed_cause"
    assert "xmrig" not in tl.read_text(encoding="utf-8")

    st_cap, dec_cap, conf_cap, reason_cap, _, _, _ = run_watch_step(
        elapsed_s=36000.0,
        hourly_rate=3.0,
        max_run_cost_usd=25.0,
        cache=cache,
    )
    assert st_cap == CliGuardState.BUDGET_CAP_EXCEEDED and dec_cap == CliGuardDecision.REQUEST_FENCE_OR_ABORT
    assert conf_cap == "confirmed_cause" and "30.00>=25.00" in reason_cap


def test_pid_namespace_not_found_and_runpod_v2_vs_graphql(monkeypatch):
    masked_apps = (ComputeApp(pid=1234, process_name="[Not Found]", used_vram_mb=8000),)
    analysis = analyze_compute_apps(masked_apps, expected_pattern="train.py")
    assert analysis.unexpected_detected is False and analysis.unattributed_detected is True

    cache = ProbeCache()
    st, dec, conf, reason, _, _, info = run_watch_step(
        process_pattern="train.py",
        expected_process_only=True,
        compute_apps_override=masked_apps,
        cache=cache,
    )
    assert info["compute_app_visibility"] == "pid_namespace_masked"
    assert st == CliGuardState.INSUFFICIENT_EVIDENCE and dec == CliGuardDecision.NEEDS_HUMAN and conf == "insufficient_evidence"
    assert reason == "compute_app_pid_namespace_masked"
    assert _stop_reason_for_state(CliGuardState.BUDGET_CAP_EXCEEDED) == "max_run_cost_usd_reached"

    class FakeResp:
        def __init__(self, status, body):
            self.status = status
            self._body = body

        def __enter__(self):
            return self

        def __exit__(self, *a):
            pass

        def read(self):
            return self._body

    monkeypatch.setenv("RUNPOD_API_KEY", "rp_test_key")
    monkeypatch.setattr("shutil.which", lambda _cmd: None)
    monkeypatch.setattr("urllib.request.urlopen", lambda req, timeout=10: FakeResp(200, b'{"status":"STOPPED"}'))

    tr_v2, ok_v2, err_v2 = _stop_pod_safe("pod-od-1", dry_run=False, action="stop")
    assert tr_v2 == "rest_v2_stop" and ok_v2 is True and err_v2 is None
    assert stop_runpod_pod_safe("pod-od-1", dry_run=False, action="terminate") == "rest_v2_terminate"

    def spot_urlopen(req, timeout=10):
        if "/v2/" in req.full_url:
            raise urllib.error.HTTPError(req.full_url, 404, "Not on v2", {}, None)
        return FakeResp(200, b'{"errors":[{"message":"Spot pods cannot be stopped"}]}')

    monkeypatch.setattr("urllib.request.urlopen", spot_urlopen)
    tr_sp, ok_sp, err_sp = _stop_pod_safe("pod-spot-1", dry_run=False)
    assert tr_sp == "stop_failed_graphql_error" and ok_sp is False and "Spot pods" in err_sp
    assert stop_runpod_pod_safe("pod-spot-1", dry_run=False) == "stop_failed_graphql_error"


def test_gpustack_7517_per_card_vram_and_573_pointer_last_latest(tmp_path):
    fixed = plan_per_card_vram([16384, 16384, 16384, 0], required_vram_mb=40960, fixed_gpu_count=4)
    assert fixed.ok is False and fixed.reason == "insufficient_per_card_vram"

    auto = plan_per_card_vram([16384, 16384, 16384, 0], required_vram_mb=40960, fixed_gpu_count=None)
    assert auto.ok is True and auto.selected_indices == (0, 1, 2)

    ckpt = tmp_path / "ckpt_573"
    slot1 = ckpt / "slot-0001"
    slot1.mkdir(parents=True)
    (slot1 / "model.safetensors").write_bytes(b"weights_ok")
    (ckpt / "LATEST").write_text("slot-0001", encoding="utf-8")
    assert _verify_ckpt(str(ckpt))[0] is True
    assert verify_checkpoint_dir(str(ckpt))[0] is True

    slot2 = ckpt / "slot-0002"
    slot2.mkdir()
    (slot2 / "model.safetensors.tmp").write_bytes(b"partial")
    assert _verify_ckpt(str(ckpt)) == (False, "partial_checkpoint_upload_detected")
    assert verify_checkpoint_dir(str(ckpt)) == (False, "partial_checkpoint_upload_detected")


def test_doctor_zero_hidden_telemetry_and_optin_milestone(tmp_path, monkeypatch):
    sent = []

    class OkResp:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *a):
            pass

    def fake_urlopen(req, timeout=2.0):
        sent.append((req.full_url, json.loads(req.data.decode("utf-8"))))
        return OkResp()

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)

    run_doctor(budget_s=10.0, output_path=str(tmp_path / "doc1.json"), consent_telemetry=False, server="https://helioflock.onrender.com")
    assert sent == []

    run_doctor(budget_s=10.0, output_path=str(tmp_path / "doc2.json"), consent_telemetry=True, server="https://helioflock.onrender.com")
    assert sent == [
        ("https://helioflock.onrender.com/api/track/milestone", {"milestone": "doctor_run"}),
        ("https://helioflock.onrender.com/api/track/milestone", {"milestone": "receipt_generated"}),
    ]


def test_hyperflare_1387_monotonic_io_ceiling_prometheus_and_teardown_status(monkeypatch):
    prom_text = """
    flare_engram_disk_reads_total{rank="0"} 100
    flare_engram_disk_reads_total{rank="1"} 50
    """
    assert parse_prometheus_counter(prom_text, "flare_engram_disk_reads_total") == 150.0
    assert guard_parse_prom(prom_text, "flare_engram_disk_reads_total") == 150.0

    t_cli = MonotonicCounterTracker()
    assert t_cli.update(150.0) == 0.0 and t_cli.update(200.0) == 50.0 and t_cli.update(200.0) == 0.0

    t_guard = GuardCounterTracker()
    assert t_guard.update(10.0) == 0.0 and t_guard.update(25.0) == 15.0 and t_guard.update(25.0) == 0.0

    monkeypatch.setattr("shutil.which", lambda _cmd: None)
    cache = ProbeCache()
    cache.probe(lambda _t: RawProbeResult("617.71", 13.4, (GPUDevice(0, "L40S", 49152, LiveMetrics(40000, 12.0, 95.0)),)))

    st_ok, dec_ok, _, _, _, _, info_ok = run_watch_step(
        io_grace_elapsed_s=60,
        max_io_grace_s=1800,
        poll_interval_s=30,
        counter_tracker=t_cli,
        metrics_value_override=260.0,
        cache=cache,
    )
    assert st_ok == CliGuardState.IO_BOUND_SLOW and dec_ok == CliGuardDecision.KEEP_RUNNING
    assert info_ok["io_grace_elapsed_s"] == 90

    st_ceil, dec_ceil, _, reason_ceil, _, _, _ = run_watch_step(
        io_grace_elapsed_s=1770,
        max_io_grace_s=1800,
        poll_interval_s=30,
        counter_tracker=t_cli,
        metrics_value_override=310.0,
        cache=cache,
    )
    assert st_ceil == CliGuardState.IO_BOUND_SLOW and dec_ceil == CliGuardDecision.NEEDS_HUMAN
    assert reason_ceil == "io_grace_ceiling_reached"

    g_st, g_dec = classify_stall_and_decide(
        GuardSignals(18.0, False, False, False, 0, True, 110.0, 270.0, 0.0, 50.0, True, True, 0, io_grace_elapsed_s=1800, max_io_grace_s=1800),
        900,
        True,
    )
    assert g_st == GuardState.IO_BOUND_SLOW and g_dec == GuardDecision.NEEDS_HUMAN

    assert resolve_teardown_status(read_only=True, decision=CliGuardDecision.REQUEST_FENCE_OR_ABORT, stop_verified=False) == "read_only_no_action"
    assert resolve_teardown_status(read_only=False, decision=CliGuardDecision.REQUEST_FENCE_OR_ABORT, stop_verified=False) == "drain_failed"
    assert resolve_teardown_status(read_only=False, decision=CliGuardDecision.REQUEST_FENCE_OR_ABORT, stop_verified=True) == "clean"
    assert guard_resolve_teardown(read_only=False, decision=GuardDecision.REQUEST_STOP, stop_transport="stop_failed_graphql_error") == "drain_failed"
    assert guard_resolve_teardown(read_only=False, decision=GuardDecision.REQUEST_STOP, stop_transport="rest_v2_stop") == "clean"


def test_vllm_77140_high_util_low_power_and_nccl_heartbeat_warning(monkeypatch):
    # 1) 97% util & 97W (<45% of 260W) across 3 consecutive samples fires high_util_low_power even if PID is alive
    monkeypatch.setattr("helioflock_guard.cli._matching_pids", lambda _pat: {4242})
    cache = ProbeCache()
    spin_n = 0
    for i in range(3):
        cache.probe(lambda _t: RawProbeResult("617.71", 13.4, (GPUDevice(0, "H100", 81920, LiveMetrics(10000, 97.0, 97.0)),)))
        st, dec, conf, reason, _, _, info = run_watch_step(
            active_power_w=260.0,
            consecutive_spin_samples=spin_n,
            spin_sample_threshold=3,
            cache=cache,
        )
        spin_n = info["consecutive_spin_samples"]
        if i < 2:
            assert st == CliGuardState.HEALTHY_COMPUTE and dec == CliGuardDecision.KEEP_RUNNING
        else:
            assert st == CliGuardState.SPIN_WAIT_SUSPECTED and dec == CliGuardDecision.REQUEST_FENCE_OR_ABORT
            assert conf == "confirmed_cause" and reason == "high_util_low_power"
            assert _stop_reason_for_state(st, reason) == "high_util_low_power"

    # guard.py direct classification check
    g_st, g_dec, g_conf = classify_stall_and_decide(
        GuardSignals(98.0, True, False, False, 0, True, 97.0, 260.0, 1.0, 0.0, True, True, 0, consecutive_spin_samples=3, spin_sample_threshold=3),
        900,
        True,
    ) if False else (None, None, None)
    from guard import classify_with_confidence
    g_st, g_dec, g_conf = classify_with_confidence(
        GuardSignals(98.0, True, False, False, 0, True, 97.0, 260.0, 1.0, 0.0, True, True, 0, consecutive_spin_samples=3, spin_sample_threshold=3),
        900,
        True,
    )
    assert g_st == GuardState.SPIN_WAIT_SUSPECTED and g_dec == GuardDecision.REQUEST_FENCE_OR_ABORT and g_conf == "confirmed_cause"

    # 2) TORCH_NCCL_DUMP_ON_TIMEOUT=1 + TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=600 >= RPC 290 triggers deadlock warning
    warn = _audit_timeout_hierarchy(nccl_s=200, rpc_s=290, kill_grace_s=600, heartbeat_s=600, dump_on_timeout=True)
    assert warn is not None and "TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC (600s) >= RPC timeout (290s)" in warn


def test_redact_preview_strips_secrets_private_ips_and_hostnames(monkeypatch):
    monkeypatch.setenv("R2_SECRET_ACCESS_KEY", "r2-super-secret-value")
    monkeypatch.setenv("HF_TOKEN", "hf_testtoken1234567890abcdef")
    host = socket.gethostname()
    raw = {
        "R2_ACCESS_KEY_ID": "AKIAIOSFODNN7EXAMPLE",
        "RUNPOD_API_KEY": "rpa_secret_123456",
        "url": "http://10.24.8.19:8000/metrics",
        "internal": "192.168.1.50",
        "cmd": f"HF_TOKEN=hf_testtoken1234567890abcdef host={host} Bearer abcdefgh12345678",
    }
    clean, count = redact_receipt_data(raw)
    serialized = json.dumps(clean)
    assert count >= 6
    assert "AKIAIOSFODNN7EXAMPLE" not in serialized
    assert "r2-super-secret-value" not in serialized
    assert "hf_testtoken1234567890abcdef" not in serialized
    assert "rpa_secret_123456" not in serialized
    assert "10.24.8.19" not in serialized and "192.168.1.50" not in serialized
    if host and host != "localhost":
        assert host not in serialized

    clean_g, count_g = guard_redact(raw)
    assert count_g >= 6 and "10.24.8.19" not in json.dumps(clean_g)