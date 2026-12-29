from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import os
import re
import socket
import subprocess
import threading
import time
from typing import Any, Callable, Optional, Sequence

DEFAULT_PROBE_TIMEOUT_S = 5.0
DEFAULT_DOCTOR_BUDGET_S = 10.0
_UNATTRIBUTED_PROCESS_TOKENS = {
    "",
    "n/a",
    "[n/a]",
    "[not found]",
    "[insufficient permissions]",
    "[not supported]",
    "[unknown]",
}

_SENSITIVE_KEY_RE = re.compile(
    r"^(r2_|aws_|hf_token|hugging_face|admin_key|credential_encryption_key|database_url|runpod_api_key|"
    r"x-admin-key|x-api-key|x-runpod-key|authorization|.*_api_key$|.*_secret.*$|.*_token$|.*_password$)",
    re.IGNORECASE,
)
_INLINE_SECRET_RES = (
    (re.compile(r"\b(R2_[A-Z0-9_]+|AWS_[A-Z0-9_]+|HF_TOKEN|HUGGING_FACE_HUB_TOKEN|[A-Z0-9_]+_API_KEY)\s*=\s*[^\s,;]+", re.IGNORECASE), r"\1=[REDACTED]"),
    (re.compile(r"\bBearer\s+[A-Za-z0-9._\-]{8,}", re.IGNORECASE), "Bearer [REDACTED]"),
    (re.compile(r"\bhf_(?:live|trial)_[A-Za-z0-9]{6,}\b"), "[REDACTED_KEY]"),
    (re.compile(r"\bhf_[A-Za-z0-9]{16,}\b"), "[REDACTED_HF_TOKEN]"),
    (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), "[REDACTED_AWS_KEY]"),
    (re.compile(r"\bsk-[A-Za-z0-9_\-]{16,}\b"), "[REDACTED_KEY]"),
)
_PRIVATE_IP_RE = re.compile(
    r"\b(?:"
    r"10\.(?:\d{1,3}\.){2}\d{1,3}|"
    r"192\.168\.\d{1,3}\.\d{1,3}|"
    r"169\.254\.\d{1,3}\.\d{1,3}|"
    r"172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}|"
    r"100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}"
    r")\b"
)


def _redact_string(text: str, hostname: str, extra_secrets: Sequence[str], counter: list[int]) -> str:
    out = text
    for sec in extra_secrets:
        if sec and len(sec) >= 6 and sec in out:
            out = out.replace(sec, "[REDACTED]")
            counter[0] += 1
    for rx, repl in _INLINE_SECRET_RES:
        new_out, n = rx.subn(repl, out)
        if n:
            counter[0] += n
            out = new_out
    new_out, n_ip = _PRIVATE_IP_RE.subn("[REDACTED_IP]", out)
    if n_ip:
        counter[0] += n_ip
        out = new_out
    if hostname and len(hostname) >= 3 and hostname not in ("localhost",) and hostname in out:
        out = out.replace(hostname, "[REDACTED_HOST]")
        counter[0] += 1
    return out


def redact_receipt_data(obj: Any, *, extra_secrets: Sequence[str] = ()) -> tuple[Any, int]:
    """
    Recursively scrubs R2_*, AWS_*, HF_TOKEN, *_API_KEY, private IPs, and hostnames
    before writing or previewing receipts/failure bundles.
    Returns (sanitized_obj, redacted_items_count).
    """
    hostname = ""
    try:
        hostname = socket.gethostname() or ""
    except Exception:
        hostname = ""

    env_secrets = [
        v.strip()
        for k, v in os.environ.items()
        if _SENSITIVE_KEY_RE.match(k) and v and len(v.strip()) >= 6
    ]
    all_secrets = tuple(dict.fromkeys([*env_secrets, *extra_secrets]))
    counter = [0]

    def _walk(node: Any) -> Any:
        if isinstance(node, dict):
            cleaned = {}
            for k, v in node.items():
                key_str = str(k)
                if _SENSITIVE_KEY_RE.match(key_str):
                    if v not in (None, "", "[REDACTED]"):
                        counter[0] += 1
                    cleaned[k] = "[REDACTED]" if v not in (None, "") else v
                else:
                    cleaned[k] = _walk(v)
            return cleaned
        if isinstance(node, list):
            return [_walk(item) for item in node]
        if isinstance(node, tuple):
            return [_walk(item) for item in node]
        if isinstance(node, str):
            return _redact_string(node, hostname, all_secrets, counter)
        return node

    return _walk(obj), counter[0]


@dataclass(frozen=True)
class LiveMetrics:
    free_vram_mb: Optional[int] = None
    utilization_pct: Optional[float] = None
    power_w: Optional[float] = None


@dataclass(frozen=True)
class GPUDevice:
    index: int
    name: str
    total_vram_mb: int
    live: LiveMetrics = field(default_factory=LiveMetrics)


@dataclass(frozen=True)
class ComputeApp:
    """Sanitized GPU compute process entry (basename only — never full path or argv)."""

    pid: int
    process_name: str
    used_vram_mb: Optional[int] = None
    is_unattributed: bool = False


@dataclass(frozen=True)
class ComputeAppAnalysis:
    unexpected_detected: bool
    unexpected_names: tuple[str, ...]
    unattributed_detected: bool


@dataclass(frozen=True)
class PerCardVramPlan:
    """Per-card VRAM admission result preventing sum-only overbooking (gpustack#7517)."""

    ok: bool
    mode: str  # "auto_select" | "fixed_count"
    selected_indices: tuple[int, ...]
    per_card_share_mb: float
    reason: str


@dataclass(frozen=True)
class RawProbeResult:
    driver_version: str
    cuda_version: Optional[float]
    devices: tuple[GPUDevice, ...]


@dataclass(frozen=True)
class ProbeSnapshot:
    status: str  # "fresh" | "kept_fallback" | "unavailable"
    is_kept_fallback: bool
    driver_version: Optional[str]
    cuda_version: Optional[float]
    devices: tuple[GPUDevice, ...]
    read_at: str
    devices_read_at: Optional[str]
    staleness_age_s: Optional[float]
    evidence_reason: str

    def to_dict(self) -> dict:
        d = asdict(self)
        d["devices"] = [asdict(dev) for dev in self.devices]
        return d


@dataclass(frozen=True)
class PersistentReportMetadata:
    """Prevents #560/#699 stale metadata poisoning in permanent bench/report records."""

    driver_version: Optional[str]
    driver_verified: bool
    is_kept_fallback: bool
    staleness_age_s: Optional[float]
    devices_read_at: Optional[str]
    read_at: str
    evidence_reason: str

    def to_dict(self) -> dict:
        return asdict(self)


def plan_per_card_vram(
    free_vram_mb_per_card: Sequence[Optional[int]],
    required_vram_mb: float,
    fixed_gpu_count: Optional[int] = None,
) -> PerCardVramPlan:
    if required_vram_mb <= 0:
        indices = tuple(range(len(free_vram_mb_per_card)))
        return PerCardVramPlan(True, "fixed_count" if fixed_gpu_count else "auto_select", indices, 0.0, "zero_vram_required")

    if any(v is None for v in free_vram_mb_per_card):
        return PerCardVramPlan(
            ok=False,
            mode="fixed_count" if fixed_gpu_count else "auto_select",
            selected_indices=(),
            per_card_share_mb=0.0,
            reason="unverified_per_card_free_vram",
        )

    cards = [(idx, int(val)) for idx, val in enumerate(free_vram_mb_per_card) if val is not None]

    if fixed_gpu_count is not None:
        if fixed_gpu_count <= 0 or len(cards) < fixed_gpu_count:
            return PerCardVramPlan(False, "fixed_count", (), 0.0, "insufficient_per_card_vram")
        chosen = sorted(cards, key=lambda c: (-c[1], c[0]))[:fixed_gpu_count]
        chosen.sort(key=lambda c: c[0])
        share = round(required_vram_mb / float(fixed_gpu_count), 1)
        if all(free_mb >= share for _, free_mb in chosen):
            return PerCardVramPlan(True, "fixed_count", tuple(idx for idx, _ in chosen), share, "per_card_vram_ok")
        return PerCardVramPlan(False, "fixed_count", (), share, "insufficient_per_card_vram")

    remaining = list(cards)
    while remaining:
        share = round(required_vram_mb / float(len(remaining)), 1)
        if all(free_mb >= share for _, free_mb in remaining):
            remaining.sort(key=lambda c: c[0])
            return PerCardVramPlan(True, "auto_select", tuple(idx for idx, _ in remaining), share, "per_card_vram_ok")
        tightest = min(remaining, key=lambda c: (c[1], -c[0]))
        remaining.remove(tightest)

    return PerCardVramPlan(False, "auto_select", (), 0.0, "insufficient_per_card_vram")


def build_persistent_report_metadata(snap: ProbeSnapshot) -> PersistentReportMetadata:
    verified_fresh = (
        snap.status == "fresh"
        and not snap.is_kept_fallback
        and snap.driver_version is not None
    )
    return PersistentReportMetadata(
        driver_version=snap.driver_version if verified_fresh else None,
        driver_verified=verified_fresh,
        is_kept_fallback=snap.is_kept_fallback,
        staleness_age_s=snap.staleness_age_s,
        devices_read_at=snap.devices_read_at,
        read_at=snap.read_at,
        evidence_reason=snap.evidence_reason,
    )


def clamp_age_seconds(read_at_ts: float, devices_read_at_ts: float) -> float:
    return round(max(0.0, float(read_at_ts) - float(devices_read_at_ts)), 3)


def format_age_duration(age_s: Optional[float]) -> str:
    if age_s is None:
        return "unknown"
    return f"{max(0.0, float(age_s)):.1f}s"


def _utc_iso(ts: Optional[float] = None) -> str:
    dt = datetime.fromtimestamp(ts if ts is not None else time.time(), tz=timezone.utc)
    return dt.isoformat().replace("+00:00", "Z")


def _parse_float(val: str) -> Optional[float]:
    cleaned = val.strip()
    if cleaned in ("", "[N/A]", "N/A", "[Not Supported]"):
        return None
    return float(cleaned)


def _parse_int(val: str) -> Optional[int]:
    parsed = _parse_float(val)
    return None if parsed is None else int(parsed)


def _sanitize_compute_app_name(raw_name: str) -> tuple[str, bool]:
    cleaned = raw_name.strip()
    if cleaned.lower() in _UNATTRIBUTED_PROCESS_TOKENS:
        return "[unattributed]", True
    normalized = cleaned.replace("\\", "/")
    basename = os.path.basename(normalized) or normalized
    if basename.lower() in _UNATTRIBUTED_PROCESS_TOKENS:
        return "[unattributed]", True
    return basename, False


def query_compute_apps(timeout_s: float = 2.0) -> Optional[tuple[ComputeApp, ...]]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,process_name,used_memory",
                "--format=csv,noheader,nounits",
            ],
            shell=False,
            text=True,
            timeout=max(0.1, min(timeout_s, 2.0)),
        )
    except Exception:
        return None

    apps: list[ComputeApp] = []
    for line in out.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        try:
            pid = int(parts[0])
        except ValueError:
            continue
        basename, is_unattr = _sanitize_compute_app_name(parts[1])
        vram_mb = _parse_int(parts[2])
        apps.append(ComputeApp(pid=pid, process_name=basename, used_vram_mb=vram_mb, is_unattributed=is_unattr))
    return tuple(apps)


def analyze_compute_apps(
    apps: Optional[tuple[ComputeApp, ...]],
    expected_pattern: str = "",
    expected_pids: Optional[set[int]] = None,
) -> ComputeAppAnalysis:
    if not apps:
        return ComputeAppAnalysis(unexpected_detected=False, unexpected_names=(), unattributed_detected=False)
    pid_set = expected_pids or set()
    pat = os.path.basename(expected_pattern.replace("\\", "/")).lower().strip()
    unexpected: list[str] = []
    unattributed = False

    for app in apps:
        if app.pid in pid_set:
            continue
        basename, is_unattr_token = _sanitize_compute_app_name(app.process_name)
        if app.is_unattributed or is_unattr_token:
            unattributed = True
            continue
        name_l = basename.lower()
        if pat and (
            pat in name_l
            or ("python" in pat and "python" in name_l)
            or (len(name_l) >= 8 and pat.startswith(name_l))
        ):
            continue
        unexpected.append(basename)

    deduped = tuple(dict.fromkeys(unexpected))
    return ComputeAppAnalysis(
        unexpected_detected=len(deduped) > 0,
        unexpected_names=deduped,
        unattributed_detected=unattributed,
    )


def detect_unexpected_compute_apps(
    apps: Optional[tuple[ComputeApp, ...]],
    expected_pattern: str = "",
    expected_pids: Optional[set[int]] = None,
) -> tuple[bool, tuple[str, ...]]:
    analysis = analyze_compute_apps(apps, expected_pattern, expected_pids)
    return analysis.unexpected_detected, analysis.unexpected_names


def run_nvidia_smi_probe(timeout_s: float) -> RawProbeResult:
    q = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,name,memory.total,memory.free,utilization.gpu,power.draw,driver_version",
            "--format=csv,noheader,nounits",
        ],
        shell=False,
        text=True,
        timeout=timeout_s,
    )
    devices: list[GPUDevice] = []
    driver_version: Optional[str] = None
    for line in q.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 7:
            raise ValueError(f"Unexpected nvidia-smi column count: {len(parts)}")
        idx = int(parts[0])
        name = parts[1]
        total_mb = _parse_int(parts[2])
        if total_mb is None or total_mb <= 0 or not name:
            raise ValueError("Invalid GPU identity row from nvidia-smi")
        free_mb = _parse_int(parts[3])
        util = _parse_float(parts[4])
        power = _parse_float(parts[5])
        drv = parts[6].strip()
        if drv and drv not in ("[N/A]", "N/A"):
            driver_version = drv
        devices.append(
            GPUDevice(
                index=idx,
                name=name,
                total_vram_mb=total_mb,
                live=LiveMetrics(free_vram_mb=free_mb, utilization_pct=util, power_w=power),
            )
        )

    if not devices or not driver_version:
        raise ValueError("nvidia-smi returned empty device list or missing driver_version")

    cuda_ver: Optional[float] = None
    try:
        header_out = subprocess.check_output(
            ["nvidia-smi"],
            shell=False,
            text=True,
            timeout=min(timeout_s, 2.0),
        )
        m = re.search(r"CUDA(?:\s+UMD)?\s+Version:\s*([\d.]+)", header_out)
        if m:
            cuda_ver = float(m.group(1))
    except Exception:
        cuda_ver = None

    return RawProbeResult(
        driver_version=driver_version,
        cuda_version=cuda_ver,
        devices=tuple(devices),
    )


class ProbeCache:
    """In-memory static-vs-live GPU cache (survives timeouts only; invalidated on real errors)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._seq = 0
        self._has_cache = False
        self._cached_driver: Optional[str] = None
        self._cached_cuda: Optional[float] = None
        self._cached_devices: tuple[GPUDevice, ...] = ()
        self._devices_read_at_iso: Optional[str] = None
        self._devices_read_mono: Optional[float] = None

    def probe(
        self,
        runner: Callable[[float], RawProbeResult] = run_nvidia_smi_probe,
        *,
        probe_timeout_s: float = DEFAULT_PROBE_TIMEOUT_S,
        parent_deadline_monotonic: Optional[float] = None,
    ) -> ProbeSnapshot:
        effective_timeout = probe_timeout_s
        budget_exhausted = False
        if parent_deadline_monotonic is not None:
            remaining = parent_deadline_monotonic - time.monotonic()
            if remaining <= 0:
                budget_exhausted = True
                effective_timeout = 0.001
            else:
                effective_timeout = min(probe_timeout_s, remaining)

        with self._lock:
            self._seq += 1
            my_seq = self._seq

        if budget_exhausted:
            raw = None
            err: Optional[BaseException] = TimeoutError("parent_check_budget_exhausted")
        else:
            try:
                raw = runner(effective_timeout)
                err = None
            except BaseException as exc:  # noqa: BLE001
                raw = None
                err = exc

        now_mono = time.monotonic()
        now_iso = _utc_iso()

        with self._lock:
            is_latest = my_seq == self._seq

            if err is None and raw is not None and len(raw.devices) > 0:
                static_only = tuple(
                    GPUDevice(
                        index=d.index,
                        name=d.name,
                        total_vram_mb=d.total_vram_mb,
                        live=LiveMetrics(),
                    )
                    for d in raw.devices
                )
                if is_latest:
                    self._has_cache = True
                    self._cached_driver = raw.driver_version
                    self._cached_cuda = raw.cuda_version
                    self._cached_devices = static_only
                    self._devices_read_at_iso = now_iso
                    self._devices_read_mono = now_mono
                return ProbeSnapshot(
                    status="fresh",
                    is_kept_fallback=False,
                    driver_version=raw.driver_version,
                    cuda_version=raw.cuda_version,
                    devices=raw.devices,
                    read_at=now_iso,
                    devices_read_at=now_iso,
                    staleness_age_s=0.0,
                    evidence_reason="probe_ok",
                )

            is_timeout = isinstance(err, (subprocess.TimeoutExpired, TimeoutError))
            if is_timeout and self._has_cache and self._devices_read_mono is not None:
                age_s = clamp_age_seconds(now_mono, self._devices_read_mono)
                return ProbeSnapshot(
                    status="kept_fallback",
                    is_kept_fallback=True,
                    driver_version=self._cached_driver,
                    cuda_version=self._cached_cuda,
                    devices=self._cached_devices,
                    read_at=now_iso,
                    devices_read_at=self._devices_read_at_iso,
                    staleness_age_s=age_s,
                    evidence_reason="probe_timeout_kept_static_identity",
                )

            if is_latest:
                self._has_cache = False
                self._cached_driver = None
                self._cached_cuda = None
                self._cached_devices = ()
                self._devices_read_at_iso = None
                self._devices_read_mono = None

            reason = "probe_timeout_cold_start_unknown" if is_timeout else f"probe_failed_cache_invalidated:{type(err).__name__ if err else 'empty_devices'}"
            return ProbeSnapshot(
                status="unavailable",
                is_kept_fallback=False,
                driver_version=None,
                cuda_version=None,
                devices=(),
                read_at=now_iso,
                devices_read_at=None,
                staleness_age_s=None,
                evidence_reason=reason,
            )


DEFAULT_PROBE_CACHE = ProbeCache()


def snapshot_to_legacy_dict(snap: ProbeSnapshot) -> dict:
    devs = snap.devices
    gpus = [d.name for d in devs]
    total_gb = round(sum(d.total_vram_mb for d in devs) / 1024.0, 1) if devs else 0.0
    utils = [d.live.utilization_pct for d in devs if d.live.utilization_pct is not None]
    powers = [d.live.power_w for d in devs if d.live.power_w is not None]
    report_meta = build_persistent_report_metadata(snap).to_dict()
    return {
        "found": len(devs) > 0,
        "status": snap.status,
        "is_kept_fallback": snap.is_kept_fallback,
        "gpus": gpus,
        "total_vram_gb": total_gb,
        "free_vram_mb_per_card": [d.live.free_vram_mb for d in devs],
        "cuda": snap.cuda_version,
        "driver_version": report_meta["driver_version"],
        "driver_verified": report_meta["driver_verified"],
        "max_util": max(utils) if utils else None,
        "avg_power_w": round(sum(powers) / len(powers), 1) if powers else None,
        "read_at": snap.read_at,
        "devices_read_at": snap.devices_read_at,
        "staleness_age_s": snap.staleness_age_s,
        "evidence_reason": snap.evidence_reason,
        "devices": [asdict(d) for d in devs],
        "report_metadata": report_meta,
    }