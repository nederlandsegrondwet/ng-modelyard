from __future__ import annotations

import json
import platform
import shutil
import subprocess
import sys
from dataclasses import dataclass
from typing import Final, Literal

import psutil

from modelyard.models.registry import BITS_PER_WEIGHT, ModelSpec

__all__ = [
    "GpuInfo",
    "GpuKind",
    "HardwareInfo",
    "LoadPlan",
    "choose_quantization",
    "detect_hardware",
    "plan_load",
]

GpuKind = Literal["cuda", "metal", "rocm", "none"]

_MIB: Final = 1024 * 1024
_COMMAND_TIMEOUT: Final = 3.0
_RAM_FRACTION: Final = 0.85
_VRAM_FRACTION: Final = 0.9
_UNIFIED_FRACTION: Final = 0.7
_OVERHEAD: Final = 1.15
_DEFAULT_CONTEXT: Final = 8192
_MIN_CONTEXT: Final = 2048
_QUALITY_CAP_BITS: Final = 6.6


@dataclass(frozen=True, slots=True)
class GpuInfo:
    kind: GpuKind
    name: str | None = None
    vram_bytes: int | None = None
    free_vram_bytes: int | None = None


@dataclass(frozen=True, slots=True)
class HardwareInfo:
    total_ram: int
    available_ram: int
    physical_cores: int
    logical_cores: int
    gpu: GpuInfo
    gpu_offload_supported: bool
    platform: str

    @property
    def ram_budget(self) -> int:
        return int(self.available_ram * _RAM_FRACTION)

    @property
    def gpu_budget(self) -> int:
        if not self.gpu_offload_supported or self.gpu.kind == "none":
            return 0
        if self.gpu.kind == "metal":
            return int(self.total_ram * _UNIFIED_FRACTION)
        free = self.gpu.free_vram_bytes or self.gpu.vram_bytes or 0
        return int(free * _VRAM_FRACTION)


@dataclass(frozen=True, slots=True)
class LoadPlan:
    n_gpu_layers: int
    context_size: int
    threads: int
    estimated_bytes: int
    fits: bool


def _run(command: list[str]) -> str | None:
    executable = shutil.which(command[0])
    if executable is None:
        return None
    try:
        result = subprocess.run(  # noqa: S603
            [executable, *command[1:]],
            capture_output=True,
            text=True,
            timeout=_COMMAND_TIMEOUT,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return result.stdout if result.returncode == 0 else None


def _detect_cuda() -> GpuInfo | None:
    output = _run(
        ["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader,nounits"]
    )
    if not output or not output.strip():
        return None
    name, total, free = (part.strip() for part in output.strip().splitlines()[0].split(",")[:3])
    try:
        return GpuInfo("cuda", name, int(float(total)) * _MIB, int(float(free)) * _MIB)
    except ValueError:
        return GpuInfo("cuda", name)


def _detect_rocm() -> GpuInfo | None:
    output = _run(["rocm-smi", "--showproductname", "--showmeminfo", "vram", "--json"])
    if not output:
        return None
    try:
        cards = json.loads(output)
    except json.JSONDecodeError:
        return GpuInfo("rocm")
    card: object = next(iter(cards.values()), {}) if isinstance(cards, dict) else {}
    if not isinstance(card, dict):
        return GpuInfo("rocm")
    total = card.get("VRAM Total Memory (B)")
    used = card.get("VRAM Total Used Memory (B)")
    try:
        total_bytes = int(total) if total is not None else None
        free_bytes = (
            total_bytes - int(used) if total_bytes is not None and used is not None else None
        )
    except (TypeError, ValueError):
        total_bytes = free_bytes = None
    return GpuInfo("rocm", card.get("Card series") or card.get("Card SKU"), total_bytes, free_bytes)


def _detect_gpu(total_ram: int) -> GpuInfo:
    if sys.platform == "darwin" and platform.machine() == "arm64":
        return GpuInfo("metal", "Apple Silicon", total_ram, None)
    return _detect_cuda() or _detect_rocm() or GpuInfo("none")


def _offload_supported(gpu: GpuInfo) -> bool:
    try:
        import llama_cpp  # noqa: PLC0415
    except ImportError:
        return gpu.kind != "none"
    return bool(llama_cpp.llama_supports_gpu_offload())


def detect_hardware() -> HardwareInfo:
    memory = psutil.virtual_memory()
    logical = psutil.cpu_count(logical=True) or 1
    physical = psutil.cpu_count(logical=False) or logical
    gpu = _detect_gpu(int(memory.total))
    return HardwareInfo(
        total_ram=int(memory.total),
        available_ram=int(memory.available),
        physical_cores=physical,
        logical_cores=logical,
        gpu=gpu,
        gpu_offload_supported=_offload_supported(gpu),
        platform=f"{platform.system()} {platform.machine()}",
    )


def _kv_bytes(model_bytes: int, context: int) -> int:
    params_billion = model_bytes * 8 / 4.85 / 1e9
    per_token = int((16 * params_billion + 32) * 1024)
    return per_token * context


def _gpu_layers(hw: HardwareInfo, model_bytes: int, kv: int, block_count: int | None) -> int:
    budget = hw.gpu_budget
    if budget <= 0:
        return 0
    if (model_bytes + kv) * _OVERHEAD <= budget:
        return -1
    if not block_count:
        return 0
    usable = max(budget - kv * _OVERHEAD, 0)
    return max(0, min(block_count, int(block_count * usable / (model_bytes * _OVERHEAD))))


def plan_load(
    hw: HardwareInfo,
    *,
    model_bytes: int,
    trained_context: int | None,
    block_count: int | None = None,
    context_size: int | None = None,
    n_gpu_layers: int | None = None,
    threads: int | None = None,
) -> LoadPlan:
    limit = trained_context or _DEFAULT_CONTEXT
    budget = max(hw.gpu_budget, hw.ram_budget)
    context = context_size or min(limit, _DEFAULT_CONTEXT)
    if context_size is None:
        while (
            context > _MIN_CONTEXT
            and (model_bytes + _kv_bytes(model_bytes, context)) * _OVERHEAD > budget
        ):
            context //= 2
    kv = _kv_bytes(model_bytes, context)
    estimated = int((model_bytes + kv) * _OVERHEAD)
    return LoadPlan(
        n_gpu_layers=n_gpu_layers
        if n_gpu_layers is not None
        else _gpu_layers(hw, model_bytes, kv, block_count),
        context_size=min(context, limit) if context_size is None else context_size,
        threads=threads or max(1, min(hw.physical_cores, 16)),
        estimated_bytes=estimated,
        fits=estimated <= budget,
    )


def choose_quantization(hw: HardwareInfo, spec: ModelSpec) -> str:
    cap = max(_QUALITY_CAP_BITS, BITS_PER_WEIGHT.get(spec.default_quantization.upper(), 0.0))
    ranked = sorted(
        (quant for quant in spec.files if BITS_PER_WEIGHT.get(quant.upper(), 99.0) <= cap),
        key=lambda quant: BITS_PER_WEIGHT.get(quant.upper(), 0.0),
        reverse=True,
    )
    budget = max(hw.gpu_budget, hw.ram_budget)
    for quant in ranked:
        size = spec.estimated_bytes(quant)
        if (size + _kv_bytes(size, _MIN_CONTEXT * 2)) * _OVERHEAD <= budget:
            return quant
    return ranked[-1] if ranked else spec.default_quantization
