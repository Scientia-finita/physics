# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0

"""Self-contained datacenter CUDA benchmark for ``colab run --gpu A100/H100/L4``.

Runs without local workspace imports on any CUDA VM with ``numpy`` and ``torch``:
1. 2D periodic advection-diffusion & thermal stencils at ``1024^2`` and ``4096^2``
   showing ``100%`` ``1e-5 K`` signal loss in naive ``float32`` around ``288 K``
   regardless of GPU tier, and measuring ``float32`` vs ``float64`` DRAM scaling.
2. Implicit Helmholtz Conjugate Gradient at ``512^2`` (and ``1024^2`` on >=12 GB GPUs)
   verifying 1-sweep mixed-precision defect correction against exact discrete Fourier.
3. Cold-L2 ``int4`` fused ``tinygemm`` (``torch._weight_int4pack_mm``) vs unfused
   dequantize+GEMM vs ``fp16`` cuBLAS across 7B (``4096x4096``, ``11008x4096``) and
   70B (``28672x8192``) decode shapes, sealed with canonical SHA-256 provenance.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import math
import platform
import subprocess
import sys
import time
from typing import Any

import numpy as np
from numpy.typing import NDArray

Int32Array = NDArray[np.int32]
Uint8Array = NDArray[np.uint8]
Float16Array = NDArray[np.float16]
Float32Array = NDArray[np.float32]
Float64Array = NDArray[np.float64]

INT4_QMAX: int = 7
INT4_OFFSET: int = 8


def _round6(val: float) -> float:
    return round(float(val), 6)


def _canonical_sha256(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _infer_peak_dram_bw_gb_s(device_name: str, vram_mib: int, mem_clock_mhz: int) -> float:
    upper = device_name.upper()
    known_specs: tuple[tuple[str, int, float], ...] = (
        ("H200", 0, 4800.0),
        ("H100", 78000, 3350.0),
        ("H100", 0, 2000.0),
        ("A100", 70000, 2039.0),
        ("A100", 0, 1555.0),
        ("L40S", 0, 864.0),
        ("L4", 0, 300.0),
        ("T4", 0, 320.0),
    )
    for token, min_vram, bw in known_specs:
        if token in upper and vram_mib >= min_vram:
            return bw
    if mem_clock_mhz > 0:
        return (2.0 * float(mem_clock_mhz) * 1e6 * (128.0 / 8.0)) / 1e9
    return 176.0


def _query_nvidia_smi() -> dict[str, Any]:
    try:
        raw = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=driver_version,memory.total,clocks.max.mem,clocks.max.sm",
                "--format=csv,noheader,nounits",
            ],
            timeout=5,
        ).decode("utf-8")
        parts = [p.strip() for p in raw.splitlines()[0].split(",")]
        return {
            "driver_version": parts[0],
            "vram_total_mib": int(parts[1]),
            "max_mem_clock_mhz": int(parts[2]),
            "max_sm_clock_mhz": int(parts[3]),
        }
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return {"driver_version": "unknown", "vram_total_mib": 0, "max_mem_clock_mhz": 0}


def _initial_perturbation_field(grid_size: int, amplitude: float) -> Float64Array:
    idx = np.arange(grid_size, dtype=np.float64)
    theta = (2.0 * math.pi * idx) / float(grid_size)
    xx, yy = np.meshgrid(theta, theta, indexing="ij")
    raw = (
        np.sin(xx) * np.cos(yy)
        + 0.5 * np.sin(2.0 * xx + 0.3) * np.cos(3.0 * yy)
        + 0.25 * np.cos(4.0 * xx) * np.sin(2.0 * yy - 0.4)
    )
    rms = float(np.sqrt(np.mean(raw * raw)))
    return ((amplitude / rms) * raw).astype(np.float64)


def _exact_fourier_implicit_diffusion(
    eta0: Float64Array,
    r_imp: float,
    steps: int,
) -> Float64Array:
    n_grid = eta0.shape[0]
    freqs = 2.0 * math.pi * np.fft.fftfreq(n_grid)
    kx, ky = np.meshgrid(freqs, freqs, indexing="ij")
    lam = 4.0 * (np.sin(0.5 * kx) ** 2 + np.sin(0.5 * ky) ** 2)
    symbol = (1.0 + r_imp * lam) ** (-steps)
    spec = np.fft.fft2(eta0) * symbol
    return np.real(np.fft.ifft2(spec)).astype(np.float64)


def _laplacian_periodic(torch_mod: Any, field: Any) -> Any:
    east = torch_mod.roll(field, shifts=-1, dims=0) - field
    west = torch_mod.roll(field, shifts=1, dims=0) - field
    north = torch_mod.roll(field, shifts=-1, dims=1) - field
    south = torch_mod.roll(field, shifts=1, dims=1) - field
    return (east + west) + (north + south)


def _bench_stencil_precision_and_bw(
    torch_mod: Any,
    grid_size: int,
    steps: int,
) -> dict[str, Any]:
    bg = 288.0
    eta_small = _initial_perturbation_field(grid_size, 1.0e-5)
    u64_init = torch_mod.tensor(eta_small + bg, device="cuda", dtype=torch_mod.float64)
    u32_naive_init = u64_init.to(torch_mod.float32)
    u32_shift_init = torch_mod.tensor(eta_small, device="cuda", dtype=torch_mod.float32)

    def advance(u_in: Any, n_steps: int) -> tuple[Any, float]:
        u = u_in.clone()
        for _ in range(8):
            u = u + 0.08 * _laplacian_periodic(torch_mod, u)
        torch_mod.cuda.synchronize()
        u = u_in.clone()
        s_ev = torch_mod.cuda.Event(enable_timing=True)
        e_ev = torch_mod.cuda.Event(enable_timing=True)
        s_ev.record()
        for _ in range(n_steps):
            u = u + 0.08 * _laplacian_periodic(torch_mod, u)
        e_ev.record()
        torch_mod.cuda.synchronize()
        return u, float(s_ev.elapsed_time(e_ev))

    out64, ms64 = advance(u64_init, steps)
    out_naive, ms_naive = advance(u32_naive_init, steps)
    out_shift, ms_shift = advance(u32_shift_init, steps)

    ref_pert = out64 - bg
    ref_norm = float(torch_mod.linalg.norm(ref_pert).item())
    naive_err = (
        float(torch_mod.linalg.norm((out_naive.to(torch_mod.float64) - bg) - ref_pert).item())
        / ref_norm
    )
    shift_err = (
        float(torch_mod.linalg.norm(out_shift.to(torch_mod.float64) - ref_pert).item()) / ref_norm
    )

    sites = float(grid_size * grid_size * steps)
    fp64_gsites = sites / (ms64 * 1e6)
    shift_gsites = sites / (ms_shift * 1e6)
    fp64_bw_gbs = (2.0 * sites * 8.0) / ((ms64 * 1e-3) * 1e9)
    shift_bw_gbs = (2.0 * sites * 4.0) / ((ms_shift * 1e-3) * 1e9)

    return {
        "grid_shape": [grid_size, grid_size],
        "steps": steps,
        "background_k": bg,
        "perturbation_rms_k": 1.0e-5,
        "fp64_ms_per_step": _round6(ms64 / steps),
        "naive_fp32_ms_per_step": _round6(ms_naive / steps),
        "shifted_fp32_ms_per_step": _round6(ms_shift / steps),
        "fp64_gsites_per_sec": _round6(fp64_gsites),
        "shifted_fp32_gsites_per_sec": _round6(shift_gsites),
        "fp64_min_dram_bw_gb_s": _round6(fp64_bw_gbs),
        "shifted_fp32_min_dram_bw_gb_s": _round6(shift_bw_gbs),
        "shifted_fp32_speedup_over_fp64": _round6(ms64 / max(ms_shift, 1e-9)),
        "naive_fp32_rel_l2_error": _round6(naive_err),
        "shifted_fp32_rel_l2_error": _round6(shift_err),
    }


def _cg_helmholtz_fixed(
    torch_mod: Any,
    rhs: Any,
    x0: Any,
    r_imp: float,
    fixed_iters: int,
) -> Any:
    tiny = torch_mod.tensor(1e-36, device=rhs.device, dtype=rhs.dtype)
    zero = torch_mod.zeros((), device=rhs.device, dtype=rhs.dtype)
    x = x0.clone()
    r = rhs - (x - r_imp * _laplacian_periodic(torch_mod, x))
    p = r.clone()
    rs_old = torch_mod.sum(r * r)
    for _ in range(fixed_iters):
        ap = p - r_imp * _laplacian_periodic(torch_mod, p)
        denom = torch_mod.maximum(torch_mod.sum(p * ap), tiny)
        alpha = torch_mod.where(rs_old > tiny, rs_old / denom, zero)
        x = x + alpha * p
        r = r - alpha * ap
        rs_new = torch_mod.sum(r * r)
        beta = torch_mod.where(rs_old > tiny, rs_new / torch_mod.maximum(rs_old, tiny), zero)
        p = r + beta * p
        rs_old = rs_new
    return x


def _run_cg_mode(
    torch_mod: Any,
    mode: str,
    eta0: Float64Array,
    exact_eta: Float64Array,
    r_imp: float,
    steps: int,
    cg_iters: int,
) -> dict[str, Any]:
    bg = 288.0
    grid_size = eta0.shape[0]
    exact_norm = float(np.linalg.norm(exact_eta))
    torch_mod.cuda.synchronize()
    s_ev = torch_mod.cuda.Event(enable_timing=True)
    e_ev = torch_mod.cuda.Event(enable_timing=True)

    if mode == "naive_fp32":
        x = torch_mod.tensor(eta0 + bg, device="cuda", dtype=torch_mod.float32)
        s_ev.record()
        for _ in range(steps):
            x = _cg_helmholtz_fixed(torch_mod, x, x, r_imp, cg_iters)
        e_ev.record()
        torch_mod.cuda.synchronize()
        eta_out = x.cpu().numpy().astype(np.float64) - bg
    elif mode == "shifted_fp32":
        eta = torch_mod.tensor(eta0, device="cuda", dtype=torch_mod.float32)
        s_ev.record()
        for _ in range(steps):
            eta = _cg_helmholtz_fixed(torch_mod, eta, eta, r_imp, cg_iters)
        e_ev.record()
        torch_mod.cuda.synchronize()
        eta_out = eta.cpu().numpy().astype(np.float64)
    elif mode == "defect_correction":
        x64 = torch_mod.tensor(eta0 + bg, device="cuda", dtype=torch_mod.float64)
        z32 = torch_mod.zeros((grid_size, grid_size), device="cuda", dtype=torch_mod.float32)
        s_ev.record()
        for _ in range(steps):
            res64 = x64 - (x64 - r_imp * _laplacian_periodic(torch_mod, x64))
            corr32 = _cg_helmholtz_fixed(
                torch_mod,
                res64.to(torch_mod.float32),
                z32,
                r_imp,
                cg_iters,
            )
            x64 = x64 + corr32.to(torch_mod.float64)
        e_ev.record()
        torch_mod.cuda.synchronize()
        eta_out = x64.cpu().numpy() - bg
    else:
        x64 = torch_mod.tensor(eta0 + bg, device="cuda", dtype=torch_mod.float64)
        s_ev.record()
        for _ in range(steps):
            x64 = _cg_helmholtz_fixed(torch_mod, x64, x64, r_imp, cg_iters)
        e_ev.record()
        torch_mod.cuda.synchronize()
        eta_out = x64.cpu().numpy() - bg

    elapsed_ms = float(s_ev.elapsed_time(e_ev))
    rel_err = float(np.linalg.norm(eta_out - exact_eta)) / exact_norm
    return {
        "total_elapsed_ms": _round6(elapsed_ms),
        "ms_per_step": _round6(elapsed_ms / steps),
        "cg_iterations_per_step": cg_iters,
        "rel_l2_error_vs_fourier": float(f"{rel_err:.6e}"),
    }


def _bench_cg_suite(torch_mod: Any, grid_size: int = 512) -> dict[str, Any]:
    steps, r_imp, cg_iters = 25, 0.35, 12
    eta0 = _initial_perturbation_field(grid_size, 0.01)
    exact_eta = _exact_fourier_implicit_diffusion(eta0, r_imp, steps)
    _ = _run_cg_mode(torch_mod, "shifted_fp32", eta0, exact_eta, r_imp, 4, cg_iters)
    modes = {
        name: _run_cg_mode(torch_mod, name, eta0, exact_eta, r_imp, steps, cg_iters)
        for name in ("naive_fp32", "shifted_fp32", "defect_correction", "reference_fp64")
    }
    return {
        "grid_shape": [grid_size, grid_size],
        "steps": steps,
        "r_imp": r_imp,
        "modes": modes,
        "defect_correction_speedup_over_fp64": _round6(
            modes["reference_fp64"]["ms_per_step"]
            / max(modes["defect_correction"]["ms_per_step"], 1e-9)
        ),
    }


def _quantize_pack_int4_gpu(
    torch_mod: Any,
    w_fp16: Any,
    group_size: int,
) -> tuple[Any, Any, Any]:
    n_rows, k_cols = int(w_fp16.shape[0]), int(w_fp16.shape[1])
    wf = w_fp16.to(torch_mod.float32).reshape(n_rows, k_cols // group_size, group_size)
    scales_fp16 = (torch_mod.amax(torch_mod.abs(wf), dim=-1) / float(INT4_QMAX)).to(
        torch_mod.float16
    )
    safe_s = torch_mod.where(
        scales_fp16.to(torch_mod.float32) == 0.0,
        torch_mod.tensor(1.0, device="cuda", dtype=torch_mod.float32),
        scales_fp16.to(torch_mod.float32),
    )
    q_i32 = (
        torch_mod.clamp(
            torch_mod.round(wf / safe_s.unsqueeze(-1)),
            -INT4_OFFSET,
            INT4_QMAX,
        ).to(torch_mod.int32)
        + INT4_OFFSET
    ).reshape(n_rows, k_cols)

    q8_packed = ((q_i32[:, ::2] << 4) | q_i32[:, 1::2]).to(torch_mod.uint8)
    shifts = torch_mod.tensor([4 * i for i in range(8)], device="cuda", dtype=torch_mod.int32)
    packed_i32 = torch_mod.zeros((n_rows, k_cols // 8), device="cuda", dtype=torch_mod.int32)
    q_groups8 = q_i32.reshape(n_rows, k_cols // 8, 8)
    for idx in range(8):
        packed_i32 = packed_i32 | (q_groups8[:, :, idx] << shifts[idx])
    return packed_i32, scales_fp16, q8_packed


def _time_ring(
    torch_mod: Any,
    fn_list: list[Any],
    warmup: int = 10,
    repeats: int = 36,
) -> tuple[float, float, float]:
    for idx in range(warmup):
        fn_list[idx % len(fn_list)]()
    torch_mod.cuda.synchronize()
    samples: list[float] = []
    for idx in range(repeats):
        s_ev = torch_mod.cuda.Event(enable_timing=True)
        e_ev = torch_mod.cuda.Event(enable_timing=True)
        s_ev.record()
        fn_list[idx % len(fn_list)]()
        e_ev.record()
        torch_mod.cuda.synchronize()
        samples.append(float(s_ev.elapsed_time(e_ev)) * 1000.0)
    arr = np.asarray(samples, dtype=np.float64)
    return float(np.median(arr)), float(np.percentile(arr, 10)), float(np.percentile(arr, 90))


def _bench_int4_layer_cold_l2(
    torch_mod: Any,
    label: str,
    out_features: int,
    in_features: int,
    l2_bytes: int,
    peak_bw_gb_s: float,
    group_size: int = 128,
) -> dict[str, Any]:
    gen = torch_mod.Generator(device="cuda")
    gen.manual_seed(1234 + out_features)
    w_fp16 = (torch_mod.randn((out_features, in_features), generator=gen, device="cuda") * 0.02).to(
        torch_mod.float16
    )
    x_fp16 = torch_mod.randn(
        (1, in_features), generator=gen, device="cuda", dtype=torch_mod.float16
    )

    packed_i32, scales_fp16, q8_packed = _quantize_pack_int4_gpu(torch_mod, w_fp16, group_size)
    shifts_t = torch_mod.tensor([4 * i for i in range(8)], device="cuda", dtype=torch_mod.int32)

    int4_bytes_single = (out_features * in_features) // 2
    target_ring_bytes = 2.4 * max(l2_bytes, 4_194_304)
    n_ring_int4 = min(10, max(3, math.ceil(target_ring_bytes / int4_bytes_single)))
    n_ring_fp16 = min(6, max(3, math.ceil(target_ring_bytes / (int4_bytes_single * 4))))

    w_fp16_ring = [w_fp16.clone() for _ in range(n_ring_fp16)]
    p_i32_ring = [packed_i32.clone() for _ in range(n_ring_int4)]

    def unpack_mm(p_i32: Any) -> Any:
        nibbles = ((p_i32.unsqueeze(-1) >> shifts_t) & 0xF).reshape(out_features, in_features)
        w_deq = (
            (nibbles.to(torch_mod.float16) - 8.0).reshape(
                out_features, in_features // group_size, group_size
            )
            * scales_fp16.unsqueeze(-1)
        ).reshape(out_features, in_features)
        return torch_mod.mm(x_fp16, w_deq.t())

    w_ref_deq = (
        (((packed_i32.unsqueeze(-1) >> shifts_t) & 0xF).to(torch_mod.float32) - 8.0).reshape(
            out_features, in_features // group_size, group_size
        )
        * scales_fp16.to(torch_mod.float32).unsqueeze(-1)
    ).reshape(out_features, in_features)
    y_ref = torch_mod.mm(x_fp16.to(torch_mod.float32), w_ref_deq.t())
    ref_norm = float(torch_mod.linalg.norm(y_ref).item())

    y_unp = unpack_mm(p_i32_ring[0])
    err_unp = float(torch_mod.linalg.norm(y_unp.to(torch_mod.float32) - y_ref).item()) / ref_norm

    unp_med, unp_p10, unp_p90 = _time_ring(
        torch_mod,
        [(lambda p=p: unpack_mm(p)) for p in p_i32_ring],
    )
    fp16_med, fp16_p10, fp16_p90 = _time_ring(
        torch_mod,
        [(lambda w=w: torch_mod.mm(x_fp16, w.t())) for w in w_fp16_ring],
    )

    bytes_tiny = (
        (out_features * in_features) // 2
        + (out_features * (in_features // group_size) * 4)
        + (in_features + out_features) * 2
    )
    bytes_unp = (
        (out_features * in_features) // 2
        + (out_features * (in_features // group_size) * 2)
        + (in_features + out_features) * 2
    )
    bytes_fp16 = out_features * in_features * 2 + (in_features + out_features) * 2

    tiny_block: dict[str, Any] | None = None
    if int(torch_mod.cuda.get_device_properties(0).major) >= 8:
        x_bf16 = x_fp16.to(torch_mod.bfloat16)
        s_bf16 = scales_fp16.to(torch_mod.bfloat16).reshape(
            out_features, in_features // group_size, 1
        )
        sz_bf16 = (
            torch_mod.cat([s_bf16, torch_mod.zeros_like(s_bf16)], dim=2)
            .transpose(0, 1)
            .contiguous()
        )
        w_int4_ring = [
            torch_mod._convert_weight_to_int4pack(q8_packed.clone(), 2) for _ in range(n_ring_int4)
        ]
        y_tiny = torch_mod._weight_int4pack_mm(x_bf16, w_int4_ring[0], group_size, sz_bf16)
        err_tiny = (
            float(torch_mod.linalg.norm(y_tiny.to(torch_mod.float32) - y_ref).item()) / ref_norm
        )
        tiny_med, tiny_p10, tiny_p90 = _time_ring(
            torch_mod,
            [
                (lambda w=w: torch_mod._weight_int4pack_mm(x_bf16, w, group_size, sz_bf16))
                for w in w_int4_ring
            ],
        )
        tiny_bw = (bytes_tiny / (tiny_med * 1e-6)) / 1e9
        tiny_block = {
            "median_us": _round6(tiny_med),
            "p10_us": _round6(tiny_p10),
            "p90_us": _round6(tiny_p90),
            "effective_bw_gb_s": _round6(tiny_bw),
            "share_of_peak_bw_pct": _round6((tiny_bw / peak_bw_gb_s) * 100.0),
            "speedup_over_fp16_mm": _round6(fp16_med / tiny_med),
            "rel_fro_error_vs_fp32_ref": _round6(err_tiny),
        }
        del w_int4_ring

    unp_bw = (bytes_unp / (unp_med * 1e-6)) / 1e9
    fp16_bw = (bytes_fp16 / (fp16_med * 1e-6)) / 1e9

    del p_i32_ring, w_fp16_ring, w_fp16, packed_i32, q8_packed, w_ref_deq
    torch_mod.cuda.empty_cache()

    return {
        "layer": label,
        "shape_n_by_k": [out_features, in_features],
        "batch_size": 1,
        "group_size": group_size,
        "cold_l2_ring_buffers": n_ring_int4,
        "int4_fused_tinygemm": tiny_block,
        "int4_unfused_unpack_mm": {
            "median_us": _round6(unp_med),
            "p10_us": _round6(unp_p10),
            "p90_us": _round6(unp_p90),
            "effective_bw_gb_s": _round6(unp_bw),
            "share_of_peak_bw_pct": _round6((unp_bw / peak_bw_gb_s) * 100.0),
            "speedup_over_fp16_mm": _round6(fp16_med / unp_med),
            "rel_fro_error_vs_fp32_ref": _round6(err_unp),
        },
        "fp16_cublas_mm": {
            "median_us": _round6(fp16_med),
            "p10_us": _round6(fp16_p10),
            "p90_us": _round6(fp16_p90),
            "effective_bw_gb_s": _round6(fp16_bw),
            "share_of_peak_bw_pct": _round6((fp16_bw / peak_bw_gb_s) * 100.0),
        },
    }


def main() -> None:
    t0 = time.perf_counter()
    torch_mod: Any = importlib.import_module("torch")
    if not torch_mod.cuda.is_available():
        msg = "CUDA GPU not available on this runtime"
        raise RuntimeError(msg)

    props = torch_mod.cuda.get_device_properties(0)
    smi = _query_nvidia_smi()
    vram_mib = int(props.total_memory // (1024 * 1024))
    l2_bytes = int(getattr(props, "L2_cache_size", 0))
    peak_bw = _infer_peak_dram_bw_gb_s(
        str(props.name),
        vram_mib,
        int(smi.get("max_mem_clock_mhz", 0)),
    )

    stencil_1k = _bench_stencil_precision_and_bw(torch_mod, grid_size=1024, steps=120)
    stencil_4k = (
        _bench_stencil_precision_and_bw(torch_mod, grid_size=4096, steps=40)
        if vram_mib >= 8000
        else None
    )
    cg_512 = _bench_cg_suite(torch_mod, grid_size=512)
    cg_1024 = _bench_cg_suite(torch_mod, grid_size=1024) if vram_mib >= 12000 else None

    gemv_layers = [
        _bench_int4_layer_cold_l2(torch_mod, "7B-attn-proj", 4096, 4096, l2_bytes, peak_bw),
        _bench_int4_layer_cold_l2(torch_mod, "7B-ffn-gate", 11008, 4096, l2_bytes, peak_bw),
    ]
    if vram_mib >= 12000:
        gemv_layers.append(
            _bench_int4_layer_cold_l2(torch_mod, "70B-ffn-gate", 28672, 8192, l2_bytes, peak_bw)
        )

    wall_s = round(time.perf_counter() - t0, 4)
    payload: dict[str, Any] = {
        "host_environment": {
            "arch": platform.machine(),
            "os": platform.system().lower(),
            "python_version": platform.python_version(),
            "numpy_version": str(np.__version__),
            "suite_wall_seconds": wall_s,
        },
        "device": {
            "name": str(props.name),
            "compute_capability": f"sm_{props.major}{props.minor}",
            "multiprocessor_count": int(props.multi_processor_count),
            "total_memory_bytes": int(props.total_memory),
            "vram_total_mib": vram_mib,
            "l2_cache_bytes": l2_bytes,
            "torch_version": str(torch_mod.__version__),
            "cuda_runtime_version": str(torch_mod.version.cuda),
            "theoretical_peak_dram_bw_gb_s": peak_bw,
            "nvidia_smi": smi,
        },
        "stencil_1024": stencil_1k,
        "stencil_4096": stencil_4k,
        "implicit_cg_512": cg_512,
        "implicit_cg_1024": cg_1024,
        "int4_vs_fp16_gemv_roofline": gemv_layers,
    }
    envelope = {
        "payload": payload,
        "provenance": {
            "schema_version": "1.0",
            "generator": "scripts/colab_datacenter_bench.py",
            "hardware_tier": f"cuda-sm_{props.major}{props.minor}",
            "lean_certificates": [
                {
                    "module": "Finitum.Precision",
                    "theorem": "stagnation_deadzone",
                    "uses_classical_choice": False,
                },
                {
                    "module": "Finitum.Precision",
                    "theorem": "earth_288K_fp32_stagnation_witness",
                    "uses_classical_choice": False,
                },
                {
                    "module": "Finitum.Precision",
                    "theorem": "shifted_perturbation_exact",
                    "uses_classical_choice": False,
                },
                {
                    "module": "Finitum.Precision",
                    "theorem": "defect_correction_contraction",
                    "uses_classical_choice": False,
                },
            ],
            "payload_sha256": _canonical_sha256(payload),
        },
    }
    sys.stdout.write("===FINITUM_JSON_BEGIN===\n")
    sys.stdout.write(json.dumps(envelope, indent=2, sort_keys=True, ensure_ascii=False) + "\n")
    sys.stdout.write("===FINITUM_JSON_END===\n")


if __name__ == "__main__":
    main()
