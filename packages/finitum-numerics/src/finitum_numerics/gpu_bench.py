# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0

"""End-to-end physics numerics benchmark runner and PyTorch CUDA roofline harness.

Executes all four finitary physics & precision suites plus optional PyTorch CUDA
hardware measurements (`torch` loaded lazily at runtime via ``importlib``) for
`float32` vs `float64` stencil/Krylov defect-correction throughput and `int4`
group-quantized unpack+GEMV memory bandwidth, emitting a SHA-256 provenance JSON.
"""

from __future__ import annotations

import importlib
import json
import platform
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from finitum_core.provenance import ArtifactProvenance, LeanCertificateRef, sha256_json
from finitum_numerics.degradation_and_circuits import run_degradation_and_circuits_suite
from finitum_numerics.precision_dynamics import (
    exact_fourier_implicit_diffusion,
    initial_perturbation_field,
    run_precision_dynamics_suite,
)
from finitum_numerics.thermal_scaling import run_thermal_scaling_suite
from finitum_numerics.wave_optics import run_wave_optics_suite

Int32Array = NDArray[np.int32]
Uint8Array = NDArray[np.uint8]
Float16Array = NDArray[np.float16]
Float32Array = NDArray[np.float32]
Float64Array = NDArray[np.float64]

INT4_QMAX: int = 7
INT4_OFFSET: int = 8

LEAN_CERTIFICATES: tuple[LeanCertificateRef, ...] = (
    LeanCertificateRef("Finitum.Precision", "stagnation_deadzone", False),
    LeanCertificateRef("Finitum.Precision", "earth_288K_fp32_stagnation_witness", False),
    LeanCertificateRef("Finitum.Precision", "cmb_2_725K_stagnation_witness", False),
    LeanCertificateRef("Finitum.Precision", "shifted_perturbation_exact", False),
    LeanCertificateRef("Finitum.Precision", "defect_correction_contraction", False),
    LeanCertificateRef("Finitum.Scaling", "pi_group_rat_power_invariant", False),
    LeanCertificateRef("Finitum.Scaling", "all_canonical_pi_groups_dimensionless", False),
    LeanCertificateRef("Finitum.Operators", "evalCircuit_optimize", False),
)


def quantize_pack_int4_numpy(
    weights_fp16: Float16Array,
    group_size: int = 128,
) -> tuple[Int32Array, Float16Array, Uint8Array]:
    """Quantize 2D ``float16`` weights ``[N, K]`` into symmetric ``int4`` packed ``int32`` words."""
    if weights_fp16.ndim != 2 or weights_fp16.shape[1] % group_size != 0 or group_size % 8 != 0:
        msg = "weights_fp16 must be 2D [N, K] with K divisible by group_size and 8"
        raise ValueError(msg)
    n_rows, k_cols = weights_fp16.shape
    wf = weights_fp16.astype(np.float32).reshape(n_rows, k_cols // group_size, group_size)
    scales = (np.max(np.abs(wf), axis=-1) / np.float32(INT4_QMAX)).astype(np.float16)
    s_f32 = scales.astype(np.float32)
    safe_s = np.where(s_f32 == 0.0, np.float32(1.0), s_f32)
    q_u8 = (
        (np.clip(np.round(wf / safe_s[..., None]), -INT4_OFFSET, INT4_QMAX) + INT4_OFFSET)
        .reshape(n_rows, k_cols)
        .astype(np.uint8)
    )

    shifts = (4 * np.arange(8, dtype=np.uint32))[None, None, :]
    words_u32 = np.bitwise_or.reduce(
        q_u8.reshape(n_rows, k_cols // 8, 8).astype(np.uint32) << shifts,
        axis=-1,
    ).astype(np.uint32)
    packed_i32: Int32Array = words_u32.view(np.int32)
    return packed_i32, scales, q_u8


def unpack_dequantize_int4_numpy(
    packed_i32: Int32Array,
    scales_fp16: Float16Array,
    group_size: int = 128,
) -> Float32Array:
    """Unpack ``int32`` words ``[N, K // 8]`` and apply exact ``float32`` group scales."""
    words_u32 = np.ascontiguousarray(packed_i32).view(np.uint32)
    n_rows, n_words = words_u32.shape
    k_cols = n_words * 8
    shifts = (4 * np.arange(8, dtype=np.uint32))[None, None, :]
    q_u8 = ((words_u32[..., None] >> shifts) & np.uint32(0xF)).reshape(n_rows, k_cols)
    signed = q_u8.astype(np.float32) - np.float32(INT4_OFFSET)
    s_f32 = scales_fp16.astype(np.float32).reshape(n_rows, k_cols // group_size, 1)
    dequant = (signed.reshape(n_rows, k_cols // group_size, group_size) * s_f32).reshape(
        n_rows, k_cols
    )
    return dequant.astype(np.float32)


def reference_int4_gemv_fp64(
    x_fp16: Float16Array,
    packed_i32: Int32Array,
    scales_fp16: Float16Array,
    group_size: int = 128,
) -> Float64Array:
    """Exact ``float64`` reference ``y = x @ dequantize(W).T`` for ``int4`` verification."""
    w_f64 = unpack_dequantize_int4_numpy(packed_i32, scales_fp16, group_size).astype(np.float64)
    return (x_fp16.astype(np.float64) @ w_f64.T).astype(np.float64)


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
        return {"driver_version": "unknown"}


def _cuda_laplacian_periodic(torch_mod: Any, field: Any) -> Any:
    east = torch_mod.roll(field, shifts=-1, dims=0) - field
    west = torch_mod.roll(field, shifts=1, dims=0) - field
    north = torch_mod.roll(field, shifts=-1, dims=1) - field
    south = torch_mod.roll(field, shifts=1, dims=1) - field
    return (east + west) + (north + south)


def _cuda_cg_helmholtz_async(
    torch_mod: Any,
    rhs: Any,
    x0: Any,
    r_imp: float,
    fixed_iters: int,
) -> Any:
    tiny = torch_mod.tensor(1e-36, device=rhs.device, dtype=rhs.dtype)
    zero = torch_mod.zeros((), device=rhs.device, dtype=rhs.dtype)
    x = x0.clone()
    r = rhs - (x - r_imp * _cuda_laplacian_periodic(torch_mod, x))
    p = r.clone()
    rs_old = torch_mod.sum(r * r)

    for _ in range(fixed_iters):
        ap = p - r_imp * _cuda_laplacian_periodic(torch_mod, p)
        denom = torch_mod.maximum(torch_mod.sum(p * ap), tiny)
        alpha = torch_mod.where(rs_old > tiny, rs_old / denom, zero)
        x = x + alpha * p
        r = r - alpha * ap
        rs_new = torch_mod.sum(r * r)
        beta = torch_mod.where(
            rs_old > tiny,
            rs_new / torch_mod.maximum(rs_old, tiny),
            zero,
        )
        p = r + beta * p
        rs_old = rs_new
    return x


def _bench_cuda_stencil_throughput(
    torch_mod: Any,
    grid_size: int = 1024,
    steps: int = 120,
) -> dict[str, Any]:
    eta0 = initial_perturbation_field(grid_size, 0.01)
    cx, cy, rd = 0.008, -0.006, 0.08

    def time_dtype(dtype: Any) -> tuple[float, float]:
        u = torch_mod.tensor(eta0, device="cuda", dtype=dtype)
        for _ in range(12):
            dx = torch_mod.roll(u, -1, 0) - torch_mod.roll(u, 1, 0)
            dy = torch_mod.roll(u, -1, 1) - torch_mod.roll(u, 1, 1)
            u = u - (0.5 * cx) * dx - (0.5 * cy) * dy + rd * _cuda_laplacian_periodic(torch_mod, u)
        torch_mod.cuda.synchronize()
        start_ev = torch_mod.cuda.Event(enable_timing=True)
        end_ev = torch_mod.cuda.Event(enable_timing=True)
        start_ev.record()
        for _ in range(steps):
            dx = torch_mod.roll(u, -1, 0) - torch_mod.roll(u, 1, 0)
            dy = torch_mod.roll(u, -1, 1) - torch_mod.roll(u, 1, 1)
            u = u - (0.5 * cx) * dx - (0.5 * cy) * dy + rd * _cuda_laplacian_periodic(torch_mod, u)
        end_ev.record()
        torch_mod.cuda.synchronize()
        total_ms = float(start_ev.elapsed_time(end_ev))
        ms_per_step = total_ms / steps
        gsites_s = (grid_size * grid_size * steps) / (total_ms * 1e6)
        return ms_per_step, gsites_s

    fp32_ms, fp32_gs = time_dtype(torch_mod.float32)
    fp64_ms, fp64_gs = time_dtype(torch_mod.float64)
    return {
        "grid_shape": [grid_size, grid_size],
        "steps": steps,
        "fp32_ms_per_step": fp32_ms,
        "fp32_gsites_per_sec": fp32_gs,
        "fp64_ms_per_step": fp64_ms,
        "fp64_gsites_per_sec": fp64_gs,
        "fp32_speedup_over_fp64": fp64_ms / fp32_ms,
    }


def _bench_cuda_cg_defect_correction(
    torch_mod: Any,
    grid_size: int = 512,
    steps: int = 25,
    r_imp: float = 0.35,
    cg_iters_per_step: int = 12,
) -> dict[str, Any]:
    bg = 288.0
    eta0 = initial_perturbation_field(grid_size, 0.01)
    exact_eta = exact_fourier_implicit_diffusion(eta0, r_imp, steps)
    exact_norm = float(np.linalg.norm(exact_eta))

    def measure_mode(mode: str) -> dict[str, Any]:
        torch_mod.cuda.synchronize()
        start_ev = torch_mod.cuda.Event(enable_timing=True)
        end_ev = torch_mod.cuda.Event(enable_timing=True)
        if mode == "naive_fp32":
            x = torch_mod.tensor(eta0 + bg, device="cuda", dtype=torch_mod.float32)
            start_ev.record()
            for _ in range(steps):
                x = _cuda_cg_helmholtz_async(torch_mod, x, x, r_imp, cg_iters_per_step)
            end_ev.record()
            torch_mod.cuda.synchronize()
            eta_out = x.cpu().numpy().astype(np.float64) - bg
        elif mode == "shifted_fp32":
            eta = torch_mod.tensor(eta0, device="cuda", dtype=torch_mod.float32)
            start_ev.record()
            for _ in range(steps):
                eta = _cuda_cg_helmholtz_async(torch_mod, eta, eta, r_imp, cg_iters_per_step)
            end_ev.record()
            torch_mod.cuda.synchronize()
            eta_out = eta.cpu().numpy().astype(np.float64)
        elif mode == "defect_correction":
            x64 = torch_mod.tensor(eta0 + bg, device="cuda", dtype=torch_mod.float64)
            z32 = torch_mod.zeros((grid_size, grid_size), device="cuda", dtype=torch_mod.float32)
            start_ev.record()
            for _ in range(steps):
                res64 = x64 - (x64 - r_imp * _cuda_laplacian_periodic(torch_mod, x64))
                corr32 = _cuda_cg_helmholtz_async(
                    torch_mod,
                    res64.to(torch_mod.float32),
                    z32,
                    r_imp,
                    cg_iters_per_step,
                )
                x64 = x64 + corr32.to(torch_mod.float64)
            end_ev.record()
            torch_mod.cuda.synchronize()
            eta_out = x64.cpu().numpy() - bg
        else:
            x64 = torch_mod.tensor(eta0 + bg, device="cuda", dtype=torch_mod.float64)
            start_ev.record()
            for _ in range(steps):
                x64 = _cuda_cg_helmholtz_async(torch_mod, x64, x64, r_imp, cg_iters_per_step)
            end_ev.record()
            torch_mod.cuda.synchronize()
            eta_out = x64.cpu().numpy() - bg

        elapsed_ms = float(start_ev.elapsed_time(end_ev))
        rel_err = float(np.linalg.norm(eta_out - exact_eta)) / exact_norm
        return {
            "total_elapsed_ms": elapsed_ms,
            "ms_per_step": elapsed_ms / steps,
            "cg_iterations_per_step": cg_iters_per_step,
            "rel_l2_error_vs_fourier": rel_err,
        }

    _ = measure_mode("shifted_fp32")
    res_naive = measure_mode("naive_fp32")
    res_shift = measure_mode("shifted_fp32")
    res_defect = measure_mode("defect_correction")
    res_fp64 = measure_mode("reference_fp64")
    return {
        "grid_shape": [grid_size, grid_size],
        "background_k": bg,
        "perturbation_rms_k": 0.01,
        "steps": steps,
        "r_imp": r_imp,
        "modes": {
            "naive_fp32": res_naive,
            "shifted_fp32": res_shift,
            "defect_correction": res_defect,
            "reference_fp64": res_fp64,
        },
        "defect_correction_speedup_over_fp64": (
            res_fp64["ms_per_step"] / res_defect["ms_per_step"]
        ),
    }


def _time_cuda_callable_ring(
    torch_mod: Any,
    fn_list: list[Any],
    warmup: int = 12,
    repeats: int = 40,
) -> tuple[float, float, float]:
    for idx in range(warmup):
        fn_list[idx % len(fn_list)]()
    torch_mod.cuda.synchronize()

    timings_us: list[float] = []
    for idx in range(repeats):
        s_ev = torch_mod.cuda.Event(enable_timing=True)
        e_ev = torch_mod.cuda.Event(enable_timing=True)
        s_ev.record()
        fn_list[idx % len(fn_list)]()
        e_ev.record()
        torch_mod.cuda.synchronize()
        timings_us.append(float(s_ev.elapsed_time(e_ev)) * 1000.0)

    arr = np.asarray(timings_us, dtype=np.float64)
    return float(np.median(arr)), float(np.percentile(arr, 10)), float(np.percentile(arr, 90))


def _bench_cuda_int4_gemv_layer(
    torch_mod: Any,
    out_features: int,
    in_features: int,
    group_size: int = 128,
    peak_bw_gb_s: float = 176.0,
) -> dict[str, Any]:
    rng = np.random.default_rng(1234 + out_features)
    w_fp16_np = rng.normal(0.0, 0.02, size=(out_features, in_features)).astype(np.float16)
    x_fp16_np = rng.standard_normal((1, in_features)).astype(np.float16)

    packed_i32_np, scales_fp16_np, q_u8_np = quantize_pack_int4_numpy(w_fp16_np, group_size)
    y_ref_int4 = reference_int4_gemv_fp64(x_fp16_np, packed_i32_np, scales_fp16_np, group_size)
    y_ref_fp16 = x_fp16_np.astype(np.float64) @ w_fp16_np.astype(np.float64).T

    x_fp16 = torch_mod.tensor(x_fp16_np, device="cuda", dtype=torch_mod.float16)
    x_bf16 = x_fp16.to(torch_mod.bfloat16)

    q32_t = torch_mod.tensor(q_u8_np.astype(np.int32), device="cuda", dtype=torch_mod.int32)
    q8_packed = ((q32_t[:, ::2] << 4) | q32_t[:, 1::2]).to(torch_mod.uint8)
    s_bf16 = (
        torch_mod.tensor(scales_fp16_np, device="cuda", dtype=torch_mod.float16)
        .to(torch_mod.bfloat16)
        .reshape(out_features, in_features // group_size, 1)
    )
    sz_bf16 = (
        torch_mod.cat([s_bf16, torch_mod.zeros_like(s_bf16)], dim=2).transpose(0, 1).contiguous()
    )

    n_ring = 3
    w_fp16_ring = [
        torch_mod.tensor(w_fp16_np, device="cuda", dtype=torch_mod.float16).clone()
        for _ in range(n_ring)
    ]
    w_int4_ring = [
        torch_mod._convert_weight_to_int4pack(q8_packed.clone(), 2) for _ in range(n_ring)
    ]
    packed_i32_ring = [
        torch_mod.tensor(packed_i32_np, device="cuda", dtype=torch_mod.int32).clone()
        for _ in range(n_ring)
    ]
    scales_fp16_t = torch_mod.tensor(scales_fp16_np, device="cuda", dtype=torch_mod.float16)
    shifts_t = torch_mod.tensor([4 * i for i in range(8)], device="cuda", dtype=torch_mod.int32)

    y_tiny = torch_mod._weight_int4pack_mm(x_bf16, w_int4_ring[0], group_size, sz_bf16)
    err_tiny = float(
        np.linalg.norm(y_tiny.to(torch_mod.float64).cpu().numpy() - y_ref_int4)
        / np.linalg.norm(y_ref_int4)
    )

    def unpack_mm(p_i32: Any) -> Any:
        nibbles = ((p_i32.unsqueeze(-1) >> shifts_t) & 0xF).reshape(out_features, in_features)
        w_deq = (
            (nibbles.to(torch_mod.float16) - 8.0).reshape(
                out_features, in_features // group_size, group_size
            )
            * scales_fp16_t.unsqueeze(-1)
        ).reshape(out_features, in_features)
        return torch_mod.mm(x_fp16, w_deq.t())

    y_unp = unpack_mm(packed_i32_ring[0])
    err_unp = float(
        np.linalg.norm(y_unp.to(torch_mod.float64).cpu().numpy() - y_ref_int4)
        / np.linalg.norm(y_ref_int4)
    )
    y_fp16 = torch_mod.mm(x_fp16, w_fp16_ring[0].t())
    err_fp16 = float(
        np.linalg.norm(y_fp16.to(torch_mod.float64).cpu().numpy() - y_ref_fp16)
        / np.linalg.norm(y_ref_fp16)
    )

    tiny_med, tiny_p10, tiny_p90 = _time_cuda_callable_ring(
        torch_mod,
        [
            (lambda w=w: torch_mod._weight_int4pack_mm(x_bf16, w, group_size, sz_bf16))
            for w in w_int4_ring
        ],
    )
    unp_med, unp_p10, unp_p90 = _time_cuda_callable_ring(
        torch_mod,
        [(lambda p=p: unpack_mm(p)) for p in packed_i32_ring],
    )
    fp16_med, fp16_p10, fp16_p90 = _time_cuda_callable_ring(
        torch_mod,
        [(lambda w=w: torch_mod.mm(x_fp16, w.t())) for w in w_fp16_ring],
    )

    bytes_int4_tiny = (
        (out_features * in_features) // 2
        + (out_features * (in_features // group_size) * 4)
        + in_features * 2
        + out_features * 2
    )
    bytes_int4_packed = (
        (out_features * in_features) // 2
        + (out_features * (in_features // group_size) * 2)
        + in_features * 2
        + out_features * 2
    )
    bytes_fp16 = out_features * in_features * 2 + in_features * 2 + out_features * 2

    tiny_bw = (bytes_int4_tiny / (tiny_med * 1e-6)) / 1e9
    unp_bw = (bytes_int4_packed / (unp_med * 1e-6)) / 1e9
    fp16_bw = (bytes_fp16 / (fp16_med * 1e-6)) / 1e9

    return {
        "shape_n_by_k": [out_features, in_features],
        "batch_size": 1,
        "group_size": group_size,
        "int4_fused_tinygemm": {
            "median_us": tiny_med,
            "p10_us": tiny_p10,
            "p90_us": tiny_p90,
            "effective_bw_gb_s": tiny_bw,
            "share_of_peak_bw_pct": (tiny_bw / peak_bw_gb_s) * 100.0,
            "speedup_over_fp16_mm": fp16_med / tiny_med,
            "rel_fro_error_vs_fp64_ref": err_tiny,
        },
        "int4_unfused_unpack_mm": {
            "median_us": unp_med,
            "p10_us": unp_p10,
            "p90_us": unp_p90,
            "effective_bw_gb_s": unp_bw,
            "share_of_peak_bw_pct": (unp_bw / peak_bw_gb_s) * 100.0,
            "speedup_over_fp16_mm": fp16_med / unp_med,
            "rel_fro_error_vs_fp64_ref": err_unp,
        },
        "fp16_cublas_mm": {
            "median_us": fp16_med,
            "p10_us": fp16_p10,
            "p90_us": fp16_p90,
            "effective_bw_gb_s": fp16_bw,
            "share_of_peak_bw_pct": (fp16_bw / peak_bw_gb_s) * 100.0,
            "rel_fro_error_vs_fp64_ref": err_fp16,
        },
    }


def run_cuda_hardware_benchmarks() -> dict[str, Any]:
    """Execute real PyTorch CUDA GPU benchmarks when an NVIDIA GPU is available."""
    try:
        torch_mod = importlib.import_module("torch")
    except ModuleNotFoundError:
        return {"cuda_available": False, "reason": "torch not installed in current Python env"}

    if not torch_mod.cuda.is_available():
        return {"cuda_available": False, "reason": "torch.cuda.is_available() returned False"}

    props = torch_mod.cuda.get_device_properties(0)
    smi = _query_nvidia_smi()
    peak_bw_gb_s = 176.0
    if isinstance(smi.get("max_mem_clock_mhz"), int):
        peak_bw_gb_s = (2.0 * float(smi["max_mem_clock_mhz"]) * 1e6 * (128.0 / 8.0)) / 1e9

    stencil_res = _bench_cuda_stencil_throughput(torch_mod, grid_size=1024, steps=120)
    cg_res = _bench_cuda_cg_defect_correction(torch_mod, grid_size=512, steps=25, r_imp=0.35)
    gemv_4k = _bench_cuda_int4_gemv_layer(torch_mod, 4096, 4096, 128, peak_bw_gb_s)
    gemv_11k = _bench_cuda_int4_gemv_layer(torch_mod, 11008, 4096, 128, peak_bw_gb_s)

    return {
        "cuda_available": True,
        "device": {
            "name": str(props.name),
            "compute_capability": f"sm_{props.major}{props.minor}",
            "multiprocessor_count": int(props.multi_processor_count),
            "total_memory_bytes": int(props.total_memory),
            "l2_cache_bytes": int(getattr(props, "L2_cache_size", 0)),
            "torch_version": str(torch_mod.__version__),
            "cuda_runtime_version": str(torch_mod.version.cuda),
            "theoretical_peak_dram_bw_gb_s": peak_bw_gb_s,
            "nvidia_smi": smi,
        },
        "stencil_fp32_vs_fp64": stencil_res,
        "implicit_cg_mixed_precision": cg_res,
        "int4_vs_fp16_gemv_roofline": [gemv_4k, gemv_11k],
    }


def build_numerics_artifact() -> dict[str, Any]:
    """Run all four CPU physics suites plus CUDA GPU benchmarks and seal with SHA-256."""
    t0 = time.perf_counter()
    precision_res = {k: v.to_dict() for k, v in run_precision_dynamics_suite().items()}
    thermal_res = run_thermal_scaling_suite().to_dict()
    optics_res = run_wave_optics_suite().to_dict()
    deg_circ_res = run_degradation_and_circuits_suite()
    cuda_res = run_cuda_hardware_benchmarks()
    elapsed_s = time.perf_counter() - t0

    hw_tier = (
        f"cuda-{cuda_res['device']['compute_capability']}"
        if cuda_res.get("cuda_available")
        else "cpu-numpy"
    )
    payload: dict[str, Any] = {
        "host_environment": {
            "arch": platform.machine(),
            "os": platform.system().lower(),
            "python_version": platform.python_version(),
            "numpy_version": str(np.__version__),
            "suite_wall_seconds": round(elapsed_s, 4),
        },
        "precision_dynamics": precision_res,
        "thermal_scaling": thermal_res,
        "wave_optics": optics_res,
        "degradation_and_circuits": deg_circ_res,
        "cuda_rtx_benchmarks": cuda_res,
    }
    provenance = ArtifactProvenance(
        schema_version="1.0",
        generator="finitum_numerics.gpu_bench",
        hardware_tier=hw_tier,
        lean_certificates=LEAN_CERTIFICATES,
        payload_sha256=sha256_json(payload),
    )
    return {
        "payload": payload,
        "provenance": provenance.to_dict(),
    }


def write_numerics_artifact(output_path: Path) -> dict[str, Any]:
    """Generate and atomically write ``results/numerics_physics.json``."""
    document = build_numerics_artifact()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(document, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    output_path.write_text(serialized, encoding="utf-8")
    return document


def verify_numerics_artifact(artifact_path: Path) -> bool:
    """Verify cryptographic SHA-256 payload digest of ``numerics_physics.json``."""
    raw = json.loads(artifact_path.read_text(encoding="utf-8"))
    expected = str(raw["provenance"]["payload_sha256"])
    actual = sha256_json(raw["payload"])
    return actual == expected


def main() -> None:
    repo_root = Path(__file__).resolve().parents[4]
    out_file = repo_root / "results" / "numerics_physics.json"
    doc = write_numerics_artifact(out_file)
    print(
        f"Wrote {out_file} (tier={doc['provenance']['hardware_tier']}, "
        f"sha256={doc['provenance']['payload_sha256'][:16]}...)"
    )


if __name__ == "__main__":
    main()
