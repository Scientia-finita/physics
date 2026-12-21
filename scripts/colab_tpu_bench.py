# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0

"""Self-contained Google Cloud TPU (v6e Trillium / v5e) JAX precision benchmark.

Runs via ``colab run --tpu V6E1`` on standard Colab TPU runtimes (``jax`` + ``numpy``):
1. Demonstrates exact dyadic stagnation on Google TPU ``bfloat16`` (``ULP(288 K) = 2.0 K``,
   destroying ``0.5 K`` weather anomalies completely) and ``float32`` (``ULP(288 K) = 3.05e-5 K``,
   destroying ``1e-5 K`` micro-perturbations), while ``shifted_bf16`` and ``shifted_fp32``
   recover full perturbation dynamics at native TPU MXU / HBM speed on ``1024^2`` & ``4096^2``.
2. Measures TPU MXU ``bfloat16`` vs ``float32`` roofline throughput on ``4096x4096`` (7B)
   and ``28672x8192`` (70B FFN gate) shapes, sealed with canonical SHA-256 provenance.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import math
import platform
import sys
import time
from typing import Any

import numpy as np
from numpy.typing import NDArray

Float64Array = NDArray[np.float64]


def _round6(val: float) -> float:
    return round(float(val), 6)


def _canonical_sha256(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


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


def _exact_explicit_stencil_ref(
    eta0: Float64Array,
    alpha: float,
    steps: int,
) -> Float64Array:
    n_grid = eta0.shape[0]
    freqs = 2.0 * math.pi * np.fft.fftfreq(n_grid)
    kx, ky = np.meshgrid(freqs, freqs, indexing="ij")
    lam = 4.0 * (np.sin(0.5 * kx) ** 2 + np.sin(0.5 * ky) ** 2)
    symbol = (1.0 - alpha * lam) ** steps
    return np.real(np.fft.ifft2(np.fft.fft2(eta0) * symbol)).astype(np.float64)


def _bench_tpu_stencil_regime(
    jax: Any,
    jnp: Any,
    grid_size: int,
    steps: int,
    amplitude_k: float,
) -> dict[str, Any]:
    bg = 288.0
    alpha = 0.08
    eta0 = _initial_perturbation_field(grid_size, amplitude_k)
    ref_pert = _exact_explicit_stencil_ref(eta0, alpha, steps)
    ref_norm = float(np.linalg.norm(ref_pert))

    def make_stepper(n_steps: int) -> Any:
        def run_steps(u0: Any) -> Any:
            def body(_i: int, u: Any) -> Any:
                lap = (
                    (jnp.roll(u, -1, axis=0) - u)
                    + (jnp.roll(u, 1, axis=0) - u)
                    + (jnp.roll(u, -1, axis=1) - u)
                    + (jnp.roll(u, 1, axis=1) - u)
                )
                return u + jnp.asarray(alpha, dtype=u.dtype) * lap

            return jax.lax.fori_loop(0, n_steps, body, u0)

        return jax.jit(run_steps)

    stepper = make_stepper(steps)

    def eval_mode(
        arr_np: Float64Array, dtype: Any, subtract_bg: bool
    ) -> tuple[Float64Array, float]:
        x_dev = jax.device_put(jnp.asarray(arr_np, dtype=dtype))
        _ = stepper(x_dev).block_until_ready()
        t0 = time.perf_counter()
        y_dev = stepper(x_dev).block_until_ready()
        ms = (time.perf_counter() - t0) * 1000.0
        out = np.asarray(y_dev, dtype=np.float64)
        if subtract_bg:
            out = out - bg
        return out, ms

    naive_bf16, ms_n_bf16 = eval_mode(eta0 + bg, jnp.bfloat16, True)
    shift_bf16, ms_s_bf16 = eval_mode(eta0, jnp.bfloat16, False)
    naive_fp32, ms_n_fp32 = eval_mode(eta0 + bg, jnp.float32, True)
    shift_fp32, ms_s_fp32 = eval_mode(eta0, jnp.float32, False)

    sites = float(grid_size * grid_size * steps)
    bf16_bw_gbs = (2.0 * sites * 2.0) / ((ms_s_bf16 * 1e-3) * 1e9)
    fp32_bw_gbs = (2.0 * sites * 4.0) / ((ms_s_fp32 * 1e-3) * 1e9)
    return {
        "grid_shape": [grid_size, grid_size],
        "steps": steps,
        "background_k": bg,
        "perturbation_rms_k": amplitude_k,
        "naive_bf16_ms_per_step": _round6(ms_n_bf16 / steps),
        "shifted_bf16_ms_per_step": _round6(ms_s_bf16 / steps),
        "naive_fp32_ms_per_step": _round6(ms_n_fp32 / steps),
        "shifted_fp32_ms_per_step": _round6(ms_s_fp32 / steps),
        "shifted_bf16_gsites_per_sec": _round6(sites / (ms_s_bf16 * 1e6)),
        "shifted_fp32_gsites_per_sec": _round6(sites / (ms_s_fp32 * 1e6)),
        "shifted_bf16_min_hbm_bw_gb_s": _round6(bf16_bw_gbs),
        "shifted_fp32_min_hbm_bw_gb_s": _round6(fp32_bw_gbs),
        "shifted_bf16_speedup_over_fp32": _round6(ms_s_fp32 / max(ms_s_bf16, 1e-9)),
        "naive_bf16_rel_l2_error": _round6(float(np.linalg.norm(naive_bf16 - ref_pert)) / ref_norm),
        "shifted_bf16_rel_l2_error": _round6(
            float(np.linalg.norm(shift_bf16 - ref_pert)) / ref_norm
        ),
        "naive_fp32_rel_l2_error": _round6(float(np.linalg.norm(naive_fp32 - ref_pert)) / ref_norm),
        "shifted_fp32_rel_l2_error": _round6(
            float(np.linalg.norm(shift_fp32 - ref_pert)) / ref_norm
        ),
    }


def _bench_tpu_mxu_matmul(
    jax: Any,
    jnp: Any,
    label: str,
    m_batch: int,
    k_dim: int,
    n_dim: int,
) -> dict[str, Any]:
    key = jax.random.PRNGKey(42 + n_dim)
    k1, k2 = jax.random.split(key)
    x_bf16 = jax.random.normal(k1, (m_batch, k_dim), dtype=jnp.bfloat16)
    w_bf16 = jax.random.normal(k2, (k_dim, n_dim), dtype=jnp.bfloat16) * jnp.asarray(
        0.02, dtype=jnp.bfloat16
    )

    def _mm_fn(a: Any, b: Any) -> Any:
        return jnp.dot(a, b, preferred_element_type=jnp.float32)

    mm_bf16 = jax.jit(_mm_fn)

    _ = mm_bf16(x_bf16, w_bf16).block_until_ready()
    reps = 30
    samples_us: list[float] = []
    for _ in range(reps):
        t0 = time.perf_counter()
        _ = mm_bf16(x_bf16, w_bf16).block_until_ready()
        samples_us.append((time.perf_counter() - t0) * 1e6)

    med_us = float(np.median(np.asarray(samples_us, dtype=np.float64)))
    flops = 2.0 * float(m_batch) * float(k_dim) * float(n_dim)
    tflops = (flops / (med_us * 1e-6)) / 1e12
    bytes_moved = (m_batch * k_dim + k_dim * n_dim) * 2.0 + (m_batch * n_dim) * 4.0
    bw_gbs = (bytes_moved / (med_us * 1e-6)) / 1e9
    return {
        "layer": label,
        "shape_m_k_n": [m_batch, k_dim, n_dim],
        "bf16_mxu_median_us": _round6(med_us),
        "effective_tflops": _round6(tflops),
        "effective_hbm_bw_gb_s": _round6(bw_gbs),
    }


def main() -> None:
    t0 = time.perf_counter()
    try:
        jax: Any = importlib.import_module("jax")
    except ModuleNotFoundError:
        subprocess = importlib.import_module("subprocess")
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "-q", "jax[tpu]"],
        )
        jax = importlib.import_module("jax")
    jnp: Any = importlib.import_module("jax.numpy")

    devices = jax.devices()
    dev0 = devices[0]
    dev_kind = str(getattr(dev0, "device_kind", str(dev0)))
    platform_name = str(dev0.platform)

    weather_05k = _bench_tpu_stencil_regime(jax, jnp, grid_size=1024, steps=120, amplitude_k=0.25)
    micro_1e5k = _bench_tpu_stencil_regime(jax, jnp, grid_size=1024, steps=120, amplitude_k=1.0e-5)
    stencil_4k = _bench_tpu_stencil_regime(jax, jnp, grid_size=4096, steps=40, amplitude_k=0.25)

    mxu_rows = [
        _bench_tpu_mxu_matmul(jax, jnp, "7B-decode-m1", 1, 4096, 4096),
        _bench_tpu_mxu_matmul(jax, jnp, "70B-ffn-decode-m1", 1, 8192, 28672),
        _bench_tpu_mxu_matmul(jax, jnp, "70B-ffn-prefill-m2048", 2048, 8192, 28672),
    ]

    payload: dict[str, Any] = {
        "host_environment": {
            "arch": platform.machine(),
            "os": platform.system().lower(),
            "python_version": platform.python_version(),
            "jax_version": str(jax.__version__),
            "numpy_version": str(np.__version__),
            "suite_wall_seconds": round(time.perf_counter() - t0, 4),
        },
        "device": {
            "platform": platform_name,
            "device_kind": dev_kind,
            "device_count": len(devices),
        },
        "stencil_weather_0p25k_1024": weather_05k,
        "stencil_micro_1e5k_1024": micro_1e5k,
        "stencil_weather_0p25k_4096": stencil_4k,
        "tpu_mxu_roofline": mxu_rows,
    }
    slug = dev_kind.lower().replace(" ", "-")
    envelope = {
        "payload": payload,
        "provenance": {
            "schema_version": "1.0",
            "generator": "scripts/colab_tpu_bench.py",
            "hardware_tier": f"tpu-{slug}",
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
            ],
            "payload_sha256": _canonical_sha256(payload),
        },
    }
    sys.stdout.write("===FINITUM_JSON_BEGIN===\n")
    sys.stdout.write(json.dumps(envelope, indent=2, sort_keys=True, ensure_ascii=False) + "\n")
    sys.stdout.write("===FINITUM_JSON_END===\n")


if __name__ == "__main__":
    main()
