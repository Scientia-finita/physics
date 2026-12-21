# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0

"""Mixed-precision PDE stencil & Krylov dynamics across macroscopic thermal offsets.

Demonstrates IEEE-754 half-ULP stagnation when evolving small physical perturbations
atop macroscopic backgrounds (`B = 288.0 K` Earth surface climate and `B = 2.725 K`
Cosmic Microwave Background), and proves numerically that reference-frame perturbation
shifting (`shifted_fp32`) and single-sweep mixed-precision iterative refinement
(`defect_correction`) recover `< 1e-6` relative L2 accuracy against both `float64`
and exact discrete 2D Fourier spectral evolution.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from finitum_core.ieee754 import FP32, analyze_addition

FloatArray = NDArray[np.floating[Any]]
Float64Array = NDArray[np.float64]
Float32Array = NDArray[np.float32]


@dataclass(frozen=True, slots=True)
class RegimeConfig:
    """Physical background, perturbation scale, and lattice step parameters."""

    name: str
    background_k: float
    perturbation_rms_k: float
    grid_size: int = 64
    steps: int = 250
    implicit_diffusion_r: float = 0.15
    explicit_diffusion_r: float = 0.08
    courant_x: float = 0.008
    courant_y: float = -0.006
    wave_courant: float = 0.125
    wave_damping: float = 0.0078125


EARTH_ROOM_REGIME = RegimeConfig(
    name="earth_surface_288k",
    background_k=288.0,
    perturbation_rms_k=0.01,
)

CMB_ANISOTROPY_REGIME = RegimeConfig(
    name="cmb_anisotropy_2p725k",
    background_k=2.725,
    perturbation_rms_k=2.7e-5,
)


@dataclass(frozen=True, slots=True)
class SchemeMetrics:
    """Accuracy, conservation, and stagnation audit for a single precision scheme."""

    scheme: str
    rel_l2_error_vs_fourier: float
    rel_l2_error_vs_fp64: float
    max_abs_error_k: float
    mean_drift_k: float
    stagnated_fraction: float
    avg_cg_iterations: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class PrecisionRegimeReport:
    """Complete precision audit across explicit stencils and implicit Krylov solves."""

    regime_name: str
    background_k: float
    perturbation_rms_k: float
    fp32_ulp_k: float
    fp32_half_ulp_k: float
    typical_step_increment_rms_k: float
    ieee754_erased_bits_per_step: int
    landauer_zeptojoules_per_erased_op_at_300k: float
    advection_diffusion: dict[str, SchemeMetrics]
    damped_wave: dict[str, SchemeMetrics]
    implicit_cg: dict[str, SchemeMetrics]

    def to_dict(self) -> dict[str, Any]:
        return {
            "regime_name": self.regime_name,
            "background_k": self.background_k,
            "perturbation_rms_k": self.perturbation_rms_k,
            "fp32_ulp_k": self.fp32_ulp_k,
            "fp32_half_ulp_k": self.fp32_half_ulp_k,
            "typical_step_increment_rms_k": self.typical_step_increment_rms_k,
            "ieee754_erased_bits_per_step": self.ieee754_erased_bits_per_step,
            "landauer_zeptojoules_per_erased_op_at_300k": (
                self.landauer_zeptojoules_per_erased_op_at_300k
            ),
            "advection_diffusion": {
                key: val.to_dict() for key, val in self.advection_diffusion.items()
            },
            "damped_wave": {key: val.to_dict() for key, val in self.damped_wave.items()},
            "implicit_cg": {key: val.to_dict() for key, val in self.implicit_cg.items()},
        }


def initial_perturbation_field(
    grid_size: int,
    rms_amplitude: float,
    seed: int = 42,
) -> Float64Array:
    """Generate a smooth zero-mean 2D periodic spectral perturbation with exact RMS."""
    if grid_size < 8 or rms_amplitude <= 0.0:
        msg = "grid_size >= 8 and rms_amplitude > 0 are required"
        raise ValueError(msg)
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal((grid_size, grid_size))
    spectrum = np.fft.fft2(noise)
    wavenumbers = np.fft.fftfreq(grid_size) * grid_size
    kx, ky = np.meshgrid(wavenumbers, wavenumbers, indexing="ij")
    envelope = 1.0 / (1.0 + kx * kx + ky * ky) ** 1.5
    envelope[0, 0] = 0.0
    raw = np.fft.ifft2(spectrum * envelope).real
    raw -= float(np.mean(raw))
    current_rms = float(np.sqrt(np.mean(raw * raw)))
    scaled: Float64Array = (raw * (rms_amplitude / current_rms)).astype(np.float64)
    return scaled


def _wavenumber_angles(grid_size: int) -> tuple[Float64Array, Float64Array]:
    angles = 2.0 * np.pi * np.fft.fftfreq(grid_size)
    kx, ky = np.meshgrid(angles, angles, indexing="ij")
    return kx.astype(np.float64), ky.astype(np.float64)


def laplacian_periodic(field: FloatArray) -> FloatArray:
    """Conservative 5-point periodic discrete Laplacian via face differences."""
    east = np.roll(field, -1, axis=0) - field
    west = np.roll(field, 1, axis=0) - field
    north = np.roll(field, -1, axis=1) - field
    south = np.roll(field, 1, axis=1) - field
    return ((east + west) + (north + south)).astype(field.dtype, copy=False)


def advection_diffusion_increment(
    field: FloatArray,
    courant_x: float,
    courant_y: float,
    r_diff: float,
) -> FloatArray:
    """Single explicit flux-form 2D periodic advection-diffusion increment."""
    dtype = field.dtype
    cx = dtype.type(courant_x)
    cy = dtype.type(courant_y)
    rd = dtype.type(r_diff)
    half = dtype.type(0.5)
    dx_face = np.roll(field, -1, axis=0) - np.roll(field, 1, axis=0)
    dy_face = np.roll(field, -1, axis=1) - np.roll(field, 1, axis=1)
    adv = -half * cx * dx_face - half * cy * dy_face
    diff = rd * laplacian_periodic(field)
    return (adv + diff).astype(dtype, copy=False)


def exact_fourier_advection_diffusion(
    eta0: Float64Array,
    courant_x: float,
    courant_y: float,
    r_diff: float,
    steps: int,
) -> Float64Array:
    """Exact discrete Fourier solution after ``steps`` explicit advection-diffusion steps."""
    theta_x, theta_y = _wavenumber_angles(eta0.shape[0])
    lap_eig = -4.0 * (np.sin(0.5 * theta_x) ** 2 + np.sin(0.5 * theta_y) ** 2)
    adv_eig = -1j * (courant_x * np.sin(theta_x) + courant_y * np.sin(theta_y))
    multiplier = (1.0 + adv_eig + r_diff * lap_eig) ** steps
    evolved = np.fft.ifft2(np.fft.fft2(eta0) * multiplier).real
    return evolved.astype(np.float64)


def exact_fourier_damped_wave(
    eta0: Float64Array,
    wave_courant: float,
    wave_damping: float,
    steps: int,
) -> Float64Array:
    """Exact discrete 2x2 modal transition solution for the 2D damped-wave stencil."""
    n = eta0.shape[0]
    theta_x, theta_y = _wavenumber_angles(n)
    mu = 4.0 * (np.sin(0.5 * theta_x) ** 2 + np.sin(0.5 * theta_y) ** 2)
    c2 = wave_courant * wave_courant
    damp = 1.0 - wave_damping
    modal = np.zeros((n, n, 2, 2), dtype=np.float64)
    modal[..., 0, 0] = 1.0 - c2 * mu
    modal[..., 0, 1] = damp
    modal[..., 1, 0] = -c2 * mu
    modal[..., 1, 1] = damp
    powered = np.linalg.matrix_power(modal, steps)
    eta_hat = np.fft.fft2(eta0) * powered[..., 0, 0]
    return np.fft.ifft2(eta_hat).real.astype(np.float64)


def exact_fourier_implicit_diffusion(
    eta0: Float64Array,
    r_imp: float,
    steps: int,
) -> Float64Array:
    """Exact discrete Fourier solution for ``steps`` backward-Euler diffusion steps."""
    theta_x, theta_y = _wavenumber_angles(eta0.shape[0])
    eig_a = 1.0 + 4.0 * r_imp * (np.sin(0.5 * theta_x) ** 2 + np.sin(0.5 * theta_y) ** 2)
    evolved = np.fft.ifft2(np.fft.fft2(eta0) / (eig_a**steps)).real
    return evolved.astype(np.float64)


def apply_helmholtz_periodic(field: FloatArray, r_imp: float) -> FloatArray:
    """Symmetric positive-definite backward-Euler operator (I - r_imp * Lap) field."""
    rd = field.dtype.type(r_imp)
    return (field - rd * laplacian_periodic(field)).astype(field.dtype, copy=False)


def conjugate_gradient_helmholtz(
    rhs: FloatArray,
    x0: FloatArray,
    r_imp: float,
    rtol: float,
    max_iter: int = 200,
) -> tuple[FloatArray, int]:
    """Matrix-free Conjugate Gradient solver in the native dtype of ``rhs``."""
    dtype = rhs.dtype
    x = x0.astype(dtype, copy=True)
    r = (rhs - apply_helmholtz_periodic(x, r_imp)).astype(dtype, copy=False)
    p = r.copy()
    rs_old = float(np.sum(r * r, dtype=dtype))
    rhs_norm_sq = float(np.sum(rhs * rhs, dtype=dtype))
    thresh_sq = (rtol * rtol) * max(rhs_norm_sq, float(np.finfo(dtype).tiny))
    if rs_old <= thresh_sq:
        return x, 0

    iters = 0
    for step_idx in range(1, max_iter + 1):
        ap = apply_helmholtz_periodic(p, r_imp)
        denom = float(np.sum(p * ap, dtype=dtype))
        if denom <= 0.0:
            break
        alpha = dtype.type(rs_old / denom)
        x = (x + alpha * p).astype(dtype, copy=False)
        r = (r - alpha * ap).astype(dtype, copy=False)
        rs_new = float(np.sum(r * r, dtype=dtype))
        iters = step_idx
        if rs_new <= thresh_sq:
            break
        beta = dtype.type(rs_new / rs_old)
        p = (r + beta * p).astype(dtype, copy=False)
        rs_old = rs_new
    return x, iters


def _summarize_scheme(
    scheme: str,
    total_field: Float64Array,
    background_k: float,
    eta_fourier: Float64Array,
    eta_fp64: Float64Array,
    stagnated_updates: int,
    total_updates: int,
    avg_cg_iterations: float = 0.0,
) -> SchemeMetrics:
    eta_est = total_field - background_k
    norm_fourier = float(np.linalg.norm(eta_fourier))
    norm_fp64 = float(np.linalg.norm(eta_fp64))
    diff_fourier = eta_est - eta_fourier
    diff_fp64 = eta_est - eta_fp64
    return SchemeMetrics(
        scheme=scheme,
        rel_l2_error_vs_fourier=float(np.linalg.norm(diff_fourier)) / norm_fourier,
        rel_l2_error_vs_fp64=float(np.linalg.norm(diff_fp64)) / norm_fp64,
        max_abs_error_k=float(np.max(np.abs(diff_fourier))),
        mean_drift_k=abs(float(np.mean(total_field)) - background_k),
        stagnated_fraction=stagnated_updates / max(1, total_updates),
        avg_cg_iterations=avg_cg_iterations,
    )


def _step_explicit_advdiff(
    u0: FloatArray,
    courant_x: float,
    courant_y: float,
    r_diff: float,
    steps: int,
    mixed_accumulator: Float64Array | None = None,
) -> tuple[Float64Array, int]:
    u = u0.copy()
    acc = mixed_accumulator.copy() if mixed_accumulator is not None else None
    stagnated = 0
    for _ in range(steps):
        if acc is not None:
            dx_f = (np.roll(acc, -1, axis=0) - np.roll(acc, 1, axis=0)).astype(np.float32)
            dy_f = (np.roll(acc, -1, axis=1) - np.roll(acc, 1, axis=1)).astype(np.float32)
            lap_f = (
                (np.roll(acc, -1, axis=0) - acc).astype(np.float32)
                + (np.roll(acc, 1, axis=0) - acc).astype(np.float32)
                + (np.roll(acc, -1, axis=1) - acc).astype(np.float32)
                + (np.roll(acc, 1, axis=1) - acc).astype(np.float32)
            )
            inc32 = (
                np.float32(-0.5 * courant_x) * dx_f
                + np.float32(-0.5 * courant_y) * dy_f
                + np.float32(r_diff) * lap_f
            )
            nxt64 = acc + inc32.astype(np.float64)
            stagnated += int(np.sum((nxt64 == acc) & (inc32 != 0)))
            acc = nxt64
        else:
            inc = advection_diffusion_increment(u, courant_x, courant_y, r_diff)
            nxt = (u + inc).astype(u.dtype, copy=False)
            stagnated += int(np.sum((nxt == u) & (inc != 0)))
            u = nxt
    if acc is not None:
        return acc, stagnated
    return u.astype(np.float64), stagnated


def run_advection_diffusion_comparison(
    cfg: RegimeConfig,
    eta0: Float64Array | None = None,
) -> dict[str, SchemeMetrics]:
    """Compare explicit 2D advection-diffusion across 4 floating-point representations."""
    pert = (
        eta0
        if eta0 is not None
        else initial_perturbation_field(cfg.grid_size, cfg.perturbation_rms_k)
    )
    exact_eta = exact_fourier_advection_diffusion(
        pert, cfg.courant_x, cfg.courant_y, cfg.explicit_diffusion_r, cfg.steps
    )
    total_ops = cfg.steps * pert.size

    u_ref64, stag_64 = _step_explicit_advdiff(
        pert + cfg.background_k, cfg.courant_x, cfg.courant_y, cfg.explicit_diffusion_r, cfg.steps
    )
    eta_fp64 = u_ref64 - cfg.background_k

    u_naive32, stag_naive = _step_explicit_advdiff(
        (pert + cfg.background_k).astype(np.float32),
        cfg.courant_x,
        cfg.courant_y,
        cfg.explicit_diffusion_r,
        cfg.steps,
    )
    eta_shift32, stag_shift = _step_explicit_advdiff(
        pert.astype(np.float32),
        cfg.courant_x,
        cfg.courant_y,
        cfg.explicit_diffusion_r,
        cfg.steps,
    )
    u_defect, stag_defect = _step_explicit_advdiff(
        pert.astype(np.float32),
        cfg.courant_x,
        cfg.courant_y,
        cfg.explicit_diffusion_r,
        cfg.steps,
        mixed_accumulator=pert + cfg.background_k,
    )

    return {
        "naive_fp32": _summarize_scheme(
            "naive_fp32", u_naive32, cfg.background_k, exact_eta, eta_fp64, stag_naive, total_ops
        ),
        "shifted_fp32": _summarize_scheme(
            "shifted_fp32",
            cfg.background_k + eta_shift32,
            cfg.background_k,
            exact_eta,
            eta_fp64,
            stag_shift,
            total_ops,
        ),
        "defect_correction": _summarize_scheme(
            "defect_correction",
            u_defect,
            cfg.background_k,
            exact_eta,
            eta_fp64,
            stag_defect,
            total_ops,
        ),
        "reference_fp64": _summarize_scheme(
            "reference_fp64", u_ref64, cfg.background_k, exact_eta, eta_fp64, stag_64, total_ops
        ),
    }


def _step_damped_wave(
    q0: FloatArray,
    wave_courant: float,
    wave_damping: float,
    steps: int,
    mixed_q64: Float64Array | None = None,
) -> tuple[Float64Array, int]:
    dtype = q0.dtype
    q = q0.copy()
    v = np.zeros_like(q)
    c2 = dtype.type(wave_courant * wave_courant)
    damp = dtype.type(1.0 - wave_damping)
    q64 = mixed_q64.copy() if mixed_q64 is not None else None
    stagnated = 0
    for _ in range(steps):
        if q64 is not None:
            lap32 = (
                (np.roll(q64, -1, axis=0) - q64).astype(np.float32)
                + (np.roll(q64, 1, axis=0) - q64).astype(np.float32)
                + (np.roll(q64, -1, axis=1) - q64).astype(np.float32)
                + (np.roll(q64, 1, axis=1) - q64).astype(np.float32)
            )
            v = (damp * v + c2 * lap32).astype(np.float32, copy=False)
            nxt64 = q64 + v.astype(np.float64)
            stagnated += int(np.sum((nxt64 == q64) & (v != 0)))
            q64 = nxt64
        else:
            v = (damp * v + c2 * laplacian_periodic(q)).astype(dtype, copy=False)
            nxt = (q + v).astype(dtype, copy=False)
            stagnated += int(np.sum((nxt == q) & (v != 0)))
            q = nxt
    if q64 is not None:
        return q64, stagnated
    return q.astype(np.float64), stagnated


def run_damped_wave_comparison(
    cfg: RegimeConfig,
    eta0: Float64Array | None = None,
) -> dict[str, SchemeMetrics]:
    """Compare 2D damped acoustic/gravity wave propagation across precision modes."""
    pert = (
        eta0
        if eta0 is not None
        else initial_perturbation_field(cfg.grid_size, cfg.perturbation_rms_k)
    )
    exact_eta = exact_fourier_damped_wave(pert, cfg.wave_courant, cfg.wave_damping, cfg.steps)
    total_ops = cfg.steps * pert.size

    q_ref64, stag_64 = _step_damped_wave(
        pert + cfg.background_k, cfg.wave_courant, cfg.wave_damping, cfg.steps
    )
    eta_fp64 = q_ref64 - cfg.background_k

    q_naive32, stag_naive = _step_damped_wave(
        (pert + cfg.background_k).astype(np.float32),
        cfg.wave_courant,
        cfg.wave_damping,
        cfg.steps,
    )
    eta_shift32, stag_shift = _step_damped_wave(
        pert.astype(np.float32), cfg.wave_courant, cfg.wave_damping, cfg.steps
    )
    q_defect, stag_defect = _step_damped_wave(
        pert.astype(np.float32),
        cfg.wave_courant,
        cfg.wave_damping,
        cfg.steps,
        mixed_q64=pert + cfg.background_k,
    )

    return {
        "naive_fp32": _summarize_scheme(
            "naive_fp32", q_naive32, cfg.background_k, exact_eta, eta_fp64, stag_naive, total_ops
        ),
        "shifted_fp32": _summarize_scheme(
            "shifted_fp32",
            cfg.background_k + eta_shift32,
            cfg.background_k,
            exact_eta,
            eta_fp64,
            stag_shift,
            total_ops,
        ),
        "defect_correction": _summarize_scheme(
            "defect_correction",
            q_defect,
            cfg.background_k,
            exact_eta,
            eta_fp64,
            stag_defect,
            total_ops,
        ),
        "reference_fp64": _summarize_scheme(
            "reference_fp64", q_ref64, cfg.background_k, exact_eta, eta_fp64, stag_64, total_ops
        ),
    }


def _run_cg_loop_direct(
    x0: FloatArray,
    r_imp: float,
    steps: int,
    rtol: float,
) -> tuple[Float64Array, int, float]:
    x = x0.copy()
    stagnated = 0
    total_iters = 0
    for _ in range(steps):
        nxt, iters = conjugate_gradient_helmholtz(x, x, r_imp, rtol=rtol)
        stagnated += int(np.sum(nxt == x))
        total_iters += iters
        x = nxt
    return x.astype(np.float64), stagnated, total_iters / max(1, steps)


def _run_cg_loop_defect_correction(
    x0_fp64: Float64Array,
    r_imp: float,
    steps: int,
    sweeps: int = 1,
    inner_rtol: float = 1e-7,
) -> tuple[Float64Array, int, float]:
    x = x0_fp64.copy()
    zeros32 = np.zeros_like(x, dtype=np.float32)
    stagnated = 0
    total_iters = 0
    for _ in range(steps):
        rhs = x
        guess = x.copy()
        for _ in range(sweeps):
            residual64 = rhs - apply_helmholtz_periodic(guess, r_imp)
            corr32, iters = conjugate_gradient_helmholtz(
                residual64.astype(np.float32), zeros32, r_imp, rtol=inner_rtol
            )
            guess = guess + corr32.astype(np.float64)
            total_iters += iters
        stagnated += int(np.sum(guess == x))
        x = guess
    return x, stagnated, total_iters / max(1, steps)


def run_implicit_cg_comparison(
    cfg: RegimeConfig,
    eta0: Float64Array | None = None,
    defect_sweeps: int = 1,
) -> dict[str, SchemeMetrics]:
    """Compare implicit backward-Euler CG across naive fp32, shifted fp32, and defect correction."""
    pert = (
        eta0
        if eta0 is not None
        else initial_perturbation_field(cfg.grid_size, cfg.perturbation_rms_k)
    )
    exact_eta = exact_fourier_implicit_diffusion(pert, cfg.implicit_diffusion_r, cfg.steps)
    total_ops = cfg.steps * pert.size

    x_ref64, stag_64, it_64 = _run_cg_loop_direct(
        pert + cfg.background_k, cfg.implicit_diffusion_r, cfg.steps, rtol=1e-14
    )
    eta_fp64 = x_ref64 - cfg.background_k

    x_naive32, stag_naive, it_naive = _run_cg_loop_direct(
        (pert + cfg.background_k).astype(np.float32),
        cfg.implicit_diffusion_r,
        cfg.steps,
        rtol=1e-8,
    )
    eta_shift32, stag_shift, it_shift = _run_cg_loop_direct(
        pert.astype(np.float32),
        cfg.implicit_diffusion_r,
        cfg.steps,
        rtol=1e-8,
    )
    x_defect, stag_defect, it_defect = _run_cg_loop_defect_correction(
        pert + cfg.background_k,
        cfg.implicit_diffusion_r,
        cfg.steps,
        sweeps=defect_sweeps,
        inner_rtol=1e-8,
    )

    return {
        "naive_fp32": _summarize_scheme(
            "naive_fp32",
            x_naive32,
            cfg.background_k,
            exact_eta,
            eta_fp64,
            stag_naive,
            total_ops,
            it_naive,
        ),
        "shifted_fp32": _summarize_scheme(
            "shifted_fp32",
            cfg.background_k + eta_shift32,
            cfg.background_k,
            exact_eta,
            eta_fp64,
            stag_shift,
            total_ops,
            it_shift,
        ),
        "defect_correction": _summarize_scheme(
            "defect_correction",
            x_defect,
            cfg.background_k,
            exact_eta,
            eta_fp64,
            stag_defect,
            total_ops,
            it_defect,
        ),
        "reference_fp64": _summarize_scheme(
            "reference_fp64",
            x_ref64,
            cfg.background_k,
            exact_eta,
            eta_fp64,
            stag_64,
            total_ops,
            it_64,
        ),
    }


def evaluate_precision_regime(cfg: RegimeConfig) -> PrecisionRegimeReport:
    """Run all three PDE operators and exact IEEE-754 stagnation audit on ``cfg``."""
    eta0 = initial_perturbation_field(cfg.grid_size, cfg.perturbation_rms_k)
    first_step_eta = exact_fourier_implicit_diffusion(eta0, cfg.implicit_diffusion_r, 1)
    step_inc_rms = float(np.sqrt(np.mean((first_step_eta - eta0) ** 2)))
    diag = analyze_addition(cfg.background_k, step_inc_rms * 0.25, FP32)
    return PrecisionRegimeReport(
        regime_name=cfg.name,
        background_k=cfg.background_k,
        perturbation_rms_k=cfg.perturbation_rms_k,
        fp32_ulp_k=float(diag.ulp),
        fp32_half_ulp_k=float(diag.half_ulp),
        typical_step_increment_rms_k=step_inc_rms,
        ieee754_erased_bits_per_step=diag.erased_bits_vs_fp64,
        landauer_zeptojoules_per_erased_op_at_300k=diag.landauer_min_joules_at_300k * 1e21,
        advection_diffusion=run_advection_diffusion_comparison(cfg, eta0),
        damped_wave=run_damped_wave_comparison(cfg, eta0),
        implicit_cg=run_implicit_cg_comparison(cfg, eta0, defect_sweeps=1),
    )


def run_precision_dynamics_suite() -> dict[str, PrecisionRegimeReport]:
    """Evaluate both Earth surface (288 K) and CMB (2.725 K) precision regimes."""
    return {
        EARTH_ROOM_REGIME.name: evaluate_precision_regime(EARTH_ROOM_REGIME),
        CMB_ANISOTROPY_REGIME.name: evaluate_precision_regime(CMB_ANISOTROPY_REGIME),
    }
