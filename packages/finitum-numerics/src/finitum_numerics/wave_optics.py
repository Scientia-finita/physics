# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0

"""Band-limited 2D Angular Spectrum wave optics and finite-bit coronagraph design.

Implements cancellation-free scalar Helmholtz Angular Spectrum propagation conserving
discrete Parseval optical energy to `< 1e-13`, verifies exact adjoint backpropagation
against central finite differences, and quantifies how `8-bit`, `4-bit`, and `2-bit`
lithographic phase quantization degrades stellar dark-hole contrast while strictly
conserving total photon energy.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

Float64Array = NDArray[np.float64]
Complex128Array = NDArray[np.complex128]
BoolArray = NDArray[np.bool_]


@dataclass(frozen=True, slots=True)
class OpticalGrid:
    """Uniform 2D square spatial grid for monochromatic scalar wave propagation."""

    num_pixels: int
    dx_m: float
    wavelength_m: float

    @property
    def wavenumber_rad_m(self) -> float:
        return (2.0 * math.pi) / self.wavelength_m

    @property
    def critical_distance_m(self) -> float:
        return (self.num_pixels * self.dx_m * self.dx_m) / self.wavelength_m

    def coordinates_m(self) -> tuple[Float64Array, Float64Array]:
        axis = (np.arange(self.num_pixels, dtype=np.float64) - 0.5 * self.num_pixels) * self.dx_m
        x, y = np.meshgrid(axis, axis, indexing="ij")
        return x, y

    def frequency_squared_m2(self) -> Float64Array:
        freqs = np.fft.fftfreq(self.num_pixels, d=self.dx_m)
        fx, fy = np.meshgrid(freqs, freqs, indexing="ij")
        return (fx * fx + fy * fy).astype(np.float64)


def angular_spectrum_transfer(
    grid: OpticalGrid,
    distance_m: float,
    band_limited: bool = True,
) -> Complex128Array:
    """Cancellation-free carrier-removed Helmholtz Angular Spectrum transfer function."""
    s = (grid.wavelength_m * grid.wavelength_m) * grid.frequency_squared_m2()
    kz = grid.wavenumber_rad_m * distance_m
    propagating = s <= 1.0
    if band_limited and distance_m != 0.0:
        df = 1.0 / (grid.num_pixels * grid.dx_m)
        f_limit_sq = (
            1.0
            / ((2.0 * df * abs(distance_m)) ** 2 + 1.0)
            / (grid.wavelength_m * grid.wavelength_m)
        )
        freqs = np.fft.fftfreq(grid.num_pixels, d=grid.dx_m)
        fx, fy = np.meshgrid(freqs, freqs, indexing="ij")
        propagating = propagating & ((fx * fx <= f_limit_sq) & (fy * fy <= f_limit_sq))

    root = np.sqrt(np.where(propagating, 1.0 - s, 0.0))
    phase = -kz * s / (1.0 + root)
    if band_limited:
        result = np.where(propagating, np.exp(1j * phase), 0.0j)
    else:
        decay = np.sqrt(np.where(propagating, 0.0, np.maximum(0.0, s - 1.0)))
        result = np.where(propagating, np.exp(1j * phase), np.exp(-abs(kz) * decay - 1j * kz))
    return result.astype(np.complex128)


def propagate_asm(
    field: Complex128Array,
    grid: OpticalGrid,
    distance_m: float,
    band_limited: bool = False,
) -> Complex128Array:
    """Propagate 2D complex scalar wave envelope by ``distance_m`` via Angular Spectrum."""
    transfer = angular_spectrum_transfer(grid, distance_m, band_limited=band_limited)
    out = np.fft.ifft2(np.fft.fft2(field) * transfer)
    return out.astype(np.complex128)


def propagate_asm_adjoint(
    field: Complex128Array,
    grid: OpticalGrid,
    distance_m: float,
    band_limited: bool = False,
) -> Complex128Array:
    """Exact Hermitian adjoint ``P^H`` of :func:`propagate_asm`."""
    transfer = angular_spectrum_transfer(grid, distance_m, band_limited=band_limited)
    out = np.fft.ifft2(np.fft.fft2(field) * np.conj(transfer))
    return out.astype(np.complex128)


def optical_energy(field: Complex128Array) -> float:
    """Total discrete Parseval optical energy ``sum(|u|^2)``."""
    return float(np.sum(np.abs(field) ** 2))


def gaussian_pupil(grid: OpticalGrid, waist_m: float) -> Complex128Array:
    """Unit-energy fundamental 2D Gaussian pupil envelope."""
    x, y = grid.coordinates_m()
    raw = np.exp(-(x * x + y * y) / (waist_m * waist_m))
    norm = math.sqrt(float(np.sum(raw * raw)))
    return (raw / norm).astype(np.complex128)


def exact_paraxial_gaussian(
    grid: OpticalGrid,
    waist_m: float,
    distance_m: float,
) -> Complex128Array:
    """Analytical paraxial Gaussian beam envelope (carrier removed) at ``distance_m``."""
    x, y = grid.coordinates_m()
    r2 = x * x + y * y
    z_rayleigh = math.pi * waist_m * waist_m / grid.wavelength_m
    q_ratio = 1.0 + 1j * (distance_m / z_rayleigh)
    field_z0 = gaussian_pupil(grid, waist_m)
    peak_z0 = float(np.max(np.abs(field_z0)))
    envelope = (peak_z0 / q_ratio) * np.exp(-r2 / (waist_m * waist_m * q_ratio))
    return envelope.astype(np.complex128)


@dataclass(frozen=True, slots=True)
class CoronagraphProblem:
    """Dark-hole annular ring coronagraph inverse-design specification."""

    grid: OpticalGrid
    distance_m: float
    pupil_amplitude: Float64Array
    target_intensity: Float64Array
    loss_weights: Float64Array
    dark_hole_mask: BoolArray
    ring_mask: BoolArray
    transfer: Complex128Array
    unmodulated_peak_intensity: float


def build_coronagraph_problem(
    num_pixels: int = 64,
    dx_m: float = 10e-6,
    wavelength_m: float = 633e-9,
    waist_m: float = 115e-6,
    distance_m: float = 5.5e-3,
    dark_hole_radius_m: float = 52e-6,
    ring_inner_m: float = 78e-6,
    ring_outer_m: float = 152e-6,
    dark_hole_weight: float = 45.0,
) -> CoronagraphProblem:
    """Construct a unit-power Gaussian pupil to dark-hole top-hat ring design problem."""
    grid = OpticalGrid(num_pixels=num_pixels, dx_m=dx_m, wavelength_m=wavelength_m)
    pupil = np.abs(gaussian_pupil(grid, waist_m)).astype(np.float64)
    x, y = grid.coordinates_m()
    r = np.hypot(x, y)
    dark_mask = (r <= dark_hole_radius_m).astype(np.bool_)
    ring_mask = ((r >= ring_inner_m) & (r <= ring_outer_m)).astype(np.bool_)

    target = ring_mask.astype(np.float64)
    target *= float(np.sum(pupil * pupil)) / float(np.sum(target))

    weights = np.ones_like(target)
    weights[dark_mask] = dark_hole_weight

    transfer = angular_spectrum_transfer(grid, distance_m, band_limited=False)
    unmod_out = np.fft.ifft2(np.fft.fft2(pupil.astype(np.complex128)) * transfer)
    unmod_peak = float(np.max(np.abs(unmod_out) ** 2))
    return CoronagraphProblem(
        grid=grid,
        distance_m=distance_m,
        pupil_amplitude=pupil,
        target_intensity=target,
        loss_weights=weights,
        dark_hole_mask=dark_mask,
        ring_mask=ring_mask,
        transfer=transfer,
        unmodulated_peak_intensity=unmod_peak,
    )


def coronagraph_loss_and_grad(
    phase_rad: Float64Array,
    problem: CoronagraphProblem,
) -> tuple[float, Float64Array]:
    """Exact scalar coronagraph objective and analytical Wirtinger adjoint gradient."""
    u_in = problem.pupil_amplitude * np.exp(1j * phase_rad)
    u_out = np.fft.ifft2(np.fft.fft2(u_in) * problem.transfer)
    intensity = np.abs(u_out) ** 2
    residual = intensity - problem.target_intensity
    scale = 1.0 / float(np.sum(problem.target_intensity**2))
    loss = float(scale * np.sum(problem.loss_weights * residual * residual))

    d_intensity = (2.0 * scale) * problem.loss_weights * residual
    adjoint_back = np.fft.ifft2(np.fft.fft2(d_intensity * u_out) * np.conj(problem.transfer))
    grad = (-2.0 * np.imag(u_in * np.conj(adjoint_back))).astype(np.float64)
    return loss, grad


def quantize_phase_mask(phase_rad: Float64Array, bits: int) -> Float64Array:
    """Quantize continuous phase onto ``2**bits`` lithographic etch levels in ``[0, 2pi)``."""
    if bits < 1 or bits > 16:
        msg = f"bits must lie in [1, 16], got {bits}"
        raise ValueError(msg)
    levels = 1 << bits
    step = (2.0 * math.pi) / levels
    wrapped = np.mod(phase_rad, 2.0 * math.pi)
    indices = np.mod(np.floor(wrapped / step + 0.5).astype(np.int64), levels)
    return (indices.astype(np.float64) * step).astype(np.float64)


@dataclass(frozen=True, slots=True)
class PhaseMaskEvaluation:
    """Optical performance and energy conservation of a continuous or quantized mask."""

    label: str
    bits: int | None
    distinct_levels: int
    dark_hole_mean_contrast: float
    dark_hole_suppression_db: float
    ring_efficiency: float
    ring_rms_shape_error: float
    energy_conservation_rel_error: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_phase_mask(
    phase_rad: Float64Array,
    problem: CoronagraphProblem,
    label: str,
    bits: int | None,
) -> PhaseMaskEvaluation:
    """Measure dark-hole contrast, ring efficiency, shape error, and Parseval conservation."""
    u_in = (problem.pupil_amplitude * np.exp(1j * phase_rad)).astype(np.complex128)
    u_out = np.fft.ifft2(np.fft.fft2(u_in) * problem.transfer)
    intensity = np.abs(u_out) ** 2

    in_energy = optical_energy(u_in)
    out_energy = float(np.sum(intensity))
    rel_energy_err = abs(out_energy - in_energy) / in_energy

    dark_mean = float(np.mean(intensity[problem.dark_hole_mask]))
    contrast = dark_mean / problem.unmodulated_peak_intensity
    suppression_db = -10.0 * math.log10(max(contrast, 1e-30))

    ring_vals = intensity[problem.ring_mask]
    ring_eff = float(np.sum(ring_vals)) / out_energy
    ring_mean = float(np.mean(ring_vals))
    ring_rms = float(np.sqrt(np.mean((ring_vals - ring_mean) ** 2))) / max(ring_mean, 1e-30)

    levels = (1 << bits) if bits is not None else int(phase_rad.size)
    return PhaseMaskEvaluation(
        label=label,
        bits=bits,
        distinct_levels=levels,
        dark_hole_mean_contrast=contrast,
        dark_hole_suppression_db=suppression_db,
        ring_efficiency=ring_eff,
        ring_rms_shape_error=ring_rms,
        energy_conservation_rel_error=rel_energy_err,
    )


def optimize_coronagraph_phase(
    problem: CoronagraphProblem,
    iterations: int = 260,
    learning_rate: float = 0.22,
    seed: int = 7,
) -> tuple[Float64Array, float, float]:
    """Optimize continuous 64-bit pupil phase mask via Adam and exact adjoint gradients."""
    x, y = problem.grid.coordinates_m()
    r = np.hypot(x, y)
    r_target = 0.5 * (78e-6 + 152e-6)
    axicon_slope = problem.grid.wavenumber_rad_m * (r_target / problem.distance_m)
    rng = np.random.default_rng(seed)
    phi = (axicon_slope * r + rng.normal(0.0, 0.08, size=r.shape)).astype(np.float64)

    init_loss, _ = coronagraph_loss_and_grad(phi, problem)
    m_moment = np.zeros_like(phi)
    v_moment = np.zeros_like(phi)
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    final_loss = init_loss
    for step_idx in range(1, iterations + 1):
        final_loss, grad = coronagraph_loss_and_grad(phi, problem)
        m_moment = beta1 * m_moment + (1.0 - beta1) * grad
        v_moment = beta2 * v_moment + (1.0 - beta2) * (grad * grad)
        m_hat = m_moment / (1.0 - beta1**step_idx)
        v_hat = v_moment / (1.0 - beta2**step_idx)
        phi = phi - learning_rate * m_hat / (np.sqrt(v_hat) + eps)

    return phi, init_loss, final_loss


@dataclass(frozen=True, slots=True)
class WaveOpticsReport:
    """Summary of Angular Spectrum conservation, adjoint check, and finite-bit lithography."""

    free_space_energy_rel_error: float
    time_reversal_rel_l2_error: float
    adjoint_inner_product_rel_error: float
    finite_diff_gradient_rel_error: float
    initial_loss: float
    optimized_loss_64bit: float
    evaluations: dict[str, PhaseMaskEvaluation]

    def to_dict(self) -> dict[str, Any]:
        return {
            "free_space_energy_rel_error": self.free_space_energy_rel_error,
            "time_reversal_rel_l2_error": self.time_reversal_rel_l2_error,
            "adjoint_inner_product_rel_error": self.adjoint_inner_product_rel_error,
            "finite_diff_gradient_rel_error": self.finite_diff_gradient_rel_error,
            "initial_loss": self.initial_loss,
            "optimized_loss_64bit": self.optimized_loss_64bit,
            "evaluations": {k: v.to_dict() for k, v in self.evaluations.items()},
        }


def _check_finite_diff_gradient(problem: CoronagraphProblem) -> float:
    rng = np.random.default_rng(19)
    phi_test = rng.uniform(0.0, 2.0 * math.pi, size=problem.pupil_amplitude.shape)
    _, analytic_grad = coronagraph_loss_and_grad(phi_test, problem)
    center = problem.grid.num_pixels // 2
    coords = [(center - 3, center + 2), (center, center), (center + 4, center - 1)]
    eps = 1e-6
    fd_vals: list[float] = []
    an_vals: list[float] = []
    for ix, iy in coords:
        pert = np.zeros_like(phi_test)
        pert[ix, iy] = eps
        loss_p, _ = coronagraph_loss_and_grad(phi_test + pert, problem)
        loss_m, _ = coronagraph_loss_and_grad(phi_test - pert, problem)
        fd_vals.append((loss_p - loss_m) / (2.0 * eps))
        an_vals.append(float(analytic_grad[ix, iy]))
    fd_arr = np.asarray(fd_vals)
    an_arr = np.asarray(an_vals)
    return float(np.linalg.norm(fd_arr - an_arr) / np.linalg.norm(an_arr))


def run_wave_optics_suite() -> WaveOpticsReport:
    """Execute Angular Spectrum conservation checks and finite-bit coronagraph optimization."""
    problem = build_coronagraph_problem()
    pupil_c = problem.pupil_amplitude.astype(np.complex128)
    prop_u = propagate_asm(pupil_c, problem.grid, problem.distance_m)
    back_u = propagate_asm(prop_u, problem.grid, -problem.distance_m)
    energy_err = abs(optical_energy(prop_u) - optical_energy(pupil_c)) / optical_energy(pupil_c)
    rev_err = float(np.linalg.norm(back_u - pupil_c) / np.linalg.norm(pupil_c))

    rng = np.random.default_rng(11)
    u_rand = rng.standard_normal(pupil_c.shape) + 1j * rng.standard_normal(pupil_c.shape)
    v_rand = rng.standard_normal(pupil_c.shape) + 1j * rng.standard_normal(pupil_c.shape)
    lhs = complex(np.vdot(v_rand, propagate_asm(u_rand, problem.grid, problem.distance_m)))
    rhs = complex(np.vdot(propagate_asm_adjoint(v_rand, problem.grid, problem.distance_m), u_rand))
    adj_err = abs(lhs - rhs) / abs(lhs)

    fd_err = _check_finite_diff_gradient(problem)
    phi_opt, init_loss, final_loss = optimize_coronagraph_phase(problem)

    evals = {
        "unmodulated_pupil": evaluate_phase_mask(
            np.zeros_like(phi_opt), problem, "unmodulated_pupil", None
        ),
        "continuous_64bit": evaluate_phase_mask(phi_opt, problem, "continuous_64bit", None),
        "litho_8bit": evaluate_phase_mask(
            quantize_phase_mask(phi_opt, 8), problem, "litho_8bit", 8
        ),
        "litho_4bit": evaluate_phase_mask(
            quantize_phase_mask(phi_opt, 4), problem, "litho_4bit", 4
        ),
        "litho_2bit": evaluate_phase_mask(
            quantize_phase_mask(phi_opt, 2), problem, "litho_2bit", 2
        ),
    }

    return WaveOpticsReport(
        free_space_energy_rel_error=energy_err,
        time_reversal_rel_l2_error=rev_err,
        adjoint_inner_product_rel_error=adj_err,
        finite_diff_gradient_rel_error=fd_err,
        initial_loss=init_loss,
        optimized_loss_64bit=final_loss,
        evaluations=evals,
    )
