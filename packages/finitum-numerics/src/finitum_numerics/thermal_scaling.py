"""Transient 1D finite-volume heat/solidification solver and Buckingham-Pi surrogates.

Verifies second-order 1D finite-volume Crank-Nicolson cooling and enthalpy-conserving
phase change against the exact analytical Robin Fourier-series solution, derives
canonical dimensionless groups (`Fo`, `Bi`, `Theta_eject`) via exact rational
Gauss-Jordan RREF (`finitum_core.buckingham_pi_basis`), and proves out-of-distribution
thick-wall generalization (`s in [5, 8] mm`) plus `int8` quantization monotonicity.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from finitum_core.units import (
    LENGTH,
    MASS,
    TEMPERATURE,
    TIME,
    PiGroup,
    QuantitySpec,
    buckingham_pi_basis,
)

Float64Array = NDArray[np.float64]

RHO_POLYMER: float = 900.0
CP_POLYMER: float = 2000.0
T_CRYST_K: float = 393.15
SIGMA_CRYST_K: float = 6.0


@dataclass(frozen=True, slots=True)
class CoolingSampleBatch:
    """Batch of symmetric 1D wall-cooling configurations."""

    s_mm: Float64Array
    alpha_m2_s: Float64Array
    h_w_m2k: Float64Array
    k_w_mk: Float64Array
    t_melt_c: Float64Array
    t_mould_c: Float64Array
    t_eject_c: Float64Array

    @property
    def size(self) -> int:
        return int(self.s_mm.shape[0])

    @property
    def s_m(self) -> Float64Array:
        return self.s_mm * 1e-3

    @property
    def biot(self) -> Float64Array:
        return (self.h_w_m2k * self.s_m) / self.k_w_mk

    @property
    def theta_eject(self) -> Float64Array:
        return (self.t_eject_c - self.t_mould_c) / (self.t_melt_c - self.t_mould_c)

    def raw_feature_matrix(self) -> Float64Array:
        return np.column_stack(
            [
                self.s_mm,
                self.alpha_m2_s,
                self.h_w_m2k,
                self.k_w_mk,
                self.t_melt_c,
                self.t_mould_c,
                self.t_eject_c,
            ]
        )

    def with_perturbed_mould(self, delta_mould_c: float) -> CoolingSampleBatch:
        return CoolingSampleBatch(
            s_mm=self.s_mm,
            alpha_m2_s=self.alpha_m2_s,
            h_w_m2k=self.h_w_m2k,
            k_w_mk=self.k_w_mk,
            t_melt_c=self.t_melt_c,
            t_mould_c=self.t_mould_c + delta_mould_c,
            t_eject_c=self.t_eject_c,
        )


def derive_cooling_pi_groups() -> dict[str, PiGroup]:
    """Derive exact rational Buckingham-Pi groups (`Fo`, `Bi`, `Theta_eject`) in SI."""
    quantities = (
        QuantitySpec("s", LENGTH, "Full wall thickness (m)"),
        QuantitySpec("alpha", LENGTH**2 / TIME, "Thermal diffusivity (m^2/s)"),
        QuantitySpec(
            "k",
            MASS * LENGTH / (TIME**3 * TEMPERATURE),
            "Thermal conductivity (W/(m*K))",
        ),
        QuantitySpec("dT_melt", TEMPERATURE, "Melt-to-mould span T_melt - T_mould (K)"),
        QuantitySpec("t_cool", TIME, "Cooling time to ejection (s)"),
        QuantitySpec(
            "h",
            MASS / (TIME**3 * TEMPERATURE),
            "Convective/contact heat transfer coefficient (W/(m^2*K))",
        ),
        QuantitySpec("dT_eject", TEMPERATURE, "Ejection-to-mould span T_eject - T_mould (K)"),
    )
    basis = buckingham_pi_basis(quantities)
    by_free: dict[str, PiGroup] = {}
    for group in basis:
        if "t_cool" in group.exponents:
            by_free["Fo"] = group
        elif "h" in group.exponents:
            by_free["Bi"] = group
        elif "dT_eject" in group.exponents:
            by_free["Theta_eject"] = group
    return by_free


def _bisect_monotone_increasing(
    fn: Any,
    lo: float,
    hi: float,
    iterations: int = 64,
) -> float:
    left, right = lo, hi
    for _ in range(iterations):
        mid = 0.5 * (left + right)
        if fn(mid) <= 0.0:
            left = mid
        else:
            right = mid
    return 0.5 * (left + right)


def robin_eigenvalues(biot_full: float, n_terms: int = 48) -> Float64Array:
    """Exact roots of ``lambda * tan(lambda) = Bi / 2`` for a symmetric slab of thickness ``s``."""
    if biot_full <= 0.0:
        msg = f"biot_full must be positive, got {biot_full}"
        raise ValueError(msg)
    bi_half = 0.5 * biot_full
    roots = np.empty(n_terms, dtype=np.float64)
    for idx in range(n_terms):
        sign = 1.0 if (idx % 2 == 0) else -1.0
        lo = idx * math.pi + 1e-14
        hi = idx * math.pi + 0.5 * math.pi - 1e-14

        def residual(lam: float, s: float = sign) -> float:
            return s * (lam * math.sin(lam) - bi_half * math.cos(lam))

        roots[idx] = _bisect_monotone_increasing(residual, lo, hi)
    return roots


def analytic_robin_profile(
    xi_half: Float64Array,
    fourier_full: float,
    biot_full: float,
    n_terms: int = 80,
) -> Float64Array:
    """Exact dimensionless temperature ``Theta(xi, Fo)`` across half-slab ``xi in [0, 1]``."""
    lam = robin_eigenvalues(biot_full, n_terms=n_terms)
    coef = 4.0 * np.sin(lam) / (2.0 * lam + np.sin(2.0 * lam))
    decay = np.exp(-4.0 * (lam * lam) * fourier_full)
    modes = np.cos(np.outer(lam, xi_half))
    result: Float64Array = ((coef * decay) @ modes).astype(np.float64)
    return result


def analytic_cooling_time(batch: CoolingSampleBatch, n_terms: int = 48) -> Float64Array:
    """Exact Robin Fourier-series cooling time (s) for zero-latent-heat walls."""
    out = np.empty(batch.size, dtype=np.float64)
    biots = batch.biot
    thetas = batch.theta_eject
    s_m = batch.s_m
    for idx in range(batch.size):
        lam = robin_eigenvalues(float(biots[idx]), n_terms=n_terms)
        coef = 4.0 * np.sin(lam) / (2.0 * lam + np.sin(2.0 * lam))
        target = float(thetas[idx])

        def neg_excess(
            fo: float, l_arr: Float64Array = lam, c_arr: Float64Array = coef, tgt: float = target
        ) -> float:
            mid_theta = float(np.sum(c_arr * np.exp(-4.0 * (l_arr * l_arr) * fo)))
            return tgt - mid_theta

        fo_cool = _bisect_monotone_increasing(neg_excess, 1e-4, 50.0)
        out[idx] = fo_cool * float(s_m[idx] ** 2) / float(batch.alpha_m2_s[idx])
    return out


def _solve_tridiagonal_batch(
    lower: Float64Array,
    diag: Float64Array,
    upper: Float64Array,
    rhs: Float64Array,
) -> Float64Array:
    """Vectorized Thomas algorithm for ``B`` independent tridiagonal systems of size ``N``."""
    b_sz, n = diag.shape
    c_star = np.empty((b_sz, n), dtype=np.float64)
    d_star = np.empty((b_sz, n), dtype=np.float64)

    c_star[:, 0] = upper[:, 0] / diag[:, 0]
    d_star[:, 0] = rhs[:, 0] / diag[:, 0]
    for col in range(1, n):
        denom = diag[:, col] - lower[:, col] * c_star[:, col - 1]
        c_star[:, col] = upper[:, col] / denom if col < n - 1 else 0.0
        d_star[:, col] = (rhs[:, col] - lower[:, col] * d_star[:, col - 1]) / denom

    sol = np.empty((b_sz, n), dtype=np.float64)
    sol[:, -1] = d_star[:, -1]
    for col in range(n - 2, -1, -1):
        sol[:, col] = d_star[:, col] - c_star[:, col] * sol[:, col + 1]
    return sol


def _norm_cdf_approx(z: Float64Array) -> Float64Array:
    """High-precision erf-based standard normal CDF without external scipy dependency."""
    vec_erf = np.vectorize(math.erf, otypes=[np.float64])
    res: Float64Array = (0.5 * (1.0 + vec_erf(z / math.sqrt(2.0)))).astype(np.float64)
    return res


def _volumetric_enthalpy(
    temp_k: Float64Array,
    rho_cp: Float64Array,
    latent_j_m3: Float64Array,
) -> Float64Array:
    z = (temp_k - T_CRYST_K) / SIGMA_CRYST_K
    return rho_cp * temp_k + latent_j_m3 * _norm_cdf_approx(z)


def _chord_heat_capacity(
    t0_k: Float64Array,
    t1_k: Float64Array,
    rho_cp: Float64Array,
    latent_j_m3: Float64Array,
) -> Float64Array:
    if float(np.max(latent_j_m3)) == 0.0:
        return np.broadcast_to(rho_cp, t0_k.shape).copy()
    dt = t1_k - t0_k
    small = np.abs(dt) < 1e-6
    safe_dt = np.where(small, 1.0, dt)
    chord = (
        _volumetric_enthalpy(t1_k, rho_cp, latent_j_m3)
        - _volumetric_enthalpy(t0_k, rho_cp, latent_j_m3)
    ) / safe_dt
    z = (t0_k - T_CRYST_K) / SIGMA_CRYST_K
    tangent = rho_cp + latent_j_m3 * np.exp(-0.5 * z * z) / (
        SIGMA_CRYST_K * math.sqrt(2.0 * math.pi)
    )
    return np.where(small, tangent, chord)


def _fvm_theta_step(
    temp_k: Float64Array,
    dt_s: Float64Array,
    half_m: Float64Array,
    k_w_mk: Float64Array,
    h_w_m2k: Float64Array,
    t_mould_k: Float64Array,
    rho_cp: Float64Array,
    latent_j_m3: Float64Array,
    theta_weight: float,
) -> tuple[Float64Array, Float64Array]:
    b_sz, n_nodes = temp_k.shape
    n_cells = n_nodes - 1
    dx = half_m / n_cells
    cond = (k_w_mk / dx)[:, None]
    weights = np.full(n_nodes, 1.0 / n_cells, dtype=np.float64)
    weights[0] = weights[-1] = 0.5 / n_cells
    vol_w = weights[None, :] * half_m[:, None]

    explicit = np.empty_like(temp_k)
    explicit[:, 0] = cond[:, 0] * (temp_k[:, 0] - temp_k[:, 1])
    explicit[:, 1:-1] = cond * (2.0 * temp_k[:, 1:-1] - temp_k[:, :-2] - temp_k[:, 2:])
    explicit[:, -1] = cond[:, 0] * (temp_k[:, -1] - temp_k[:, -2]) + h_w_m2k * (
        temp_k[:, -1] - t_mould_k
    )
    explicit *= 1.0 - theta_weight
    explicit[:, -1] -= theta_weight * h_w_m2k * t_mould_k

    k_diag = np.repeat(2.0 * cond, n_nodes, axis=1)
    k_diag[:, 0] = cond[:, 0]
    k_diag[:, -1] = cond[:, 0] + h_w_m2k
    upper = np.repeat(-theta_weight * cond, n_nodes, axis=1)
    upper[:, -1] = 0.0
    lower = np.repeat(-theta_weight * cond, n_nodes, axis=1)
    lower[:, 0] = 0.0

    rho_cp_col = rho_cp[:, None]
    lat_col = latent_j_m3[:, None]
    picard_iters = 8 if float(np.max(latent_j_m3)) > 0.0 else 1
    nxt = temp_k.copy()
    for it in range(picard_iters):
        cap = (
            _chord_heat_capacity(temp_k, temp_k, rho_cp_col, lat_col)
            if it == 0
            else _chord_heat_capacity(temp_k, nxt, rho_cp_col, lat_col)
        )
        mass_over_dt = vol_w * cap / dt_s[:, None]
        diag = mass_over_dt + theta_weight * k_diag
        rhs = mass_over_dt * temp_k - explicit
        prev = nxt
        nxt = _solve_tridiagonal_batch(lower, diag, upper, rhs)
        if b_sz > 0 and it > 0 and float(np.max(np.abs(nxt - prev))) < 1e-8:
            break

    face_temp = theta_weight * nxt[:, -1] + (1.0 - theta_weight) * temp_k[:, -1]
    flux_j_m2 = h_w_m2k * (face_temp - t_mould_k) * dt_s
    return nxt, flux_j_m2


@dataclass(frozen=True, slots=True)
class FvmCoolingResult:
    """Output of the 1D finite-volume cooling/solidification solver."""

    t_cool_s: Float64Array
    final_profile_c: Float64Array
    relative_energy_residual: Float64Array


def solve_fvm_cooling(
    batch: CoolingSampleBatch,
    n_cells: int = 32,
    dfo_half: float = 0.005,
    latent_kj_kg: float = 0.0,
) -> FvmCoolingResult:
    """March symmetric 1D wall cooling until mid-plane reaches ``t_eject_c``."""
    half_m = 0.5 * batch.s_m
    rho_cp = batch.k_w_mk / batch.alpha_m2_s
    latent_j_m3 = np.full(batch.size, latent_kj_kg * 1e3 * RHO_POLYMER, dtype=np.float64)

    t_melt_k = batch.t_melt_c + 273.15
    t_mould_k = batch.t_mould_c + 273.15
    t_eject_k = batch.t_eject_c + 273.15

    dt_s = dfo_half * (half_m * half_m) / batch.alpha_m2_s
    temp = np.repeat(t_melt_k[:, None], n_cells + 1, axis=1)
    t_cool = np.full(batch.size, np.nan, dtype=np.float64)
    final_prof = temp.copy()
    cum_flux = np.zeros(batch.size, dtype=np.float64)
    final_flux = np.zeros(batch.size, dtype=np.float64)
    done_mask = np.zeros(batch.size, dtype=np.bool_)

    max_steps = math.ceil(80.0 / dfo_half)
    for step_idx in range(max_steps):
        theta_w = 1.0 if step_idx < 4 else 0.5
        nxt, flux = _fvm_theta_step(
            temp, dt_s, half_m, batch.k_w_mk, batch.h_w_m2k, t_mould_k, rho_cp, latent_j_m3, theta_w
        )
        cum_flux += flux
        newly_done = (~done_mask) & (nxt[:, 0] <= t_eject_k)
        if np.any(newly_done):
            frac = (temp[newly_done, 0] - t_eject_k[newly_done]) / (
                temp[newly_done, 0] - nxt[newly_done, 0]
            )
            t_cool[newly_done] = (step_idx + frac) * dt_s[newly_done]
            final_prof[newly_done] = nxt[newly_done]
            final_flux[newly_done] = cum_flux[newly_done]
            done_mask |= newly_done
            if bool(np.all(done_mask)):
                break
        temp = nxt

    if not bool(np.all(done_mask)):
        msg = "One or more cooling cases did not reach ejection temperature within Fo_half=80"
        raise RuntimeError(msg)

    weights = np.full(n_cells + 1, 1.0 / n_cells, dtype=np.float64)
    weights[0] = weights[-1] = 0.5 / n_cells
    h_init = half_m * np.sum(
        weights[None, :]
        * _volumetric_enthalpy(t_melt_k[:, None], rho_cp[:, None], latent_j_m3[:, None]),
        axis=1,
    )
    h_end = half_m * np.sum(
        weights[None, :] * _volumetric_enthalpy(final_prof, rho_cp[:, None], latent_j_m3[:, None]),
        axis=1,
    )
    removable = half_m * (
        _volumetric_enthalpy(t_melt_k, rho_cp, latent_j_m3)
        - _volumetric_enthalpy(t_mould_k, rho_cp, latent_j_m3)
    )
    rel_energy_err = np.abs((h_init - h_end) - final_flux) / removable
    return FvmCoolingResult(
        t_cool_s=t_cool,
        final_profile_c=final_prof - 273.15,
        relative_energy_residual=rel_energy_err,
    )


def sample_cooling_batches(
    n_train: int = 320,
    n_id_test: int = 120,
    n_ood_thick: int = 120,
    seed: int = 17,
) -> tuple[CoolingSampleBatch, CoolingSampleBatch, CoolingSampleBatch]:
    """Generate thin-wall training/test splits (`[1, 3] mm`) and thick-wall OOD (`[5, 8] mm`)."""
    rng = np.random.default_rng(seed)

    def draw(count: int, s_lo: float, s_hi: float) -> CoolingSampleBatch:
        return CoolingSampleBatch(
            s_mm=rng.uniform(s_lo, s_hi, size=count),
            alpha_m2_s=rng.uniform(0.8e-7, 1.4e-7, size=count),
            h_w_m2k=rng.uniform(800.0, 4000.0, size=count),
            k_w_mk=rng.uniform(0.16, 0.34, size=count),
            t_melt_c=rng.uniform(210.0, 260.0, size=count),
            t_mould_c=rng.uniform(25.0, 60.0, size=count),
            t_eject_c=rng.uniform(90.0, 110.0, size=count),
        )

    return (
        draw(n_train, 1.0, 3.0),
        draw(n_id_test, 1.0, 3.0),
        draw(n_ood_thick, 5.0, 8.0),
    )


@dataclass(frozen=True, slots=True)
class RawDimensionalModel:
    """Ridge-fitted MLP feature surrogate operating directly on 7 dimensional inputs."""

    x_mean: Float64Array
    x_std: Float64Array
    w_hidden: Float64Array
    b_hidden: Float64Array
    w_out: Float64Array
    b_out: float
    quantized_activations: bool = False

    def predict_t_cool(self, batch: CoolingSampleBatch) -> Float64Array:
        z = (batch.raw_feature_matrix() - self.x_mean) / self.x_std
        hidden = np.tanh(z @ self.w_hidden + self.b_hidden)
        if self.quantized_activations:
            z_q = _symmetric_quantize_dequantize_int8(z)
            h_q = np.round(hidden * 127.0) / 127.0
            features = np.hstack([z_q, h_q])
        else:
            features = np.hstack([z, hidden])
        log_t = features @ self.w_out + self.b_out
        return np.exp(log_t).astype(np.float64)


@dataclass(frozen=True, slots=True)
class BuckinghamPiModel:
    """Dimensionless Buckingham-Pi surrogate predicting ``log(Fo)`` from Pi groups."""

    pi_groups: dict[str, PiGroup]
    feat_mean: Float64Array
    feat_std: Float64Array
    w_hidden: Float64Array
    b_hidden: Float64Array
    w_out: Float64Array
    b_out: float
    quantized_activations: bool = False

    def _dimensionless_features(self, batch: CoolingSampleBatch) -> Float64Array:
        bi = np.empty(batch.size, dtype=np.float64)
        theta = np.empty(batch.size, dtype=np.float64)
        s_m = batch.s_m
        for idx in range(batch.size):
            vals = {
                "s": float(s_m[idx]),
                "alpha": float(batch.alpha_m2_s[idx]),
                "k": float(batch.k_w_mk[idx]),
                "h": float(batch.h_w_m2k[idx]),
                "dT_melt": float(batch.t_melt_c[idx] - batch.t_mould_c[idx]),
                "dT_eject": float(batch.t_eject_c[idx] - batch.t_mould_c[idx]),
                "t_cool": 1.0,
            }
            bi[idx] = self.pi_groups["Bi"].evaluate(vals)
            theta[idx] = self.pi_groups["Theta_eject"].evaluate(vals)
        log_bi = np.log(bi)
        log_theta = np.log(theta)
        robin_sat = 1.0 / (1.0 + 2.0 * np.exp(-log_bi))
        log_comp = np.log(1.0 - np.exp(log_theta))
        return np.column_stack(
            [
                log_bi,
                log_theta,
                robin_sat,
                robin_sat * robin_sat,
                log_comp,
                robin_sat * log_theta,
            ]
        )

    def predict_t_cool(self, batch: CoolingSampleBatch) -> Float64Array:
        raw_pi = self._dimensionless_features(batch)
        z = (raw_pi - self.feat_mean) / self.feat_std
        hidden = np.tanh(z @ self.w_hidden + self.b_hidden)
        if self.quantized_activations:
            h_q = np.round(hidden * 127.0) / 127.0
            features = np.hstack([z, h_q])
        else:
            features = np.hstack([z, hidden])
        log_fo = features @ self.w_out + self.b_out
        fo_pred = np.exp(log_fo)
        return (fo_pred * (batch.s_m**2) / batch.alpha_m2_s).astype(np.float64)


def _fit_ridge_mlp(
    x_raw: Float64Array,
    y_target: Float64Array,
    n_hidden: int,
    ridge_lambda: float,
    seed: int,
) -> tuple[Float64Array, Float64Array, Float64Array, Float64Array, Float64Array, float]:
    rng = np.random.default_rng(seed)
    x_mean = np.mean(x_raw, axis=0)
    x_std = np.std(x_raw, axis=0) + 1e-12
    z = (x_raw - x_mean) / x_std
    w_hid = rng.normal(0.0, 0.75 / math.sqrt(x_raw.shape[1]), size=(x_raw.shape[1], n_hidden))
    b_hid = rng.uniform(-1.2, 1.2, size=(n_hidden,))
    hidden = np.tanh(z @ w_hid + b_hid)
    design = np.hstack([z, hidden])
    y_mean = float(np.mean(y_target))
    gram = design.T @ design + ridge_lambda * np.eye(design.shape[1], dtype=np.float64)
    w_out = np.linalg.solve(gram, design.T @ (y_target - y_mean))
    return x_mean, x_std, w_hid, b_hid, w_out, y_mean


def fit_raw_dimensional_model(
    train_batch: CoolingSampleBatch,
    t_cool_train: Float64Array,
    n_hidden: int = 96,
    ridge_lambda: float = 1e-4,
    seed: int = 101,
) -> RawDimensionalModel:
    """Fit ``raw_dimensional_model`` predicting ``log(t_cool)`` from raw dimensional inputs."""
    x_mean, x_std, w_hid, b_hid, w_out, b_out = _fit_ridge_mlp(
        train_batch.raw_feature_matrix(),
        np.log(t_cool_train),
        n_hidden=n_hidden,
        ridge_lambda=ridge_lambda,
        seed=seed,
    )
    return RawDimensionalModel(
        x_mean=x_mean,
        x_std=x_std,
        w_hidden=w_hid,
        b_hidden=b_hid,
        w_out=w_out,
        b_out=b_out,
    )


def fit_buckingham_pi_model(
    train_batch: CoolingSampleBatch,
    t_cool_train: Float64Array,
    n_hidden: int = 32,
    ridge_lambda: float = 1e-6,
    seed: int = 202,
) -> BuckinghamPiModel:
    """Fit ``buckingham_pi_model`` predicting ``log(Fo)`` from Buckingham-Pi invariants."""
    pi_groups = derive_cooling_pi_groups()
    proto = BuckinghamPiModel(
        pi_groups=pi_groups,
        feat_mean=np.zeros(6, dtype=np.float64),
        feat_std=np.ones(6, dtype=np.float64),
        w_hidden=np.zeros((6, 1), dtype=np.float64),
        b_hidden=np.zeros(1, dtype=np.float64),
        w_out=np.zeros(7, dtype=np.float64),
        b_out=0.0,
    )
    x_pi = proto._dimensionless_features(train_batch)
    fo_train = np.empty(train_batch.size, dtype=np.float64)
    s_m = train_batch.s_m
    for idx in range(train_batch.size):
        fo_train[idx] = pi_groups["Fo"].evaluate(
            {
                "s": float(s_m[idx]),
                "alpha": float(train_batch.alpha_m2_s[idx]),
                "t_cool": float(t_cool_train[idx]),
            }
        )
    f_mean, f_std, w_hid, b_hid, w_out, b_out = _fit_ridge_mlp(
        x_pi,
        np.log(fo_train),
        n_hidden=n_hidden,
        ridge_lambda=ridge_lambda,
        seed=seed,
    )
    return BuckinghamPiModel(
        pi_groups=pi_groups,
        feat_mean=f_mean,
        feat_std=f_std,
        w_hidden=w_hid,
        b_hidden=b_hid,
        w_out=w_out,
        b_out=b_out,
    )


def _symmetric_quantize_dequantize_int8(tensor: Float64Array) -> Float64Array:
    max_abs = float(np.max(np.abs(tensor)))
    if max_abs == 0.0:
        return tensor.copy()
    scale = max_abs / 127.0
    q_int8 = np.clip(np.round(tensor / scale), -127.0, 127.0)
    return (q_int8 * scale).astype(np.float64)


def quantize_int8(
    model: RawDimensionalModel | BuckinghamPiModel,
) -> RawDimensionalModel | BuckinghamPiModel:
    """Simulate symmetric per-tensor ``int8`` weight and activation quantization."""
    if isinstance(model, RawDimensionalModel):
        return RawDimensionalModel(
            x_mean=model.x_mean,
            x_std=model.x_std,
            w_hidden=_symmetric_quantize_dequantize_int8(model.w_hidden),
            b_hidden=_symmetric_quantize_dequantize_int8(model.b_hidden),
            w_out=_symmetric_quantize_dequantize_int8(model.w_out),
            b_out=model.b_out,
            quantized_activations=True,
        )
    return BuckinghamPiModel(
        pi_groups=model.pi_groups,
        feat_mean=model.feat_mean,
        feat_std=model.feat_std,
        w_hidden=_symmetric_quantize_dequantize_int8(model.w_hidden),
        b_hidden=_symmetric_quantize_dequantize_int8(model.b_hidden),
        w_out=_symmetric_quantize_dequantize_int8(model.w_out),
        b_out=model.b_out,
        quantized_activations=True,
    )


def mape_percent(pred: Float64Array, target: Float64Array) -> float:
    """Mean Absolute Percentage Error in `[0, 100+]` percent."""
    return float(np.mean(np.abs(pred - target) / target) * 100.0)


def count_monotone_cooling_violations(
    model: RawDimensionalModel | BuckinghamPiModel,
    batch: CoolingSampleBatch,
    delta_mould_c: float = 0.5,
) -> tuple[int, int]:
    """Audit violations of the parabolic comparison invariant ``d t_cool / d T_mould > 0``.

    Returns ``(non_positive_slope_violations, strict_negative_slope_violations)``.
    """
    base_pred = model.predict_t_cool(batch)
    warmer_pred = model.predict_t_cool(batch.with_perturbed_mould(delta_mould_c))
    diff = warmer_pred - base_pred
    return int(np.sum(diff <= 0.0)), int(np.sum(diff < 0.0))


@dataclass(frozen=True, slots=True)
class ThermalScalingReport:
    """Complete solver verification, OOD scaling, and int8 monotonicity audit."""

    pi_monomials: dict[str, str]
    fvm_vs_robin_analytic_mape_pct: float
    fvm_vs_robin_analytic_max_rel_err_pct: float
    fvm_convergence_order_16_to_32: float
    fvm_solidification_max_energy_residual: float
    thin_wall_id_raw_mape_pct: float
    thin_wall_id_buckingham_mape_pct: float
    thick_wall_ood_raw_mape_pct: float
    thick_wall_ood_buckingham_mape_pct: float
    raw_fp64_monotone_violations: int
    raw_int8_monotone_violations: int
    raw_int8_strict_reversal_violations: int
    buckingham_int8_monotone_violations: int
    test_cases_audited: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def run_thermal_scaling_suite() -> ThermalScalingReport:
    """Execute the 1D heat/solidification verification and Buckingham-Pi OOD benchmark."""
    train_b, id_b, ood_b = sample_cooling_batches()
    pi_groups = derive_cooling_pi_groups()

    verify_sub = CoolingSampleBatch(
        s_mm=id_b.s_mm[:32],
        alpha_m2_s=id_b.alpha_m2_s[:32],
        h_w_m2k=id_b.h_w_m2k[:32],
        k_w_mk=id_b.k_w_mk[:32],
        t_melt_c=id_b.t_melt_c[:32],
        t_mould_c=id_b.t_mould_c[:32],
        t_eject_c=id_b.t_eject_c[:32],
    )
    exact_sub = analytic_cooling_time(verify_sub)
    fvm_16 = solve_fvm_cooling(verify_sub, n_cells=16, dfo_half=0.010)
    fvm_32 = solve_fvm_cooling(verify_sub, n_cells=32, dfo_half=0.005)
    err_16 = float(np.max(np.abs(fvm_16.t_cool_s - exact_sub) / exact_sub))
    err_32 = float(np.max(np.abs(fvm_32.t_cool_s - exact_sub) / exact_sub))
    conv_order = math.log2(err_16 / err_32)

    solid_res = solve_fvm_cooling(verify_sub, n_cells=32, dfo_half=0.005, latent_kj_kg=50.0)
    max_energy_resid = float(np.max(solid_res.relative_energy_residual))

    t_train = solve_fvm_cooling(train_b, n_cells=32, dfo_half=0.005).t_cool_s
    t_id = solve_fvm_cooling(id_b, n_cells=32, dfo_half=0.005).t_cool_s
    t_ood = solve_fvm_cooling(ood_b, n_cells=32, dfo_half=0.005).t_cool_s

    raw_model = fit_raw_dimensional_model(train_b, t_train)
    pi_model = fit_buckingham_pi_model(train_b, t_train)

    raw_int8 = quantize_int8(raw_model)
    pi_int8 = quantize_int8(pi_model)

    raw_fp64_viol, _ = count_monotone_cooling_violations(raw_model, id_b)
    raw_int8_viol, raw_int8_strict = count_monotone_cooling_violations(raw_int8, id_b)
    pi_int8_viol, _ = count_monotone_cooling_violations(pi_int8, id_b)

    return ThermalScalingReport(
        pi_monomials={k: g.format_monomial() for k, g in pi_groups.items()},
        fvm_vs_robin_analytic_mape_pct=mape_percent(fvm_32.t_cool_s, exact_sub),
        fvm_vs_robin_analytic_max_rel_err_pct=err_32 * 100.0,
        fvm_convergence_order_16_to_32=conv_order,
        fvm_solidification_max_energy_residual=max_energy_resid,
        thin_wall_id_raw_mape_pct=mape_percent(raw_model.predict_t_cool(id_b), t_id),
        thin_wall_id_buckingham_mape_pct=mape_percent(pi_model.predict_t_cool(id_b), t_id),
        thick_wall_ood_raw_mape_pct=mape_percent(raw_model.predict_t_cool(ood_b), t_ood),
        thick_wall_ood_buckingham_mape_pct=mape_percent(pi_model.predict_t_cool(ood_b), t_ood),
        raw_fp64_monotone_violations=raw_fp64_viol,
        raw_int8_monotone_violations=raw_int8_viol,
        raw_int8_strict_reversal_violations=raw_int8_strict,
        buckingham_int8_monotone_violations=pi_int8_viol,
        test_cases_audited=id_b.size,
    )
