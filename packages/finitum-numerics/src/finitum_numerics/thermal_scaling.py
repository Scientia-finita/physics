# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Dimensionless Buckingham-Pi surrogates, OOD wall scaling, and int8 Second-Law audits."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from finitum_numerics.thermal_fvm import (
    CP_POLYMER,
    RHO_POLYMER,
    SIGMA_CRYST_K,
    T_CRYST_K,
    CoolingSampleBatch,
    Float64Array,
    FvmCoolingResult,
    analytic_cooling_time,
    analytic_robin_profile,
    derive_cooling_pi_groups,
    robin_eigenvalues,
    sample_cooling_batches,
    solve_fvm_cooling,
)

if TYPE_CHECKING:
    from finitum_core.units import PiGroup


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


__all__ = [
    "CP_POLYMER",
    "RHO_POLYMER",
    "SIGMA_CRYST_K",
    "T_CRYST_K",
    "BuckinghamPiModel",
    "CoolingSampleBatch",
    "Float64Array",
    "FvmCoolingResult",
    "RawDimensionalModel",
    "ThermalScalingReport",
    "analytic_cooling_time",
    "analytic_robin_profile",
    "count_monotone_cooling_violations",
    "derive_cooling_pi_groups",
    "fit_buckingham_pi_model",
    "fit_raw_dimensional_model",
    "mape_percent",
    "quantize_int8",
    "robin_eigenvalues",
    "run_thermal_scaling_suite",
    "sample_cooling_batches",
    "solve_fvm_cooling",
]
