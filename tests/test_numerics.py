# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0

"""Verification suite for :mod:`finitum_numerics` and ``results/numerics_physics.json``."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from finitum_numerics import (
    CMB_ANISOTROPY_REGIME,
    EARTH_ROOM_REGIME,
    CoolingSampleBatch,
    GateOp,
    OpticalGrid,
    analytic_cooling_time,
    analytic_robin_profile,
    build_coronagraph_problem,
    cancel_commuting_involutions,
    circuit_unitary,
    coronagraph_loss_and_grad,
    count_monotone_cooling_violations,
    derive_cooling_pi_groups,
    evaluate_prospective_battery_suite,
    exact_paraxial_gaussian,
    fit_buckingham_pi_model,
    fit_raw_dimensional_model,
    forecast_theil_sen_recent,
    gate_unitary,
    gates_commute,
    gaussian_pupil,
    load_nasa_pcoe_cells,
    optical_energy,
    propagate_asm,
    propagate_asm_adjoint,
    quantize_int8,
    quantize_pack_int4_numpy,
    quantize_phase_mask,
    reference_int4_gemv_fp64,
    robin_eigenvalues,
    run_implicit_cg_comparison,
    run_precision_dynamics_suite,
    run_thermal_scaling_suite,
    run_wave_optics_suite,
    sample_cooling_batches,
    solve_fvm_cooling,
    unpack_dequantize_int4_numpy,
    verify_numerics_artifact,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_PATH = REPO_ROOT / "results" / "numerics_physics.json"


def test_precision_dynamics_fourier_and_conservation() -> None:
    suite = run_precision_dynamics_suite()
    for regime_name in (EARTH_ROOM_REGIME.name, CMB_ANISOTROPY_REGIME.name):
        rep = suite[regime_name]
        assert rep.advection_diffusion["reference_fp64"].rel_l2_error_vs_fourier < 1e-10
        assert rep.damped_wave["reference_fp64"].rel_l2_error_vs_fourier < 1e-9
        assert rep.implicit_cg["reference_fp64"].rel_l2_error_vs_fourier < 1e-6
        assert rep.advection_diffusion["reference_fp64"].mean_drift_k < 1e-12
        assert rep.damped_wave["reference_fp64"].mean_drift_k < 1e-12
        assert rep.implicit_cg["reference_fp64"].mean_drift_k < 1e-12


def test_precision_dynamics_stagnation_and_sub_ppm_recovery() -> None:
    suite = run_precision_dynamics_suite()
    for regime_name in (EARTH_ROOM_REGIME.name, CMB_ANISOTROPY_REGIME.name):
        rep = suite[regime_name]
        assert rep.ieee754_erased_bits_per_step >= 24
        assert rep.landauer_zeptojoules_per_erased_op_at_300k > 50.0
        for op_name in ("advection_diffusion", "damped_wave", "implicit_cg"):
            metrics_map = getattr(rep, op_name)
            naive = metrics_map["naive_fp32"]
            shifted = metrics_map["shifted_fp32"]
            defect = metrics_map["defect_correction"]
            assert naive.rel_l2_error_vs_fp64 > 0.02
            assert naive.stagnated_fraction > 0.15
            assert shifted.rel_l2_error_vs_fp64 < 1e-6
            assert defect.rel_l2_error_vs_fp64 < 1e-6
            assert defect.rel_l2_error_vs_fourier < 1e-6

    two_sweep = run_implicit_cg_comparison(CMB_ANISOTROPY_REGIME, defect_sweeps=2)
    assert two_sweep["defect_correction"].rel_l2_error_vs_fourier < 1e-10


def test_thermal_fvm_robin_analytical_and_solidification_energy() -> None:
    biot = 6.4
    lam = robin_eigenvalues(biot, n_terms=24)
    residual = lam * np.tan(lam) - 0.5 * biot
    assert float(np.max(np.abs(residual))) < 1e-12

    xi = np.linspace(0.0, 1.0, 201)
    prof = analytic_robin_profile(xi, fourier_full=0.12, biot_full=biot)
    dtheta_dxi_face = (prof[-1] - prof[-2]) / (xi[-1] - xi[-2])
    assert abs(-dtheta_dxi_face - 0.5 * biot * prof[-1]) < 5e-3

    rep = run_thermal_scaling_suite()
    assert rep.fvm_vs_robin_analytic_mape_pct < 0.05
    assert rep.fvm_convergence_order_16_to_32 > 1.85
    assert rep.fvm_solidification_max_energy_residual < 1e-6


def test_buckingham_pi_ood_generalization_and_int8_monotonicity() -> None:
    pi_groups = derive_cooling_pi_groups()
    assert set(pi_groups) == {"Fo", "Bi", "Theta_eject"}
    assert pi_groups["Fo"].exponents == {"alpha": 1, "t_cool": 1, "s": -2}
    assert pi_groups["Bi"].exponents == {"s": 1, "h": 1, "k": -1}

    thin_pair = CoolingSampleBatch(
        s_mm=np.array([2.0, 4.0]),
        alpha_m2_s=np.array([1.0e-7, 1.0e-7]),
        h_w_m2k=np.array([2000.0, 1000.0]),
        k_w_mk=np.array([0.25, 0.25]),
        t_melt_c=np.array([240.0, 240.0]),
        t_mould_c=np.array([40.0, 40.0]),
        t_eject_c=np.array([100.0, 100.0]),
    )
    t_exact = analytic_cooling_time(thin_pair)
    assert abs((t_exact[1] / t_exact[0]) - 4.0) < 1e-12

    train_b, id_b, _ = sample_cooling_batches(n_train=160, n_id_test=60, n_ood_thick=40, seed=17)
    t_train = solve_fvm_cooling(train_b).t_cool_s
    pi_model = fit_buckingham_pi_model(train_b, t_train)
    t_pred_pair = pi_model.predict_t_cool(thin_pair)
    assert abs((t_pred_pair[1] / t_pred_pair[0]) - 4.0) < 1e-12

    raw_model = fit_raw_dimensional_model(train_b, t_train)
    raw_q = quantize_int8(raw_model)
    pi_q = quantize_int8(pi_model)
    raw_viol, raw_strict = count_monotone_cooling_violations(raw_q, id_b)
    pi_viol, _ = count_monotone_cooling_violations(pi_q, id_b)
    assert raw_viol > 0
    assert raw_strict > 0
    assert pi_viol == 0

    rep = run_thermal_scaling_suite()
    assert rep.thick_wall_ood_raw_mape_pct > 15.0
    assert rep.thick_wall_ood_buckingham_mape_pct < 1.0
    assert rep.raw_int8_monotone_violations > 0
    assert rep.buckingham_int8_monotone_violations == 0


def test_wave_optics_energy_unitarity_and_paraxial_limit() -> None:
    grid = OpticalGrid(num_pixels=96, dx_m=12e-6, wavelength_m=633e-9)
    waist_m = 120e-6
    z_rayleigh = math.pi * waist_m * waist_m / grid.wavelength_m
    u0 = gaussian_pupil(grid, waist_m)
    u_z = propagate_asm(u0, grid, z_rayleigh)
    u_back = propagate_asm(u_z, grid, -z_rayleigh)
    u_parax = exact_paraxial_gaussian(grid, waist_m, z_rayleigh)

    assert abs(optical_energy(u_z) - optical_energy(u0)) < 1e-13
    assert float(np.linalg.norm(u_back - u0) / np.linalg.norm(u0)) < 1e-13
    assert float(np.linalg.norm(u_z - u_parax) / np.linalg.norm(u_parax)) < 1e-4

    rng = np.random.default_rng(5)
    v_field = rng.standard_normal(u0.shape) + 1j * rng.standard_normal(u0.shape)
    lhs = complex(np.vdot(v_field, propagate_asm(u0, grid, z_rayleigh)))
    rhs = complex(np.vdot(propagate_asm_adjoint(v_field, grid, z_rayleigh), u0))
    assert abs(lhs - rhs) / abs(lhs) < 1e-13


def test_wave_optics_adjoint_gradient_and_finite_bit_coronagraph() -> None:
    prob = build_coronagraph_problem()
    phi = np.zeros_like(prob.pupil_amplitude) + 0.3
    _, grad = coronagraph_loss_and_grad(phi, prob)
    eps = 1e-6
    pert = np.zeros_like(phi)
    pert[30, 34] = eps
    lp, _ = coronagraph_loss_and_grad(phi + pert, prob)
    lm, _ = coronagraph_loss_and_grad(phi - pert, prob)
    fd_grad = (lp - lm) / (2.0 * eps)
    assert abs(fd_grad - float(grad[30, 34])) < 1e-7

    with pytest.raises(ValueError, match="bits must lie"):
        quantize_phase_mask(phi, 0)

    rep = run_wave_optics_suite()
    assert rep.free_space_energy_rel_error < 1e-13
    assert rep.finite_diff_gradient_rel_error < 1e-7
    ev = rep.evaluations
    assert ev["continuous_64bit"].dark_hole_suppression_db > 20.0
    assert (
        ev["continuous_64bit"].ring_rms_shape_error
        < ev["litho_4bit"].ring_rms_shape_error
        < ev["litho_2bit"].ring_rms_shape_error
        < ev["unmodulated_pupil"].ring_rms_shape_error
    )
    for item in ev.values():
        assert item.energy_conservation_rel_error < 1e-13


def test_prospective_survival_free_battery_forecasting() -> None:
    cells = load_nasa_pcoe_cells()
    expected_eol = {"B0005": 101, "B0006": 61, "B0007": 124, "B0018": 75}
    for cid, eol in expected_eol.items():
        assert cells[cid].measured_end_of_life == eol
        f_ts = forecast_theil_sen_recent(cells[cid].capacity_ah, 50, cells[cid].threshold_ah, eol)
        assert f_ts.slope_ci_low <= f_ts.slope_ah_per_cycle <= f_ts.slope_ci_high

    suite = evaluate_prospective_battery_suite()
    by_cp = {row["known_cycles"]: row for row in suite["prospective_checkpoints"]}
    assert by_cp[50]["active_cells"] == ["B0005", "B0006", "B0007", "B0018"]
    assert by_cp[75]["active_cells"] == ["B0005", "B0007"]
    assert by_cp[50]["theil_sen_mae_cycles"] < 15.0
    assert by_cp[50]["whole_history_ols_mae_cycles"] > 45.0


def test_commuting_involution_gate_cancellation_unitary_equivalence() -> None:
    single_3q = [
        GateOp("X", (0,)),
        GateOp("Y", (1,)),
        GateOp("Z", (2,)),
        GateOp("H", (0,)),
        GateOp("CX", (0, 1)),
        GateOp("CZ", (1, 2)),
        GateOp("SWAP", (0, 2)),
        GateOp("CCX", (0, 1, 2)),
        GateOp("CCZ", (0, 1, 2)),
    ]
    eye8 = np.eye(8, dtype=np.complex128)
    for g in single_3q:
        u = gate_unitary(g, 3)
        assert np.allclose(u, u.conj().T, atol=1e-14)
        assert np.allclose(u @ u, eye8, atol=1e-14)

    for idx_a, ga in enumerate(single_3q):
        for gb in single_3q[idx_a:]:
            if gates_commute(ga, gb):
                ua = gate_unitary(ga, 3)
                ub = gate_unitary(gb, 3)
                assert np.allclose(ua @ ub, ub @ ua, atol=1e-14)

    rng = np.random.default_rng(99)
    pool = [*single_3q, GateOp("CZ", (2, 1)), GateOp("SWAP", (2, 0)), GateOp("CCX", (1, 0, 2))]
    for _ in range(25):
        half = [pool[int(i)] for i in rng.integers(0, len(pool), size=14)]
        circ = half + list(reversed(half))
        reduced = cancel_commuting_involutions(circ)
        assert len(reduced) == 0
        assert np.allclose(circuit_unitary(circ, 3), circuit_unitary(reduced, 3), atol=1e-12)

    mixed = [
        GateOp("H", (0,)),
        GateOp("CX", (0, 1)),
        GateOp("Z", (0,)),
        GateOp("CX", (0, 2)),
        GateOp("CX", (0, 1)),
        GateOp("Z", (0,)),
    ]
    red_mixed = cancel_commuting_involutions(mixed)
    assert len(red_mixed) == 2
    assert np.allclose(circuit_unitary(mixed, 3), circuit_unitary(red_mixed, 3), atol=1e-12)


def test_int4_quantization_bijectivity_and_provenance_artifact() -> None:
    rng = np.random.default_rng(2026)
    w_fp16 = rng.normal(0.0, 0.05, size=(64, 256)).astype(np.float16)
    x_fp16 = rng.standard_normal((4, 256)).astype(np.float16)
    packed, scales, q_u8 = quantize_pack_int4_numpy(w_fp16, group_size=128)
    w_deq = unpack_dequantize_int4_numpy(packed, scales, group_size=128)

    s_f32 = scales.astype(np.float32).reshape(64, 2, 1)
    expected_deq = ((q_u8.astype(np.float32) - 8.0).reshape(64, 2, 128) * s_f32).reshape(64, 256)
    assert np.array_equal(w_deq, expected_deq)

    y_ref = reference_int4_gemv_fp64(x_fp16, packed, scales, group_size=128)
    y_f32 = x_fp16.astype(np.float32) @ w_deq.T
    assert float(np.linalg.norm(y_f32 - y_ref) / np.linalg.norm(y_ref)) < 1e-6

    assert ARTIFACT_PATH.is_file()
    assert verify_numerics_artifact(ARTIFACT_PATH)
    doc = json.loads(ARTIFACT_PATH.read_text(encoding="utf-8"))
    cuda_sec = doc["payload"]["cuda_rtx_benchmarks"]
    assert cuda_sec["cuda_available"] is True
    assert "RTX 3050" in cuda_sec["device"]["name"]
    assert cuda_sec["device"]["compute_capability"] == "sm_86"
    assert cuda_sec["stencil_fp32_vs_fp64"]["fp32_speedup_over_fp64"] > 1.5
    assert (
        cuda_sec["implicit_cg_mixed_precision"]["modes"]["defect_correction"][
            "rel_l2_error_vs_fourier"
        ]
        < 1e-6
    )
    assert (
        cuda_sec["int4_vs_fp16_gemv_roofline"][0]["int4_fused_tinygemm"]["speedup_over_fp16_mm"]
        > 1.2
    )
