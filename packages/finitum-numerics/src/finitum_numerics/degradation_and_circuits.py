# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0

"""Prospective survival-free Li-ion fade forecasting and commuting gate cancellation.

Combines nonparametric Sen-Kendall median-slope capacity-fade forecasting on measured
NASA PCoE cells (`B0005`, `B0006`, `B0007`, `B0018`) without hindsight conditioning
on end-of-life, alongside commutation-aware involutive quantum/reversible circuit
reduction verified for exact `complex128` unitary equivalence.
"""

from __future__ import annotations

import heapq
import math
from collections import defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass
from statistics import median
from typing import Any

import numpy as np
from numpy.typing import NDArray

from finitum_numerics._nasa_pcoe_data import NASA_PCOE_CAPACITIES_AH

Complex128Array = NDArray[np.complex128]

FLAT_SLOPE_AH_PER_CYCLE: float = 1e-9
END_OF_LIFE_CAPACITY_RATIO: float = 0.80
PROSPECTIVE_CHECKPOINTS: tuple[int, ...] = (30, 40, 50, 60, 75, 90)

_GATE_ARITY: dict[str, int] = {
    "X": 1,
    "Y": 1,
    "Z": 1,
    "H": 1,
    "CX": 2,
    "CZ": 2,
    "SWAP": 2,
    "CCX": 3,
    "CCZ": 3,
}


@dataclass(frozen=True, slots=True)
class BatteryCellCurve:
    """Measured constant-current discharge trajectory of a single Li-ion cell."""

    cell_id: str
    capacity_ah: tuple[float, ...]

    @property
    def initial_capacity_ah(self) -> float:
        return self.capacity_ah[0]

    @property
    def threshold_ah(self) -> float:
        return round(END_OF_LIFE_CAPACITY_RATIO * self.capacity_ah[0], 5)

    @property
    def measured_end_of_life(self) -> int | None:
        thresh = self.threshold_ah
        for cycle_num, cap in enumerate(self.capacity_ah, start=1):
            if cap <= thresh:
                return cycle_num
        return None


def load_nasa_pcoe_cells() -> dict[str, BatteryCellCurve]:
    """Load embedded NASA PCoE room-temperature aging curves (`B0005`..`B0018`)."""
    return {
        cell_id: BatteryCellCurve(cell_id=cell_id, capacity_ah=curve)
        for cell_id, curve in NASA_PCOE_CAPACITIES_AH.items()
    }


@dataclass(frozen=True, slots=True)
class FadeForecast:
    """Prospective linear crossing forecast with nonparametric or OLS slope intervals."""

    method: str
    known_cycles: int
    slope_ah_per_cycle: float
    intercept_ah: float
    slope_ci_low: float
    slope_ci_high: float
    predicted_eol: int | None
    eol_ci_lower: int | None
    eol_ci_upper: int | None
    signed_error_cycles: int | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _crossing_cycle(intercept: float, slope: float, threshold_ah: float, after: int) -> int | None:
    if slope > -FLAT_SLOPE_AH_PER_CYCLE:
        return None
    exact = (threshold_ah - intercept) / slope
    return max(math.ceil(exact), after + 1)


def forecast_whole_history_ols(
    capacities: Sequence[float],
    known_cycles: int,
    threshold_ah: float,
    measured_eol: int | None = None,
    z_value: float = 1.959964,
) -> FadeForecast:
    """Fit ordinary least squares across ``capacities[:known_cycles]``."""
    if not 6 <= known_cycles <= len(capacities):
        msg = f"known_cycles={known_cycles} out of valid range [6, {len(capacities)}]"
        raise ValueError(msg)
    seen = np.asarray(capacities[:known_cycles], dtype=np.float64)
    cycles = np.arange(1, known_cycles + 1, dtype=np.float64)
    x_mean = float(np.mean(cycles))
    y_mean = float(np.mean(seen))
    dx = cycles - x_mean
    dy = seen - y_mean
    s_xx = float(np.sum(dx * dx))
    slope = float(np.sum(dx * dy) / s_xx)
    intercept = y_mean - slope * x_mean

    residuals = seen - (intercept + slope * cycles)
    s2 = float(np.sum(residuals * residuals)) / max(1, known_cycles - 2)
    se_slope = math.sqrt(s2 / s_xx)
    slope_lo = slope - z_value * se_slope
    slope_hi = slope + z_value * se_slope

    pred = _crossing_cycle(intercept, slope, threshold_ah, after=known_cycles)
    eol_lo = _crossing_cycle(y_mean - slope_lo * x_mean, slope_lo, threshold_ah, after=known_cycles)
    eol_hi = _crossing_cycle(y_mean - slope_hi * x_mean, slope_hi, threshold_ah, after=known_cycles)
    err = None if (pred is None or measured_eol is None) else pred - measured_eol
    return FadeForecast(
        method="whole_history_ols",
        known_cycles=known_cycles,
        slope_ah_per_cycle=slope,
        intercept_ah=intercept,
        slope_ci_low=slope_lo,
        slope_ci_high=slope_hi,
        predicted_eol=pred,
        eol_ci_lower=eol_lo,
        eol_ci_upper=eol_hi,
        signed_error_cycles=err,
    )


def forecast_theil_sen_recent(
    capacities: Sequence[float],
    known_cycles: int,
    threshold_ah: float,
    measured_eol: int | None = None,
    window: int = 30,
    z_value: float = 1.959964,
) -> FadeForecast:
    """Prospective recent-window Theil-Sen median-slope forecaster with Sen-Kendall CI."""
    if not 6 <= known_cycles <= len(capacities):
        msg = f"known_cycles={known_cycles} out of valid range [6, {len(capacities)}]"
        raise ValueError(msg)
    seen = capacities[:known_cycles]
    start = max(known_cycles - window, 0)
    points = list(enumerate(seen, start=1))[start:]
    m = len(points)
    slopes = sorted(
        (val_j - val_i) / (cyc_j - cyc_i)
        for idx, (cyc_i, val_i) in enumerate(points)
        for cyc_j, val_j in points[idx + 1 :]
    )
    med_slope = float(median(slopes))
    intercept = float(median(val - med_slope * cyc for cyc, val in points))

    n_pairs = len(slopes)
    sigma_kendall = math.sqrt(m * (m - 1) * (2 * m + 5) / 18.0)
    rank_delta = z_value * sigma_kendall
    idx_lo = max(0, math.floor(0.5 * (n_pairs - rank_delta)))
    idx_hi = min(n_pairs - 1, math.ceil(0.5 * (n_pairs + rank_delta)) - 1)
    slope_lo = float(slopes[idx_lo])
    slope_hi = float(slopes[max(idx_lo, idx_hi)])

    int_lo = float(median(val - slope_lo * cyc for cyc, val in points))
    int_hi = float(median(val - slope_hi * cyc for cyc, val in points))
    pred = _crossing_cycle(intercept, med_slope, threshold_ah, after=known_cycles)
    eol_lo = _crossing_cycle(int_lo, slope_lo, threshold_ah, after=known_cycles)
    eol_hi = _crossing_cycle(int_hi, slope_hi, threshold_ah, after=known_cycles)
    err = None if (pred is None or measured_eol is None) else pred - measured_eol
    return FadeForecast(
        method="theil_sen_recent",
        known_cycles=known_cycles,
        slope_ah_per_cycle=med_slope,
        intercept_ah=intercept,
        slope_ci_low=slope_lo,
        slope_ci_high=slope_hi,
        predicted_eol=pred,
        eol_ci_lower=eol_lo,
        eol_ci_upper=eol_hi,
        signed_error_cycles=err,
    )


@dataclass(frozen=True, slots=True)
class CheckpointSummary:
    """Survival-free prospective evaluation at a fixed cycle count ``known_cycles``."""

    known_cycles: int
    active_cells: tuple[str, ...]
    theil_sen_mae_cycles: float | None
    whole_history_ols_mae_cycles: float | None
    cell_forecasts: dict[str, dict[str, FadeForecast]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "known_cycles": self.known_cycles,
            "active_cells": list(self.active_cells),
            "theil_sen_mae_cycles": self.theil_sen_mae_cycles,
            "whole_history_ols_mae_cycles": self.whole_history_ols_mae_cycles,
            "cell_forecasts": {
                cid: {m: f.to_dict() for m, f in m_map.items()}
                for cid, m_map in self.cell_forecasts.items()
            },
        }


def _evaluate_checkpoint(
    cells: dict[str, BatteryCellCurve],
    known_cycles: int,
    window: int,
) -> CheckpointSummary:
    active: list[str] = []
    ts_errors: list[int] = []
    ols_errors: list[int] = []
    per_cell: dict[str, dict[str, FadeForecast]] = {}

    for cell_id, cell in cells.items():
        if known_cycles > len(cell.capacity_ah):
            continue
        seen = cell.capacity_ah[:known_cycles]
        if min(seen) <= cell.threshold_ah:
            continue
        active.append(cell_id)
        ts_f = forecast_theil_sen_recent(
            cell.capacity_ah, known_cycles, cell.threshold_ah, cell.measured_end_of_life, window
        )
        ols_f = forecast_whole_history_ols(
            cell.capacity_ah, known_cycles, cell.threshold_ah, cell.measured_end_of_life
        )
        per_cell[cell_id] = {"theil_sen_recent": ts_f, "whole_history_ols": ols_f}
        if ts_f.signed_error_cycles is not None:
            ts_errors.append(abs(ts_f.signed_error_cycles))
        if ols_f.signed_error_cycles is not None:
            ols_errors.append(abs(ols_f.signed_error_cycles))

    ts_mae = (
        float(sum(ts_errors)) / len(ts_errors) if active and len(ts_errors) == len(active) else None
    )
    ols_mae = (
        float(sum(ols_errors)) / len(ols_errors)
        if active and len(ols_errors) == len(active)
        else None
    )
    return CheckpointSummary(
        known_cycles=known_cycles,
        active_cells=tuple(active),
        theil_sen_mae_cycles=ts_mae,
        whole_history_ols_mae_cycles=ols_mae,
        cell_forecasts=per_cell,
    )


def evaluate_prospective_battery_suite(
    checkpoints: Sequence[int] = PROSPECTIVE_CHECKPOINTS,
    window: int = 30,
) -> dict[str, Any]:
    """Run strictly prospective survival-free battery forecasting across NASA cells."""
    cells = load_nasa_pcoe_cells()
    summaries = [_evaluate_checkpoint(cells, cp, window) for cp in checkpoints]
    return {
        "cells_metadata": {
            cid: {
                "num_discharges": len(c.capacity_ah),
                "initial_capacity_ah": c.initial_capacity_ah,
                "threshold_ah": c.threshold_ah,
                "measured_end_of_life": c.measured_end_of_life,
            }
            for cid, c in cells.items()
        },
        "prospective_checkpoints": [s.to_dict() for s in summaries],
    }


@dataclass(frozen=True, slots=True)
class GateOp:
    """Self-inverse unitary quantum/reversible gate acting on distinct wire indices."""

    name: str
    qubits: tuple[int, ...]

    def __post_init__(self) -> None:
        if self.name not in _GATE_ARITY:
            msg = f"Unsupported involution gate {self.name!r}; expected one of {tuple(_GATE_ARITY)}"
            raise ValueError(msg)
        expected = _GATE_ARITY[self.name]
        if len(self.qubits) != expected:
            msg = f"Gate {self.name} requires {expected} qubits, got {self.qubits}"
            raise ValueError(msg)
        if any(q < 0 for q in self.qubits) or len(set(self.qubits)) != expected:
            msg = f"Gate qubits must be distinct non-negative integers, got {self.qubits}"
            raise ValueError(msg)

    def canonical_key(self) -> tuple[str, tuple[int, ...]]:
        if self.name in ("CZ", "SWAP", "CCZ"):
            return self.name, tuple(sorted(self.qubits))
        if self.name == "CCX":
            c0, c1, target = self.qubits
            return self.name, (min(c0, c1), max(c0, c1), target)
        return self.name, self.qubits


def _x_flip_controls_and_target(gate: GateOp) -> tuple[frozenset[int], int] | None:
    if gate.name in ("X", "CX", "CCX"):
        return frozenset(gate.qubits[:-1]), gate.qubits[-1]
    return None


def gates_commute(first: GateOp, second: GateOp) -> bool:
    """Sound algebraic commutation check ``U(first) U(second) == U(second) U(first)``."""
    q1 = frozenset(first.qubits)
    q2 = frozenset(second.qubits)
    if q1.isdisjoint(q2) or first.canonical_key() == second.canonical_key():
        return True

    diag1 = first.name in ("Z", "CZ", "CCZ")
    diag2 = second.name in ("Z", "CZ", "CCZ")
    if diag1 and diag2:
        return True

    flip1 = _x_flip_controls_and_target(first)
    flip2 = _x_flip_controls_and_target(second)
    if flip1 is not None and flip2 is not None:
        ctrl1, tgt1 = flip1
        ctrl2, tgt2 = flip2
        return tgt1 not in ctrl2 and tgt2 not in ctrl1
    if flip1 is not None and diag2:
        return flip1[1] not in q2
    if diag1 and flip2 is not None:
        return flip2[1] not in q1
    return False


def _latest_shared_indices(
    qubits: tuple[int, ...],
    earlier_on: defaultdict[int, list[int]],
) -> Iterator[int]:
    prev = -1
    merged = heapq.merge(*(reversed(earlier_on[q]) for q in qubits), reverse=True)
    for idx in merged:
        if idx != prev:
            yield idx
            prev = idx


def _find_cancelling_partner(
    gate: GateOp,
    circuit: Sequence[GateOp],
    removed: set[int],
    earlier_on: defaultdict[int, list[int]],
) -> int | None:
    key = gate.canonical_key()
    for j in _latest_shared_indices(gate.qubits, earlier_on):
        if j in removed:
            continue
        candidate = circuit[j]
        if candidate.canonical_key() == key:
            return j
        if not gates_commute(candidate, gate):
            return None
    return None


def cancel_commuting_involutions(circuit: Sequence[GateOp]) -> list[GateOp]:
    """Single-pass commutation-aware self-inverse gate cancellation (`G^2 = I`)."""
    removed: set[int] = set()
    earlier_on: defaultdict[int, list[int]] = defaultdict(list)

    for idx, gate in enumerate(circuit):
        partner = _find_cancelling_partner(gate, circuit, removed, earlier_on)
        if partner is None:
            for q in gate.qubits:
                earlier_on[q].append(idx)
            continue
        removed.add(idx)
        removed.add(partner)
        for q in circuit[partner].qubits:
            while earlier_on[q] and earlier_on[q][-1] in removed:
                earlier_on[q].pop()

    return [gate for idx, gate in enumerate(circuit) if idx not in removed]


def gate_unitary(gate: GateOp, num_qubits: int) -> Complex128Array:
    """Exact ``2^n x 2^n`` unitary matrix of ``gate`` in little-endian qubit indexing."""
    dim = 1 << num_qubits
    basis = np.arange(dim, dtype=np.int64)
    mat = np.zeros((dim, dim), dtype=np.complex128)

    if gate.name in ("X", "CX", "CCX"):
        controls = gate.qubits[:-1]
        target = gate.qubits[-1]
        active = np.ones(dim, dtype=np.bool_)
        for ctrl in controls:
            active &= ((basis >> ctrl) & 1) == 1
        dest = np.where(active, basis ^ (1 << target), basis)
        mat[dest, basis] = 1.0 + 0.0j
        return mat

    if gate.name in ("Z", "CZ", "CCZ"):
        active = np.ones(dim, dtype=np.bool_)
        for q in gate.qubits:
            active &= ((basis >> q) & 1) == 1
        phases = np.where(active, -1.0 + 0.0j, 1.0 + 0.0j)
        mat[basis, basis] = phases
        return mat

    if gate.name == "Y":
        t = gate.qubits[0]
        bit_t = (basis >> t) & 1
        dest = basis ^ (1 << t)
        mat[dest, basis] = np.where(bit_t == 0, 1j, -1j)
        return mat

    if gate.name == "H":
        t = gate.qubits[0]
        inv_s2 = 1.0 / math.sqrt(2.0)
        bit_t = (basis >> t) & 1
        flipped = basis ^ (1 << t)
        mat[basis, basis] = np.where(bit_t == 0, inv_s2, -inv_s2)
        mat[flipped, basis] = inv_s2
        return mat

    u, v = gate.qubits
    diff = ((basis >> u) ^ (basis >> v)) & 1
    mask = (diff << u) | (diff << v)
    mat[basis ^ mask, basis] = 1.0 + 0.0j
    return mat


def circuit_unitary(circuit: Sequence[GateOp], num_qubits: int) -> Complex128Array:
    """Exact dense ``2^n x 2^n`` unitary operator for left-to-right ``circuit`` execution."""
    if num_qubits < 1 or num_qubits > 10:
        msg = f"num_qubits must lie in [1, 10], got {num_qubits}"
        raise ValueError(msg)
    dim = 1 << num_qubits
    op = np.eye(dim, dtype=np.complex128)
    for gate in circuit:
        op = gate_unitary(gate, num_qubits) @ op
    return op


def run_circuit_cancellation_suite() -> dict[str, Any]:
    """Benchmark commutation-aware gate cancellation and verify exact unitary invariance."""
    workloads: dict[str, tuple[int, list[GateOp]]] = {
        "ising_qaoa_commuting_sandwich_5q": (
            5,
            [
                GateOp("H", (0,)),
                GateOp("H", (1,)),
                GateOp("CX", (0, 1)),
                GateOp("CZ", (0, 2)),
                GateOp("CX", (0, 3)),
                GateOp("Z", (0,)),
                GateOp("CX", (1, 0)),
                GateOp("H", (4,)),
                GateOp("CX", (1, 0)),
                GateOp("CX", (0, 3)),
                GateOp("CZ", (2, 0)),
                GateOp("Z", (0,)),
                GateOp("CX", (0, 1)),
                GateOp("H", (4,)),
                GateOp("H", (1,)),
            ],
        ),
        "reversible_toffoli_ripple_6q": (
            6,
            [
                GateOp("CCX", (0, 1, 2)),
                GateOp("CX", (0, 3)),
                GateOp("CZ", (1, 4)),
                GateOp("SWAP", (4, 5)),
                GateOp("SWAP", (5, 4)),
                GateOp("X", (2,)),
                GateOp("CCX", (1, 0, 2)),
                GateOp("CZ", (4, 1)),
                GateOp("CX", (0, 3)),
                GateOp("X", (2,)),
            ],
        ),
    }

    reports: list[dict[str, Any]] = []
    for name, (n_qubits, circ) in workloads.items():
        reduced = cancel_commuting_involutions(circ)
        u_orig = circuit_unitary(circ, n_qubits)
        u_red = circuit_unitary(reduced, n_qubits)
        max_err = float(np.max(np.abs(u_orig - u_red)))
        reports.append(
            {
                "workload": name,
                "num_qubits": n_qubits,
                "original_gates": len(circ),
                "reduced_gates": len(reduced),
                "gates_eliminated": len(circ) - len(reduced),
                "reduction_ratio": (len(circ) - len(reduced)) / max(1, len(circ)),
                "max_unitary_abs_error": max_err,
                "unitary_equivalent_1e12": bool(np.allclose(u_orig, u_red, atol=1e-12)),
            }
        )
    return {"workloads": reports}


def run_degradation_and_circuits_suite() -> dict[str, Any]:
    """Run both prospective NASA battery fade forecasting and quantum gate cancellation."""
    return {
        "battery_prospective_forecasting": evaluate_prospective_battery_suite(),
        "commuting_gate_cancellation": run_circuit_cancellation_suite(),
    }
