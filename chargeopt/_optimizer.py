# Copyright 2026 Zifan Liu
# SPDX-License-Identifier: Apache-2.0

"""Vectorized charging LP, its immediate-charging baseline, and result checks."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, replace
from datetime import datetime
from math import isfinite
from typing import Literal, TypeAlias

import cvxpy as cp
import numpy as np

from ._inputs import FloatArray, InputError, PowerInput, TariffInterval, Vehicle, _Case, _number, _prepare
from ._tariffs import TariffMode, TariffPlan


SolverName: TypeAlias = Literal["CLARABEL", "HIGHS"]
SolverMode: TypeAlias = SolverName | Literal["AUTO"]
PlanStatus: TypeAlias = Literal["optimal", "feasible", "partial"]
Strategy: TypeAlias = Literal["economy", "fast", "balanced", "grid_friendly"]
InfeasibleReason: TypeAlias = Literal[
    "insufficient_charging_time", "insufficient_vehicle_power",
    "insufficient_individual_capacity", "shared_capacity", "undetermined",
]

POWER_TOL_KW = 1e-6
ENERGY_TOL_KWH = 1e-6
COST_ABS_TOL = 1e-7
COST_REL_TOL = 1e-9
OBJECTIVE_TOL = 1e-7


class InfeasibleSchedule(RuntimeError):
    """The supplied targets cannot be met within the supplied constraints."""

    def __init__(self, reason: InfeasibleReason, detail: str, vehicle: str | None = None) -> None:
        self.reason = reason
        self.vehicle = vehicle
        super().__init__(detail)


class SolverFailure(RuntimeError):
    """The solver is unavailable, encountered an error, or gave no definite result."""


class PrecisionError(RuntimeError):
    """The solver did not return a schedule that passed the numerical checks."""

    def __init__(self, detail: str, validation: Validation | None = None) -> None:
        self.validation = validation
        super().__init__(detail)


@dataclass(frozen=True)
class Validation:
    """Maximum positive violations in kW and kWh, and absolute cost error."""

    negative_power_kw: float
    vehicle_limit_kw: float
    outside_window_kw: float
    facility_limit_kw: float
    battery_bounds_kwh: float
    target_excess_kwh: float
    terminal_shortfall_kwh: float
    target_required: bool
    cost_error: float
    cost_tolerance: float
    objective_error: float = 0.0

    @property
    def max_power_residual_kw(self) -> float:
        return max(self.negative_power_kw, self.vehicle_limit_kw,
                   self.outside_window_kw, self.facility_limit_kw)

    @property
    def max_energy_residual_kwh(self) -> float:
        shortfall = self.terminal_shortfall_kwh if self.target_required else 0.0
        return max(self.battery_bounds_kwh, self.target_excess_kwh, shortfall)

    @property
    def passed(self) -> bool:
        return (self.max_power_residual_kw <= POWER_TOL_KW
                and self.max_energy_residual_kwh <= ENERGY_TOL_KWH
                and self.cost_error <= self.cost_tolerance
                and self.objective_error <= OBJECTIVE_TOL)


@dataclass(frozen=True)
class VehiclePlan:
    """A vehicle schedule. Battery kWh includes the initial value at index 0."""

    name: str
    power_kw: FloatArray
    battery_kwh: FloatArray
    total_grid_kwh: float
    cost: float
    final_soc: float
    target_soc: float
    target_met: bool
    unmet_battery_kwh: float
    estimated_completion: datetime | None


@dataclass(frozen=True)
class ChargingPlan:
    """An evaluated plan with vehicles in input order and load in grid-side kW."""

    status: PlanStatus
    solver: SolverName | None
    vehicles: tuple[VehiclePlan, ...]
    total_load_kw: FloatArray
    total_grid_kwh: float
    total_cost: float
    validation: Validation
    facility_load_kw: FloatArray | None = None
    delay_kwh_hours: float = 0.0

    @property
    def all_targets_met(self) -> bool:
        return all(vehicle.target_met for vehicle in self.vehicles)

    @property
    def charging_peak_kw(self) -> float:
        return _positive_max(self.total_load_kw)

    @property
    def facility_peak_kw(self) -> float | None:
        if self.facility_load_kw is None:
            return None
        return _positive_max(self.facility_load_kw)


@dataclass(frozen=True)
class OptimizationResult:
    """Optimized and baseline plans on the same UTC set of intervals.

    Economy reports the first LP's independently calculated minimum_cost and
    its cost_tolerance. Other strategies report actual plan cost in plan.total_cost.
    savings_fraction is a fraction, or None if the baseline is unsuitable.
    """

    intervals: tuple[TariffInterval, ...]
    available_kw: FloatArray
    base_kw: FloatArray | None
    plan: ChargingPlan
    baseline: ChargingPlan
    minimum_cost: float | None
    cost_tolerance: float | None
    savings_amount: float | None
    savings_fraction: float | None
    tariff_mode: TariffMode = "custom"
    tariff_is_demo: bool = False
    strategy: Strategy = "economy"
    cost_weight: float | None = None
    peak_weight: float | None = None
    fallback_reason: str | None = None


def _readonly(values: FloatArray) -> FloatArray:
    values.setflags(write=False)
    return values


def _positive_max(values: FloatArray) -> float:
    return max(0.0, float(np.max(values, initial=0.0)))


def _cost_tolerance(cost: float) -> float:
    return max(COST_ABS_TOL, COST_REL_TOL * abs(cost))


def _midpoints(hours: FloatArray) -> FloatArray:
    return np.cumsum(hours) - 0.5 * hours


def _evaluate(
    case: _Case, power: FloatArray, *, status: PlanStatus, solver: SolverName | None = None,
    reference_cost: float | None = None,
) -> ChargingPlan:
    if power.shape != case.max_power.shape or not np.all(np.isfinite(power)):
        raise PrecisionError("invalid power matrix")
    if reference_cost is not None and not isfinite(reference_cost):
        raise PrecisionError("the reference cost is not finite")

    grid = power * case.hours
    added = np.concatenate((np.zeros((len(case.vehicles), 1)),
                            np.cumsum(grid * case.efficiency[:, None], axis=1)), axis=1)
    battery = case.initial[:, None] + added
    vehicle_cost = grid @ case.prices
    total_cost = float(vehicle_cost.sum())
    total_load = power.sum(axis=0)
    total_grid = float(grid.sum())
    delay = float(np.sum(grid, axis=0) @ _midpoints(case.hours))
    facility_load = None
    if case.base_known and case.base_kw is not None:
        facility_load = total_load + case.base_kw
    if not (np.all(np.isfinite(battery)) and isfinite(total_cost) and isfinite(total_grid)
            and np.all(np.isfinite(total_load)) and isfinite(delay)
            and (facility_load is None or np.all(np.isfinite(facility_load)))):
        raise PrecisionError("battery energy, load, cost, or weighted energy is not finite")

    shortfall = case.demand - added[:, -1]
    validation = Validation(
        negative_power_kw=_positive_max(-power),
        vehicle_limit_kw=_positive_max((power - case.max_power)[case.present]),
        outside_window_kw=_positive_max(np.abs(power[~case.present])),
        facility_limit_kw=_positive_max(total_load - case.available_kw),
        battery_bounds_kwh=max(_positive_max(-battery), _positive_max(battery - case.capacity[:, None])),
        target_excess_kwh=_positive_max(added - case.demand[:, None]),
        terminal_shortfall_kwh=_positive_max(shortfall),
        target_required=status == "optimal",
        cost_error=0.0 if reference_cost is None else abs(total_cost - reference_cost),
        cost_tolerance=_cost_tolerance(0.0 if reference_cost is None else reference_cost),
    )
    if not validation.passed:
        raise PrecisionError(
            f"plan failed validation: {validation.max_power_residual_kw:.3g} kW, "
            f"{validation.max_energy_residual_kwh:.3g} kWh, "
            f"cost error {validation.cost_error:.3g}", validation,
        )

    results = []
    for i, car in enumerate(case.vehicles):
        target_met = abs(shortfall[i]) <= ENERGY_TOL_KWH
        reached = np.flatnonzero(case.present[i] & (added[i, 1:] >= case.demand[i] - ENERGY_TOL_KWH))
        completion = None
        if case.demand[i] == 0:
            completion = car.arrival
        elif target_met and reached.size:
            completion = case.intervals[reached[0]].end
        results.append(VehiclePlan(
            car.name, _readonly(power[i]), _readonly(battery[i]), float(grid[i].sum()),
            float(vehicle_cost[i]), float(battery[i, -1] / car.capacity_kwh), car.target_soc,
            bool(target_met), max(0.0, float(shortfall[i])), completion,
        ))
    if status == "feasible" and not all(car.target_met for car in results):
        status = "partial"
    return ChargingPlan(status, solver, tuple(results), _readonly(total_load), total_grid, total_cost, validation,
                        None if facility_load is None else _readonly(facility_load), delay)


def _diagnose_individual_limits(case: _Case) -> FloatArray:
    """Compare each battery demand with genuine upper bounds, without competition."""
    supplied = (case.present * case.available_kw) @ case.hours * case.efficiency
    vehicle_limited = (case.max_power @ case.hours) * case.efficiency
    attainable = (np.minimum(case.max_power, case.available_kw) @ case.hours) * case.efficiency
    without_power = (case.demand > 0) & (attainable == 0)
    for i in np.flatnonzero((case.demand - attainable > ENERGY_TOL_KWH) | without_power):
        car = case.vehicles[i]
        demand = case.demand[i]
        if car.max_kw == 0:
            raise InfeasibleSchedule("insufficient_vehicle_power",
                                     f"{car.name}: positive energy demand with a 0 kW vehicle limit", car.name)
        if supplied[i] == 0 or demand - supplied[i] > ENERGY_TOL_KWH:
            raise InfeasibleSchedule("insufficient_charging_time",
                                     f"{car.name}: the supplied window contains at most "
                                     f"{supplied[i]:.6g} kWh of battery energy from the facility; "
                                     f"{demand:.6g} kWh required even with no other vehicles", car.name)
        if demand - vehicle_limited[i] > ENERGY_TOL_KWH:
            raise InfeasibleSchedule("insufficient_vehicle_power",
                                     f"{car.name}: at {car.max_kw:g} kW its window permits at most "
                                     f"{vehicle_limited[i]:.6g} kWh of battery energy; "
                                     f"{demand:.6g} kWh required", car.name)
        raise InfeasibleSchedule("insufficient_individual_capacity",
                                 f"{car.name}: the combination of its power limit, time window and "
                                 f"facility capacity permits {attainable[i]:.6g} kWh of battery energy; "
                                 f"{demand:.6g} kWh required", car.name)
    return attainable - case.demand


def _solve_lp(
    problem: cp.Problem, solver: SolverName, stage: str, *,
    individually_feasible: bool, shared: bool, initial: bool,
) -> float:
    options = (
        {"tol_gap_abs": 1e-9, "tol_gap_rel": 1e-9, "tol_feas": 1e-9}
        if solver == "CLARABEL"
        else {"primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9}
    )
    try:
        value = problem.solve(solver=solver, warm_start=False, **options)
    except cp.SolverError as exc:
        raise SolverFailure(f"{solver} failed during {stage}: {exc}") from exc
    if problem.status == cp.INFEASIBLE and initial:
        if individually_feasible and shared:
            raise InfeasibleSchedule("shared_capacity", "the vehicles can each fit alone, "
                                     "but their targets cannot be met together under the shared capacity")
        raise InfeasibleSchedule("undetermined", "the solver reported infeasibility; "
                                 "the individual bounds do not establish a definite cause")
    if problem.status in {cp.OPTIMAL_INACCURATE, cp.INFEASIBLE_INACCURATE, cp.UNBOUNDED_INACCURATE,
                          cp.INFEASIBLE}:
        raise PrecisionError(f"{solver} reported {problem.status} during {stage}")
    if problem.status != cp.OPTIMAL:
        raise SolverFailure(f"{solver} returned {problem.status} during {stage}")
    if value is None or not isfinite(value):
        raise PrecisionError(f"{solver} returned no finite objective during {stage}")
    return float(value)


def _relative_prices(prices: FloatArray) -> FloatArray:
    with np.errstate(over="ignore"):
        spread = prices - prices.min()
    if not np.all(np.isfinite(spread)):
        scaled = prices / np.max(np.abs(prices))
        spread = scaled - scaled.min()
    maximum = float(spread.max())
    return spread / maximum if maximum else spread


def _optimize_case(
    case: _Case, solver: SolverName, strategy: Strategy, cost_weight: float, peak_weight: float,
) -> tuple[float | None, ChargingPlan]:
    margins = _diagnose_individual_limits(case)
    active = case.demand > 0
    power_matrix = np.zeros_like(case.max_power)
    if not np.any(active):
        cost = 0.0 if strategy == "economy" else None
        return cost, _evaluate(case, power_matrix, status="optimal", reference_cost=cost)

    power = cp.Variable(case.max_power[active].shape, nonneg=True)
    load = cp.sum(power, axis=0)
    constraints = [
        power <= case.max_power[active],
        load <= case.available_kw,
        cp.multiply(case.efficiency[active], power @ case.hours) == case.demand[active],
    ]
    shared = bool(np.count_nonzero(active) > 1)
    individually_feasible = bool(np.all(margins[active] >= -1e-12))
    weights = _midpoints(case.hours) / case.hours.sum()

    def solve(objective: cp.Expression, stage: str, *, initial: bool = True) -> float:
        problem = cp.Problem(cp.Minimize(objective), constraints)
        value = _solve_lp(problem, solver, stage, individually_feasible=individually_feasible,
                          shared=shared, initial=initial)
        if power.value is None:
            raise PrecisionError(f"{solver} returned no power values during {stage}")
        power_matrix[active] = power.value
        return value

    grid_energy = float(np.sum(case.demand[active] / case.efficiency[active]))
    if not isfinite(grid_energy) or grid_energy <= 0:
        raise InputError("positive grid energy must be representable")
    if strategy == "economy":
        # Fixed energy makes subtracting the minimum price a constant cost shift.
        price_offset = float(case.prices.min())
        with np.errstate(over="ignore", invalid="ignore"):
            cost_coefficients = (case.prices - price_offset) * case.hours
        if not np.all(np.isfinite(cost_coefficients)):
            raise InputError("tariff price spread or duration is too large for floating-point arithmetic")
        variable_cost = cp.sum(power @ cost_coefficients)
        value = solve(variable_cost, "minimum cost")
        cost = _evaluate(case, power_matrix, status="optimal", solver=solver,
                         reference_cost=value + price_offset * grid_energy).total_cost
        if np.any(cost_coefficients):
            constraints.append(variable_cost <= value + 0.5 * _cost_tolerance(cost))
        solve(cp.sum(power @ (case.hours * weights)), "early charging", initial=False)
        return cost, _evaluate(case, power_matrix, status="optimal", solver=solver, reference_cost=cost)

    peak_relief = None
    peak_factor = 0.0
    if strategy == "fast":
        unit_weights = weights
    elif strategy == "balanced":
        unit_weights = cost_weight * _relative_prices(case.prices) + (1 - cost_weight) * weights
    else:
        unit_weights = (1 - peak_weight) * _relative_prices(case.prices)
    with np.errstate(over="ignore", invalid="ignore"):
        coefficients = (case.hours * unit_weights) / grid_energy
    if not np.all(np.isfinite(coefficients)):
        raise InputError("normalized energy objective is outside floating-point range")
    objective = cp.sum(power @ coefficients)
    if strategy == "grid_friendly" and peak_weight > 0:
        # Additional peak above the highest base load. With unknown base load,
        # use the charging-only peak. Capacities bound any relevant relief.
        peak_limit = float(np.minimum(case.available_kw, case.max_power[active].sum(axis=0)).max())
        base = case.base_kw if case.base_known and case.base_kw is not None else np.zeros_like(case.hours)
        peak_relief = base.max() - base
        peak = cp.Variable(nonneg=True)
        peak_factor = peak_weight / (peak_limit if peak_limit > 0 else 1.0)
        if not isfinite(peak_factor):
            raise InputError("normalized peak objective is outside floating-point range")
        constraints.append(load <= peak + np.minimum(peak_relief, peak_limit))
        objective = objective + peak_factor * peak

    value = solve(objective, strategy)
    plan = _evaluate(case, power_matrix, status="optimal", solver=solver)
    checked_objective = float(plan.total_load_kw @ coefficients)
    if peak_relief is not None:
        checked_objective += peak_factor * _positive_max(plan.total_load_kw - peak_relief)
    checked = replace(plan.validation, objective_error=abs(checked_objective - value))
    if not checked.passed:
        raise PrecisionError(f"{solver} {strategy} objective differs from the evaluated plan", checked)
    return None, replace(plan, validation=checked)


def _immediate_plan(case: _Case) -> ChargingPlan:
    order = np.array(sorted(range(len(case.vehicles)), key=lambda i: case.vehicles[i].arrival))
    remaining = case.demand[order] / case.efficiency[order]
    power = np.zeros_like(case.max_power)
    for t, (limit, hours) in enumerate(zip(case.available_kw, case.hours, strict=True)):
        requested = np.minimum(case.max_power[order, t], remaining / hours)
        # The demands of all preceding vehicles determine a vehicle's residual
        # capacity; once the site is saturated, later vehicles receive zero.
        preceding = np.concatenate(([0.0], np.cumsum(requested[:-1])))
        assigned = np.minimum(requested, np.maximum(0.0, limit - preceding))
        power[order, t] = assigned
        remaining = np.maximum(0.0, remaining - assigned * hours)
    return _evaluate(case, power, status="feasible")


def optimize(
    vehicles: Vehicle | Iterable[Vehicle], tariff: Iterable[TariffInterval] | TariffPlan, *,
    available_kw: PowerInput | None = None, total_kw: PowerInput | None = None,
    base_kw: PowerInput | None = None, solver: SolverMode = "CLARABEL",
    strategy: Strategy = "economy", cost_weight: float | None = None, peak_weight: float | None = None,
) -> OptimizationResult:
    """Optimize one or more charging schedules and evaluate an immediate baseline.

    Supply one vehicle or an iterable in baseline tie order. Tariff intervals
    and tariff plans use a single currency per grid kWh. Specify available_kw alone,
    or total_kw and optional base_kw (default zero). Each power input is a
    constant in kW or a series of PowerInterval values. Input timestamps
    require UTC offsets. The result and estimated slot-end times use UTC.
    Economy is the default; set cost_weight for balanced or peak_weight for
    grid_friendly, between 0 and 1 (default 0.5 for each applicable strategy).

    CLARABEL (default) and HIGHS select a single solver. AUTO retries a
    failed or inaccurate Clarabel solve with HiGHS when installed, including
    both Economy stages. See plan.solver and fallback_reason on success.

    Raises InputError (including CoverageError), InfeasibleSchedule,
    SolverFailure, or PrecisionError. A fleet with zero demand is solved
    analytically and reports solver=None.
    """
    if solver not in ("CLARABEL", "HIGHS", "AUTO"):
        raise InputError("solver must be CLARABEL, HIGHS or AUTO")
    if strategy not in ("economy", "fast", "balanced", "grid_friendly"):
        raise InputError("strategy must be economy, fast, balanced, or grid_friendly")
    if strategy != "balanced" and cost_weight is not None:
        raise InputError("cost_weight applies to balanced only")
    if strategy != "grid_friendly" and peak_weight is not None:
        raise InputError("peak_weight applies to grid_friendly only")
    cost_preference = 0.5 if cost_weight is None else _number(cost_weight, "cost_weight")
    peak_preference = 0.5 if peak_weight is None else _number(peak_weight, "peak_weight")
    if not (0 <= cost_preference <= 1 and 0 <= peak_preference <= 1):
        raise InputError("strategy weights must be between 0 and 1")
    tariff_input = tariff.intervals_for if isinstance(tariff, TariffPlan) else tariff
    case = _prepare(vehicles, tariff_input, available_kw=available_kw, total_kw=total_kw, base_kw=base_kw)
    primary: SolverName = "CLARABEL" if solver == "AUTO" else solver
    fallback_reason = None
    try:
        cost, plan = _optimize_case(case, primary, strategy, cost_preference, peak_preference)
    except (SolverFailure, PrecisionError) as first:
        if solver != "AUTO":
            raise
        if "HIGHS" not in cp.installed_solvers():
            first.args = (f"{first} (AUTO: HIGHS unavailable)",)
            raise
        fallback_reason = f"CLARABEL ({type(first).__name__}): {first}"
        # Reuse only validated inputs. A new optimization rebuilds both LPs
        # and recomputes the cost bound from the new solver's first stage.
        try:
            cost, plan = _optimize_case(case, "HIGHS", strategy, cost_preference, peak_preference)
        except (SolverFailure, PrecisionError, InfeasibleSchedule) as second:
            # Preserve the final exception type, diagnosis and residuals.
            second.args = (f"{fallback_reason}. HIGHS ({type(second).__name__}): {second}",)
            raise second from first
    baseline = _immediate_plan(case)
    savings = baseline.total_cost - plan.total_cost if baseline.all_targets_met else None
    fraction = (savings / baseline.total_cost
                if savings is not None and baseline.total_cost > COST_ABS_TOL else None)
    return OptimizationResult(
        case.intervals, _readonly(case.available_kw),
        None if case.base_kw is None else _readonly(case.base_kw),
        plan, baseline, cost, None if cost is None else _cost_tolerance(cost), savings, fraction,
        tariff.mode if isinstance(tariff, TariffPlan) else "custom",
        tariff.is_demo if isinstance(tariff, TariffPlan) else False, strategy,
        cost_preference if strategy == "balanced" else None,
        peak_preference if strategy == "grid_friendly" else None, fallback_reason,
    )
