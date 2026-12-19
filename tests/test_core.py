from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import cvxpy as cp
import numpy as np
import pytest

from chargeopt import (
    CoverageError,
    InfeasibleSchedule,
    InputError,
    PowerInterval,
    PrecisionError,
    SolverFailure,
    TariffInterval,
    Vehicle,
    load_tariff_csv,
    optimize,
)
from chargeopt._inputs import _prepare
from chargeopt._optimizer import _evaluate


START = datetime(2026, 12, 11, 16, tzinfo=timezone.utc)
END = START + timedelta(hours=1)
CAR = Vehicle("A", START, END, 20, 0.3, 0.5, 4, 1)
SLOT = TariffInterval(START, END, 0.5)
SOLVERS = ("CLARABEL", "HIGHS")


@pytest.mark.parametrize("solver", SOLVERS)
def test_phase0_single_through_public_api(solver):
    prices = load_tariff_csv(Path(__file__).resolve().parents[1] / "examples" / "tariff-demo.csv")
    car = Vehicle("A", prices[0].start, prices[-1].end, 50, 0.4, 0.508, 4, 0.9)
    result = optimize(car, prices, available_kw=4, solver=solver)
    plan, immediate = result.plan, result.baseline
    assert result.minimum_cost == pytest.approx(2.60, abs=1e-7)
    assert plan.total_cost == pytest.approx(result.minimum_cost, abs=result.cost_tolerance, rel=0)
    assert plan.status == "optimal"
    assert plan.solver == solver
    assert plan.validation.passed
    assert plan.all_targets_met
    assert plan.total_grid_kwh == pytest.approx(6.0)
    assert plan.vehicles[0].estimated_completion == prices[-1].end
    assert immediate.vehicles[0].estimated_completion == prices[1].end
    np.testing.assert_allclose(plan.vehicles[0].power_kw, [0, 4, 8 / 3], atol=1e-6, rtol=0)
    np.testing.assert_allclose(plan.vehicles[0].battery_kwh, [20, 20, 21.8, 25.4], atol=1e-6, rtol=0)
    assert immediate.total_cost == pytest.approx(5.40)
    assert result.savings_amount == pytest.approx(2.80)
    assert result.savings_fraction == pytest.approx(2.80 / 5.40)
    with pytest.raises(ValueError, match="read-only"):
        plan.vehicles[0].power_kw[0] = 100


@pytest.mark.parametrize("solver", SOLVERS)
def test_phase0_fleet_through_public_api(solver):
    edges = [START + timedelta(hours=h) for h in range(5)]
    prices = [TariffInterval(edges[i], edges[i + 1], p) for i, p in enumerate([1.1, 0.8, 0.25, 0.5])]
    base = [PowerInterval(edges[i], edges[i + 1], p) for i, p in enumerate([2, 4, 3, 2])]
    cars = [Vehicle("A", edges[0], edges[3], 50, 0.4, 0.508, 5, 0.9),
            Vehicle("B", edges[1], edges[4], 40, 0.3, 0.44, 4, 0.8)]
    result = optimize(cars, prices, total_kw=8, base_kw=base, solver=solver)
    assert result.minimum_cost == pytest.approx(6.45, abs=1e-7)
    assert result.plan.total_cost == pytest.approx(result.minimum_cost, abs=result.cost_tolerance, rel=0)
    assert result.baseline.total_cost == pytest.approx(9.70)
    assert result.savings_amount == pytest.approx(3.25)
    assert result.plan.total_grid_kwh == pytest.approx(13)
    assert result.plan.validation.passed
    assert result.plan.total_cost == pytest.approx(sum(car.cost for car in result.plan.vehicles))
    np.testing.assert_allclose(result.plan.total_load_kw, [0, 4, 5, 4], atol=1e-6, rtol=0)
    np.testing.assert_allclose([car.final_soc for car in result.plan.vehicles], [0.508, 0.44])
    assert all(car.target_met for car in result.plan.vehicles)


@pytest.mark.parametrize("solver", SOLVERS)
def test_equal_cost_energy_moves_to_earlier_slots(solver):
    half_hour = START + timedelta(minutes=30)
    later = END + timedelta(minutes=30)
    leave = END + timedelta(hours=1)
    slots = [TariffInterval(START, half_hour, 0.3), TariffInterval(half_hour, later, 1.0),
             TariffInterval(later, leave, 0.3)]
    car = replace(CAR, target_soc=0.4, departure=leave)
    result = optimize(car, slots, available_kw=4, solver=solver)
    assert result.minimum_cost == pytest.approx(0.6, abs=1e-7)
    assert abs(result.plan.total_cost - result.minimum_cost) <= result.cost_tolerance
    assert result.plan.vehicles[0].estimated_completion == half_hour
    np.testing.assert_allclose(result.plan.total_load_kw, [4, 0, 0], atol=1e-6, rtol=0)
    assert result.plan.validation.passed


@pytest.mark.parametrize("solver", SOLVERS)
def test_equal_price_fleet_prefers_early_aggregate_energy(solver):
    leave = END + timedelta(hours=2)
    slots = [SLOT, TariffInterval(END, leave, SLOT.price_per_kwh)]
    cars = [replace(CAR, departure=leave), replace(CAR, name="B", departure=leave)]
    result = optimize(cars, slots, available_kw=4, solver=solver)
    np.testing.assert_allclose(result.plan.total_load_kw, [4, 2], atol=1e-6, rtol=0)
    assert result.plan.all_targets_met
    assert result.plan.total_cost == pytest.approx(4)


@pytest.mark.parametrize("solver", SOLVERS)
def test_cost_preservation_with_fleet_scale(solver):
    # This regression exercises accumulated solver feasibility error in the cost lock.
    edges = [START + timedelta(minutes=15 * i) for i in range(97)]
    slots = [TariffInterval(edges[i], edges[i + 1], 0.3 + 0.2 * ((i // 16) % 3)) for i in range(96)]
    cars = [Vehicle(str(i), edges[i % 16], edges[80 + i % 17], 50, 0.25, 0.55, 7, 0.9)
            for i in range(100)]
    capacity = [PowerInterval(edges[i], edges[i + 1], 250 if 20 <= i < 68 else 300) for i in range(96)]
    result = optimize(cars, slots, available_kw=capacity, solver=solver)
    assert result.minimum_cost == pytest.approx(500, abs=1e-6, rel=0)
    assert abs(result.plan.total_cost - result.minimum_cost) <= result.cost_tolerance
    assert result.plan.validation.passed
    assert result.plan.all_targets_met


def test_dynamic_supply_and_load_have_distinct_boundaries():
    local = timezone(timedelta(hours=8))
    start = datetime(2026, 12, 11, 23, tzinfo=local)

    def at(minutes):
        return start + timedelta(minutes=minutes)

    car = Vehicle("A", at(15), at(120), 30, 0.4, 0.5, 4, 1)
    idle = replace(car, name="Idle", target_soc=0.4, arrival=at(0), departure=at(135))
    prices = [TariffInterval(at(0), at(60), 0.9), TariffInterval(at(60), at(135), 0.2)]
    supply = [PowerInterval(at(0), at(75), 6), PowerInterval(at(75), at(135), 4)]
    base = [PowerInterval(at(0), at(30), 1), PowerInterval(at(30), at(90), 3),
            PowerInterval(at(90), at(135), 2)]
    result = optimize([car, idle], prices, total_kw=supply, base_kw=base)
    minutes = [0, 15, 30, 60, 75, 90, 120, 135]
    assert [s.start for s in result.intervals] + [result.intervals[-1].end] == [at(m) for m in minutes]
    assert all(s.start.tzinfo is timezone.utc for s in result.intervals)
    np.testing.assert_allclose(result.available_kw, [5, 5, 3, 3, 1, 2, 2])
    np.testing.assert_allclose(result.base_kw, [1, 1, 3, 3, 3, 2, 2])
    np.testing.assert_allclose(result.plan.total_load_kw, [0, 4, 0, 3, 1, 2, 0], atol=1e-6, rtol=0)
    assert result.plan.total_cost == pytest.approx(1.3)
    assert result.plan.vehicles[1].total_grid_kwh == 0
    assert result.plan.vehicles[1].estimated_completion == at(0)
    available = [PowerInterval(s.start, s.end, kw)
                 for s, kw in zip(result.intervals, result.available_kw, strict=True)]
    direct = optimize([car, idle], prices, available_kw=reversed(available))
    assert direct.base_kw is None
    np.testing.assert_allclose(direct.available_kw, result.available_kw)
    assert direct.plan.total_cost == pytest.approx(result.plan.total_cost)


@pytest.mark.parametrize("price", [-0.4, 0.0, 1e-10])
def test_zero_negative_and_near_zero_baseline_prices(price):
    result = optimize(CAR, [replace(SLOT, price_per_kwh=price)], available_kw=4)
    assert result.plan.total_grid_kwh == pytest.approx(4)
    assert result.plan.total_cost == pytest.approx(4 * price)
    assert result.savings_amount == pytest.approx(0, abs=1e-7)
    assert result.savings_fraction is None


def test_negative_price_does_not_allow_overcharging_or_override_cost_priority():
    leave = END + timedelta(hours=1)
    more_negative = TariffInterval(END, leave, -1.2)
    result = optimize(replace(CAR, departure=leave), [replace(SLOT, price_per_kwh=-0.1), more_negative],
                      available_kw=4)
    np.testing.assert_allclose(result.plan.total_load_kw, [0, 4], atol=1e-6, rtol=0)
    assert result.plan.total_grid_kwh == pytest.approx(4)
    assert result.plan.vehicles[0].final_soc == pytest.approx(0.5)
    assert result.savings_amount == pytest.approx(4.4)
    assert result.savings_fraction is None


def test_zero_demand_has_exactly_zero_output_without_solver():
    car = replace(CAR, target_soc=CAR.initial_soc, max_kw=0)
    result = optimize(car, [SLOT], available_kw=0)
    assert result.plan.solver is None
    assert result.plan.status == "optimal"
    assert result.plan.total_grid_kwh == result.plan.total_cost == 0
    assert result.plan.vehicles[0].power_kw.tolist() == [0]
    assert result.plan.vehicles[0].battery_kwh.tolist() == [6, 6]
    assert result.plan.vehicles[0].estimated_completion == START


def test_incomplete_immediate_baseline_with_stable_arrival_ties():
    leave = END + timedelta(hours=1)
    long = replace(CAR, departure=leave)
    urgent = replace(CAR, name="Urgent")
    slots = [SLOT, TariffInterval(END, leave, 0.75)]
    result = optimize([long, urgent], slots, available_kw=4)
    assert result.plan.all_targets_met
    assert result.baseline.validation.passed
    assert result.baseline.status == "partial"
    assert result.baseline.vehicles[1].unmet_battery_kwh == pytest.approx(4)
    assert result.baseline.vehicles[1].estimated_completion is None
    assert result.savings_amount is None
    assert result.savings_fraction is None
    reversed_order = optimize([urgent, long], slots, available_kw=4)
    assert reversed_order.baseline.all_targets_met


def test_capacity_shortfall_in_window_and_vehicle_power_are_distinct():
    short = replace(CAR, departure=START + timedelta(minutes=30))
    with pytest.raises(InfeasibleSchedule) as time_error:
        optimize(short, [SLOT], available_kw=4)
    assert time_error.value.reason == "insufficient_charging_time"
    assert time_error.value.vehicle == CAR.name
    with pytest.raises(InfeasibleSchedule) as power_error:
        optimize(replace(CAR, max_kw=2), [SLOT], available_kw=8)
    assert power_error.value.reason == "insufficient_vehicle_power"


def test_combination_of_local_limits_can_make_one_vehicle_infeasible():
    half_hour = START + timedelta(minutes=30)
    available = [PowerInterval(START, half_hour, 0), PowerInterval(half_hour, END, 8)]
    with pytest.raises(InfeasibleSchedule) as error:
        optimize(CAR, [SLOT], available_kw=available)
    assert error.value.reason == "insufficient_individual_capacity"


@pytest.mark.parametrize("solver", SOLVERS)
def test_shared_capacity_is_the_identifiable_conflict(solver):
    with pytest.raises(InfeasibleSchedule) as error:
        optimize([CAR, replace(CAR, name="B")], [SLOT], available_kw=4, solver=solver)
    assert error.value.reason == "shared_capacity"
    assert error.value.vehicle is None


@pytest.mark.parametrize(("kwargs", "series"), [
    ({"available_kw": [PowerInterval(START, START + timedelta(minutes=30), 5)]}, "available_kw"),
    ({"total_kw": [PowerInterval(START + timedelta(minutes=30), END, 5)]}, "total_kw"),
    ({"total_kw": 5, "base_kw": [PowerInterval(START, START + timedelta(minutes=30), 2)]}, "base_kw"),
])
def test_capacity_series_must_cover_the_plan(kwargs, series):
    with pytest.raises(CoverageError) as error:
        optimize(CAR, [SLOT], **kwargs)
    assert error.value.series == series


def test_tariffs_must_cover_the_plan():
    with pytest.raises(CoverageError) as error:
        optimize(CAR, [replace(SLOT, end=START + timedelta(minutes=15))], available_kw=4)
    assert error.value.series == "tariff"


@pytest.mark.parametrize("kwargs", [
    {"total_kw": 4, "available_kw": 4},
    {"available_kw": 4, "base_kw": 1},
    {"total_kw": 3, "base_kw": 4},
    {"available_kw": float("nan")},
    {"available_kw": [PowerInterval(START, END, -1)]},
])
def test_invalid_capacity_inputs(kwargs):
    with pytest.raises(InputError):
        optimize(CAR, [SLOT], **kwargs)


@pytest.mark.parametrize(("car", "message"), [
    (replace(CAR, target_soc=0.2), "cannot discharge"),
    (replace(CAR, efficiency=0), "efficiency"),
    (replace(CAR, arrival=START.replace(tzinfo=None)), "UTC offset"),
    (replace(CAR, departure=START), "departure must be after arrival"),
])
def test_invalid_vehicle_inputs(car, message):
    with pytest.raises(InputError, match=message):
        optimize(car, [SLOT], available_kw=4)


@pytest.mark.parametrize(("rows", "error", "message"), [
    ("2026-12-12T00:00+08:00,2026-12-12T00:30+08:00,0.3\n" * 2, InputError, "duplicate"),
    ("2026-12-12T00:00+08:00,2026-12-12T00:30+08:00,0.3\n"
     "2026-12-12T00:45+08:00,2026-12-12T01:00+08:00,0.7\n", CoverageError, "gap"),
    ("2026-12-12T00:00,2026-12-12T00:30,0.3\n", InputError, "UTC offset"),
    ("2026-12-12T00:00+08:00,2026-12-12T00:30+08:00,wrong\n", InputError, "CSV line 2"),
    ("2026-12-12T00:00+08:00,2026-12-12T00:30+08:00,nan\n", InputError, "finite number"),
])
def test_csv_rejects_bad_data(tmp_path, rows, error, message):
    data = tmp_path / "tariff.csv"
    data.write_text("start,end,price_per_kwh\n" + rows, encoding="utf-8")
    with pytest.raises(error, match=message):
        load_tariff_csv(data)


def test_solver_failure_is_distinct_from_infeasibility(monkeypatch):
    def fail(problem, **kwargs):
        raise cp.SolverError("test solver failure")

    monkeypatch.setattr(cp.Problem, "solve", fail)
    with pytest.raises(SolverFailure, match="CLARABEL failed during minimum cost"):
        optimize(CAR, [SLOT], available_kw=4)


def test_inaccurate_status_is_rejected(monkeypatch):
    def inaccurate(problem, **kwargs):
        problem._status = cp.OPTIMAL_INACCURATE
        return 2.0

    monkeypatch.setattr(cp.Problem, "solve", inaccurate)
    with pytest.raises(PrecisionError, match="optimal_inaccurate"):
        optimize(CAR, [SLOT], available_kw=4)


def test_unexplained_infeasibility_stays_undetermined(monkeypatch):
    def infeasible(problem, **kwargs):
        problem._status = cp.INFEASIBLE
        return float("inf")

    monkeypatch.setattr(cp.Problem, "solve", infeasible)
    with pytest.raises(InfeasibleSchedule) as error:
        optimize(CAR, [SLOT], available_kw=4)
    assert error.value.reason == "undetermined"


@pytest.mark.parametrize(("power", "cost", "message"), [
    (np.array([[4.1]]), 2.05, "plan failed validation"),
    (np.array([[3.9]]), 1.95, "plan failed validation"),
    (np.array([[np.nan]]), None, "invalid power matrix"),
    (np.array([[4.0]]), np.inf, "reference cost is not finite"),
    (np.array([[4.0]]), 2.5, "cost error"),
])
def test_invalid_solver_output_is_rejected(power, cost, message):
    case = _prepare(CAR, [SLOT], available_kw=4, total_kw=None, base_kw=None)
    with pytest.raises(PrecisionError, match=message):
        _evaluate(case, power, status="optimal", solver="CLARABEL", reference_cost=cost)


def test_early_stage_is_independently_checked_against_cost_cap(monkeypatch):
    actual_solve = cp.Problem.solve
    calls = 0

    def fake_expensive_early_plan(problem, **kwargs):
        nonlocal calls
        calls += 1
        value = actual_solve(problem, **kwargs)
        if calls == 2:
            problem.variables()[0].save_value(np.array([[4.0, 0.0]]))
        return value

    monkeypatch.setattr(cp.Problem, "solve", fake_expensive_early_plan)
    leave = END + timedelta(hours=1)
    with pytest.raises(PrecisionError) as error:
        optimize(replace(CAR, departure=leave), [SLOT, TariffInterval(END, leave, 0.2)], available_kw=4)
    check = error.value.validation
    assert check.max_power_residual_kw == 0
    assert check.max_energy_residual_kwh == pytest.approx(0, abs=1e-12)
    assert check.cost_error == pytest.approx(1.2)
    assert not check.passed
