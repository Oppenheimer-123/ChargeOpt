from dataclasses import replace
from datetime import datetime, timedelta, timezone

import cvxpy as cp
import numpy as np
import pytest

from .phase0 import (
    InfeasibleSchedule, InvalidSolution, Slot, Vehicle, comparison, demo_cases,
    immediate, load_tariff, prepare, solve, verify,
)


START = datetime(2026, 12, 11, 16, tzinfo=timezone.utc)
END = START + timedelta(hours=1)
CAR = Vehicle("A", START, END, 20, 0.3, 0.5, 4, 1)
SLOT = Slot(START, END, 0.5)


@pytest.mark.parametrize("solver", [cp.CLARABEL, cp.HIGHS])
def test_single_analytic_solution(solver):
    case, _ = demo_cases()
    assert case.hours.tolist() == [1, 0.5, 1.5]
    plan = solve(case, solver)
    np.testing.assert_allclose(plan.power, [[0, 4, 8 / 3]], atol=1e-6, rtol=0)
    np.testing.assert_allclose(plan.battery_kwh, [[20, 21.8, 25.4]], atol=1e-6, rtol=0)
    assert plan.cost == pytest.approx(2.60)
    assert plan.completion[0] == case.slots[-1].end
    baseline = immediate(case)
    assert baseline.cost == pytest.approx(5.40)
    assert baseline.completion[0] == case.slots[1].end
    assert comparison(plan, baseline) == pytest.approx((2.80, 2.80 / 5.40))


@pytest.mark.parametrize("solver", [cp.CLARABEL, cp.HIGHS])
def test_multi_analytic_solution(solver):
    _, case = demo_cases()
    plan = solve(case, solver)
    # The aggregate has a unique optimum even though vehicle allocations can differ.
    np.testing.assert_allclose(plan.power.sum(axis=0), [0, 4, 5, 4], atol=1e-6, rtol=0)
    np.testing.assert_allclose(plan.battery_kwh[:, -1], [25.4, 17.6], atol=1e-6, rtol=0)
    assert plan.cost == pytest.approx(6.45)
    np.testing.assert_allclose(immediate(case).power, [[5, 1, 0, 0], [0, 3, 4, 0]], atol=1e-6)
    assert immediate(case).cost == pytest.approx(9.70)


def test_align_vehicle_boundaries_and_signed_tariff():
    car = replace(CAR, arrival=START + timedelta(minutes=15),
                  departure=START + timedelta(minutes=45), target_soc=0.35)
    case = prepare([car, CAR], [replace(SLOT, price=-0.5)], available_kw=8)
    assert case.hours.tolist() == [0.25, 0.5, 0.25]
    plan = solve(case)
    np.testing.assert_allclose(plan.power[0], [0, 2, 0], atol=1e-6)
    np.testing.assert_allclose(plan.battery_kwh[:, -1], [7, 10], atol=1e-6)
    assert plan.cost == pytest.approx(-2.5)
    assert comparison(plan, immediate(case))[1] is None


def test_zero_demand_and_zero_capacity():
    case = prepare([replace(CAR, target_soc=CAR.initial_soc)], [SLOT], available_kw=0)
    plan = solve(case)
    assert plan.completion == (START,)
    assert plan.cost == pytest.approx(0, abs=1e-6)


def test_shared_capacity_infeasible_even_if_each_vehicle_fits_alone():
    case = prepare([CAR, replace(CAR, name="B")], [SLOT], available_kw=4)
    with pytest.raises(InfeasibleSchedule):
        solve(case)


def test_single_vehicle_window_too_short():
    case = prepare([replace(CAR, departure=START + timedelta(minutes=30))],
                   [SLOT], available_kw=4)
    with pytest.raises(InfeasibleSchedule):
        solve(case)


def test_baseline_with_unmet_target_is_excluded_from_savings():
    long_car = replace(CAR, departure=END + timedelta(hours=1))
    slots = [SLOT, Slot(END, long_car.departure, 0.75)]
    case = prepare([long_car, replace(CAR, name="Urgent")], slots, available_kw=4)
    plan = solve(case)
    np.testing.assert_allclose(plan.power, [[0, 4], [4, 0]], atol=1e-6)
    baseline = immediate(case)
    np.testing.assert_allclose(baseline.unmet_kwh, [0, 4])
    assert baseline.completion[1] is None
    assert comparison(plan, baseline) == (None, None)


@pytest.mark.parametrize("kwargs", [
    {"available_kw": 4, "base_kw": 1},
    {"total_kw": 3, "base_kw": 4},
    {"available_kw": [3, 4]},
])
def test_invalid_site_budget(kwargs):
    with pytest.raises(ValueError):
        prepare([CAR], [SLOT], **kwargs)


@pytest.mark.parametrize("car", [
    replace(CAR, target_soc=0.2),
    replace(CAR, efficiency=0),
    replace(CAR, departure=START),
])
def test_invalid_vehicle(car):
    with pytest.raises(ValueError, match="invalid"):
        prepare([car], [SLOT], available_kw=4)


@pytest.mark.parametrize(("rows", "message"), [
    ("2026-12-12T00:00+08:00,2026-12-12T00:30+08:00,0.3\n"
     "2026-12-12T00:45+08:00,2026-12-12T01:00+08:00,0.7\n", "gap"),
    ("2026-12-12T00:00+08:00,2026-12-12T00:30+08:00,0.3\n" * 2, "overlap or duplicate"),
    ("2026-12-12T00:00,2026-12-12T00:30,0.3\n", "UTC offset"),
    ("2026-12-12T00:00+08:00,2026-12-12T00:30+08:00,wrong\n", "CSV line 2"),
    ("2026-12-12T00:00+08:00,2026-12-12T00:30+08:00,nan\n", "invalid tariff"),
])
def test_bad_tariff_csv(tmp_path, rows, message):
    tariff = tmp_path / "tariff.csv"
    tariff.write_text("start,end,price_per_kwh\n" + rows, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_tariff(tariff)


def test_tariff_must_cover_whole_horizon():
    with pytest.raises(ValueError, match="complete charging horizon"):
        prepare([CAR], [replace(SLOT, end=START + timedelta(minutes=30))], available_kw=4)


def test_unsorted_slot_limits_follow_original_intervals():
    earlier = replace(SLOT, price=0.8)
    later = Slot(END, END + timedelta(hours=1), 0.2)
    car = replace(CAR, departure=later.end)
    case = prepare([car], [later, earlier], available_kw=[1, 4])
    np.testing.assert_allclose(solve(case).power, [[3, 1]], atol=1e-6)


def test_solver_error_becomes_invalid_solution():
    case = prepare([CAR], [SLOT], available_kw=4)
    with pytest.raises(InvalidSolution, match="not installed"):
        solve(case, "UNAVAILABLE_TEST_SOLVER")


def test_inaccurate_status_is_rejected(monkeypatch):
    def inaccurate(problem, **kwargs):
        problem._status = cp.OPTIMAL_INACCURATE
        return 2.0

    monkeypatch.setattr(cp.Problem, "solve", inaccurate)
    case = prepare([CAR], [SLOT], available_kw=4)
    with pytest.raises(InvalidSolution, match="optimal_inaccurate"):
        solve(case)


@pytest.mark.parametrize(("power", "cost", "message"), [
    (np.array([[4.1]]), 2.05, "residuals"),
    (np.array([[3.9]]), 1.95, "residuals"),
    (np.array([[np.nan]]), np.nan, "power matrix"),
    (np.array([[4.0]]), 2.5, "recomputed cost"),
])
def test_invalid_solution_is_rejected(power, cost, message):
    case = prepare([CAR], [SLOT], available_kw=4)
    with pytest.raises(InvalidSolution, match=message):
        verify(case, power, require_target=True, reported_cost=cost)
