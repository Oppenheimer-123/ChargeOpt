"""Recovery must preserve the full model and the distinction between errors."""

from dataclasses import replace
from datetime import datetime, timedelta, timezone

import cvxpy as cp
import pytest

from chargeopt import (
    InfeasibleSchedule, InputError, PrecisionError, SolverFailure, Vehicle, fixed_tariff, optimize,
)
from chargeopt import _optimizer as engine


START = datetime(2026, 12, 13, tzinfo=timezone.utc)
CAR = Vehicle("A", START, START + timedelta(hours=2), 20, .2, .5, 4, 1)
PRICE = fixed_tariff(.6)


def test_auto_restarts_both_stages_even_for_one_shot_input(monkeypatch):
    calls = []
    original = engine._solve_lp

    def interrupt(problem, solver, stage, **kwargs):
        calls.append((solver, stage))
        if solver == "CLARABEL" and stage == "early charging":
            raise PrecisionError("inaccurate second stage")
        return original(problem, solver, stage, **kwargs)

    monkeypatch.setattr(engine, "_solve_lp", interrupt)
    from chargeopt import TariffInterval
    mid = START + timedelta(hours=1)
    prices = [TariffInterval(START, mid, 1), TariffInterval(mid, CAR.departure, .3)]
    r = optimize(iter([CAR]), iter(prices), available_kw=4, solver="AUTO")
    assert calls == [(s, stage) for s in ("CLARABEL", "HIGHS")
                     for stage in ("minimum cost", "early charging")]
    assert r.plan.solver == "HIGHS" and "inaccurate second stage" in r.fallback_reason
    assert r.minimum_cost == pytest.approx(3.2)
    assert abs(r.plan.total_cost - r.minimum_cost) <= r.cost_tolerance
    assert r.plan.validation.passed and r.baseline.validation.passed


@pytest.mark.parametrize("strategy", ["economy", "fast", "balanced", "grid_friendly"])
def test_auto_recovers_solver_failure(monkeypatch, strategy):
    original = cp.Problem.solve

    def unavailable(problem, **kwargs):
        if kwargs["solver"] == "CLARABEL":
            raise cp.SolverError("unavailable")
        return original(problem, **kwargs)

    monkeypatch.setattr(cp.Problem, "solve", unavailable)
    r = optimize(CAR, PRICE, available_kw=4, solver="AUTO", strategy=strategy)
    assert r.plan.solver == "HIGHS" and "unavailable" in r.fallback_reason
    assert r.plan.validation.passed and r.plan.all_targets_met and r.strategy == strategy


@pytest.mark.parametrize("options,expected", [({}, "CLARABEL"), ({"solver": "CLARABEL"}, "CLARABEL"),
                                               ({"solver": "HIGHS"}, "HIGHS")])
def test_single_solver_never_switches(monkeypatch, options, expected):
    calls = []

    def fail(problem, **kwargs):
        calls.append(kwargs["solver"])
        raise cp.SolverError("test failure")

    monkeypatch.setattr(cp.Problem, "solve", fail)
    with pytest.raises(SolverFailure):
        optimize(CAR, PRICE, available_kw=4, **options)
    assert calls == [expected]


def test_auto_preserves_infeasibility_and_bad_inputs(monkeypatch):
    calls = []
    original = engine._optimize_case

    def count(case, solver, *args):
        calls.append(solver)
        return original(case, solver, *args)

    monkeypatch.setattr(engine, "_optimize_case", count)
    with pytest.raises(InputError):
        optimize(CAR, PRICE, available_kw=-1, solver="AUTO")
    assert not calls
    with pytest.raises(InfeasibleSchedule) as err:
        optimize([CAR, replace(CAR, name="B")], PRICE, available_kw=4, solver="AUTO")
    assert err.value.reason == "shared_capacity" and calls == ["CLARABEL"]


def test_reject_both_invalid_plans_and_retain_diagnostics(monkeypatch):
    original = engine._solve_lp

    def corrupt(problem, solver, stage, **kwargs):
        value = original(problem, solver, stage, **kwargs)
        problem.variables()[0].value *= 0
        return value

    monkeypatch.setattr(engine, "_solve_lp", corrupt)
    with pytest.raises(PrecisionError, match="CLARABEL.*HIGHS") as err:
        optimize(CAR, PRICE, available_kw=4, solver="AUTO")
    assert err.value.validation.terminal_shortfall_kwh == pytest.approx(6)
    assert isinstance(err.value.__cause__, PrecisionError)


def test_auto_success_and_zero_demand():
    r = optimize(CAR, PRICE, available_kw=4, solver="AUTO")
    assert r.plan.solver == "CLARABEL" and r.fallback_reason is None
    r = optimize(replace(CAR, target_soc=.2), PRICE, available_kw=0, solver="AUTO")
    assert r.plan.solver is None and r.fallback_reason is None


def test_backup_reports_shared_capacity(monkeypatch):
    original = engine._solve_lp

    def fail_once(problem, solver, stage, **kwargs):
        if solver == "CLARABEL":
            raise SolverFailure("interrupted")
        return original(problem, solver, stage, **kwargs)

    monkeypatch.setattr(engine, "_solve_lp", fail_once)
    with pytest.raises(InfeasibleSchedule, match="interrupted.*HIGHS") as err:
        optimize([CAR, replace(CAR, name="B")], PRICE, available_kw=4, solver="AUTO")
    assert err.value.reason == "shared_capacity"
