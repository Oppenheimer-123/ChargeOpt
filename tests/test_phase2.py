from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

from chargeopt import (
    CoverageError, DailyBand, InfeasibleSchedule, InputError, PowerInterval, TariffInterval, Vehicle,
    csv_tariff, custom_tariff, fixed_tariff, load_tariff_csv, optimize, peak_flat_valley_tariff,
    peak_valley_tariff, tariff_template,
)


LOCAL = timezone(timedelta(hours=8))
START = datetime(2026, 12, 12, 22, tzinfo=LOCAL)
EDGES = [START + timedelta(hours=i) for i in range(9)]
CAR = Vehicle("A", EDGES[0], EDGES[2], 20, .2, .4, 4, 1)
PRICES = [TariffInterval(EDGES[0], EDGES[1], 1.0),
          TariffInterval(EDGES[1], EDGES[2], .2)]
STRATEGIES = ("economy", "fast", "balanced", "grid_friendly")


def test_fixed_tariff_covers_fleet_horizon_and_permits_early_charging():
    car = replace(CAR, departure=EDGES[3])
    result = optimize(car, fixed_tariff(.6), available_kw=4)
    assert result.tariff_mode == "fixed"
    assert result.strategy == "economy"
    assert result.plan.total_cost == pytest.approx(2.4)
    assert result.plan.vehicles[0].estimated_completion == EDGES[1]
    np.testing.assert_allclose(result.plan.total_load_kw, [4, 0, 0], atol=1e-6)
    assert result.plan.validation.passed


def test_daily_tariff_repeats_across_dates_with_discontinuous_windows():
    tariff = peak_valley_tariff(
        1, .3, peak=[("07:00", "10:00"), ("17:00", "23:00")],
        valley=[("23:00", "07:00"), ("10:00", "17:00")], tz=LOCAL,
    )
    slots = tariff.intervals_for(START, START + timedelta(hours=30))
    assert [s.price_per_kwh for s in slots] == [1, .3, .3, 1, .3, 1, .3, .3]
    assert slots[0].start == START
    assert slots[-1].end == START + timedelta(hours=30)
    assert all(left.end == right.start for left, right in zip(slots, slots[1:]))
    result = optimize(CAR, tariff, available_kw=4)
    assert result.tariff_mode == "peak_valley"
    assert result.plan.total_cost == pytest.approx(1.2)


def test_peak_flat_valley_assignment():
    tariff = peak_flat_valley_tariff(
        1, .65, .25, peak=[("08:00", "20:00")], flat=[("20:00", "23:00")],
        valley=[("23:00", "08:00")], tz=LOCAL,
    )
    slots = tariff.intervals_for(START - timedelta(hours=3), EDGES[3])
    assert [s.price_per_kwh for s in slots] == [1, .65, .25, .25]
    assert optimize(CAR, tariff, available_kw=4).tariff_mode == "peak_flat_valley"


@pytest.mark.parametrize(("peak", "valley", "error"), [
    ([("08:00", "16:00")], [("17:00", "08:00")], CoverageError),
    ([("08:00", "17:00")], [("16:00", "08:00")], InputError),
    ([("24:00", "17:00")], [("17:00", "08:00")], InputError),
])
def test_daily_tariff_rejects_unknown_or_ambiguous_windows(peak, valley, error):
    with pytest.raises(error):
        peak_valley_tariff(1, .2, peak=peak, valley=valley, tz=LOCAL)


@pytest.mark.parametrize("name", ["fixed", "peak_valley", "peak_flat_valley", "high_peak_spread"])
def test_templates_are_demo_rates_and_can_be_edited(name):
    template = tariff_template(name, tz=LOCAL)
    assert template.is_demo
    assert optimize(CAR, template, available_kw=4).tariff_is_demo
    if name == "fixed":
        edited = replace(template, price_per_kwh=-.2, interval_minutes=30)
        result = optimize(CAR, edited, available_kw=4)
        assert result.plan.total_cost == pytest.approx(-.8)
        assert len(result.intervals) == 4
    else:
        local = datetime(2026, 12, 12, 8, tzinfo=LOCAL)
        car = replace(CAR, arrival=local, departure=local + timedelta(hours=1))
        edited = replace(template, bands=(DailyBand("00:00", "08:30", 0),
                                         DailyBand("08:30", "24:00", 2)))
        result = optimize(car, edited, available_kw=4)
        assert result.plan.total_cost == pytest.approx(4)
        assert len(result.intervals) == 2


def test_custom_and_csv_preserve_signed_prices_and_unequal_durations():
    path = Path(__file__).resolve().parents[1] / "examples" / "tariff-dynamic-demo.csv"
    source = csv_tariff(path)
    car = replace(CAR, arrival=source.intervals[0].start, departure=source.intervals[-1].end)
    csv_result = optimize(car, source, available_kw=4)
    custom_result = optimize(car, custom_tariff(reversed(source.intervals)), available_kw=4)
    assert csv_result.tariff_mode == "csv"
    assert custom_result.tariff_mode == "custom"
    assert [i.price_per_kwh for i in csv_result.intervals] == [.9, 0, -.1, .3]
    assert [(i.end - i.start).total_seconds() / 60 for i in csv_result.intervals] == [15, 45, 30, 60]
    assert csv_result.plan.total_cost == pytest.approx(-.20, abs=1e-7)
    assert custom_result.plan.total_cost == pytest.approx(csv_result.plan.total_cost)


@pytest.mark.parametrize(("row", "message"), [
    ("2026-12-12T22:00+08:00,2026-12-12T15:00Z,1", "inconsistent UTC offsets"),
    ("2026-12-12T22:00-00:00,2026-12-12T23:00+00:00,1", "known UTC offset"),
    ("2026-12-12T22:00+07:60,2026-12-12T23:00+08:00,1", "malformed UTC offset"),
    ("2026-12-12T22:00,2026-12-12T23:00,1", "UTC offset"),
    ("2026-12-12T22:00+08:00,2026-12-12T23:00+08:00", "wrong field count"),
    ("2026-12-12T22:00+08:00,2026-12-12T23:00+08:00,inf", "finite number"),
])
def test_csv_requires_complete_unambiguous_rows(tmp_path, row, message):
    path = tmp_path / "rates.csv"
    path.write_text("start,end,price_per_kwh\n" + row + "\n", encoding="utf-8")
    with pytest.raises(InputError, match=message):
        csv_tariff(path)


def test_csv_accepts_both_utc_spellings_and_optimize_checks_coverage(tmp_path):
    path = tmp_path / "rates.csv"
    path.write_text("start,end,price_per_kwh\n"
                    "2026-12-12T14:00Z,2026-12-12T15:00+00:00,1\n", encoding="utf-8")
    assert len(load_tariff_csv(path)) == 1
    with pytest.raises(CoverageError, match="complete charging horizon"):
        optimize(CAR, csv_tariff(path), available_kw=4)


@pytest.mark.parametrize("solver", ("CLARABEL", "HIGHS"))
@pytest.mark.parametrize("strategy", STRATEGIES)
def test_all_strategies_match_analytic_physical_results(solver, strategy):
    weights = {"peak_weight": .25} if strategy == "grid_friendly" else {}
    result = optimize(CAR, PRICES, available_kw=4, strategy=strategy, solver=solver, **weights)
    expected = [4, 0] if strategy == "fast" else [0, 4]
    np.testing.assert_allclose(result.plan.total_load_kw, expected, atol=1e-6)
    assert result.plan.total_grid_kwh == pytest.approx(4)
    assert result.plan.all_targets_met and result.plan.validation.passed
    assert result.plan.facility_peak_kw is None
    assert result.plan.charging_peak_kw == pytest.approx(4)
    assert result.plan.delay_kwh_hours == pytest.approx(2 if strategy == "fast" else 6)
    assert result.strategy == strategy
    assert (result.minimum_cost is not None) == (strategy == "economy")


def test_equal_grid_objectives_allow_distinct_feasible_plans():
    for solver in ("CLARABEL", "HIGHS"):
        result = optimize(CAR, PRICES, available_kw=4, strategy="grid_friendly", solver=solver)
        first_slot_kwh = result.plan.total_load_kw[0]
        objective = .5 * (first_slot_kwh + result.plan.charging_peak_kw) / 4
        assert objective == pytest.approx(.5)
        assert result.plan.validation.passed and result.plan.all_targets_met


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_zero_demand_and_negative_price(strategy):
    empty = replace(CAR, target_soc=CAR.initial_soc, max_kw=0)
    result = optimize(empty, fixed_tariff(-1), total_kw=3, base_kw=2, strategy=strategy)
    assert result.plan.solver is None
    assert result.plan.total_cost == result.plan.charging_peak_kw == 0
    assert result.plan.facility_peak_kw == 2
    assert result.plan.all_targets_met and result.plan.validation.passed


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_all_strategies_diagnose_shared_infeasibility(strategy):
    car = replace(CAR, departure=EDGES[1])
    with pytest.raises(InfeasibleSchedule) as error:
        optimize([car, replace(car, name="B")], fixed_tariff(.4), available_kw=4, strategy=strategy)
    assert error.value.reason == "shared_capacity"


@pytest.mark.parametrize(("strategy", "kwarg", "expected"), [
    ("balanced", {"cost_weight": 0}, [4, 0]),
    ("balanced", {"cost_weight": 1}, [0, 4]),
    ("grid_friendly", {"peak_weight": 0}, [0, 4]),
    ("grid_friendly", {"peak_weight": 1}, [2, 2]),
])
def test_weight_endpoints(strategy, kwarg, expected):
    result = optimize(CAR, PRICES, available_kw=4, strategy=strategy, **kwarg)
    np.testing.assert_allclose(result.plan.total_load_kw, expected, atol=1e-6)
    assert result.plan.validation.passed
    for weight, value in kwarg.items():
        assert getattr(result, weight) == value


@pytest.mark.parametrize("kwarg", [
    {"strategy": "fast", "cost_weight": .5},
    {"strategy": "balanced", "cost_weight": -1},
    {"strategy": "balanced", "cost_weight": float("nan")},
    {"strategy": "grid_friendly", "peak_weight": 1.01},
])
def test_invalid_weights(kwarg):
    with pytest.raises(InputError):
        optimize(CAR, PRICES, available_kw=4, **kwarg)


@pytest.mark.parametrize("price", [-3, 0, 4])
def test_balanced_degenerates_to_fast_at_fixed_price(price):
    result = optimize(CAR, fixed_tariff(price), available_kw=4, strategy="balanced")
    np.testing.assert_allclose(result.plan.total_load_kw, [4, 0], atol=1e-6)
    assert result.plan.total_cost == pytest.approx(4 * price)


@pytest.mark.parametrize("scale", [1e-150, 1e150, 1e308])
def test_balanced_price_range_stays_well_scaled(scale):
    car = replace(CAR, target_soc=.225, max_kw=1)
    rates = [replace(PRICES[0], price_per_kwh=scale), replace(PRICES[1], price_per_kwh=-scale)]
    result = optimize(car, rates, available_kw=1, strategy="balanced", cost_weight=.75)
    np.testing.assert_allclose(result.plan.total_load_kw, [0, .5], atol=1e-6)
    assert result.plan.total_cost / scale == pytest.approx(-.5)
    assert result.plan.validation.passed


def test_fast_weights_use_elapsed_time_on_unequal_intervals():
    middle = START + timedelta(minutes=15)
    tariff = [TariffInterval(START, middle, 1), TariffInterval(middle, EDGES[2], .2)]
    result = optimize(CAR, tariff, available_kw=4, strategy="fast")
    np.testing.assert_allclose(result.plan.total_load_kw, [4, 12 / 7], atol=1e-6)
    assert result.plan.delay_kwh_hours == pytest.approx(1 * .125 + 3 * 1.125)


@pytest.mark.parametrize("solver", ("CLARABEL", "HIGHS"))
def test_grid_friendly_uses_real_base_and_reports_both_peaks(solver):
    base = [PowerInterval(EDGES[0], EDGES[1], 6), PowerInterval(EDGES[1], EDGES[2], 1)]
    rates = [replace(PRICES[0], price_per_kwh=.2), replace(PRICES[1], price_per_kwh=.6)]
    economy = optimize(CAR, rates, total_kw=10, base_kw=base, solver=solver)
    grid = optimize(CAR, rates, total_kw=10, base_kw=base, solver=solver,
                    strategy="grid_friendly", peak_weight=.90)
    assert economy.plan.facility_peak_kw == pytest.approx(10)
    assert grid.plan.facility_peak_kw == pytest.approx(6)
    assert grid.plan.charging_peak_kw == pytest.approx(4)
    assert grid.plan.total_cost > economy.plan.total_cost
    assert grid.baseline.facility_peak_kw == pytest.approx(10)
    assert grid.plan.validation.passed


def test_facility_peak_requires_explicit_base_even_when_total_limit_is_known():
    implicit = optimize(CAR, PRICES, total_kw=4, strategy="grid_friendly", peak_weight=1)
    explicit = optimize(CAR, PRICES, total_kw=4, base_kw=0, strategy="grid_friendly", peak_weight=1)
    assert implicit.plan.facility_peak_kw is None
    assert explicit.plan.facility_peak_kw == pytest.approx(explicit.plan.charging_peak_kw)


def test_old_tariff_call_and_strategy_default_are_unchanged():
    implicit = optimize(CAR, iter(PRICES), available_kw=4)
    explicit = optimize(CAR, custom_tariff(PRICES), available_kw=4, strategy="economy")
    assert implicit.strategy == explicit.strategy == "economy"
    assert implicit.tariff_mode == explicit.tariff_mode == "custom"
    assert implicit.minimum_cost == explicit.minimum_cost
    assert implicit.plan.total_cost == explicit.plan.total_cost
