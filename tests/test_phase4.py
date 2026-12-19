import csv
from datetime import datetime, timedelta, timezone
from io import StringIO

import numpy as np
import pytest

from chargeopt import InfeasibleSchedule, InputError, PowerInterval, PrecisionError, TariffInterval, Vehicle, optimize
from chargeopt import _inputs, _optimizer
from chargeopt_web import data


START = datetime(2026, 12, 12, 23, 45, tzinfo=timezone(timedelta(hours=8)))
MID = START + timedelta(minutes=30)
END = MID + timedelta(minutes=90)
CAR = Vehicle("家庭车辆", START, END, 25, .2, .29, 4, .75)
TARIFF = [TariffInterval(START, MID, 1.), TariffInterval(MID, END, .2)]
BASE = [PowerInterval(START, MID, 2), PowerInterval(MID, END, .5)]


@pytest.mark.parametrize("solver", ["CLARABEL", "HIGHS"])
@pytest.mark.parametrize(("strategy", "weights", "early_kwh"), [
    ("economy", {}, 0.), ("fast", {}, 2.), ("balanced", {"cost_weight": 0.}, 2.),
    ("balanced", {"cost_weight": 1.}, 0.), ("balanced", {"cost_weight": 1 / 3}, None),
    ("grid_friendly", {"peak_weight": 0.}, 0.), ("grid_friendly", {"peak_weight": 1.}, .1875),
])
def test_closed_form_across_strategies_and_solvers(solver, strategy, weights, early_kwh):
    result = optimize(CAR, TARIFF, total_kw=6, base_kw=BASE, strategy=strategy, solver=solver, **weights)
    battery = result.plan.vehicles[0]
    x = float(battery.power_kw[0]) * .5
    y = float(battery.power_kw[1]) * 1.5
    assert result.plan.validation.passed and result.plan.all_targets_met
    assert x + y == pytest.approx(3, abs=1e-7)
    assert battery.battery_kwh.tolist() == pytest.approx([5, 5 + x * .75, 7.25])
    assert battery.final_soc == pytest.approx(.29)
    assert result.plan.total_cost == pytest.approx(.6 + .8 * x)
    assert result.plan.delay_kwh_hours == pytest.approx(3.75 - x)
    assert result.plan.facility_peak_kw == pytest.approx(max(2 + 2 * x, .5 + y / 1.5))
    if early_kwh is None:
        assert (x / 3) / 3 + (3.75 - x) / 6 * 2 / 3 == pytest.approx(5 / 12)
    else:
        assert x == pytest.approx(early_kwh, abs=1e-6)
    if strategy == "economy":
        assert abs(result.plan.total_cost - result.minimum_cost) <= result.cost_tolerance


def test_vectorized_baseline_matches_independent_greedy_order():
    # Late arrival first in caller order, plus two vehicles tied at arrival.
    vehicles = [
        Vehicle("Late", MID, END, 10, .2, .5, 2.7, .8),
        Vehicle("Tie-1", START, MID, 10, .2, .45, 4, .85),
        Vehicle("Tie-2", START, END, 10, .3, .5, 4, .9),
    ]
    case = _inputs._prepare(vehicles, TARIFF, available_kw=4.5, total_kw=None, base_kw=None)
    left = [(car.target_soc - car.initial_soc) * car.capacity_kwh / car.efficiency for car in vehicles]
    expected = np.zeros((3, 2))
    for t, (slot, hours) in enumerate(zip(TARIFF, (.5, 1.5), strict=True)):
        available = 4.5
        for i in (1, 2, 0):
            car = vehicles[i]
            want = min(car.max_kw, left[i] / hours) if car.arrival <= slot.start < car.departure else 0.
            expected[i, t] = min(want, available)
            left[i] -= expected[i, t] * hours
            available -= expected[i, t]
    result = _optimizer._immediate_plan(case)
    np.testing.assert_allclose([car.power_kw for car in result.vehicles], expected, atol=1e-12)
    assert result.status == "partial" and result.validation.passed


@pytest.mark.parametrize("solver", ["CLARABEL", "HIGHS"])
def test_positive_below_tolerance_demand_has_exact_zero_supply_diagnosis(solver):
    very_short = START + timedelta(minutes=1)
    car = Vehicle("Small", START, very_short, 20, .2, .200000000005, 4, 1)
    with pytest.raises(InfeasibleSchedule) as exc:
        optimize(car, [TariffInterval(START, very_short, .5)], available_kw=0, solver=solver)
    assert exc.value.reason == "insufficient_charging_time"


@pytest.mark.parametrize("value", ["=1+1", "+文本", "-文本", "@文本", "  ＝文本", "\t标签", "\r标签", "\n标签"])
def test_csv_literal_escaping_keeps_negative_numbers_and_chinese(value):
    content = data.csv_bytes(("vehicle_id", "cost_cny", "status"),
                             [{"vehicle_id": value, "cost_cny": -.3, "status": '已通过, "中文"'}])
    assert content.startswith(b"\xef\xbb\xbf")
    [row] = list(csv.DictReader(StringIO(content.decode("utf-8-sig"))))
    assert row == {"vehicle_id": "'" + value, "cost_cny": "-0.3", "status": '已通过, "中文"'}


@pytest.mark.parametrize("value", ["2026-12-12T23:45+07:60", "2026-12-12T23:45-00:00"])
def test_vehicle_and_capacity_reject_ambiguous_offsets(value):
    vehicle = dict(zip(data.VEHICLE_FIELDS, ("EV", 25, 20, 29, 4, 75, value, END.isoformat()), strict=True))
    with pytest.raises(InputError, match="UTC offset"):
        data.vehicles_from_rows([vehicle], explicit=True)
    with pytest.raises(InputError, match="UTC offset"):
        data.power_from_rows([{"start": value, "end": END.isoformat(), "kw": 4}], explicit=True)


def test_duplicate_vehicle_id_is_rejected_in_web_import():
    row = dict(zip(data.VEHICLE_FIELDS, ("重复", 25, 20, 29, 4, 75, START.isoformat(), END.isoformat()), strict=True))
    with pytest.raises(InputError, match="distinct identifier"):
        data.vehicles_from_rows([row, row], explicit=True)


@pytest.mark.parametrize("highs_installed", [True, False])
def test_web_retry_only_accepts_validated_independent_solver(monkeypatch, highs_installed):
    calls = []

    original = _optimizer._optimize_case

    def precision_once(case, solver, *args):
        calls.append(solver)
        if solver == "CLARABEL":
            raise PrecisionError("early charging precision")
        return original(case, solver, *args)

    monkeypatch.setattr(_optimizer, "_optimize_case", precision_once)
    monkeypatch.setattr(_optimizer.cp, "installed_solvers", lambda: ["CLARABEL", "HIGHS"] if highs_installed else ["CLARABEL"])
    req = data.Request((CAR,), data.TariffPlan("custom", intervals=tuple(TARIFF)), (("available_kw", 4),),
                       "economy", .5, .5)
    if highs_installed:
        plan = req.run("economy").plan
        assert calls == ["CLARABEL", "HIGHS"] and plan.solver == "HIGHS" and plan.validation.passed
    else:
        with pytest.raises(PrecisionError, match="early charging"):
            req.run("economy")
        assert calls == ["CLARABEL"]


def test_figures_take_core_values_on_uneven_midnight_grid():
    pytest.importorskip("streamlit")
    pytest.importorskip("pandas")
    pytest.importorskip("plotly")
    from chargeopt_web.results import load_figure, price_figure

    def en(zh, english):
        return english

    result = optimize(CAR, TARIFF, available_kw=4)
    chart = price_figure(result.intervals, en, result.plan)
    rates, load = chart.data
    assert rates.line.shape == load.line.shape == "hv"
    assert list(rates.x) == ["2026-12-12 23:45:00", "2026-12-13 00:15:00", "2026-12-13 01:45:00"]
    assert list(rates.y) == [1., .2, .2]
    assert list(load.y) == pytest.approx([*result.plan.total_load_kw, result.plan.total_load_kw[-1]])
    assert "Facility load" not in [trace.name for trace in load_figure(result, en).data]
    known = optimize(CAR, TARIFF, total_kw=6, base_kw=BASE)
    facility = next(trace for trace in load_figure(known, en).data if trace.name == "Facility load")
    assert list(facility.y) == pytest.approx([*known.plan.facility_load_kw, known.plan.facility_load_kw[-1]])
