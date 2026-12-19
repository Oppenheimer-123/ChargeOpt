from datetime import datetime, timedelta
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
pytest.importorskip("plotly")
pytest.importorskip("pandas")

from streamlit.testing.v1 import AppTest

from chargeopt import InputError, SolverFailure, fixed_tariff
from chargeopt_web.data import (LOCAL, POWER_FIELDS, STRATEGIES, VEHICLE_FIELDS, Request, comparison_rows, csv_bytes,
                                csv_rows, plan_csv, power_from_rows, tariff_from_upload, vehicles_from_rows)


ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "chargeopt_web" / "app.py"
FIRST = datetime(2026, 12, 12, 23, tzinfo=LOCAL)
SECOND = FIRST + timedelta(hours=1)
LAST = FIRST + timedelta(hours=2)


def row(name, arrival=FIRST, departure=LAST):
    return dict(zip(VEHICLE_FIELDS, (name, 20, 20, 40, 4, 100, arrival.isoformat(), departure.isoformat()), strict=True))


@pytest.fixture
def app():
    return AppTest.from_file(str(APP), default_timeout=30).run()


def test_personal_language_and_stale_output(app):
    app.number_input(key="personal-target").set_value(52.).run()
    app.radio(key="language").set_value("English").run()
    assert app.number_input(key="personal-target").value == 52.
    app.button(key="personal-run").click().run()
    request, runs, _ = app.session_state["personal-result"]
    assert request.vehicles[0].target_soc == .52
    assert runs["economy"].plan.validation.passed
    assert runs["economy"].plan.facility_peak_kw is None
    assert runs["economy"].intervals[0].start.astimezone(LOCAL).date() != (
        runs["economy"].intervals[-1].end.astimezone(LOCAL).date())
    app.number_input(key="personal-target").set_value(53.).run()
    assert any("Inputs changed" in message.value for message in app.warning)
    assert not len(app.metric)
    assert not any("personal-plan-download" in item.proto.id for item in app.get("download_button"))


def test_fleet_table_and_compare_weights(app):
    editor_key = "fleet-vehicles-editor-0"
    app.session_state[editor_key] = {"edited_rows": {"0": {"target_soc_pct": 48}},
                                     "added_rows": [], "deleted_rows": [1]}
    app.slider(key="fleet-cost-weight").set_value(.7)
    app.slider(key="fleet-peak-weight").set_value(.8)
    app.button(key="fleet-compare").click().run()
    request, results, compared = app.session_state["fleet-result"]
    assert compared and tuple(results) == STRATEGIES
    assert [v.target_soc for v in request.vehicles] == [.48]
    assert results["balanced"].cost_weight == .7
    assert results["grid_friendly"].peak_weight == .8
    assert all(item.plan.validation.passed for item in results.values())
    assert len(comparison_rows(results)) == 4


def test_template_edit_and_negative_cost(app):
    app.selectbox(key="personal-template").select("fixed").run()
    app.button(key="personal-template-apply").click().run()
    assert app.radio(key="personal-tariff-mode").value == "fixed"
    app.number_input(key="personal-price").set_value(-.35)
    app.button(key="personal-run").click().run()
    _, runs, _ = app.session_state["personal-result"]
    result = runs["economy"]
    assert result.tariff_mode == "fixed" and result.tariff_is_demo
    assert result.plan.total_cost < 0 and result.savings_fraction is None


@pytest.mark.parametrize("mode", ["peak_valley", "peak_flat_valley", "custom"])
def test_non_csv_modes_through_page(app, mode):
    app.radio(key="personal-tariff-mode").set_value(mode).run()
    app.button(key="personal-run").click().run()
    _, results, _ = app.session_state["personal-result"]
    assert results["economy"].tariff_mode == mode
    assert not app.exception


def test_invalid_inputs_and_infeasibility_hide_previous_plan(app):
    app.button(key="personal-run").click().run()
    app.number_input(key="personal-available-constant").set_value(0.)
    app.button(key="personal-run").click().run()
    assert len(app.error) == 1
    assert not len(app.metric)
    app.number_input(key="personal-target").set_value(10.)
    app.number_input(key="personal-available-constant").set_value(7.)
    app.button(key="personal-run").click().run()
    assert "仅支持充电" in app.error[0].value
    assert not app.exception


def test_solver_failure_without_traceback(app, monkeypatch):
    app.button(key="personal-run").click().run()

    def failed(self, strategy):
        raise SolverFailure("solver unavailable")

    monkeypatch.setattr(Request, "run", failed)
    app.button(key="personal-run").click().run()
    assert not len(app.metric) and not len(app.exception)
    assert "求解器" in app.error[0].value


def test_upload_inputs_and_full_precision_schedule():
    fleet = vehicles_from_rows(csv_rows(csv_bytes(VEHICLE_FIELDS, [row("A"), row("B")]), VEHICLE_FIELDS),
                               explicit=True)
    rate = tariff_from_upload(
        b"start,end,price_per_kwh\n2026-12-12T23:00+08:00,2026-12-13T01:00+08:00,-0.6\n"
    )
    power_rows = [{"start": FIRST.isoformat(), "end": LAST.isoformat(), "kw": 8}]
    supply = power_from_rows(csv_rows(csv_bytes(POWER_FIELDS, power_rows), POWER_FIELDS), explicit=True)
    result = Request(fleet, rate, (("total_kw", supply), ("base_kw", 1)), "balanced", .7, .5).run("balanced")
    assert result.plan.facility_peak_kw is not None
    exported = plan_csv(result).decode("utf-8-sig")
    assert FIRST.isoformat() in exported and LAST.isoformat() in exported
    assert str(float(result.plan.vehicles[0].power_kw[0])) in exported
    assert result.plan.total_cost < 0
    with pytest.raises(InputError):
        csv_rows(b"vehicle_id,capacity_kwh\nA,40\n", VEHICLE_FIELDS)


def test_uncomparable_partial_immediate_plan():
    fleet = vehicles_from_rows([row("Flexible"), row("Urgent", departure=SECOND)])
    result = Request(fleet, fixed_tariff(.6), (("available_kw", 4),), "economy", .5, .5).run("economy")
    assert result.plan.all_targets_met
    assert not result.baseline.all_targets_met
    assert result.baseline.vehicles[1].unmet_battery_kwh == pytest.approx(4)
    assert result.savings_amount is None and result.savings_fraction is None
