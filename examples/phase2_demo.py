"""Reproduce the Phase 2 simulated cases and display strategy trade-offs."""

import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path

from chargeopt import (
    OptimizationResult, PowerInterval, TariffInterval, Vehicle, csv_tariff, custom_tariff,
    fixed_tariff, optimize, peak_valley_tariff,
)


LOCAL = timezone(timedelta(hours=8))


def display(label: str, result: OptimizationResult) -> None:
    plan = result.plan
    completion = "/".join(
        car.estimated_completion.astimezone(LOCAL).strftime("%m-%d %H:%M")
        if car.estimated_completion else "-" for car in plan.vehicles
    )
    facility = "-" if plan.facility_peak_kw is None else f"{plan.facility_peak_kw:.3f}"
    print(f"{label:2} {result.tariff_mode:12} {result.strategy:14} "
          f"cost={plan.total_cost:6.3f} completion={completion:24} "
          f"EV peak={plan.charging_peak_kw:.3f} facility peak={facility:5} "
          f"delay={plan.delay_kwh_hours:.3f} residual="
          f"{plan.validation.max_power_residual_kw:.2g}kW/"
          f"{plan.validation.max_energy_residual_kwh:.2g}kWh")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solver", choices=("CLARABEL", "HIGHS"), default="CLARABEL")
    solver = parser.parse_args().solver
    start = datetime(2026, 12, 12, 18, tzinfo=LOCAL)
    e = [start + timedelta(hours=i) for i in range(5)]
    single = Vehicle("A", e[0], e[4], 20, 0.2, 0.5, 4, 1)
    midnight_start = start.replace(hour=22)
    night = Vehicle("A", midnight_start, midnight_start + timedelta(hours=8), 20, 0.2, 0.5, 4, 1)
    night_tariff = peak_valley_tariff(
        1.10, 0.30, peak=[("07:00", "01:00")], valley=[("01:00", "07:00")],
        tz=LOCAL, interval_minutes=60,
    )
    fleet = [Vehicle("A", e[0], e[3], 20, .2, .6, 4, 1),
             Vehicle("B", e[0], e[4], 20, .2, .6, 4, 1)]
    fleet_tariff = custom_tariff(TariffInterval(e[i], e[i + 1], c)
                                 for i, c in enumerate((.90, .70, .35, .55)))
    site_car = Vehicle("A", e[0], e[4], 20, .2, .5, 6, 1)
    site_tariff = custom_tariff(TariffInterval(e[i], e[i + 1], c)
                                for i, c in enumerate((.20, .45, .60, .90)))
    base = [PowerInterval(e[i], e[i + 1], kw) for i, kw in enumerate((6, 1, 5, 1))]
    data = csv_tariff(Path(__file__).with_name("tariff-dynamic-demo.csv"))
    csv_start = data.intervals[0].start
    csv_end = data.intervals[-1].end
    csv_car = Vehicle("A", csv_start, csv_end, 20, .2, .3, 4, 1)

    print(f"All prices and scenarios are illustrative. Solver: {solver}. Times UTC+08:00.")
    for strategy in ("economy", "fast", "balanced", "grid_friendly"):
        display("A", optimize(single, fixed_tariff(.60), available_kw=4, strategy=strategy, solver=solver))
        choice = {"cost_weight": .30} if strategy == "balanced" else {}
        display("B", optimize(night, night_tariff, available_kw=4, strategy=strategy, solver=solver, **choice))
        choice = ({"cost_weight": .30} if strategy == "balanced"
                  else {"peak_weight": .80} if strategy == "grid_friendly" else {})
        display("C", optimize(fleet, fleet_tariff, available_kw=8, strategy=strategy, solver=solver, **choice))
    for strategy in ("economy", "grid_friendly"):
        choice = {"peak_weight": .90} if strategy == "grid_friendly" else {}
        display("D", optimize(site_car, site_tariff, total_kw=10, base_kw=base,
                              strategy=strategy, solver=solver, **choice))
    display("CSV", optimize(csv_car, data, available_kw=4, solver=solver))


if __name__ == "__main__":
    main()
