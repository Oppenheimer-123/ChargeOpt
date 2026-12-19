"""Run the Phase 1 acceptance cases against the installed package."""

from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

from chargeopt import (
    CoverageError, InfeasibleSchedule, OptimizationResult, PowerInterval, TariffInterval, Vehicle,
    load_tariff_csv, optimize,
)


LOCAL = timezone(timedelta(hours=8))


def display(label: str, result: OptimizationResult) -> None:
    plan = result.plan
    print(f"{label} {plan.solver}: minimum={result.minimum_cost:.9f}, selected={plan.total_cost:.9f}, "
          f"immediate={result.baseline.total_cost:.2f}, grid={plan.total_grid_kwh:.3f} kWh")
    print(f"  load={plan.total_load_kw.round(6).tolist()}, "
          f"residual={plan.validation.max_power_residual_kw:.3g} kW / "
          f"{plan.validation.max_energy_residual_kwh:.3g} kWh, "
          f"cost difference={plan.validation.cost_error:.3g}")
    for car in plan.vehicles:
        completed = (car.estimated_completion.astimezone(LOCAL).isoformat()
                     if car.estimated_completion is not None else "-")
        print(f"  {car.name}: target={car.target_met}, SOC={car.final_soc:.4%}, "
              f"cost={car.cost:.6f}, finish={completed}")


def main() -> None:
    single_tariff = load_tariff_csv(Path(__file__).with_name("tariff-demo.csv"))
    a = Vehicle("A", single_tariff[0].start, single_tariff[-1].end, 50, 0.4, 0.508, 4, 0.9)
    start = datetime(2026, 12, 11, 18, tzinfo=LOCAL)
    e = [start + timedelta(hours=i) for i in range(5)]
    fleet_tariff = [TariffInterval(e[i], e[i + 1], price) for i, price in enumerate([1.1, .8, .25, .5])]
    cars = [Vehicle("A", e[0], e[3], 50, .4, .508, 5, .9),
            Vehicle("B", e[1], e[4], 40, .3, .44, 4, .8)]
    base = [PowerInterval(e[i], e[i + 1], kw) for i, kw in enumerate([2, 4, 3, 2])]
    half_hour = start + timedelta(minutes=30)
    late = start + timedelta(minutes=90)
    tie_tariff = [TariffInterval(start, half_hour, .3), TariffInterval(half_hour, late, 1),
                  TariffInterval(late, e[2], .3)]
    tie = Vehicle("T", start, e[2], 20, .30, .40, 4, 1)

    for solver in ("CLARABEL", "HIGHS"):
        display("Single", optimize(a, single_tariff, available_kw=4, solver=solver))
        display("Fleet", optimize(cars, fleet_tariff, total_kw=8, base_kw=base, solver=solver))
        display("Equal-price slots", optimize(tie, tie_tariff, available_kw=4, solver=solver))

    slot = TariffInterval(e[0], e[1], .5)
    four_kwh = Vehicle("A", e[0], e[1], 20, .3, .5, 4, 1)
    scenarios = [
        (replace(four_kwh, departure=half_hour), 4),
        (replace(four_kwh, max_kw=2), 8),
        ([four_kwh, replace(four_kwh, name="B")], 4),
        (four_kwh, [PowerInterval(e[0], half_hour, 4)]),
    ]
    for vehicles, available_kw in scenarios:
        try:
            optimize(vehicles, [slot], available_kw=available_kw)
        except InfeasibleSchedule as error:
            print(f"{error.reason}: {error}")
        except CoverageError as error:
            print(f"coverage: {error}")


if __name__ == "__main__":
    main()
