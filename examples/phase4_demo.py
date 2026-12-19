"""Simulated household, residential fleet, and strategy trade-off cases."""

from datetime import datetime, timedelta, timezone

from chargeopt import TariffInterval, Vehicle, optimize, peak_valley_tariff


LOCAL = timezone(timedelta(hours=8))


def home():
    start = datetime(2026, 12, 12, 22, tzinfo=LOCAL)
    vehicle = Vehicle("Home", start, start + timedelta(hours=8), 50, .40, .56, 4.5, .9)
    tariff = peak_valley_tariff(1, .35, peak=[("07:00", "23:00")], valley=[("23:00", "07:00")],
                                tz=LOCAL, interval_minutes=60)
    return optimize(vehicle, tariff, available_kw=7)


def residential():
    start = datetime(2026, 12, 12, 18, tzinfo=LOCAL)
    edges = [start + timedelta(hours=i) for i in range(5)]
    cars = [
        Vehicle("Resident-A", edges[0], edges[4], 50, .4, .58, 4, .9),
        Vehicle("Resident-B", edges[0], edges[2], 50, .4, .508, 4, .9),
        Vehicle("Resident-C", edges[1], edges[4], 50, .4, .544, 4, .9),
    ]
    rates = [TariffInterval(edges[i], edges[i + 1], price)
             for i, price in enumerate((.80, .65, .43, .32))]
    return optimize(cars, rates, total_kw=10, base_kw=3)


def tradeoffs():
    start = datetime(2026, 12, 12, 18, tzinfo=LOCAL)
    edges = [start + timedelta(hours=i) for i in range(5)]
    cars = [Vehicle("A", edges[0], edges[3], 20, .2, .6, 4, 1),
            Vehicle("B", edges[0], edges[4], 20, .2, .6, 4, 1)]
    rates = [TariffInterval(edges[i], edges[i + 1], price)
             for i, price in enumerate((.90, .70, .35, .55))]
    return [optimize(cars, rates, available_kw=8, strategy=strategy, **weights)
            for strategy, weights in (("economy", {}), ("fast", {}),
                                      ("balanced", {"cost_weight": .30}),
                                      ("grid_friendly", {"peak_weight": .80}))]


def display(label, result):
    plan, baseline = result.plan, result.baseline
    periods = ", ".join(f"{car.name}={car.estimated_completion.astimezone(LOCAL):%m-%d %H:%M}"
                        for car in plan.vehicles)
    print(f"{label} / {result.strategy}: cost={plan.total_cost:.2f} CNY, "
          f"EV peak={plan.charging_peak_kw:.2f} kW, facility peak={plan.facility_peak_kw}, "
          f"grid={plan.total_grid_kwh:.2f} kWh, completion={periods}, checked={plan.validation.passed}")
    if baseline.all_targets_met:
        print(f"  immediate cost={baseline.total_cost:.2f} CNY")
    else:
        print(f"  immediate shortfalls in kWh: {[car.unmet_battery_kwh for car in baseline.vehicles]}")


if __name__ == "__main__":
    print("Simulated prices, vehicles and site limits. Times in UTC+08:00.")
    display("A household", home())
    display("B residential", residential())
    for result in tradeoffs():
        display("C trade-offs", result)
