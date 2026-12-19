# Python API guide

[Overview](../README.md) · [Model](model.md)

## Plan a charge

```python
from datetime import datetime, timedelta, timezone

from chargeopt import TariffInterval, Vehicle, optimize

start = datetime(2026, 12, 11, 23, tzinfo=timezone(timedelta(hours=8)))
midnight = start + timedelta(hours=1)
leave = start + timedelta(hours=3)
car = Vehicle("A", start, leave, capacity_kwh=50,
              initial_soc=0.40, target_soc=0.508, max_kw=4, efficiency=0.90)
tariff = [TariffInterval(start, midnight, 1.20),
          TariffInterval(midnight, leave, 0.30)]

result = optimize(car, tariff, available_kw=4)
print(result.plan.total_cost, result.baseline.total_cost)
print(result.plan.vehicles[0].estimated_completion)
for interval, kw in zip(result.intervals, result.plan.total_load_kw, strict=True):
    print(interval.start, interval.end, kw)
```

Pass a list of vehicles for a fleet. Two site input forms are available.

- `available_kw=7` uses the remaining EV capacity directly.
- `total_kw=10, base_kw=3` deducts the base load once. Omitting `base_kw` uses zero.

Each power input also accepts an iterable of `PowerInterval(start, end, kw)` records. Tariff and power series are piecewise constant, with half-open intervals. They may use different boundaries and lengths. Each series must be contiguous and cover the horizon from the earliest arrival to the latest departure. Vehicles, tariffs, and power series require offset-aware datetimes. The optimizer aligns all boundaries in UTC, and the result uses UTC for times. Use `astimezone()` for local display.

## Tariff modes

| Mode | Constructor |
| --- | --- |
| Fixed | `fixed_tariff(0.60)` spans the fleet horizon with one price and hourly planning slots. Change the step with `interval_minutes`. |
| Peak/valley | `peak_valley_tariff(1.0, 0.3, peak=[("07:00", "23:00")], valley=[("23:00", "07:00")], tz=local)` |
| Peak/flat/valley | `peak_flat_valley_tariff(1.0, 0.6, 0.3, peak=…, flat=…, valley=…, tz=local)` |
| Custom | `custom_tariff([TariffInterval(start, end, price), ...])`. A bare iterable of intervals still works. |
| Dynamic CSV | `csv_tariff("examples/tariff-dynamic-demo.csv")` preserves the CSV mode in the result. `load_tariff_csv(path)` still returns a tuple of intervals. |

Use an explicit fixed offset for recurring plans, such as `local = timezone(timedelta(hours=8))`. The windows can cross midnight and must cover all 24 hours without overlap. Use `24:00` only for an end time. Both recurring modes accept `interval_minutes` to add planning boundaries inside each window.

CSV uses UTF-8 with `start,end,price_per_kwh`, explicit ISO start and end timestamps, and a single UTC offset per file. `Z` and `+00:00` both mean UTC. Convert a source that changes offsets to UTC before importing. Durations may vary by row. Invalid prices, duplicate or overlapping rows, gaps, and insufficient coverage produce errors. All modes accept finite signed prices in a single currency per solve.

`tariff_template("fixed")`, `"peak_valley"`, `"peak_flat_valley"`, and `"high_peak_spread"` provide illustrative prices. Recurring templates default to UTC and accept `tz=local`. Each template sets `is_demo=True`. Use `dataclasses.replace` to edit `price_per_kwh` on the fixed template or replace the complete `bands` tuple with your own `DailyBand(start, end, price_per_kwh)` records. Template values do not describe official rates.

## Solver selection

The default is `solver="CLARABEL"`. Both that mode and `solver="HIGHS"` are strict. To match the web app, use `solver="AUTO"` for a Clarabel attempt with one possible HiGHS retry. The solver of record is `result.plan.solver`. A successful retry sets `result.fallback_reason`, otherwise it is `None`. If no solver is needed, both fields are `None`. See [failure handling](model.md).

## Strategies

Economy is the default. Set `strategy="fast"`, `strategy="balanced", cost_weight=0.7`, or `strategy="grid_friendly", peak_weight=0.8` to use another objective.

- **Economy** minimizes cost, then minimizes elapsed-time-weighted grid energy within the verified cost allowance.
- **Fast** minimizes weighted grid energy. A slot's weight is its midpoint in hours from the horizon start. The objective encourages earlier energy delivery across the fleet and completion estimates are derived from the schedule.
- **Balanced** minimizes `α × normalized_cost + (1 − α) × normalized_delay`, with `cost_weight=α` in [0, 1], default 0.5.
- **Grid-Friendly** minimizes `(1 − β) × normalized_cost + β × normalized_peak`, with `peak_weight=β` in [0, 1], default 0.5.

Normalized cost averages `(price − min_price) / (max_price − min_price)` over purchased energy. It is zero for constant prices. Normalized delay is elapsed-time-weighted energy divided by fixed fleet grid energy and total horizon hours. Normalized peak is the increase over the highest base load, divided by a fixed upper bound on aggregate EV power. If base load was omitted, it is the EV charging peak on that same scale. The denominators come from the inputs. A zero-demand fleet is solved directly. Strategy weights trade objectives against each other, and equivalent solutions can allocate energy differently.

## Results, units, and validation

| Member | Meaning |
| --- | --- |
| `result.intervals`, `available_kw`, `base_kw` | Aligned price intervals and site limits in kW. `base_kw` is available when the total-capacity form was used. |
| `result.plan`, `result.baseline` | Optimized and immediate charging plans. Each exposes its status, solver, aggregate grid-side load in kW, purchased energy in kWh, total cost, and validation. |
| `plan.vehicles` | Per-vehicle schedules in input order. `power_kw` is grid-side. `battery_kwh` starts with the initial battery energy and then gives the energy at each interval end. Each schedule has its own purchased kWh, cost, final and target SOC, target flag, shortfall, and estimated completion. SOC is a fraction. |
| `result.minimum_cost`, `result.cost_tolerance` | Economy's first-stage cost and maximum allowed absolute cost difference. Other strategies leave these fields unset. |
| `result.tariff_mode`, `tariff_is_demo`, `strategy`, `cost_weight`, `peak_weight` | Tariff origin and the selected strategy and applicable weights. |
| `plan.charging_peak_kw`, `facility_load_kw`, `facility_peak_kw`, `delay_kwh_hours` | Peak EV load, total facility load and peak, and unnormalized elapsed-time-weighted energy. Facility metrics require explicit `base_kw`, including `base_kw=0` for a known zero load. |
| `result.savings_amount`, `result.savings_fraction` | Cost difference and fractional savings. Both are `None` when any baseline target is missed. The fraction is also `None` for a baseline cost at or below `1e-7` currency units. |

The model buys `power_kw × duration_hours` from the grid and stores that energy multiplied by the constant charging efficiency. It enforces each vehicle's energy target at departure, presence and power limits, and the shared site limit. A vehicle whose current and target SOC match has zero scheduled power. A fleet whose demands are all zero is handled directly and reports `solver=None`.

Economy's first LP subtracts the smallest tariff from all prices, a constant shift because required grid energy is fixed. Its second LP reserves half of `max(1e-7, 1e-9 × abs(minimum_cost))` as room above the first-stage objective. The independent check applies the full allowance to the recalculated unshifted cost. For the other strategies the check compares the recomputed and solver-reported normalized objectives within `1e-7`.

A schedule is returned only after verifying original-precision power, energy, and cost. Power and energy violation tolerances are `1e-6 kW` and `1e-6 kWh`. Estimated completion is the first interval end at which the battery reaches the target within tolerance, or arrival time for zero demand. The immediate baseline allocates power in arrival order in each interval, breaking ties by input order. A partial baseline can pass its physical constraint checks while still reporting an unmet target. Savings are signed relative to the immediate baseline.

## Diagnosing an unsuccessful run

| Exception | Meaning |
| --- | --- |
| `InputError` | Invalid time, SOC, power, tariff, or capacity. The model only supports one-way charging. |
| `CoverageError` | A missing range in a tariff or power series. `series` identifies the affected input. This is a subtype of `InputError`. |
| `InfeasibleSchedule` | Targets are infeasible. Read `reason` and, when known, `vehicle`. Individual diagnostics compare battery demand with facility supply in the window, with the vehicle's power limit, and with both limits together. If individually feasible vehicles fail together, the exception can identify shared capacity. An unexplained result is reported as `undetermined`. |
| `SolverFailure` | Solver error, unavailable solver, or an unresolved status. |
| `PrecisionError` | An inaccurate status or verification failure. `validation` contains residuals when they could be computed. |
