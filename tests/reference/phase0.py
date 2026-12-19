"""Phase 0 experiment for continuous-power, cost-minimizing EV charging."""

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from math import isclose, isfinite
from pathlib import Path
from statistics import median
from time import perf_counter

import cvxpy as cp
import numpy as np


POWER_TOL = 1e-6  # kW
ENERGY_TOL = 1e-6  # kWh
COST_ABS_TOL = 1e-6


class InfeasibleSchedule(RuntimeError):
    pass


class InvalidSolution(RuntimeError):
    pass


@dataclass(frozen=True)
class Vehicle:
    name: str
    arrival: datetime
    departure: datetime
    capacity_kwh: float
    initial_soc: float
    target_soc: float
    max_kw: float
    efficiency: float


@dataclass(frozen=True)
class Slot:
    start: datetime
    end: datetime
    price: float


@dataclass(frozen=True)
class Case:
    vehicles: tuple[Vehicle, ...]
    slots: tuple[Slot, ...]
    available: np.ndarray
    max_power: np.ndarray
    present: np.ndarray
    initial: np.ndarray
    target: np.ndarray
    capacity: np.ndarray
    efficiency: np.ndarray
    hours: np.ndarray

    @property
    def cost_per_kw(self):
        return self.hours * np.array([slot.price for slot in self.slots])


@dataclass(frozen=True)
class VerifiedPlan:
    power: np.ndarray
    battery_kwh: np.ndarray
    cost: float
    unmet_kwh: np.ndarray
    completion: tuple[datetime | None, ...]
    residual_kw: float
    residual_kwh: float


def utc(value):
    if value.utcoffset() is None:
        raise ValueError("timestamps must include a UTC offset")
    return value.astimezone(timezone.utc)


def validate_tariff(slots):
    ordered = sorted(
        (Slot(utc(slot.start), utc(slot.end), slot.price) for slot in slots),
        key=lambda slot: slot.start,
    )
    if not ordered:
        raise ValueError("no tariff intervals")
    for index, slot in enumerate(ordered):
        if slot.end <= slot.start or not isfinite(slot.price):
            raise ValueError(f"invalid tariff interval at {slot.start.isoformat()}")
        if index:
            previous_end = ordered[index - 1].end
            if slot.start < previous_end:
                raise ValueError(f"overlap or duplicate tariff at {slot.start.isoformat()}")
            if slot.start > previous_end:
                raise ValueError(f"gap in tariff after {previous_end.isoformat()}")
    return ordered


def load_tariff(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        if reader.fieldnames != ["start", "end", "price_per_kwh"]:
            raise ValueError("CSV header must be start,end,price_per_kwh")
        slots = []
        try:
            for row in reader:
                try:
                    start, end, price = (row[name] for name in reader.fieldnames)
                    if None in row or None in (start, end, price):
                        raise ValueError("wrong field count")
                    slots.append(Slot(utc(datetime.fromisoformat(start)),
                                      utc(datetime.fromisoformat(end)), float(price)))
                except ValueError as exc:
                    raise ValueError(f"CSV line {reader.line_num}: {exc}") from exc
        except csv.Error as exc:
            raise ValueError(f"CSV line {reader.line_num}: {exc}") from exc
    return validate_tariff(slots)


def power_vector(value, count, label):
    values = np.asarray(value, dtype=float)
    if values.ndim == 0:
        values = np.full(count, values.item())
    if values.shape != (count,) or not np.all(np.isfinite(values)) or np.any(values < 0):
        raise ValueError(f"{label} must be a nonnegative finite value or one value per tariff interval")
    return values


def prepare(vehicles, tariff, *, available_kw=None, total_kw=None, base_kw=None):
    vehicles = tuple(vehicles)
    if not vehicles:
        raise ValueError("at least one vehicle is required")
    windows = []
    for car in vehicles:
        arrival, departure = utc(car.arrival), utc(car.departure)
        values = (car.capacity_kwh, car.initial_soc, car.target_soc, car.max_kw, car.efficiency)
        if not (all(map(isfinite, values)) and car.capacity_kwh > 0 and car.max_kw >= 0
                and 0 <= car.initial_soc <= car.target_soc <= 1 and 0 < car.efficiency <= 1
                and arrival < departure):
            raise ValueError(f"{car.name}: invalid SOC, capacity, charging power, efficiency or time window")
        windows.append((arrival, departure))

    tariff = tuple(tariff)
    ordered = validate_tariff(tariff)
    horizon_start = min(arrival for arrival, _ in windows)
    horizon_end = max(departure for _, departure in windows)
    if ordered[0].start > horizon_start or ordered[-1].end < horizon_end:
        raise ValueError("tariff must cover the complete charging horizon")
    count = len(tariff)
    if available_kw is not None and total_kw is None and base_kw is None:
        available = power_vector(available_kw, count, "available_kw")
    elif available_kw is None and total_kw is not None:
        total = power_vector(total_kw, count, "total_kw")
        base = power_vector(0 if base_kw is None else base_kw, count, "base_kw")
        if np.any(base > total):
            raise ValueError("base_kw exceeds total_kw")
        available = total - base
    else:
        raise ValueError("use available_kw alone, or total_kw with optional base_kw")
    limits = {utc(slot.start): limit for slot, limit in zip(tariff, available, strict=True)}

    edges = sorted({edge for window in windows for edge in window}
                   | {slot.start for slot in ordered if horizon_start < slot.start < horizon_end})
    slots = []
    slot_limits = []
    tariff_index = 0
    for start, end in zip(edges, edges[1:]):
        while ordered[tariff_index].end <= start:
            tariff_index += 1
        interval = ordered[tariff_index]
        slots.append(Slot(start, end, interval.price))
        slot_limits.append(limits[interval.start])

    present = np.array([[arrival <= slot.start and slot.end <= departure for slot in slots]
                        for arrival, departure in windows])
    capacity = np.array([car.capacity_kwh for car in vehicles])
    return Case(
        vehicles, tuple(slots), np.array(slot_limits),
        np.array([car.max_kw for car in vehicles])[:, None] * present, present,
        capacity * np.array([car.initial_soc for car in vehicles]),
        capacity * np.array([car.target_soc for car in vehicles]), capacity,
        np.array([car.efficiency for car in vehicles]),
        np.array([(slot.end - slot.start).total_seconds() / 3600 for slot in slots]),
    )


def verify(case, power, *, require_target, reported_cost=None):
    if power.shape != case.max_power.shape or not np.all(np.isfinite(power)):
        raise InvalidSolution("invalid power matrix")
    residual_kw = max(0.0, float(np.max(-power)), float(np.max(power - case.max_power)),
                      float(np.max(np.abs(power[~case.present]), initial=0.0)),
                      float(np.max(power.sum(axis=0) - case.available)))
    charge = power * case.hours * case.efficiency[:, None]
    battery = case.initial[:, None] + np.cumsum(charge, axis=1)
    difference = case.target - battery[:, -1]
    residual_kwh = max(0.0, float(np.max(-battery)),
                       float(np.max(battery - case.capacity[:, None])),
                       float(np.max(battery - case.target[:, None])))
    if require_target:
        residual_kwh = max(residual_kwh, float(np.max(np.abs(difference))))
    cost = float(np.sum(power * case.cost_per_kw))
    if (not np.all(np.isfinite(battery)) or not isfinite(cost)
            or residual_kw > POWER_TOL or residual_kwh > ENERGY_TOL):
        raise InvalidSolution(f"constraint residuals: {residual_kw:.3g} kW, {residual_kwh:.3g} kWh")
    if reported_cost is not None and not isclose(
        cost, reported_cost, rel_tol=1e-9, abs_tol=COST_ABS_TOL
    ):
        raise InvalidSolution("the recomputed cost differs from the solver objective")

    completion = []
    for index, car in enumerate(case.vehicles):
        if car.initial_soc == car.target_soc:
            completion.append(utc(car.arrival))
        else:
            reached = case.present[index] & (battery[index] >= case.target[index] - ENERGY_TOL)
            first = np.flatnonzero(reached)
            completion.append(case.slots[first[0]].end if first.size else None)
    return VerifiedPlan(power, battery, cost, np.maximum(difference, 0.0),
                        tuple(completion), residual_kw, residual_kwh)


def solve(case, solver=cp.CLARABEL):
    power = cp.Variable(case.max_power.shape, nonneg=True)
    battery_gain = cp.multiply(case.efficiency, power @ case.hours)
    problem = cp.Problem(cp.Minimize(cp.sum(power @ case.cost_per_kw)), [
        power <= case.max_power,
        cp.sum(power, axis=0) <= case.available,
        battery_gain == case.target - case.initial,
    ])
    if not problem.is_dcp():
        raise InvalidSolution("expected a DCP linear program")
    try:
        value = problem.solve(solver=solver, warm_start=False)
    except cp.SolverError as exc:
        raise InvalidSolution(f"{solver}: {exc}") from exc
    if problem.status == cp.INFEASIBLE:
        raise InfeasibleSchedule("the vehicles cannot meet all targets within the supplied windows and capacity")
    if problem.status != cp.OPTIMAL or power.value is None or value is None:
        raise InvalidSolution(f"{solver}: {problem.status}")
    return verify(case, power.value, require_target=True, reported_cost=value)


def immediate(case):
    """Charge in arrival order, breaking ties by input order, with constant slot power."""
    remaining_grid = (case.target - case.initial) / case.efficiency
    order = sorted(range(len(case.vehicles)), key=lambda i: utc(case.vehicles[i].arrival))
    power = np.zeros_like(case.max_power, dtype=float)
    for t, (limit, hours) in enumerate(zip(case.available, case.hours, strict=True)):
        for i in order:
            assigned = min(case.max_power[i, t], limit, remaining_grid[i] / hours)
            power[i, t] = assigned
            limit = max(0.0, limit - assigned)
            remaining_grid[i] = max(0.0, remaining_grid[i] - assigned * hours)
    return verify(case, power, require_target=False)


def comparison(plan, baseline):
    if np.any(baseline.unmet_kwh > ENERGY_TOL):
        return None, None
    saving = baseline.cost - plan.cost
    fraction = saving / baseline.cost if baseline.cost > COST_ABS_TOL else None
    return saving, fraction


def demo_cases():
    local_time = timezone(timedelta(hours=8))
    tariff = load_tariff(Path(__file__).resolve().parents[2] / "examples" / "tariff-demo.csv")
    single = prepare(
        [Vehicle("A", tariff[0].start, tariff[-1].end, 50, 0.4, 0.508, 4, 0.9)],
        tariff, available_kw=4,
    )
    start = datetime(2026, 12, 11, 18, tzinfo=local_time)
    edges = [start + timedelta(hours=h) for h in range(5)]
    slots = [Slot(edges[i], edges[i + 1], price) for i, price in enumerate([1.1, 0.8, 0.25, 0.5])]
    multi = prepare([
        Vehicle("A", edges[0], edges[3], 50, 0.4, 0.508, 5, 0.9),
        Vehicle("B", edges[1], edges[4], 40, 0.3, 0.44, 4, 0.8),
    ], slots, total_kw=8, base_kw=[2, 4, 3, 2])
    return single, multi


def run_demos():
    print(f"CVXPY {cp.__version__}, installed solvers: {', '.join(cp.installed_solvers())}")
    local = timezone(timedelta(hours=8))
    for name, case in zip(("Single", "Multi"), demo_cases(), strict=True):
        print(f"\n{name} vehicle case (demonstration prices)")
        baseline = immediate(case)
        for label, plan in [("IMMEDIATE", baseline), *[
            (solver, solve(case, solver)) for solver in (cp.CLARABEL, cp.HIGHS)
        ]]:
            print(f"  {label}: cost={plan.cost:.6f}, residual={plan.residual_kw:.3g} kW / "
                  f"{plan.residual_kwh:.3g} kWh")
            for i, car in enumerate(case.vehicles):
                finish = plan.completion[i].astimezone(local).isoformat() if plan.completion[i] else "-"
                print(f"    {car.name}: power={plan.power[i].round(6).tolist()}, "
                      f"SOC={(plan.battery_kwh[i] / car.capacity_kwh).round(6).tolist()}, "
                      f"finish={finish}, unmet={plan.unmet_kwh[i]:.3g} kWh")
            if label != "IMMEDIATE":
                saving, fraction = comparison(plan, baseline)
                if saving is None:
                    print("    savings unavailable: the immediate plan missed a target")
                else:
                    percent = f"{fraction:.2%}" if fraction is not None else "n/a"
                    print(f"    delta={saving:.6f}, saving={percent}")


def run_benchmark():
    start = demo_cases()[0].slots[0].start
    edges = [start + timedelta(minutes=15 * t) for t in range(97)]
    slots = [Slot(edges[t], edges[t + 1], 0.3 + 0.2 * ((t // 16) % 3)) for t in range(96)]
    for count in (20, 100):
        cars = [
            Vehicle(str(i), edges[i % 16], edges[80 + i % 17], 50, 0.25, 0.55, 7, 0.9)
            for i in range(count)
        ]
        case = prepare(cars, slots, available_kw=[2.5 * count if 20 <= t < 68 else 3 * count
                                                  for t in range(96)])
        costs = []
        for solver in (cp.CLARABEL, cp.HIGHS):
            solve(case, solver)  # Warm up the Python process, using a fresh model on each call.
            times = []
            for _ in range(3):
                begin = perf_counter()
                plan = solve(case, solver)
                times.append(perf_counter() - begin)
            costs.append(plan.cost)
            print(f"{count} vehicles x {len(case.slots)} slots, {solver}: "
                  f"median={median(times):.4f}s, cost={plan.cost:.6f}, "
                  f"residual={plan.residual_kw:.3g} kW / {plan.residual_kwh:.3g} kWh")
        if not isclose(*costs, abs_tol=1e-5, rel_tol=1e-8):
            raise InvalidSolution("benchmark solvers disagree on the optimal cost")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", action="store_true", help="also time two synthetic fleets")
    args = parser.parse_args()
    run_demos()
    if args.benchmark:
        run_benchmark()
