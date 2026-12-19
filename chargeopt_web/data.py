# Copyright 2026 Zifan Liu
# SPDX-License-Identifier: Apache-2.0

"""Turn web inputs into core API objects and serialize the returned plans."""

import csv
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from io import StringIO
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from unicodedata import normalize

from chargeopt import (
    CoverageError, InfeasibleSchedule, InputError, OptimizationResult, PowerInterval,
    PrecisionError, SolverFailure, Strategy, TariffPlan, Vehicle, csv_tariff, optimize,
)
from chargeopt._inputs import _csv_timestamp


LOCAL = timezone(timedelta(hours=8))
STRATEGIES = ("economy", "fast", "balanced", "grid_friendly")
VEHICLE_FIELDS = ("vehicle_id", "capacity_kwh", "initial_soc_pct", "target_soc_pct",
                  "max_kw", "efficiency_pct", "arrival", "departure")
POWER_FIELDS = ("start", "end", "kw")
TARIFF_FIELDS = ("start", "end", "price_per_kwh")
EXPECTED = (InputError, InfeasibleSchedule, SolverFailure, PrecisionError)


def local_iso(value):
    return "" if value is None else value.astimezone(LOCAL).isoformat(timespec="auto")


def finite(value, field):
    try:
        out = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise InputError(f"{field}: enter a number") from exc
    if not isfinite(out):
        raise InputError(f"{field}: enter a finite number")
    return out


def timestamp(value, field, *, explicit=False):
    text = str(value).strip()
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError as exc:
        raise InputError(f"{field}: expected a date and time such as 2026-12-12 22:00") from exc
    if "T" not in text and " " not in text:
        raise InputError(f"{field}: date and clock time are both required")
    if parsed.utcoffset() is None:
        if explicit:
            raise InputError(f"{field}: CSV timestamps require an explicit UTC offset")
        return parsed.replace(tzinfo=LOCAL)
    try:
        return _csv_timestamp(text)
    except ValueError as exc:
        raise InputError(f"{field}: {exc}") from exc


def vehicles_from_rows(rows, *, explicit=False):
    cars = []
    ids = set()
    for row in rows:
        raw_name = row["vehicle_id"]
        name = str(raw_name).strip() if raw_name is not None else ""
        if not name or name in ids:
            raise InputError("vehicle_id: each vehicle needs a distinct identifier")
        ids.add(name)
        cars.append(Vehicle(
            name, timestamp(row["arrival"], f"{name} arrival", explicit=explicit),
            timestamp(row["departure"], f"{name} departure", explicit=explicit),
            finite(row["capacity_kwh"], "capacity_kwh"),
            finite(row["initial_soc_pct"], "initial_soc_pct") / 100,
            finite(row["target_soc_pct"], "target_soc_pct") / 100,
            finite(row["max_kw"], "max_kw"), finite(row["efficiency_pct"], "efficiency_pct") / 100,
        ))
    if not cars:
        raise InputError("Add at least one vehicle")
    return tuple(cars)


def power_from_rows(rows, *, explicit=False):
    return tuple(PowerInterval(timestamp(row["start"], "start", explicit=explicit),
                               timestamp(row["end"], "end", explicit=explicit),
                               finite(row["kw"], "kw")) for row in rows)


def csv_rows(content, fields):
    try:
        reader = csv.DictReader(StringIO(content.decode("utf-8-sig")), strict=True)
        if reader.fieldnames is None or sorted(reader.fieldnames) != sorted(fields):
            raise InputError(f"CSV column names must be {', '.join(fields)}")
        rows = []
        for row in reader:
            if None in row or any(value is None or not value.strip() for value in row.values()):
                raise InputError(f"CSV line {reader.line_num}: a field is missing")
            rows.append(row)
    except (UnicodeError, csv.Error) as exc:
        raise InputError(f"Invalid UTF-8 CSV: {exc}") from exc
    if not rows:
        raise InputError("CSV requires at least one data row")
    return rows


def tariff_from_upload(content):
    with TemporaryDirectory(prefix="chargeopt-tariff-") as directory:
        path = Path(directory) / "tariff.csv"
        path.write_bytes(content)
        return csv_tariff(path)


def _spreadsheet_cell(value):
    if isinstance(value, str):
        # Check only the prefix. Keep numeric values (including negative
        # floats), literal strings and the source data used in the app intact.
        head = re.sub(r"^[\s\ufeff]+", "", value)[:1]
        if normalize("NFKC", head) in ("=", "+", "-", "@") or value.startswith(("\t", "\r", "\n")):
            return "'" + value
    return value


def csv_bytes(fields, rows):
    output = StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=fields, quoting=csv.QUOTE_NONNUMERIC)
    writer.writeheader()
    writer.writerows({key: _spreadsheet_cell(value) for key, value in row.items()} for row in rows)
    return output.getvalue().encode("utf-8-sig")


@dataclass(frozen=True)
class Request:
    vehicles: tuple[Vehicle, ...]
    tariff: TariffPlan
    capacity: tuple
    strategy: Strategy
    cost_weight: float
    peak_weight: float

    def run(self, strategy: Strategy) -> OptimizationResult:
        weights = {}
        if strategy == "balanced":
            weights["cost_weight"] = self.cost_weight
        if strategy == "grid_friendly":
            weights["peak_weight"] = self.peak_weight
        kwargs = dict(self.capacity) | weights
        return optimize(self.vehicles, self.tariff, strategy=strategy, solver="AUTO", **kwargs)


def readable_error(error, zh):
    if not zh:
        return str(error)
    if isinstance(error, InfeasibleSchedule):
        title = {"insufficient_charging_time": "充电窗口内可用电量不足",
                 "insufficient_vehicle_power": "车辆最大充电功率不足",
                 "insufficient_individual_capacity": "车辆功率和设施容量的组合不足",
                 "shared_capacity": "车辆单独充电可行，同时充电时共享容量不足",
                 "undetermined": "当前条件下无法排出可行计划，具体原因未确定"}[error.reason]
    elif isinstance(error, CoverageError):
        title = "电价或供电容量数据存在缺口，或未覆盖车辆充电窗口"
    elif isinstance(error, SolverFailure):
        title = "求解器未能完成计算"
    elif isinstance(error, PrecisionError):
        title = "求解精度不足或结果未通过校验"
    else:
        detail = str(error)
        if "overlap" in detail or "duplicate" in detail:
            title = "输入时间区间重叠或重复"
        elif "below initial" in detail:
            title = "目标电量低于当前电量，当前模型仅支持充电"
        else:
            title = "请检查输入参数或 CSV 字段"
    return f"{title}。{error}"


def fleet_finish(plan):
    times = [car.estimated_completion for car in plan.vehicles]
    return max(times) if times and all(time is not None for time in times) else None


def vehicle_rows(result):
    return [{
        "vehicle_id": car.name, "completion": local_iso(car.estimated_completion),
        "initial_soc_pct": source.initial_soc * 100, "final_soc_pct": car.final_soc * 100,
        "target_soc_pct": car.target_soc * 100, "target_met": car.target_met,
        "grid_kwh": car.total_grid_kwh, "cost_cny": car.cost,
        "baseline_completion": local_iso(base.estimated_completion),
        "baseline_cost_cny": base.cost, "baseline_unmet_kwh": base.unmet_battery_kwh,
    } for source, car, base in zip(result.request.vehicles, result.value.plan.vehicles,
                                   result.value.baseline.vehicles, strict=True)]


@dataclass(frozen=True)
class Scenario:
    request: Request
    value: OptimizationResult


def plan_csv(result):
    rows = []
    for i, interval in enumerate(result.intervals):
        for car, baseline in zip(result.plan.vehicles, result.baseline.vehicles, strict=True):
            rows.append({
                "interval_start": local_iso(interval.start), "interval_end": local_iso(interval.end),
                "vehicle_id": car.name, "strategy": result.strategy, "tariff_mode": result.tariff_mode,
                "price_cny_per_kwh": interval.price_per_kwh, "power_kw": float(car.power_kw[i]),
                "battery_start_kwh": float(car.battery_kwh[i]), "battery_end_kwh": float(car.battery_kwh[i+1]),
                "baseline_power_kw": float(baseline.power_kw[i]),
                "ev_total_kw": float(result.plan.total_load_kw[i]), "ev_available_kw": float(result.available_kw[i]),
                "facility_total_kw": (None if result.plan.facility_load_kw is None
                                      else float(result.plan.facility_load_kw[i])),
            })
    return csv_bytes(tuple(rows[0]), rows)


def comparison_rows(runs):
    rows = []
    for strategy in STRATEGIES:
        result = runs[strategy]
        if isinstance(result, Exception):
            rows.append({"strategy": strategy, "status": "failed", "cost_cny": None,
                         "latest_completion": "", "vehicle_completion": "", "ev_peak_kw": None,
                         "facility_peak_kw": None, "all_targets_met": None, "detail": str(result), "solver": ""})
        else:
            plan = result.plan
            rows.append({"strategy": strategy, "status": plan.status, "cost_cny": plan.total_cost,
                         "latest_completion": local_iso(fleet_finish(plan)),
                         "vehicle_completion": "; ".join(f"{car.name}: {local_iso(car.estimated_completion)}"
                                                         for car in plan.vehicles),
                         "ev_peak_kw": plan.charging_peak_kw, "facility_peak_kw": plan.facility_peak_kw,
                         "all_targets_met": plan.all_targets_met, "detail": result.fallback_reason or "",
                         "solver": plan.solver or "analytical"})
    return rows
