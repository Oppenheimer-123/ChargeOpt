# Copyright 2026 Zifan Liu
# SPDX-License-Identifier: Apache-2.0

"""Public input types and alignment of piecewise-constant series."""

from __future__ import annotations

import csv
import re
from bisect import bisect_right
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from math import isfinite
from numbers import Real
from pathlib import Path
from typing import TypeAlias, TypeVar

import numpy as np
from numpy.typing import NDArray


FloatArray: TypeAlias = NDArray[np.float64]


class InputError(ValueError):
    """The supplied charging, tariff, or capacity parameters are invalid."""


class CoverageError(InputError):
    """A time series has a gap or does not span the complete planning horizon."""

    def __init__(self, series: str, detail: str) -> None:
        self.series = series
        super().__init__(f"{series}: {detail}")


@dataclass(frozen=True)
class Vehicle:
    """A vehicle with a name, offset-aware times, and capacity in kWh.

    SOC and efficiency are fractions. max_kw is the grid-side power ceiling.
    """

    name: str
    arrival: datetime
    departure: datetime
    capacity_kwh: float
    initial_soc: float
    target_soc: float
    max_kw: float
    efficiency: float


@dataclass(frozen=True)
class TariffInterval:
    """A half-open interval with a price in currency units per grid kWh."""

    start: datetime
    end: datetime
    price_per_kwh: float


@dataclass(frozen=True)
class PowerInterval:
    """A half-open interval with a nonnegative, constant power in kW."""

    start: datetime
    end: datetime
    kw: float


PowerInput: TypeAlias = float | Iterable[PowerInterval]
Interval = TypeVar("Interval", TariffInterval, PowerInterval)


@dataclass(frozen=True)
class _Case:
    vehicles: tuple[Vehicle, ...]
    intervals: tuple[TariffInterval, ...]
    available_kw: FloatArray
    base_kw: FloatArray | None
    base_known: bool
    present: NDArray[np.bool_]
    max_power: FloatArray
    hours: FloatArray
    prices: FloatArray
    capacity: FloatArray
    initial: FloatArray
    demand: FloatArray
    efficiency: FloatArray


def _utc(value: datetime) -> datetime:
    if not isinstance(value, datetime) or value.utcoffset() is None:
        raise InputError("timestamps must be datetimes with a UTC offset")
    return value.astimezone(timezone.utc)


def _number(value: float, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise InputError(f"{label} must be a finite number")
    try:
        number = float(value)
    except OverflowError as exc:
        raise InputError(f"{label} must be a finite number") from exc
    if not isfinite(number):
        raise InputError(f"{label} must be a finite number")
    return number


def _intervals(
    intervals: Iterable[Interval], kind: type[Interval], label: str,
) -> tuple[Interval, ...]:
    ordered = []
    try:
        items = iter(intervals)
    except TypeError as exc:
        raise InputError(f"{label} must contain {kind.__name__} values") from exc
    for interval in items:
        if not isinstance(interval, kind):
            raise InputError(f"{label} must contain {kind.__name__} values")
        start, end = _utc(interval.start), _utc(interval.end)
        if start >= end:
            raise InputError(f"{label}: interval at {start.isoformat()} must have positive duration")
        if isinstance(interval, TariffInterval):
            _number(interval.price_per_kwh, f"{label} price at {start.isoformat()}")
        elif _number(interval.kw, f"{label} power at {start.isoformat()}") < 0:
            raise InputError(f"{label}: negative power at {start.isoformat()}")
        ordered.append(replace(interval, start=start, end=end))
    if not ordered:
        raise CoverageError(label, "no intervals supplied")
    ordered.sort(key=lambda interval: interval.start)
    for previous, interval in zip(ordered, ordered[1:]):
        if interval.start < previous.end:
            raise InputError(f"{label}: overlap or duplicate at {interval.start.isoformat()}")
        if interval.start > previous.end:
            raise CoverageError(label, f"gap from {previous.end.isoformat()} to {interval.start.isoformat()}")
    return tuple(ordered)


def _csv_timestamp(text: str) -> datetime:
    value = datetime.fromisoformat(text)
    if value.utcoffset() is None:
        raise InputError("timestamps must be datetimes with a UTC offset")
    if not text.endswith("Z"):
        offset = re.search(r"([+-])([0-9]{2})(?::?([0-9]{2}))?(?::?([0-9]{2})(?:[.,][0-9]+)?)?$", text)
        if offset is None or int(offset.group(2)) >= 24 or any(
            int(part) >= 60 for part in offset.groups()[2:] if part
        ):
            raise InputError("malformed UTC offset")
        if offset.group(1) == "-" and value.utcoffset() == timezone.utc.utcoffset(None):
            raise InputError("use a known UTC offset; write +00:00 or Z for UTC")
    return value


def load_tariff_csv(path: str | Path) -> tuple[TariffInterval, ...]:
    """Load UTF-8 CSV with start,end,price_per_kwh and offset-aware ISO datetimes.

    Use a single explicit UTC offset throughout the file. Sort and validate
    intervals, returning UTC timestamps. The optimizer checks horizon coverage.
    """
    slots = []
    try:
        with Path(path).open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream, strict=True)
            if reader.fieldnames != ["start", "end", "price_per_kwh"]:
                raise InputError("CSV header must be start,end,price_per_kwh")
            offset = None
            for row in reader:
                try:
                    start, end, price = row["start"], row["end"], row["price_per_kwh"]
                    if None in row or start is None or end is None or price is None:
                        raise ValueError("wrong field count")
                    left, right = _csv_timestamp(start), _csv_timestamp(end)
                    if offset is None:
                        offset = left.utcoffset()
                    if left.utcoffset() != offset or right.utcoffset() != offset:
                        raise InputError("inconsistent UTC offsets; convert all timestamps to one offset")
                    slots.append(TariffInterval(left, right, float(price)))
                except ValueError as exc:
                    raise InputError(f"CSV line {reader.line_num}: {exc}") from exc
    except (csv.Error, OSError, UnicodeError) as exc:
        raise InputError(f"could not read tariff CSV {path}: {exc}") from exc
    return _intervals(slots, TariffInterval, "tariff")


def _vehicles(vehicles: Vehicle | Iterable[Vehicle]) -> tuple[Vehicle, ...]:
    try:
        supplied = (vehicles,) if isinstance(vehicles, Vehicle) else tuple(vehicles)
    except TypeError as exc:
        raise InputError("supply a Vehicle or an iterable of Vehicle values") from exc
    if not supplied:
        raise InputError("at least one vehicle is required")

    normalized = []
    for car in supplied:
        if not isinstance(car, Vehicle):
            raise InputError("vehicles must contain Vehicle values")
        if not isinstance(car.name, str) or not car.name.strip():
            raise InputError("vehicle names must be nonempty strings")
        arrival, departure = _utc(car.arrival), _utc(car.departure)
        capacity = _number(car.capacity_kwh, f"{car.name} capacity_kwh")
        initial = _number(car.initial_soc, f"{car.name} initial_soc")
        target = _number(car.target_soc, f"{car.name} target_soc")
        power = _number(car.max_kw, f"{car.name} max_kw")
        efficiency = _number(car.efficiency, f"{car.name} efficiency")
        if not (0 <= initial <= 1 and 0 <= target <= 1):
            raise InputError(f"{car.name}: initial and target SOC must each be between 0 and 1")
        if target < initial:
            raise InputError(f"{car.name}: target SOC is below initial SOC; "
                             "this model supports one-way charging only and cannot discharge")
        if arrival >= departure:
            raise InputError(f"{car.name}: departure must be after arrival")
        if not (capacity > 0 and power >= 0 and 0 < efficiency <= 1):
            raise InputError(f"{car.name}: capacity must be positive, power nonnegative, "
                             "and efficiency in (0, 1]")
        normalized.append(Vehicle(car.name, arrival, departure, capacity, initial, target, power, efficiency))
    return tuple(normalized)


def _power_series(
    value: PowerInput, start: datetime, end: datetime, label: str,
) -> tuple[PowerInterval, ...]:
    if isinstance(value, Real):
        power = _number(value, label)
        if power < 0:
            raise InputError(f"{label} must be nonnegative")
        return (PowerInterval(start, end, power),)
    return _intervals(value, PowerInterval, label)


def _check_coverage(
    series: Sequence[TariffInterval | PowerInterval], start: datetime, end: datetime, label: str,
) -> None:
    if series[0].start > start or series[-1].end < end:
        raise CoverageError(label, f"must cover the complete charging horizon "
                                   f"{start.isoformat()} to {end.isoformat()}")


def _sample_power(series: tuple[PowerInterval, ...], edges: list[datetime]) -> FloatArray:
    starts = [interval.start for interval in series]
    return np.array([series[bisect_right(starts, edge) - 1].kw for edge in edges[:-1]], dtype=float)


def _prepare(
    vehicles: Vehicle | Iterable[Vehicle],
    tariff: Iterable[TariffInterval] | Callable[[datetime, datetime], Iterable[TariffInterval]], *,
    available_kw: PowerInput | None, total_kw: PowerInput | None, base_kw: PowerInput | None,
) -> _Case:
    cars = _vehicles(vehicles)
    start = min(car.arrival for car in cars)
    end = max(car.departure for car in cars)
    prices = _intervals(tariff(start, end) if callable(tariff) else tariff, TariffInterval, "tariff")
    _check_coverage(prices, start, end, "tariff")
    if available_kw is not None and total_kw is None and base_kw is None:
        supply_label = "available_kw"
        supply = _power_series(available_kw, start, end, supply_label)
        base = ()
    elif available_kw is None and total_kw is not None:
        supply_label = "total_kw"
        supply = _power_series(total_kw, start, end, supply_label)
        base = _power_series(0.0 if base_kw is None else base_kw, start, end, "base_kw")
        _check_coverage(base, start, end, "base_kw")
    else:
        raise InputError("use available_kw alone, or total_kw with optional base_kw")
    _check_coverage(supply, start, end, supply_label)

    edges = {edge for car in cars for edge in (car.arrival, car.departure)}
    edges.update(interval.start for series in (prices, supply, base) for interval in series
                 if start < interval.start < end)
    ordered_edges = sorted(edges)
    price_starts = [interval.start for interval in prices]
    aligned = tuple(TariffInterval(left, right, float(prices[bisect_right(price_starts, left) - 1].price_per_kwh))
                    for left, right in zip(ordered_edges, ordered_edges[1:]))
    available = _sample_power(supply, ordered_edges)
    aligned_base = _sample_power(base, ordered_edges) if base else None
    if aligned_base is not None:
        available = available - aligned_base
        if np.any(available < 0):
            first = aligned[np.flatnonzero(available < 0)[0]].start
            raise InputError(f"base_kw exceeds total_kw at {first.isoformat()}")

    edge_index = {edge: index for index, edge in enumerate(ordered_edges)}
    arrivals = np.array([edge_index[car.arrival] for car in cars])[:, None]
    departures = np.array([edge_index[car.departure] for car in cars])[:, None]
    slots = np.arange(len(aligned))
    present = (arrivals <= slots) & (slots < departures)
    capacity = np.array([car.capacity_kwh for car in cars])
    return _Case(
        vehicles=cars, intervals=aligned, available_kw=available, base_kw=aligned_base,
        base_known=base_kw is not None,
        present=present, max_power=np.array([car.max_kw for car in cars])[:, None] * present,
        hours=np.array([(slot.end - slot.start).total_seconds() / 3600 for slot in aligned]),
        prices=np.array([slot.price_per_kwh for slot in aligned]), capacity=capacity,
        initial=capacity * np.array([car.initial_soc for car in cars]),
        demand=capacity * np.array([car.target_soc - car.initial_soc for car in cars]),
        efficiency=np.array([car.efficiency for car in cars]),
    )
