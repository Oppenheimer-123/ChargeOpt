# Copyright 2026 Zifan Liu
# SPDX-License-Identifier: Apache-2.0

"""Convert user-selected prices to the core's absolute tariff intervals."""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, replace
from datetime import datetime, time, timedelta, timezone
from pathlib import Path
from typing import Literal, TypeAlias

from ._inputs import CoverageError, InputError, TariffInterval, _intervals, _number, _utc, load_tariff_csv


TariffMode: TypeAlias = Literal["fixed", "peak_valley", "peak_flat_valley", "custom", "csv"]
TemplateName: TypeAlias = Literal["fixed", "peak_valley", "peak_flat_valley", "high_peak_spread"]
DailyWindow: TypeAlias = tuple[str, str]


@dataclass(frozen=True)
class DailyBand:
    """Price per kWh in a repeating local HH:MM window."""

    start: str
    end: str
    price_per_kwh: float


@dataclass(frozen=True)
class TariffPlan:
    """Tariff selection. Use the named constructors or edit a template with replace()."""

    mode: TariffMode
    price_per_kwh: float | None = None
    bands: tuple[DailyBand, ...] = ()
    tz: timezone = timezone.utc
    intervals: tuple[TariffInterval, ...] = ()
    is_demo: bool = False
    interval_minutes: int | None = None

    def intervals_for(self, start: datetime, end: datetime) -> tuple[TariffInterval, ...]:
        """Expand fixed and daily rates over an offset-aware horizon."""
        left, right = _utc(start), _utc(end)
        if left >= right:
            raise InputError("tariff horizon must have positive duration")
        if self.mode == "fixed":
            if self.price_per_kwh is None:
                raise InputError("fixed price is required")
            return _refine((TariffInterval(left, right, _number(self.price_per_kwh, "fixed price")),),
                           self.interval_minutes)
        if self.mode in ("custom", "csv"):
            intervals = _intervals(self.intervals, TariffInterval, "tariff")
            if intervals[0].start > left or intervals[-1].end < right:
                raise CoverageError("tariff", f"must cover the complete charging horizon "
                                              f"{left.isoformat()} to {right.isoformat()}")
            return intervals
        if self.mode not in ("peak_valley", "peak_flat_valley"):
            raise InputError(f"unknown tariff mode {self.mode}")
        if not isinstance(self.tz, timezone):
            raise InputError("daily tariffs require a fixed-offset datetime.timezone")
        parts = _daily_parts(self.bands)
        first, last = left.astimezone(self.tz), right.astimezone(self.tz)
        day = datetime.combine(first.date(), time.min, tzinfo=self.tz)
        result = []
        while day < last:
            for start_minute, end_minute, price in parts:
                if start_minute >= (last - day).total_seconds() / 60:
                    break
                segment_start = max(first, day + timedelta(minutes=start_minute))
                segment_end = (last if end_minute >= (last - day).total_seconds() / 60
                               else day + timedelta(minutes=end_minute))
                if segment_start < segment_end:
                    result.append(TariffInterval(_utc(segment_start), _utc(segment_end), price))
            if day.date() == last.date():
                break
            day += timedelta(days=1)
        return _refine(result, self.interval_minutes)


def _refine(slots: Iterable[TariffInterval], minutes: int | None) -> tuple[TariffInterval, ...]:
    if minutes is None:
        return tuple(slots)
    if isinstance(minutes, bool) or not isinstance(minutes, int) or minutes <= 0:
        raise InputError("interval_minutes must be a positive integer")
    try:
        step = timedelta(minutes=minutes)
    except OverflowError as exc:
        raise InputError("interval_minutes is too large") from exc
    refined = []
    for slot in slots:
        start = slot.start
        while start < slot.end:
            end = slot.end if slot.end - start <= step else start + step
            refined.append(TariffInterval(start, end, slot.price_per_kwh))
            start = end
    return tuple(refined)


def _minute(value: str, *, end: bool) -> int:
    if end and value == "24:00":
        return 1440
    if not isinstance(value, str) or not re.fullmatch(r"(?:[01][0-9]|2[0-3]):[0-5][0-9]", value):
        raise InputError(f"invalid daily time {value!r}; use HH:MM (24:00 is allowed as an end)")
    hour, minute = map(int, value.split(":"))
    return hour * 60 + minute


def _daily_parts(bands: Iterable[DailyBand]) -> list[tuple[int, int, float]]:
    parts = []
    for band in bands:
        if not isinstance(band, DailyBand):
            raise InputError("daily tariff bands must be DailyBand values")
        start, end = _minute(band.start, end=False), _minute(band.end, end=True)
        price = _number(band.price_per_kwh, "daily tariff price")
        if start == end:
            raise InputError(f"daily interval {band.start}–{band.end} has zero duration")
        if start < end:
            parts.append((start, end, price))
        else:
            parts.append((start, 1440, price))
            if end > 0:
                parts.append((0, end, price))
    parts.sort()
    previous = 0
    for start, end, _ in parts:
        if start < previous:
            raise InputError(f"daily tariff windows overlap at minute {start}")
        if start > previous:
            raise CoverageError("tariff", f"daily tariff gap at minutes {previous}–{start}")
        previous = end
    if previous != 1440:
        raise CoverageError("tariff", f"daily tariff gap at minutes {previous}–1440")
    return parts


def fixed_tariff(price_per_kwh: float, *, interval_minutes: int | None = 60) -> TariffPlan:
    """Use one price across the horizon, with hourly planning slots by default."""
    return TariffPlan("fixed", price_per_kwh=_number(price_per_kwh, "fixed price"),
                      interval_minutes=interval_minutes)


def _bands(price: float, windows: Iterable[DailyWindow]) -> tuple[DailyBand, ...]:
    price = _number(price, "daily tariff price")
    try:
        bands = tuple(DailyBand(start, end, price) for start, end in windows)
    except (TypeError, ValueError) as exc:
        raise InputError("daily windows must contain (start, end) pairs") from exc
    if not bands:
        raise InputError("each declared price band needs at least one daily window")
    return bands


def peak_valley_tariff(
    peak_price: float, valley_price: float, *,
    peak: Iterable[DailyWindow], valley: Iterable[DailyWindow], tz: timezone, interval_minutes: int | None = None,
) -> TariffPlan:
    """Build a repeating, fully covered daily tariff in a fixed-offset timezone."""
    bands = _bands(peak_price, peak) + _bands(valley_price, valley)
    _daily_parts(bands)
    return TariffPlan("peak_valley", bands=bands, tz=tz, interval_minutes=interval_minutes)


def peak_flat_valley_tariff(
    peak_price: float, flat_price: float, valley_price: float, *,
    peak: Iterable[DailyWindow], flat: Iterable[DailyWindow], valley: Iterable[DailyWindow], tz: timezone,
    interval_minutes: int | None = None,
) -> TariffPlan:
    """Build a daily tariff with configurable peak, flat and valley windows."""
    bands = _bands(peak_price, peak) + _bands(flat_price, flat) + _bands(valley_price, valley)
    _daily_parts(bands)
    return TariffPlan("peak_flat_valley", bands=bands, tz=tz, interval_minutes=interval_minutes)


def custom_tariff(intervals: Iterable[TariffInterval]) -> TariffPlan:
    """Use any contiguous set of offset-aware, absolute price intervals."""
    return TariffPlan("custom", intervals=_intervals(intervals, TariffInterval, "tariff"))


def csv_tariff(path: str | Path) -> TariffPlan:
    """Load a price CSV and retain its mode in the optimization result."""
    return TariffPlan("csv", intervals=load_tariff_csv(path))


def tariff_template(name: TemplateName, *, tz: timezone = timezone.utc) -> TariffPlan:
    """Return an editable demonstration tariff. Prices are illustrative."""
    if name == "fixed":
        plan = fixed_tariff(0.60)
    elif name == "peak_valley":
        plan = peak_valley_tariff(1.00, 0.35, peak=[("07:00", "23:00")],
                                  valley=[("23:00", "07:00")], tz=tz)
    elif name in ("peak_flat_valley", "high_peak_spread"):
        peak_price = 1.00 if name == "peak_flat_valley" else 1.80
        plan = peak_flat_valley_tariff(
            peak_price, 0.60, 0.30, peak=[("08:00", "11:00"), ("17:00", "21:00")],
            flat=[("07:00", "08:00"), ("11:00", "17:00"), ("21:00", "23:00")],
            valley=[("23:00", "07:00")], tz=tz,
        )
    else:
        raise InputError(f"unknown demo tariff {name!r}")
    return replace(plan, is_demo=True)
