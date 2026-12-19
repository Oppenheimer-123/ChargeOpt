# Copyright 2026 Zifan Liu
# SPDX-License-Identifier: Apache-2.0

"""Plan single-vehicle and fleet EV charging with CVXPY."""

from importlib.metadata import version as _version

__version__ = _version("ChargeOpt")

from ._inputs import CoverageError, InputError, PowerInput, PowerInterval, TariffInterval, Vehicle, load_tariff_csv
from ._optimizer import (
    ChargingPlan,
    InfeasibleReason,
    InfeasibleSchedule,
    OptimizationResult,
    PrecisionError,
    SolverFailure,
    SolverMode,
    SolverName,
    Strategy,
    Validation,
    VehiclePlan,
    optimize,
)
from ._tariffs import (
    DailyBand, TariffMode, TariffPlan, TemplateName, csv_tariff, custom_tariff,
    fixed_tariff, peak_flat_valley_tariff, peak_valley_tariff, tariff_template,
)

__all__ = [
    "ChargingPlan", "CoverageError", "DailyBand", "InfeasibleReason", "InfeasibleSchedule", "InputError",
    "OptimizationResult", "PowerInput", "PowerInterval", "PrecisionError", "SolverFailure",
    "SolverMode", "SolverName", "Strategy", "TariffInterval", "TariffMode", "TariffPlan", "TemplateName", "Validation",
    "Vehicle", "VehiclePlan", "csv_tariff", "custom_tariff", "fixed_tariff", "load_tariff_csv", "optimize",
    "peak_flat_valley_tariff", "peak_valley_tariff", "tariff_template",
]
