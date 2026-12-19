"""Run deterministic LP benchmarks and write raw timings plus medians to JSON."""

import argparse
import ctypes
import functools
import json
import platform
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from importlib.metadata import version
from pathlib import Path
from statistics import median
from time import perf_counter


CASES = {
    "N1-60m": (1, 60), "N10-30m": (10, 30), "N20-15m": (20, 15),
    "N50-30m": (50, 30), "N100-15m": (100, 15), "N200-5m": (200, 5),
    "shared-infeasible": (20, 30),
}
STRATEGIES = ("economy", "fast", "balanced", "grid_friendly")


def inputs(name):
    from chargeopt import PowerInterval, TariffInterval, Vehicle

    count, minutes = CASES[name]
    start = datetime(2026, 12, 12, 16, tzinfo=timezone.utc)
    if name == "shared-infeasible":
        end = start + timedelta(hours=1)
        return ([Vehicle(str(i), start, end, 40, .2, .3, 7, 1) for i in range(count)],
                [TariffInterval(start, end, .3)], {"available_kw": 60})

    spans = 480 // minutes
    edges = [start + timedelta(minutes=i * minutes + (i % 3 - 1 if 0 < i < spans else 0))
             for i in range(spans + 1)]
    # Construct a feasible witness but leave only 5% extra site capacity.
    # Individual windows, per-slot witness power, and base load all vary.
    witness = [0.0] * spans
    cars = []
    for i in range(count):
        a = (i % 4) * spans // 16
        b = spans - (i % 5) * spans // 20
        energy = 0.0
        for t in range(a, b):
            kw = (1.0 + .25 * ((i + t // 3) % 4))
            witness[t] += kw
            energy += kw * (edges[t + 1] - edges[t]).total_seconds() / 3600
        efficiency = .85 + .03 * (i % 4)
        cars.append(Vehicle(str(i), edges[a], edges[b], 50, .25, .25 + energy * efficiency / 50,
                            3.6 + i % 4, efficiency))
    prices, total, base = [], [], []
    for t, (left, right) in enumerate(zip(edges, edges[1:])):
        load = 2 + .5 * (t % 5)
        prices.append(TariffInterval(left, right, (.34, 1.08, .58, .23)[(t // 2) % 4]))
        base.append(PowerInterval(left, right, load))
        total.append(PowerInterval(left, right, load + 1.05 * witness[t]))
    return cars, prices, {"total_kw": total, "base_kw": base}


def peak_rss_mib():
    if sys.platform == "win32":
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
                (name, ctypes.c_size_t) for name in (
                    "peak_working", "working", "peak_paged", "paged", "peak_nonpaged", "nonpaged",
                    "pagefile", "peak_pagefile",
                )
            ]

        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        get_process = ctypes.windll.kernel32.GetCurrentProcess
        get_process.restype = wintypes.HANDLE
        get_memory = ctypes.windll.psapi.GetProcessMemoryInfo
        get_memory.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        if not get_memory(get_process(), ctypes.byref(counters), counters.cb):
            raise ctypes.WinError()
        return counters.peak_working / 2**20
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2**20 if sys.platform == "darwin" else 1024)


def run_case(name, solver, repeat):
    import cvxpy as cp
    from chargeopt import InfeasibleSchedule, PrecisionError, SolverFailure, optimize
    from chargeopt import _optimizer as impl

    counters = {}

    def timed(obj, attr, key):
        original = getattr(obj, attr)

        @functools.wraps(original)
        def measured(*args, **kwargs):
            began = perf_counter()
            check_before = counters.get("check_s", 0.)
            try:
                return original(*args, **kwargs)
            finally:
                counters[key] = counters.get(key, 0.) + perf_counter() - began
                if key == "baseline_including_check_s":
                    counters["baseline_check_s"] = (counters.get("baseline_check_s", 0.)
                                                    + counters.get("check_s", 0.) - check_before)
                if key == "solve_wall_s":
                    compilation = args[0].compilation_time or 0.
                    counters["compile_s"] = counters.get("compile_s", 0.) + compilation
                    stats = args[0].solver_stats
                    if stats and stats.solve_time is not None:
                        counters["solver_reported_s"] = counters.get("solver_reported_s", 0.) + stats.solve_time

        setattr(obj, attr, measured)

    timed(impl, "_prepare", "prepare_s")
    timed(impl, "_optimize_case", "optimizer_s")
    timed(impl, "_immediate_plan", "baseline_including_check_s")
    timed(impl, "_evaluate", "check_s")
    timed(cp.Problem, "solve", "solve_wall_s")
    args, tariff, kwargs = inputs(name)

    def run(strategy):
        counters.clear()
        began = perf_counter()
        outcomes = []
        for selected in STRATEGIES if strategy == "compare" else (strategy,):
            detail = ""
            try:
                result = optimize(args, tariff, solver=solver, strategy=selected, **kwargs)
                status = result.plan.status
                assert result.plan.validation.passed and result.plan.all_targets_met
            except (InfeasibleSchedule, PrecisionError, SolverFailure) as exc:
                status = getattr(exc, "reason", type(exc).__name__)
                detail = str(exc)
            outcomes.append((status, detail))
        total = perf_counter() - began
        base = counters.get("baseline_including_check_s", 0.)
        base_check = counters.get("baseline_check_s", 0.)
        solve_wall = counters.get("solve_wall_s", 0.)
        build = counters.get("optimizer_s", 0.) - (counters.get("check_s", 0.) - base_check) - solve_wall
        return {"total_s": total, **counters, "build_diagnose_est_s": build,
                "baseline_scheduler_s": base - base_check, "solver_interface_s": solve_wall - counters.get("compile_s", 0.),
                "outcomes": outcomes}

    records = {}
    for strategy in (*STRATEGIES, "compare"):
        run(strategy)
        samples = [run(strategy) for _ in range(repeat)]
        stats = {k: median([entry.get(k, 0.) for entry in samples])
                 for k in samples[0] if k != "outcomes"}
        records[strategy] = {"median": stats, "samples": samples}
    return {"vehicles": len(args), "slots": len(tariff), "solver": solver,
            "process_peak_mib": peak_rss_mib(), "strategies": records}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--solver", choices=("CLARABEL", "HIGHS"), default="CLARABEL")
    parser.add_argument("--source", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--cases", nargs="+", choices=tuple(CASES), default=list(CASES))
    parser.add_argument("--worker", choices=tuple(CASES), help=argparse.SUPPRESS)
    options = parser.parse_args()
    if options.repeat < 2:
        parser.error("repeat must be at least 2")
    if options.worker:
        sys.path.insert(0, str(options.source.resolve()))
        print(json.dumps(run_case(options.worker, options.solver, options.repeat)))
        return
    if options.output is None:
        parser.error("--output is required")
    data = {"python": sys.version, "platform": platform.platform(),
            "dependencies": {name: version(name) for name in
                             ("numpy", "cvxpy", "clarabel" if options.solver == "CLARABEL" else "highspy")},
            "repeat": options.repeat, "results": {}}
    for name in options.cases:
        output = subprocess.check_output(
            [sys.executable, str(Path(__file__).resolve()), "--source", str(options.source.resolve()),
             "--solver", options.solver, "--repeat", str(options.repeat), "--worker", name], text=True,
        )
        result = json.loads(output)
        data["results"][name] = result
        stats = result["strategies"]["compare"]["median"]
        print(name, f"compare={stats['total_s'] * 1000:.1f} ms", f"peak={result['process_peak_mib']:.1f} MiB", flush=True)
    options.output.write_text(json.dumps(data, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
