# ChargeOpt — Intelligent EV Charging Optimization

[中文使用说明](README.zh-CN.md) · [Python API](docs/api.md) · [Model and validation](docs/model.md) · [Benchmarks](docs/benchmarks.md)

**Version 1.0.0** · A lightweight convex optimization toolkit and interactive decision-support application for smart electric vehicle charging.

**When should charging start, and how much power can each car draw?** Give ChargeOpt your parking windows, target battery levels, prices and site limits. It returns a charging schedule and checks it against those limits. Compare it with charging immediately or explore what changes when you prioritize earlier charging or a lower peak.

All examples and screenshots use simulated vehicles, prices and site loads.

![Personal charging plan with estimated cost, energy and grid power](docs/screenshots/personal.png)

## Core features

- Plan for one vehicle or a fleet sharing a time-varying power limit. Supply spare capacity directly or deduct a base load from total supply.
- Choose fixed, peak/valley, peak/flat/valley, custom or CSV prices. Use uneven intervals, overnight windows and signed prices.
- Compare **Economy**, **Fast**, **Balanced** and **Grid-Friendly** on the same inputs. Inspect per-vehicle state of charge (SOC), costs, finish estimates and numerical checks.
- Use the Python API or the local English/Chinese Streamlit app. Import prices, vehicles and capacity, then export schedules, per-vehicle results and strategy comparisons as CSV.

## Quick start

Download and extract the ChargeOpt 1.0.0 source ZIP. Open a terminal in the folder containing `pyproject.toml`. Use Python 3.11+ in a fresh virtual environment, for example `python -m venv .venv`. Activate it with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in Bash.

```sh
python -m pip install ".[web]"
python -m streamlit run chargeopt_web/app.py --server.address 127.0.0.1 --server.port 8501 --server.headless true
```

Open [localhost:8501](http://127.0.0.1:8501), select **English**, then **Optimize**. The sample data are simulated. The app displays CNY and UTC+08:00. Press Ctrl+C in the terminal to stop it.

### Python API

For the core alone, run `python -m pip install .` from the source folder. This example charges a 50 kWh battery from 40% to 56% overnight.

```python
from datetime import datetime, timedelta, timezone
from chargeopt import Vehicle, optimize, peak_valley_tariff

local = timezone(timedelta(hours=8))
start = datetime(2026, 12, 12, 22, tzinfo=local)
car = Vehicle("Home", start, start + timedelta(hours=8), capacity_kwh=50,
              initial_soc=0.40, target_soc=0.56, max_kw=4.5, efficiency=0.90)
rates = peak_valley_tariff(1.00, 0.35, peak=[("07:00", "23:00")],
                           valley=[("23:00", "07:00")], tz=local, interval_minutes=60)
result = optimize(car, rates, available_kw=7, solver="AUTO")
print(f"Plan {result.plan.total_cost:.2f} | Immediate {result.baseline.total_cost:.2f}")
print(result.plan.solver, result.plan.validation.passed)
```

Expected cost in this simulated case is **3.11 CNY** compared with **6.04 CNY** for immediate charging. Omit `solver` for strict Clarabel, or request `"HIGHS"` explicitly. The web app uses `"AUTO"`, which can restart the entire solve with HiGHS after a solver failure or precision error. Check `result.fallback_reason` for the reason.

## Application scenarios

| Situation | What to compare |
| --- | --- |
| Home charging | Shift purchases to lower overnight prices while meeting a morning departure. |
| Shared residential supply | Allocate the remaining capacity across overlapping parking windows. |
| Fleet dispatch | Check each vehicle's target and finish estimate before choosing a schedule. |
| Site planning | Compare expense, earlier energy delivery and the facility peak with a known base load. |

![Fleet scheduling and vehicle load allocation](docs/screenshots/fleet.png)

![Four charging strategies compared on shared inputs](docs/screenshots/comparison.png)

[Price and power curve](docs/screenshots/price-power.png) · [Phone-width view](docs/screenshots/mobile.png) · [Simulated examples](examples/phase4_demo.py)

## Mathematical foundation

CVXPY builds a linear program. Clarabel and HiGHS solve it numerically. Power in kW multiplied by each interval's actual duration in hours gives purchased kWh. A constant efficiency converts purchases to battery energy. Vehicle windows, power limits, exact departure targets and shared capacity constrain every strategy.

Economy minimizes cost and then favors earlier delivery within a verified cost tolerance. Fast minimizes time-weighted energy. Balanced combines normalized cost and delay. Grid-Friendly combines normalized cost and peak load. Without explicit base load, only the EV peak is available. [Equations and tolerances](docs/model.md)

## Benchmark

On Windows 11 with an Intel Core i5-13500H, Python 3.13.0, NumPy 2.5.5, CVXPY 1.9.4 and HiGHS 1.16.1, four consecutive strategy calls for **200 vehicles × 96 intervals** took **607.9 ms** (median of three warmed runs on 0.4.0). This excludes UI work and retries. Clarabel 0.11.1 reported insufficient precision on the second Economy stage in this case. [Reproduction steps and recovery results](docs/benchmarks.md)

## Limitations

Inputs are deterministic. Charging power is continuous and constant within each interval, with fixed efficiency per vehicle. Finish times are interval-end estimates. Earlier aggregate delivery cannot guarantee every car finishes first. ChargeOpt does not control hardware, simulate battery chemistry, support V2G or solve network power flows.

## Development and license

Run `python -m pip install ".[web,test]" build`, `python -m pytest -q` and `python -m build` in the source folder. See [verification instructions](docs/benchmarks.md) for separate browser checks.

Copyright 2026 Zifan Liu. ChargeOpt's scheduling model, input handling, validation and interface are licensed under [Apache-2.0](LICENSE). The project relies on [CVXPY](https://www.cvxpy.org/), [Clarabel](https://clarabel.org/), [HiGHS](https://highs.dev/) and other independently maintained libraries. See [third-party credits](docs/third-party.md).
