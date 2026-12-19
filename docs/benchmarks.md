# Benchmarks and verification

## Local measurements

These are baseline measurements from ChargeOpt 0.4.0 on Windows 11, Intel Core i5-13500H (16 logical processors), 15.7 GiB RAM, Python 3.13.0, NumPy 2.5.5, CVXPY 1.9.4, Clarabel 0.11.1 and HiGHS 1.16.1. The [generator](../examples/phase4_benchmark.py) uses varying parking windows, a changing base load, irregular boundaries and 5% spare capacity above a constructed feasible schedule.

Each scenario runs in a separate process. Columns are wall-clock medians in milliseconds after one warm-up, over five repeats for Clarabel and three for HiGHS. Compare measures four consecutive calls, including preprocessing and checks but excluding web rendering. Peak memory is the Windows process peak working set, including dependencies.

| Vehicles × slots | Solver | Economy | Fast | Balanced | Grid-Friendly | Compare | Peak MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 × 8 | Clarabel | 5.9 | 3.0 | 3.3 | 3.8 | 18.0 | 90.9 |
| 10 × 16 | Clarabel | 8.3 | 4.3 | 4.3 | 5.3 | 22.9 | 90.4 |
| 20 × 32 | Clarabel | 15.9 | 8.1 | 8.2 | 9.4 | 43.2 | 92.1 |
| 50 × 16 | Clarabel | 18.1 | 8.8 | 8.6 | 11.5 | 46.7 | 91.9 |
| 100 × 32 | Clarabel | rejected | 30.1 | 29.4 | 37.2 | incomplete | 96.9 |
| 200 × 96 | Clarabel | rejected | 273.9 | 276.7 | 295.2 | incomplete | 132.6 |
| 100 × 32 | HiGHS | 45.0 | 22.8 | 22.4 | 44.6 | 136.5 | 104.5 |
| 200 × 96 | HiGHS | 257.7 | 125.5 | 121.4 | 161.3 | 607.9 | 133.4 |

Reproduce from the project root after installing the test extra. Timing varies by hardware, solver build and load. The default suite includes a deliberately infeasible shared-capacity case. Inspect the outcomes in the JSON before interpreting any timings.

```sh
python examples/phase4_benchmark.py --solver CLARABEL --repeat 5 --output benchmark-clarabel.json
python examples/phase4_benchmark.py --solver HIGHS --repeat 3 --output benchmark-highs.json
```

## Solver recovery checks

In local release-candidate tests on the same two large Economy cases, strict Clarabel returned `optimal_inaccurate` during early charging. AUTO and the web adapter retried with HiGHS. Both matched a full explicit HiGHS solve and passed all target and residual checks. The timing table above excludes retries.

| Case | First-stage cost | Final cost | Allowed absolute cost difference |
| --- | ---: | ---: | ---: |
| N100-15m | 477.062187500 | 477.062187739 | 4.77e-7 |
| N200-5m | 948.526312500 | 948.526312974 | 9.49e-7 |

```python
from chargeopt import optimize
from examples.phase4_benchmark import inputs

for name in ("N100-15m", "N200-5m"):
    cars, rates, site = inputs(name)
    result = optimize(cars, rates, solver="AUTO", **site)
    assert result.plan.validation.passed and result.plan.all_targets_met
    assert abs(result.minimum_cost - result.plan.total_cost) <= result.cost_tolerance
    print(name, result.plan.solver, result.fallback_reason, result.plan.total_cost)
```

Other environments may solve the first attempt directly.

## Verification

Run from the source root with the virtual environment activated.

```sh
python -m pip install ".[web,test]" build
python -m pip check
python -m pytest -q
python -m build
python examples/phase4_demo.py
```

For separate end-to-end checks, start the app using the [quick start](../README.md#quick-start), install Microsoft Edge and use another terminal in the same environment.

```sh
python -m pip install playwright
python tests/browser_phase3.py --output screenshots/desktop
python tests/browser_phase4.py --output screenshots/mobile
```

The browser scripts use real Edge with desktop and mobile viewports. Mobile emulation does not verify physical phones. The [CI matrix](../.github/workflows/ci.yml) targets Python 3.11 and 3.13 on Windows and Linux. Workflow configuration does not establish that any hosted job has passed.
