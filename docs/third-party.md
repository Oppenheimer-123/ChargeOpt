# Third-party credits

ChargeOpt provides the EV scheduling formulation, time alignment, tariff handling, comparison baseline, checks and application. Mathematical modeling, numerical solvers and visualization libraries come from the projects below. The package installs dependencies separately. The [Apache-2.0 license](../LICENSE) applies to ChargeOpt's own code.

| Project | Role | Upstream license or distribution terms |
| --- | --- | --- |
| [CVXPY](https://www.cvxpy.org/) | Convex modeling and compilation | [Apache-2.0](https://github.com/cvxpy/cvxpy/blob/v1.9.4/LICENSE) |
| [Clarabel](https://clarabel.org/) | Default solver | [Apache-2.0](https://github.com/oxfordcontrol/Clarabel.rs/blob/v0.11.1/LICENSE.md) |
| [HiGHS / highspy](https://highs.dev/) | Independent LP solver and retry | [MIT](https://github.com/ERGO-Code/HiGHS/blob/master/LICENSE.txt) |
| [NumPy](https://numpy.org/) | Arrays and numerical checks | [BSD-3-Clause and bundled component terms](https://github.com/numpy/numpy/blob/main/LICENSE.txt) |
| [Streamlit](https://streamlit.io/) | Optional web UI | [Apache-2.0](https://github.com/streamlit/streamlit/blob/develop/LICENSE) |
| [pandas](https://pandas.pydata.org/) | Optional web tables | [BSD-3-Clause](https://github.com/pandas-dev/pandas/blob/main/LICENSE) |
| [Plotly.py](https://plotly.com/python/) | Optional charts | [MIT](https://github.com/plotly/plotly.py/blob/main/LICENSE.txt) |

Development uses [pytest](https://github.com/pytest-dev/pytest) (MIT), [Playwright for Python](https://github.com/microsoft/playwright-python) (Apache-2.0) for separate browser checks, [setuptools](https://github.com/pypa/setuptools) and [build](https://github.com/pypa/build) (MIT). CI uses [checkout](https://github.com/actions/checkout) and [setup-python](https://github.com/actions/setup-python). The repository contains local screenshots of the running application and simulated data. It does not bundle browser binaries or solver implementations.

For redistribution of third-party packages, consult the license and notices distributed with each package, including transitive dependencies. See [Apache License 2.0, section 4](https://www.apache.org/licenses/LICENSE-2.0#redistribution) for its redistribution terms.
