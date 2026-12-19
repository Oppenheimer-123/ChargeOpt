# Charging model and numerical checks

[API](api.md) · [Benchmark cases](benchmarks.md)

## Inputs and time

Let $t$ index half-open intervals between consecutive events in UTC, clipped to the earliest arrival and latest departure. Events include vehicle arrivals and departures, tariff boundaries, capacity and base-load changes, and any requested planning subdivisions. Each duration $h_t$ is measured in hours. The elapsed midpoint $m_t=\sum_{s<t}h_s+h_t/2$ weights earlier delivery. Let $H=\sum_t h_t$.

A vehicle $i$ has usable capacity $B_i$ (kWh), initial and target SOC fractions $s_i^0,s_i^*$, efficiency $0<\eta_i\le1$, and maximum grid power $P_i$ (kW). Required battery energy is $d_i=B_i(s_i^*-s_i^0)$. Lower targets are invalid. Equal targets give zero charging throughout.

## Feasible schedules

The decision $p_{it}$ is average grid-side power in kW, held constant during the interval. With presence indicator $a_{it}$ and available EV capacity $A_t$, the constraints are

$$
0\le p_{it}\le a_{it}P_i,\qquad q_t=\sum_i p_{it}\le A_t,\qquad
\eta_i\sum_t p_{it}h_t=d_i.
$$

Enter $A_t$ directly, or compute it once from the supply limit minus base load $L_t$. A missing base in the total-capacity input is treated as zero for feasibility. Only an explicit base, even an explicit zero, enables facility metrics.

Grid energy is $p_{it}h_t$ and battery gain is $\eta_i p_{it}h_t$. Battery energy through interval $k$ is $B_i s_i^0+\eta_i\sum_{t\le k}p_{it}h_t$. Divide by $B_i$ for SOC. Nonnegative power and exact terminal energy keep the entire path within battery and target bounds. Early completion is allowed. Negative prices cannot justify buying more energy.

## Objectives

With price $c_t$ in a single currency per grid kWh, cost $C=\sum_t c_t q_t h_t$, delay $D=\sum_t m_t q_t h_t$ and fixed grid requirement $E=\sum_i d_i/\eta_i$, define

$$
\widehat C=\frac{C-c_{\min} E}{(c_{\max}-c_{\min})E},
\quad \widehat D=\frac{D}{HE}.
$$

Constant prices set the normalized cost term to zero. Implementation scales the price differences before aggregation, including a rescaling step if the raw difference overflows. Zero total demand bypasses all solves and divisions.

For peak control set $U=\max_t\min(A_t,\sum_{i:d_i>0} a_{it}P_i)$. This bounds aggregate charging power. Use $L_t=0$ for an unknown base, with only the EV peak reported. A nonnegative auxiliary variable $z$ bounds the additional peak above the maximum base load.

$$
q_t \le z+\min(\max_s L_s-L_t,U),
\qquad \widehat G=z/U.
$$

The cap on headroom is equivalent because $q_t\le U$. When minimizing peak, $z=\max_t(L_t+q_t)-\max_t L_t$. Positive feasible demand implies $U>0$.

| Strategy | Minimize |
| --- | --- |
| Economy | First $C$, then $D/H$ subject to a cost bound |
| Fast | $\widehat D$ |
| Balanced | $\alpha\widehat C+(1-\alpha)\widehat D$ |
| Grid-Friendly | $(1-\beta)\widehat C+\beta\widehat G$ |

Weights are in $[0,1]$ and default to 0.5. All normalization scales come from the inputs, so the problems remain linear. At a cost-only endpoint the weighted modes have no early tie-break. Equivalent allocations may differ by solver. Minimizing delay favors earlier fleet energy delivery without minimizing every completion time.

## Economy and validation

Economy solves for shifted cost $C-c_{\min}E$. It verifies phase one against the unshifted reference cost, then recalculates the actual cost $C^*$ from the schedule. The phase-two LP restricts the shifted cost to its first optimum plus half of $\epsilon=\max(10^{-7},10^{-9}|C^*|)$. A constant price needs no extra bound. The independent final test requires $|C-C^*|\le\epsilon$.

Both solvers request feasibility tolerances of $10^{-9}$. Clarabel also uses absolute and relative gap tolerances of $10^{-9}$. These settings are distinct from the checks performed on returned values.

- Reject nonfinite outputs and inaccurate statuses. Recompute grid energy, battery path, aggregate power, costs, target errors and limits using unrounded values.
- Power and energy residuals may be at most $10^{-6}$ kW and $10^{-6}$ kWh respectively. Fast, Balanced and Grid-Friendly also check the normalized objective against the reported value within $10^{-7}$. These checks do not constitute an independent proof of global optimality.
- Completion is the first in-window interval end reaching the target within energy tolerance, or arrival for zero demand.
- Immediate charging allocates each interval in arrival order, with ties in input order. A partial baseline reports shortfalls. Savings require all baseline targets, and fractional savings additionally require baseline cost above $10^{-7}$.

## Solver recovery and scope

Explicit Clarabel (the API default) and HiGHS never switch solvers. AUTO starts with Clarabel. Only a solver failure or precision error during optimization permits one retry with installed HiGHS. The retry rebuilds all decision variables and constraints from the prepared inputs and repeats both Economy stages. The result records the successful solver and original failure. A failed retry retains diagnostics for both attempts.

Invalid inputs, individual bound failures and a definite initial infeasible status stop that path. A second-stage infeasible status after a verified feasible first stage indicates a numerical conflict with the cost lock. It is treated as a precision failure. No retry changes targets, windows or tolerances.

Inputs are deterministic. This model excludes discrete charger states, taper curves, bidirectional transfer and distribution network physics. Intervals are the resolution of the plan.
