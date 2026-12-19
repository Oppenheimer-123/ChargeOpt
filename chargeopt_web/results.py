# Copyright 2026 Zifan Liu
# SPDX-License-Identifier: Apache-2.0

"""Visualization and downloads for validated core results."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from chargeopt_web.data import LOCAL, Scenario, comparison_rows, csv_bytes, fleet_finish, plan_csv, readable_error, vehicle_rows


GREEN, BLUE, AMBER, GREY = "#087d69", "#2565ac", "#b56328", "#7a8a98"
STRATEGY_NAMES = {"economy": ("经济", "Economy"), "fast": ("快速", "Fast"),
                  "balanced": ("均衡", "Balanced"), "grid_friendly": ("电网友好", "Grid-Friendly")}


def wall(value):
    return value.astimezone(LOCAL).replace(tzinfo=None).isoformat(sep=" ")


def end_label(value):
    return value.astimezone(LOCAL).strftime("%m-%d %H:%M") if value else "—"


def axes(intervals):
    return [wall(item.start) for item in intervals] + [wall(intervals[-1].end)]


def style(fig, *, height=340):
    fig.update_layout(
        height=height, margin=dict(l=62, r=64, t=38, b=54), paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff", font=dict(color="#21394b", size=12), hovermode="x unified",
        legend=dict(orientation="h", y=1.03, yanchor="bottom"),
    )
    fig.update_xaxes(gridcolor="#e8eef0", automargin=True)
    fig.update_yaxes(gridcolor="#e8eef0", zerolinecolor="#c8d7dd", automargin=True)
    return fig


def step(x, data, name, color=None, *, dash=None, stack=None):
    values = list(map(float, data))
    return go.Scatter(x=x, y=values + [values[-1]], name=name, mode="lines", stackgroup=stack,
                      line=dict(shape="hv", color=color, width=2.4, dash=dash))


def price_figure(intervals, t, plan=None):
    x = axes(intervals)
    fig = make_subplots(specs=[[{"secondary_y": plan is not None}]])
    fig.add_trace(step(x, [item.price_per_kwh for item in intervals], t("电价", "Electricity price"), AMBER))
    fig.update_yaxes(title_text=t("电价 (元/kWh)", "Price (CNY/kWh)"), secondary_y=False)
    if plan is not None:
        fig.add_trace(step(x, plan.total_load_kw, t("车辆总充电功率", "EV charging load"), GREEN), secondary_y=True)
        fig.update_yaxes(title_text=t("总充电功率 (kW)", "Charging load (kW)"), secondary_y=True)
    fig.update_xaxes(type="date", title=t("计划时间 (UTC+08:00)", "Time (UTC+08:00)"))
    return style(fig, height=305)


def soc_figure(scenario, t):
    result = scenario.value
    x = axes(result.intervals)
    fig = go.Figure()
    for index, (car, source) in enumerate(zip(result.plan.vehicles, scenario.request.vehicles, strict=True)):
        color = (GREEN, BLUE, AMBER, "#7756a8")[index % 4]
        fig.add_scatter(x=x, y=car.battery_kwh / source.capacity_kwh * 100, name=car.name,
                        mode="lines+markers", line=dict(color=color))
        fig.add_scatter(x=[wall(source.arrival), wall(source.departure)], y=[source.target_soc * 100] * 2,
                        name=f'{car.name} · {t("目标", "target")}', mode="lines", line=dict(dash="dot", color=color))
        if car.estimated_completion:
            fig.add_scatter(x=[wall(car.estimated_completion)], y=[car.target_soc * 100], mode="markers",
                            name=f'{car.name} · {t("预计达标", "estimated target reached")}',
                            marker=dict(color=color, size=11, symbol="diamond"))
    fig.update_layout(xaxis_title=t("计划时间 (UTC+08:00)", "Time (UTC+08:00)"), yaxis_title="SOC (%)")
    return style(fig)


def baseline_figure(result, t):
    x = axes(result.intervals)
    optimized, immediate = t("优化", "Optimized"), t("立即充电", "Immediate")
    fig = make_subplots(rows=1, cols=2, column_widths=[.28, .72], horizontal_spacing=.16)
    fig.add_trace(go.Bar(x=[optimized, immediate], y=[result.plan.total_cost, result.baseline.total_cost],
                         marker_color=[GREEN, GREY], name=t("实际费用", "Actual cost"), showlegend=False), row=1, col=1)
    fig.add_trace(step(x, result.plan.total_load_kw, optimized, GREEN), row=1, col=2)
    fig.add_trace(step(x, result.baseline.total_load_kw, immediate, GREY, dash="dash"), row=1, col=2)
    fig.update_yaxes(title=t("费用 (元)", "Cost (CNY)"), row=1, col=1)
    fig.update_yaxes(title=t("功率 (kW)", "Power (kW)"), row=1, col=2)
    fig.update_xaxes(title=t("计划时间 (UTC+08:00)", "Time (UTC+08:00)"), type="date", row=1, col=2)
    return style(fig)


def load_figure(result, t):
    x = axes(result.intervals)
    fig = go.Figure()
    for index, car in enumerate(result.plan.vehicles):
        palette = ("#34ae93", "#72a0d5", "#b993e0", "#d69963")
        fig.add_trace(step(x, car.power_kw, car.name, palette[index % len(palette)], stack="vehicles"))
    fig.add_trace(step(x, result.plan.total_load_kw, t("充电总负荷", "Total EV load"), GREEN))
    if result.plan.facility_load_kw is not None:
        fig.add_trace(step(x, result.plan.facility_load_kw, t("设施总负荷", "Facility load"), BLUE))
        fig.add_trace(step(x, result.available_kw + result.base_kw, t("设施总容量", "Facility capacity"), GREY, dash="dot"))
    fig.add_trace(step(x, result.available_kw, t("可用充电容量", "Available EV capacity"), AMBER, dash="dash"))
    fig.update_layout(xaxis_title=t("计划时间 (UTC+08:00)", "Time (UTC+08:00)"),
                      yaxis_title=t("功率 (kW)", "Power (kW)"))
    return style(fig)


def chart(fig, key):
    st.plotly_chart(fig, width="stretch", theme=None, key=key, config={"displaylogo": False, "scrollZoom": False})


def show_comparison(runs, t, key):
    st.subheader(t("四种策略对比", "Four-strategy comparison"), anchor=False)
    st.caption(t("费用、时间和峰值均来自同一组输入。车队时间为最晚预计达标。",
                 "Shared inputs across all runs. The fleet time is the latest estimated completion."))
    rows = comparison_rows(runs)
    summary = []
    details = []
    for row in rows:
        name = t(*STRATEGY_NAMES[row["strategy"]])
        item = runs[row["strategy"]]
        failed = isinstance(item, Exception)
        summary.append({
            t("策略", "Strategy"): name,
            t("费用 (元)", "Cost (CNY)"): None if failed else round(item.plan.total_cost, 2),
            t("最晚预计完成", "Latest finish"): "—" if failed else end_label(fleet_finish(item.plan)),
            t("充电峰值 (kW)", "EV peak (kW)"): None if failed else round(item.plan.charging_peak_kw, 2),
            t("设施峰值 (kW)", "Facility peak (kW)"): (None if failed or item.plan.facility_peak_kw is None
                                                    else round(item.plan.facility_peak_kw, 2)),
            t("全部达标", "Targets met"): row["all_targets_met"],
            t("状态", "Status"): t("失败", "Failed") if failed else t("最优", "Optimal"),
        })
        if failed:
            st.warning(f"{name} · {readable_error(item, t(True, False))}")
        else:
            if item.fallback_reason:
                st.caption(f"{name} · {item.plan.solver} · {item.fallback_reason}")
            details.extend({t("策略", "Strategy"): name, t("车辆", "Vehicle"): car.name,
                            t("预计达标 (UTC+08:00)", "Completion (UTC+08:00)"): end_label(car.estimated_completion)}
                           for car in item.plan.vehicles)
    st.dataframe(pd.DataFrame(summary), hide_index=True, width="stretch")
    if details:
        with st.expander(t("按策略查看各车辆完成时间", "Completion by vehicle and strategy")):
            st.dataframe(pd.DataFrame(details), hide_index=True, width="stretch")
    st.download_button(t("下载策略比较 CSV", "Download strategy comparison CSV"), csv_bytes(tuple(rows[0]), rows),
                       "chargeopt-comparison.csv", "text/csv", key=f"{key}-comparison-download", on_click="ignore")


def show_result(request, result, t, key):
    st.subheader(t("优化结果", "Charging plan") + f" · {t(*STRATEGY_NAMES[result.strategy])}", anchor=False)
    plan = result.plan
    m1, m2, m3 = st.columns(3)
    m1.metric(t("预计费用", "Estimated cost"), f"¥{plan.total_cost:,.2f}")
    m2.metric(t("最晚预计达标", "Latest estimated finish"), end_label(fleet_finish(plan)))
    m3.metric(t("总购电量", "Grid energy"), f"{plan.total_grid_kwh:.2f} kWh")
    m1, m2, m3 = st.columns(3)
    m1.metric(t("充电峰值", "EV peak"), f"{plan.charging_peak_kw:.2f} kW")
    m2.metric(t("设施峰值", "Facility peak"), "—" if plan.facility_peak_kw is None else f"{plan.facility_peak_kw:.2f} kW")
    m3.metric(t("结果校验", "Validation"), t("通过", "Passed") if plan.validation.passed else t("未通过", "Failed"))
    if result.fallback_reason:
        st.caption(t("自动回退原因", "Reason for solver fallback") + f" · {result.fallback_reason}")
    solver = plan.solver or t("直接计算", "Analytical")
    st.caption(t(f"求解器 {solver} · 时间按离散计划估计，时区 UTC+08:00。",
                 f"Solver {solver} · Times are slot-based estimates in UTC+08:00."))
    if result.savings_amount is None:
        st.info(t("立即充电基准未完成全部目标。逐车缺电量见表，费用差省略。",
                  "The immediate plan missed a target. See per-vehicle shortfalls. Cost savings are unavailable."))
    else:
        amount = result.savings_amount
        fraction = "" if result.savings_fraction is None else f" ({result.savings_fraction:+.1%})"
        st.caption(t(f"立即充电 ¥{result.baseline.total_cost:.2f} · 节省金额（负值为额外费用） {amount:+.2f} 元{fraction}",
                     f"Immediate ¥{result.baseline.total_cost:.2f} · Savings (negative = extra cost) ¥{amount:+.2f}{fraction}"))
    tabs = st.tabs([t("电价与功率", "Price & power"), t("SOC 变化", "SOC"),
                    t("基准对比", "Baseline"), t("负荷分配", "Load allocation")])
    scenario = Scenario(request, result)
    with tabs[0]:
        chart(price_figure(result.intervals, t, plan), f"{key}-price")
    with tabs[1]:
        chart(soc_figure(scenario, t), f"{key}-soc")
    with tabs[2]:
        chart(baseline_figure(result, t), f"{key}-baseline")
        st.caption(t(f"立即充电最晚预计达标 {end_label(fleet_finish(result.baseline))}。逐车完成时间见下表。",
                     f"Immediate latest completion {end_label(fleet_finish(result.baseline))}. See vehicle times below."))
    with tabs[3]:
        chart(load_figure(result, t), f"{key}-load")
    rows = vehicle_rows(scenario)
    cols = {
        "vehicle_id": t("车辆", "Vehicle"), "initial_soc_pct": t("初始 SOC (%)", "Initial SOC (%)"),
        "final_soc_pct": t("最终 SOC (%)", "Final SOC (%)"), "target_soc_pct": t("目标 SOC (%)", "Target SOC (%)"),
        "completion": t("预计达标 (UTC+08:00)", "Completion (UTC+08:00)"),
        "target_met": t("达标", "Target met"), "grid_kwh": t("购电量 (kWh)", "Energy (kWh)"),
        "cost_cny": t("费用 (元)", "Cost (CNY)"), "baseline_completion": t("基准完成", "Baseline completion"),
        "baseline_cost_cny": t("基准费用 (元)", "Baseline cost (CNY)"),
        "baseline_unmet_kwh": t("基准缺电 (kWh)", "Baseline shortfall (kWh)"),
    }
    st.dataframe(pd.DataFrame(rows).rename(columns=cols), hide_index=True, width="stretch")
    left, right = st.columns(2)
    left.download_button(t("下载充电计划 CSV", "Download schedule CSV"), plan_csv(result), "chargeopt-plan.csv",
                         "text/csv", key=f"{key}-plan-download", on_click="ignore")
    right.download_button(t("下载逐车结果 CSV", "Download vehicle results CSV"), csv_bytes(tuple(rows[0]), rows),
                          "chargeopt-vehicles.csv", "text/csv", key=f"{key}-vehicles-download", on_click="ignore")
