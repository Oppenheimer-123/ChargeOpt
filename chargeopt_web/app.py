# Copyright 2026 Zifan Liu
# SPDX-License-Identifier: Apache-2.0

"""Run locally with python -m streamlit run chargeopt_web/app.py."""

import logging
from dataclasses import replace
from datetime import datetime, timedelta
from hashlib import sha256

import pandas as pd
import streamlit as st

from chargeopt import __version__, DailyBand, InputError, TariffInterval, TariffPlan, custom_tariff, fixed_tariff, tariff_template
from chargeopt_web.data import (
    EXPECTED, LOCAL, POWER_FIELDS, STRATEGIES, TARIFF_FIELDS, VEHICLE_FIELDS, Request, csv_bytes, csv_rows,
    finite, local_iso, power_from_rows, readable_error, tariff_from_upload, timestamp, vehicles_from_rows,
)
from chargeopt_web.results import STRATEGY_NAMES, chart, price_figure, show_comparison, show_result


STYLE = """
<style>
:root {color-scheme: light;}
[data-testid="stAppViewContainer"] {background: #f2f6f7; color: #193448;}
[data-testid="stHeader"] {background: transparent;}
.block-container {max-width: 1420px; padding: 2.6rem 2.6rem 3rem;}
.chargeopt-hero {
    background: linear-gradient(105deg,#0c293c 0%,#10434d 72%,#166858 100%);
    color: white; padding: 1.75rem 2rem 1.65rem; border-radius: 17px;
    margin: 0.35rem 0 1rem; box-shadow: 0 8px 16px #12344515;
}
.chargeopt-brand {display:flex; gap:.85rem; align-items:center; margin-bottom:.55rem;}
.chargeopt-logo {display:grid; place-items:center; border-radius: 11px; width:41px; height:41px;
    background:#adebcf; color:#114740; font-size:24px; font-weight:700;}
.chargeopt-brand h1 {padding:0; color:#fff; font-size:2.45rem; letter-spacing:-.07rem;}
.chargeopt-hero p {margin:0 0 .15rem; padding:0; font-size:1.04rem; color:#e7fffa;}
.chargeopt-hero .sub {font-size:.86rem; color:#b8d9d9;}
[data-testid="stVerticalBlockBorderWrapper"], [data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] h3) {border-radius:15px;}
[data-testid="stMetric"] {background:#f3f8f8; border:1px solid #e2ebee; border-radius:11px; padding:.6rem .72rem;}
[data-testid="stMetricValue"] {font-size:clamp(1rem,2vw,1.55rem);}
[data-testid="stTabs"] button {font-weight:600;}
[data-testid="stBaseButton-primary"] {background:#087d69; border-color:#087d69; color:white;}
[data-testid="stBaseButton-primary"]:hover {background:#066858; border-color:#066858;}
@media(max-width:680px) {.block-container{padding:2rem .9rem;} .chargeopt-hero{padding:1.1rem;}}
</style>
"""
MODES = {"fixed": ("固定电价", "Fixed price"), "peak_valley": ("峰谷电价", "Peak/valley"),
         "peak_flat_valley": ("峰平谷电价", "Peak/flat/valley"), "custom": ("自定义电价", "Custom intervals"),
         "csv": ("CSV 分时电价", "Dynamic CSV")}
TEMPLATES = {**{k: MODES[k] for k in ("fixed", "peak_valley", "peak_flat_valley")},
             "high_peak_spread": ("高峰差价", "High peak spread")}
PAGE_LABELS = (("个人充电规划", "Personal Charging"), ("多车辆充电调度", "Fleet Scheduling"),
               ("项目与数学原理", "About & Methodology"))
NUMERIC = {"capacity_kwh", "initial_soc_pct", "target_soc_pct", "max_kw", "efficiency_pct", "price_per_kwh", "kw"}


def translate(zh, en):
    return zh if st.session_state.get("language", "中文") == "中文" else en


t = translate


def demo_rows():
    start = datetime.now(LOCAL).replace(hour=22, minute=0, second=0, microsecond=0)
    return [
        dict(zip(VEHICLE_FIELDS, ("EV-01", 50., 40., 56., 4.5, 90., local_iso(start),
                                  local_iso(start + timedelta(hours=8))), strict=True)),
        dict(zip(VEHICLE_FIELDS, ("EV-02", 40., 30., 50., 4., 90., local_iso(start + timedelta(hours=1)),
                                  local_iso(start + timedelta(hours=6))), strict=True)),
    ]


def editor(key, fields, default):
    # Keep a stable editor seed while Streamlit applies table patches. Save the
    # materialized rows separately when a control becomes temporarily hidden.
    revision = st.session_state.get(f"{key}-revision", 0)
    widget = f"{key}-editor-{revision}"
    if widget not in st.session_state or f"{key}-seed" not in st.session_state:
        st.session_state[f"{key}-seed"] = st.session_state.get(f"{key}-rows", default)
    seed = pd.DataFrame(st.session_state[f"{key}-seed"], columns=fields)
    for column in fields:
        if column in NUMERIC:
            seed[column] = pd.to_numeric(seed[column])
        else:
            seed[column] = seed[column].astype("string")
    labels = {"vehicle_id": "车辆 / EV ID", "capacity_kwh": "电池 / Battery (kWh)",
              "initial_soc_pct": "当前 / Initial SOC (%)", "target_soc_pct": "目标 / Target SOC (%)",
              "max_kw": "最大 / Max (kW)", "efficiency_pct": "效率 / Efficiency (%)",
              "arrival": "到达 / Arrival", "departure": "离开 / Departure", "start": "开始 / Start",
              "end": "结束 / End", "kw": "功率 / Power (kW)", "price_per_kwh": "电价 / Price (CNY/kWh)"}
    config = {field: st.column_config.NumberColumn(labels[field], required=True) if field in NUMERIC
              else st.column_config.TextColumn(labels[field], required=True) for field in fields}
    edited = st.data_editor(seed, num_rows="dynamic", hide_index=True, width="stretch",
                            column_config=config, key=widget)
    obj = edited.astype(object)
    rows = obj.where(pd.notna(obj), None).to_dict("records")
    st.session_state[f"{key}-rows"] = rows
    return rows


def replace_rows(key, rows):
    st.session_state[f"{key}-rows"] = rows
    st.session_state[f"{key}-revision"] = st.session_state.get(f"{key}-revision", 0) + 1
    st.session_state.pop(f"{key}-seed", None)


def stage_upload(file, *, table_key, button_key, label, fields, validate):
    if file is None:
        return
    content = file.getvalue()
    digest = sha256(content).hexdigest()
    applied = f"{table_key}-applied-upload"
    if st.button(t(*label), key=button_key):
        rows = csv_rows(content, fields)
        validate(rows, explicit=True)
        replace_rows(table_key, rows)
        st.session_state[applied] = digest
    if st.session_state.get(applied) != digest:
        raise InputError(t("请载入已选的 CSV，再计算充电计划。", "Load the selected CSV before calculating a plan."))


def vehicle_controls(key, fleet):
    seed = st.session_state["demo-vehicles"]
    if fleet:
        st.caption(t("初始两行为模拟数据。表末可添加，选中行后按 Delete 可删除。",
                     "The initial two rows are simulated. Add at the bottom; select rows and press Delete to remove."))
        file = st.file_uploader(t("导入车辆 CSV", "Import vehicles CSV"), type="csv", key=f"{key}-vehicle-upload")
        stage_upload(file, table_key=f"{key}-vehicles", button_key=f"{key}-vehicle-apply",
                     label=("载入车辆表", "Load vehicles"), fields=VEHICLE_FIELDS, validate=vehicles_from_rows)
        with st.expander(t("车辆 CSV 字段与样例", "Vehicle CSV fields and example")):
            st.code(",".join(VEHICLE_FIELDS), language=None)
            st.caption(t("SOC 和效率填百分数 0–100，时间需带 UTC 偏移。",
                         "Use percentage points (0–100) and timestamps with UTC offsets."))
            st.download_button(t("下载车辆 CSV 样例", "Download vehicle CSV example"),
                               csv_bytes(VEHICLE_FIELDS, seed), "chargeopt-demo-vehicles.csv", "text/csv",
                               key=f"{key}-vehicle-sample")
        return vehicles_from_rows(editor(f"{key}-vehicles", VEHICLE_FIELDS, seed))

    st.caption(t("初始值为模拟数据。时间以 UTC+08:00 输入。", "Initial values are simulated. Enter times in UTC+08:00."))
    a, b = st.columns(2)
    capacity = a.number_input(t("电池容量 (kWh)", "Battery capacity (kWh)"), min_value=0.0, value=50.0,
                              key=f"{key}-battery")
    power = b.number_input(t("最大充电功率 (kW)", "Maximum charging power (kW)"), min_value=0.0, value=4.5,
                           key=f"{key}-power")
    a, b, c = st.columns(3)
    initial = a.number_input(t("当前 SOC (%)", "Initial SOC (%)"), 0., 100., 40., key=f"{key}-initial")
    target = b.number_input(t("目标 SOC (%)", "Target SOC (%)"), 0., 100., 56., key=f"{key}-target")
    efficiency = c.number_input(t("效率 (%)", "Efficiency (%)"), 0., 100., 90., key=f"{key}-efficiency")
    start, end = (timestamp(seed[0][field], field) for field in ("arrival", "departure"))
    a, b = st.columns(2)
    day = a.date_input(t("开始日期", "Start date"), start.date(), key=f"{key}-start-date")
    hour = b.time_input(t("开始时间", "Start time"), start.time(), key=f"{key}-start-time")
    a, b = st.columns(2)
    leave_day = a.date_input(t("离开日期", "Departure date"), end.date(), key=f"{key}-end-date")
    leave_time = b.time_input(t("离开时间", "Departure time"), end.time(), key=f"{key}-end-time")
    row = dict(zip(VEHICLE_FIELDS, ("EV-01", capacity, initial, target, power, efficiency,
                                   datetime.combine(day, hour, LOCAL).isoformat(),
                                   datetime.combine(leave_day, leave_time, LOCAL).isoformat()), strict=True))
    return vehicles_from_rows([row])


def power_control(key, label, start, end, initial):
    dynamic = st.checkbox(t(f"按时段设置{label[0]}", f"Vary {label[1]} by interval"), key=f"{key}-dynamic")
    if not dynamic:
        return st.number_input(t(*label) + " (kW)", min_value=0.0, value=initial, key=f"{key}-constant")
    default = [{"start": local_iso(start), "end": local_iso(end), "kw": initial}]
    file = st.file_uploader(t(f"导入{label[0]} CSV", f"Import {label[1]} CSV"), type="csv", key=f"{key}-upload")
    stage_upload(file, table_key=key, button_key=f"{key}-apply",
                 label=("载入功率时段", "Load power intervals"), fields=POWER_FIELDS, validate=power_from_rows)
    st.caption(t("CSV 字段为 start,end,kw，时间需带 UTC 偏移。",
                 "CSV columns are start,end,kw. Include UTC offsets."))
    st.download_button(t("下载容量 CSV 样例", "Download power CSV example"),
                       csv_bytes(POWER_FIELDS, default), "chargeopt-demo-power.csv", "text/csv",
                       key=f"{key}-sample")
    return power_from_rows(editor(key, POWER_FIELDS, default))


def capacity_controls(key, start, end):
    labels = {"available": t("剩余可用", "Available EV capacity"),
              "facility": t("总容量与基础负荷", "Facility limit and base load")}
    mode = st.radio(t("容量口径", "Capacity basis"), ("available", "facility"), horizontal=True,
                    format_func=labels.__getitem__,
                    key=f"{key}-capacity-mode")
    if mode == "available":
        return (("available_kw", power_control(f"{key}-available", ("可用充电容量", "available EV capacity"),
                                               start, end, 7.0)),)
    total = power_control(f"{key}-total", ("设施总容量", "facility limit"), start, end, 10.0)
    base = power_control(f"{key}-base", ("基础负荷", "base load"), start, end, 2.0)
    return (("total_kw", total), ("base_kw", base))


def band_rows(plan):
    return [{"start": b.start, "end": b.end, "price_per_kwh": b.price_per_kwh} for b in plan.bands]


def tariff_controls(key, start, end):
    mode_key = f"{key}-tariff-mode"
    template_labels = {item: t(*label) for item, label in TEMPLATES.items()}
    with st.expander(t("演示模板", "Demo templates")):
        chosen = st.selectbox(t("选用演示模板", "Choose demo tariff"), tuple(TEMPLATES),
                              format_func=template_labels.__getitem__, key=f"{key}-template")
        if st.button(t("应用模板", "Apply template"), key=f"{key}-template-apply"):
            template = tariff_template(chosen, tz=LOCAL)
            st.session_state[mode_key] = template.mode
            st.session_state[f"{key}-{template.mode}-own"] = False
            if template.mode == "fixed":
                st.session_state[f"{key}-price"] = template.price_per_kwh
            else:
                replace_rows(f"{key}-{template.mode}", band_rows(template))
        st.caption(t("所有模板为模拟价格，可编辑。", "All templates are simulated prices and can be edited."))
    mode_labels = {item: t(*label) for item, label in MODES.items()}
    mode = st.radio(t("电价方案", "Tariff mode"), tuple(MODES), index=1, horizontal=True,
                    format_func=mode_labels.__getitem__, key=mode_key)
    if mode == "csv":
        st.caption(t("CSV 字段为 start,end,price_per_kwh，文件内需使用一致的 UTC 偏移。",
                     "Use start,end,price_per_kwh with one explicit UTC offset throughout the file."))
        sample = [{"start": local_iso(start), "end": local_iso(end), "price_per_kwh": .35}]
        st.download_button(t("下载电价 CSV 样例", "Download tariff CSV example"),
                           csv_bytes(TARIFF_FIELDS, sample), "chargeopt-demo-tariff.csv", "text/csv",
                           key=f"{key}-tariff-sample")
        file = st.file_uploader(t("导入分时电价 CSV", "Import tariff CSV"), type="csv", key=f"{key}-tariff-file")
        if file is None:
            raise InputError(t("请选择电价 CSV。", "Choose a tariff CSV."))
        return tariff_from_upload(file.getvalue())
    if mode == "custom":
        seed = [{"start": local_iso(start), "end": local_iso(end), "price_per_kwh": .60}]
        rows = editor(f"{key}-custom", TARIFF_FIELDS, seed)
        plan = custom_tariff(TariffInterval(timestamp(row["start"], "start"), timestamp(row["end"], "end"),
                                            finite(row["price_per_kwh"], "price_per_kwh")) for row in rows)
        return replace(plan, is_demo=rows == seed)
    mark = st.checkbox(t("标记为我的电价方案", "Label these rates as mine"), key=f"{key}-{mode}-own")
    is_demo = not mark
    if mode == "fixed":
        price = st.number_input(t("电价 (元/kWh)", "Price (CNY/kWh)"), value=.60, step=.05, key=f"{key}-price")
        return replace(fixed_tariff(price), is_demo=is_demo)
    template = tariff_template(mode, tz=LOCAL)
    st.caption(t("时间 HH:MM，每天完整覆盖；可用 24:00 作为结束。",
                 "Use HH:MM and cover the full day. 24:00 is accepted as an end time."))
    rows = editor(f"{key}-{mode}", TARIFF_FIELDS, band_rows(template))
    bands = tuple(DailyBand(r["start"], r["end"], finite(r["price_per_kwh"], "price_per_kwh")) for r in rows)
    if len({band.price_per_kwh for band in bands}) > (2 if mode == "peak_valley" else 3):
        raise InputError(t("价格档数超出所选模式，请改用自定义电价。",
                           "Too many distinct prices for this mode. Use custom intervals."))
    return TariffPlan(mode, bands=bands, tz=LOCAL, is_demo=is_demo, interval_minutes=60)


def strategy_controls(key):
    labels = {item: t(*label) for item, label in STRATEGY_NAMES.items()}
    strategy = st.radio(t("优化策略", "Strategy"), STRATEGIES, horizontal=True,
                        format_func=labels.__getitem__, key=f"{key}-strategy")
    names = {
        "economy": ("优先降低费用，同价时优先早充。", "Minimize cost and prefer earlier energy at equivalent cost."),
        "fast": ("整体优先早充。每辆车的完成时刻仍取决于共享约束。",
                 "Favor earlier delivery across the fleet. Individual finish times depend on shared constraints."),
        "balanced": ("权重越高，越重视充电费用。", "Higher cost weight gives cost more influence."),
        "grid_friendly": ("权重越高，越重视降低峰值。基础负荷未知时只优化充电峰值。",
                          "Higher peak weight gives peak load more influence. Unknown base load uses EV peak only."),
    }
    st.caption(t(*names[strategy]))
    with st.expander(t("策略权重", "Strategy weights"), expanded=strategy in ("balanced", "grid_friendly")):
        cost = st.slider(t("均衡 · 成本偏好", "Balanced · cost weight"), 0., 1., .5, .05, key=f"{key}-cost-weight")
        peak = st.slider(t("电网友好 · 峰值偏好", "Grid-Friendly · peak weight"), 0., 1., .5, .05, key=f"{key}-peak-weight")
    return strategy, cost, peak


def try_input(function, *args):
    try:
        return function(*args), None
    except EXPECTED as exc:
        return None, exc


def planner(key, fleet):
    left, right = st.columns([.95, 1.55], gap="large")
    with left, st.container(border=True):
        st.subheader(t("车辆信息" if not fleet else "车辆清单", "Vehicle details" if not fleet else "Vehicle list"),
                     anchor=False)
        cars, car_error = try_input(vehicle_controls, key, fleet)
        first = timestamp(st.session_state["demo-vehicles"][0]["arrival"], "arrival")
        last = timestamp(st.session_state["demo-vehicles"][0]["departure"], "departure")
        if cars:
            first = min(car.arrival for car in cars)
            last = max(car.departure for car in cars)
        with st.expander(t("供电容量", "Power capacity")):
            capacity, capacity_error = try_input(capacity_controls, key, first, last)
        with st.expander(t("分时电价", "Tariff settings")):
            tariff, tariff_error = try_input(tariff_controls, key, first, last)
        strategy, cost, peak = strategy_controls(key)
        inputs_error = car_error or capacity_error or tariff_error
        request = Request(cars, tariff, capacity, strategy, cost, peak) if not inputs_error else None

    with right, st.container(border=True):
        a, b = st.columns(2)
        run = a.button(t("计算充电计划", "Optimize"), type="primary", key=f"{key}-run", width="stretch")
        compare = b.button(t("比较四种策略", "Compare all strategies"), key=f"{key}-compare", width="stretch")
        record_key = f"{key}-result"
        if run or compare:
            st.session_state.pop(record_key, None)
            if inputs_error is None:
                with st.spinner(t("正在求解…", "Solving…")):
                    runs = {}
                    for selected in STRATEGIES if compare else (strategy,):
                        try:
                            runs[selected] = request.run(selected)
                        except EXPECTED as exc:
                            runs[selected] = exc
                        except Exception:
                            logging.exception("Unexpected ChargeOpt web error")
                            runs[selected] = InputError(t("计算异常，请检查输入后重试。",
                                                          "Unexpected calculation error. Check inputs and retry."))
                    st.session_state[record_key] = (request, runs, compare)
        record = st.session_state.get(record_key)
        if inputs_error:
            st.error(readable_error(inputs_error, t(True, False)))
        if record is not None and record[0] != request:
            st.warning(t("输入已修改。请重新计算，旧结果与下载已隐藏。",
                         "Inputs changed. Recalculate to see current results. Previous downloads are hidden."))
        if record is not None and record[0] == request:
            _, runs, compared = record
            if compared:
                show_comparison(runs, t, key)
            plan = runs[strategy]
            if isinstance(plan, Exception):
                st.error(readable_error(plan, t(True, False)))
            else:
                provenance = (t("演示电价（可编辑）", "Demo rates (editable)") if tariff.is_demo
                              else t("导入电价", "Imported rates") if tariff.mode == "csv"
                              else t("用户电价", "User rates"))
                st.caption(provenance + " · " + t(*MODES[tariff.mode]))
                show_result(request, plan, t, key)
            return
        st.subheader(t("电价预览", "Tariff preview"), anchor=False)
        if tariff is not None and cars:
            try:
                intervals = tariff.intervals_for(first, last)
                # Absolute inputs may extend beyond the visible planning horizon.
                intervals = tuple(TariffInterval(max(first, i.start), min(last, i.end), i.price_per_kwh)
                                  for i in intervals if i.end > first and i.start < last)
                badge = (t("演示电价（可编辑）", "Demo rates (editable)") if tariff.is_demo
                         else t("导入电价", "Imported rates") if tariff.mode == "csv"
                         else t("用户电价", "User rates"))
                st.caption(badge + " · " + t(*MODES[tariff.mode]))
                chart(price_figure(intervals, t), f"{key}-preview")
            except EXPECTED as exc:
                st.info(readable_error(exc, t(True, False)))
        st.caption(t("计算后查看预计费用、达标时间、负荷与立即充电对比。",
                     "Run a plan to see cost, estimated completion, load, and the immediate-charging comparison."))


def methodology():
    with st.container(border=True):
        st.subheader(t("项目与数学原理", "About & Methodology"), anchor=False)
        st.write(t("ChargeOpt 用于新能源汽车充电规划、仿真和辅助决策。模型按车辆离场目标分配各时段的充电功率，不直接控制真实设备。",
                   "ChargeOpt plans and simulates EV charging for decision support. It assigns interval power to meet departure targets and does not control hardware."))
        st.latex(r"E_{\mathrm{grid}}=p\,\Delta t,\qquad E_{\mathrm{battery}}=\eta\,p\,\Delta t")
        st.write(t("例如 4 kW 充半小时购电 2 kWh。效率 90% 时电池获得 1.8 kWh。车辆离场外的时段不充电，车辆功率和设施总容量受各自上限约束。",
                   "Charging at 4 kW for half an hour buys 2 kWh and adds 1.8 kWh to a battery at 90% efficiency. Charging is limited to each vehicle's window and the vehicle and site power limits."))
        st.write(t("经济模式先求最低费用，再优先早充。快速模式强调全车队更早获得能量。均衡模式权衡费用和延后。电网友好模式权衡费用和峰值。",
                   "Economy minimizes cost with an early-charge tie-break. Fast favors earlier fleet energy. Balanced weighs cost against timing. Grid-Friendly weighs cost against peak load."))
        st.write(t("核心使用 CVXPY 建模与编译，网页优先使用 Clarabel，遇到求解失败或精度不足时可用 HiGHS 从头重算。费用、功率和能量会重新校验。时段内功率和效率视为恒定，完成时间取预计达标时段的末端。",
                   "CVXPY models and compiles the problem. The app tries Clarabel first and can retry with HiGHS after solver or precision errors. Cost, energy and power are rechecked. Each interval assumes constant power and efficiency, and the finish estimate uses an interval end."))
        st.markdown(f"ChargeOpt v{__version__} · Copyright 2026 Zifan Liu · Apache-2.0 | [CVXPY · Apache-2.0](https://github.com/cvxpy/cvxpy/blob/v1.9.4/LICENSE)"
                    " | [Clarabel · Apache-2.0](https://github.com/oxfordcontrol/Clarabel.rs/blob/v0.11.1/LICENSE.md)"
                    " | [HiGHS · MIT](https://github.com/ERGO-Code/HiGHS/blob/master/LICENSE.txt)")


def retain_page_on_language_change():
    active = st.session_state.get("main-page")
    for pair in PAGE_LABELS:
        if active in pair:
            st.session_state["main-page"] = t(*pair)
            return


def main():
    st.set_page_config(page_title="ChargeOpt", page_icon="⚡", layout="wide")
    st.markdown(STYLE, unsafe_allow_html=True)
    if "demo-vehicles" not in st.session_state:
        st.session_state["demo-vehicles"] = demo_rows()
    st.markdown(
        '<div class="chargeopt-hero"><div class="chargeopt-brand"><span class="chargeopt-logo">ϟ</span>'
        '<h1>ChargeOpt</h1></div><p>Intelligent EV Charging Optimization</p>'
        '<p class="sub">新能源汽车智能充电优化 · UTC+08:00</p></div>', unsafe_allow_html=True)
    st.radio("Language / 语言", ("中文", "English"), horizontal=True, key="language", label_visibility="collapsed",
             on_change=retain_page_on_language_change)
    personal, fleet, about = st.tabs([t(*labels) for labels in PAGE_LABELS], key="main-page", on_change="rerun")
    with personal:
        planner("personal", False)
    with fleet:
        planner("fleet", True)
    with about:
        methodology()


if __name__ == "__main__":
    main()
