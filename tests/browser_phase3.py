"""Run against the local Streamlit app. Install playwright separately for this check."""

import argparse
import csv
from pathlib import Path

from playwright.sync_api import expect, sync_playwright


ROOT = Path(__file__).resolve().parents[1]


def widget(page, key):
    return page.locator(f".st-key-{key}")


def upload(page, key, file):
    widget(page, key).locator("input[type=file]").set_input_files(ROOT / "examples" / file)


def capture(page, path):
    page.get_by_role("heading", name="ChargeOpt", exact=True).scroll_into_view_if_needed()
    page.screenshot(path=str(path), animations="disabled")


def read_download(page, label):
    with page.expect_download() as pending:
        page.get_by_role("button", name=label, exact=True).click()
    with pending.value.path().open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8501")
    parser.add_argument("--output", type=Path, default=ROOT / "docs" / "phase3")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel="msedge", headless=True)
        page = browser.new_page(viewport={"width": 1480, "height": 1220}, accept_downloads=True)
        page.set_default_timeout(30000)
        page.goto(args.url)
        page.get_by_role("button", name="计算充电计划", exact=True).click()
        expect(page.get_by_text("预计费用", exact=True)).to_be_visible()
        expect(page.get_by_text("¥3.11", exact=True)).to_be_visible()
        expect(page.get_by_text("设施峰值", exact=True)).to_be_visible()
        capture(page, args.output / "personal.png")
        plan = read_download(page, "下载充电计划 CSV")
        assert plan and {row["vehicle_id"] for row in plan} == {"EV-01"}
        assert all(row["interval_start"].endswith("+08:00") for row in plan)
        assert all(row["facility_total_kw"] == "" for row in plan)
        page.get_by_text("English", exact=True).click()
        expect(page.get_by_text("Estimated cost", exact=True)).to_be_visible()
        target = widget(page, "personal-target").get_by_role("spinbutton")
        assert float(target.input_value()) == 56
        target.fill("54")
        target.press("Enter")
        expect(page.get_by_text("Inputs changed.", exact=False)).to_be_visible()
        expect(page.get_by_role("button", name="Download schedule CSV")).to_have_count(0)
        page.get_by_text("中文", exact=True).click()
        assert float(widget(page, "personal-target").get_by_role("spinbutton").input_value()) == 54

        page.get_by_role("tab", name="多车辆充电调度", exact=True).click()
        page.get_by_text("分时电价", exact=True).filter(visible=True).click()
        widget(page, "fleet-tariff-mode").get_by_text("CSV 分时电价", exact=True).click()
        upload(page, "fleet-tariff-file", "tariff-dynamic-demo.csv")
        upload(page, "fleet-vehicle-upload", "phase3-vehicles.csv")
        page.get_by_role("button", name="载入车辆表").click()
        expect(widget(page, "fleet-vehicles-editor-1")).to_be_visible()
        page.get_by_text("供电容量", exact=True).filter(visible=True).click()
        widget(page, "fleet-capacity-mode").get_by_text("总容量与基础负荷", exact=True).click()
        widget(page, "fleet-total-dynamic").get_by_text("按时段设置设施总容量", exact=True).click()
        upload(page, "fleet-total-upload", "phase3-capacity.csv")
        widget(page, "fleet-total-apply").get_by_role("button").click()
        expect(widget(page, "fleet-total-editor-1")).to_be_visible()
        page.get_by_role("button", name="比较四种策略", exact=True).click()
        expect(page.get_by_role("heading", name="四种策略对比")).to_be_visible()
        expect(page.get_by_text("结果校验", exact=True)).to_be_visible()
        capture(page, args.output / "fleet-comparison.png")
        comparison = read_download(page, "下载策略比较 CSV")
        assert {row["strategy"] for row in comparison} == {"economy", "fast", "balanced", "grid_friendly"}
        assert all(row["all_targets_met"] == "True" and row["facility_peak_kw"] for row in comparison)
        vehicles = read_download(page, "下载逐车结果 CSV")
        assert {row["vehicle_id"] for row in vehicles} == {"EV-A", "EV-B"}
        print("Fleet comparison:", comparison)
        page.get_by_role("tab", name="项目与数学原理", exact=True).click()
        expect(page.get_by_role("heading", name="项目与数学原理", exact=True)).to_be_visible()
        expect(page.get_by_text("ChargeOpt v1.0.0", exact=False)).to_be_visible()
        expect(page.locator(".katex:visible").first).to_be_visible()
        capture(page, args.output / "methodology.png")
        expect(page.get_by_test_id("stException")).to_have_count(0)
        browser.close()
    print("Edge end-to-end passed. Screenshots:", args.output)


if __name__ == "__main__":
    main()
