"""Exercise a mobile planner and stale CSV state in Edge against a running app."""

import argparse
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

from browser_phase3 import capture, upload, widget


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8501")
    parser.add_argument("--output", type=Path, required=True)
    opts = parser.parse_args()
    opts.output.mkdir(parents=True, exist_ok=True)

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel="msedge", headless=True)
        mobile = browser.new_page(viewport={"width": 390, "height": 844}, is_mobile=True, has_touch=True)
        mobile.goto(opts.url)
        mobile.get_by_role("button", name="计算充电计划").click()
        expect(mobile.get_by_text("¥3.11", exact=True)).to_be_visible()
        expect(mobile.get_by_text("预计费用", exact=True)).to_be_visible()
        assert mobile.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
        plot = mobile.locator(".js-plotly-plot:visible").first
        expect(plot).to_be_visible()
        assert plot.bounding_box()["width"] <= 390
        mobile.get_by_text("预计费用", exact=True).scroll_into_view_if_needed()
        mobile.screenshot(path=str(opts.output / "mobile-390.png"), animations="disabled")
        mobile.close()

        page = browser.new_page(viewport={"width": 1440, "height": 1080})
        page.goto(opts.url)
        page.get_by_role("tab", name="多车辆充电调度").click()
        page.get_by_role("button", name="计算充电计划").click()
        expect(page.get_by_role("button", name="下载充电计划 CSV")).to_be_visible()
        upload(page, "fleet-vehicle-upload", "phase3-vehicles.csv")
        expect(page.get_by_text("请载入已选的 CSV", exact=False)).to_be_visible()
        expect(page.get_by_role("button", name="下载充电计划 CSV")).to_have_count(0)
        widget(page, "fleet-vehicle-apply").get_by_role("button").click()
        expect(widget(page, "fleet-vehicles-editor-1")).to_be_visible()
        page.get_by_role("button", name="计算充电计划").click()
        expect(page.get_by_role("button", name="下载充电计划 CSV")).to_be_visible()
        page.get_by_text("English", exact=True).click()
        expect(page.get_by_role("button", name="Download schedule CSV")).to_be_visible()
        capture(page, opts.output / "fleet-english.png")
        expect(page.get_by_test_id("stException")).to_have_count(0)
        browser.close()
    print("Phase 4 browser verification passed at 390 px and 1440 px")


if __name__ == "__main__":
    main()
