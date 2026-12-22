"""Browser regression against a local, key-free cloud/private_ui.py on port 8549."""
import os
from pathlib import Path

from playwright.sync_api import sync_playwright


def check(browser, simulate_failure):
    page = browser.new_page()
    page.set_default_timeout(30000)
    pdf = next((Path(__file__).resolve().parents[1] / "data/insurance").glob("OptimaLite*"))

    def button(label):
        return page.get_by_role("button", name=label)

    try:
        page.goto("http://127.0.0.1:8549")
        button("Use selected brochure").wait_for()
        if simulate_failure:
            page.route("**/_stcore/upload_file/**",
                       lambda route: route.fulfill(status=400, body="Invalid session_id"))
        page.locator("input[type=file]").first.set_input_files(pdf)
        if simulate_failure:
            page.get_by_text("400").first.wait_for()
            assert button("Use uploaded policy").is_disabled()
            page.get_by_text("Use alternate upload").first.click()
            picker = page.frame_locator("iframe[title*='direct_pdf']").first
            picker.locator("input").set_input_files(pdf)
        page.get_by_text("Received " + pdf.name).first.wait_for()
        button("Use uploaded policy").click()
        button("Show key details").wait_for(timeout=120000)
        button("Show key details").click()
        page.get_by_text("Daily room rent is limited").first.wait_for()
        button("Change policy").click()
        page.get_by_text("Answers are paused").first.wait_for()
        assert page.get_by_role("tab").count() == 0
        button("Cancel and return").click()
        button("Show key details").wait_for()
        assert page.get_by_text("Check the original wording", exact=True).count() == 0
        print("Recovered from HTTP 400" if simulate_failure else "Normal upload passed", flush=True)
    finally:
        page.close()


if __name__ == "__main__":
    with sync_playwright() as runner:
        browser = runner.chromium.launch(executable_path=os.getenv("CHROMIUM_PATH"))
        check(browser, False)
        check(browser, True)
        browser.close()
