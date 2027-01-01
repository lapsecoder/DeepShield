import io
import threading
import time
from hashlib import sha256

import uvicorn
from PIL import Image
from playwright.sync_api import sync_playwright
from pypdf import PdfReader

from app import app

server = uvicorn.Server(
    uvicorn.Config(app, host="127.0.0.1", port=18773, log_level="error")
)
thread = threading.Thread(target=server.run, daemon=True)
thread.start()
try:
    for _ in range(100):
        if server.started:
            break
        time.sleep(0.1)
    assert server.started
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        for width, size in [(390, (301, 509)), (1280, (751, 421))]:
            page = browser.new_page(
                viewport={"width": width, "height": 844}, has_touch=width == 390
            )
            calls = []
            page.on(
                "request",
                lambda r, calls=calls: (
                    calls.append(r.url) if "/api/scan" in r.url else None
                ),
            )
            page.goto("http://127.0.0.1:18773")
            data = io.BytesIO()
            Image.effect_noise(size, 80).convert("RGB").save(data, "JPEG", quality=82)
            page.locator("input[type=file]").set_input_files(
                {
                    "name": "coffee.jpg",
                    "mimeType": "image/jpeg",
                    "buffer": data.getvalue(),
                }
            )
            page.locator(".assessment").wait_for()
            frame = page.locator(".image-frame").bounding_box()
            print(width, frame, flush=True)
            assert (
                frame["height"] > 140
                and abs(frame["width"] / frame["height"] - size[0] / size[1]) < 0.01
            )
            page.get_by_role("button", name="Compression", exact=True).click()
            page.get_by_text("Compare with original").click()
            slider = page.get_by_role("slider")
            slider.press("ArrowRight")
            assert slider.input_value() == "51"
            position = slider.bounding_box()
            x = position["x"] + position["width"] * 0.75
            y = position["y"] + position["height"] * 0.5
            if width == 390:
                page.touchscreen.tap(x, y)
            else:
                page.mouse.click(x, y)
            assert int(slider.input_value()) > 65
            page.get_by_text("Full view", exact=True).click()
            page.get_by_role("button", name="Frequency", exact=True).click()
            assert not page.get_by_role("slider").count() and len(calls) == 2
            if width == 390:
                page.get_by_role("button", name="Heatmap", exact=True).click()
                page.get_by_text("Compare with original").click(timeout=60000)
                assert slider.input_value() == "50"
                page.emulate_media(media="print")
                assert not slider.is_visible()
                page.emulate_media(media="screen")
            page.locator("summary").first.click()
            page.get_by_role("button", name="Check regions", exact=False).click()
            page.locator(".region-preview img").wait_for()
            before = len(calls)
            for index in range(4):
                page.locator(".regions button").nth(index).click()
                outer = page.locator(".region-preview").bounding_box()
                inner = page.locator(".region-preview span").bounding_box()
                for axis, dim, edge in [
                    ("x", "width", index % 2),
                    ("y", "height", index // 2),
                ]:
                    assert (
                        abs(
                            inner[axis]
                            + edge * inner[dim]
                            - outer[axis]
                            - edge * outer[dim]
                        )
                        < 1
                    )
            assert len(calls) == before and page.evaluate(
                "document.body.scrollWidth<=innerWidth"
            )
            print("Passed", width, len(calls), flush=True)
            assert "No embedded" in page.locator(".evidence").inner_text()
            page.emulate_media(media="print")
            pdf = PdfReader(io.BytesIO(page.pdf(prefer_css_page_size=True)))
            assert len(pdf.pages) == 1, [x.extract_text()[:100] for x in pdf.pages]
            report = pdf.pages[0].extract_text()
            assert "Scan record" in report and "Regions from top" in report, report
            assert sha256(data.getvalue()).hexdigest() in "".join(report.split()), (
                report
            )
            page.emulate_media(media="screen")

            def repeat(portrait=False, page=page, data=data):
                page.get_by_text("New scan", exact=True).click()
                if portrait:
                    page.get_by_role("checkbox").check()
                page.locator("input[type=file]").set_input_files(
                    {
                        "name": "copy.jpg",
                        "mimeType": "image/jpeg",
                        "buffer": data.getvalue(),
                    }
                )
                page.locator(".assessment").wait_for()

            repeat()
            assert len(calls) == before
            assert page.get_by_text("Reused the last", exact=False).is_visible()
            assert "digest" not in page.evaluate("JSON.stringify(localStorage)")
            repeat(True)
            assert len(calls) == before + 1
            page.get_by_text("History", exact=True).click()
            page.get_by_text("Clear history").click()
            page.get_by_role("button", name="Close").click()
            repeat(True)
            assert len(calls) == before + 2
            print("Report and cache passed", width, flush=True)
            if width == 390:
                from PIL.PngImagePlugin import PngInfo

                page.get_by_text("New scan", exact=True).click()
                tags = PngInfo()
                tags.add_text(
                    "parameters", "PRIVATE TEXT Steps: 12, Sampler: Euler, Seed: 2"
                )
                png = io.BytesIO()
                Image.new("RGBA", (128, 128)).save(png, "PNG", pnginfo=tags)
                page.locator("input[type=file]").set_input_files(
                    {
                        "name": "test.png",
                        "mimeType": "image/png",
                        "buffer": png.getvalue(),
                    }
                )
                flags = page.locator(".evidence").inner_text()
                assert "diffusion sampler" in flags and "transparency" in flags
                assert "PRIVATE TEXT" not in page.content()
            page.close()
        browser.close()
finally:
    server.should_exit = True
    thread.join(timeout=15)
