"""Render docs/assets/architecture.html to architecture.png (README) and architecture.jpg (thumbnail).

    uv run python scripts/render_architecture.py

Needs the dev dependencies and a browser once: `uv run playwright install chromium`.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image
from playwright.sync_api import sync_playwright

ASSETS = Path(__file__).resolve().parents[1] / "docs" / "assets"
SIZE = (2000, 1500)


def main() -> None:
    png, jpg = ASSETS / "architecture.png", ASSETS / "architecture.jpg"
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": SIZE[0], "height": SIZE[1]}, device_scale_factor=1)
        page.goto((ASSETS / "architecture.html").as_uri())
        page.screenshot(path=str(png))
        browser.close()
    img = Image.open(png).convert("RGB")
    assert img.size == SIZE, img.size
    img.save(jpg, "JPEG", quality=90, optimize=True)
    assert jpg.stat().st_size < 5_000_000, "Upwork limit is 5 MB"
    print(f"{png}\n{jpg} ({jpg.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
