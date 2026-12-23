"""Render assets/hero.gif by stepping the explorer's globe one frame at a time.

Needs the ``globe`` extra, a Chromium browser and ffmpeg:
    pip install -e ".[globe]" && playwright install chromium
    python scripts/render_hero.py
"""

from __future__ import annotations

import base64
import os
import subprocess
import tempfile
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
WIDTH, HEIGHT, FRAMES, FPS = 960, 480, 96, 14

SETUP = """async ([width, height]) => {
  await Promise.all([document.fonts.load('40px "Young Serif"'),
                     document.fonts.load('18px "Instrument Sans"')]);
  const canvas = Object.assign(document.createElement('canvas'), {width, height});
  const ctx = canvas.getContext('2d');
  const known = new Map(MODEL.countries.filter(c => c.num != null).map(c => [c.num, c.oof]));
  window.renderFrame = t => {
    ctx.fillStyle = '#0C2130'; ctx.fillRect(0, 0, width, height);
    Globe.draw(ctx, {cx: 706, cy: height / 2, radius: 186, rotate: [-90 + 360 * t, -16],
      phase: Math.PI * 2 * t, probability: n => known.has(n) ? known.get(n) : null});
    ctx.textBaseline = 'alphabetic'; ctx.fillStyle = '#EAF1EC'; ctx.font = '44px "Young Serif"';
    ['Guess a country’s', 'wealth without', 'looking at its', 'money'].forEach((line, i) =>
      ctx.fillText(line, 44, 134 + i * 54));
    ctx.font = '17px "Instrument Sans"'; ctx.fillStyle = '#9DB4B8';
    ctx.fillText('Chance of being high income, from', 44, 344);
    ctx.fillText('17 non-monetary indicators', 44, 367);
    const ramp = ctx.createLinearGradient(44, 0, 304, 0);
    ramp.addColorStop(0, Globe.colour(0)); ramp.addColorStop(.5, Globe.colour(.5));
    ramp.addColorStop(1, Globe.colour(1));
    ctx.fillStyle = ramp; ctx.fillRect(44, 388, 260, 10);
    ctx.fillStyle = '#9DB4B8'; ctx.font = '15px "Instrument Sans"';
    ctx.fillText('0%', 44, 418); ctx.textAlign = 'right'; ctx.fillText('100%', 304, 418);
    ctx.textAlign = 'left';
    return canvas.toDataURL('image/png').split(',')[1];
  };
}"""


def main() -> None:
    """Capture one seamless rotation and encode it with a shared palette."""
    with tempfile.TemporaryDirectory() as folder, sync_playwright() as p:
        browser = p.chromium.launch(executable_path=os.environ.get("CHROME_PATH"))
        page = browser.new_page()
        page.goto((ROOT / "docs" / "index.html").as_uri())
        page.evaluate(SETUP, [WIDTH, HEIGHT])
        for i in range(FRAMES):
            png = base64.b64decode(page.evaluate("t => renderFrame(t)", i / FRAMES))
            Path(folder, f"{i:03}.png").write_bytes(png)
        browser.close()
        graph = (
            "split[a][b];[a]palettegen=max_colors=96:stats_mode=full[p];"
            "[b][p]paletteuse=dither=none:diff_mode=rectangle"
        )
        source = ["-framerate", str(FPS), "-i", f"{folder}/%03d.png"]
        target = str(ROOT / "assets" / "hero.gif")
        command = ["ffmpeg", "-y", "-loglevel", "error", *source, "-filter_complex", graph, target]
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
