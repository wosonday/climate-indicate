"""Export a stepper page for a GitHub README: <out>-light/-dark.svg (last step) and <out>-light/-dark.gif (all steps).

    python export_readme.py page.html images/name

The page needs <svg id="figure">, an element with id="say" and stepper.js.
Needs Chrome or Edge (or CHROME_PATH), Node 22+ and Pillow.
"""

import html
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

BACKGROUND = {"light": (255, 255, 255), "dark": (13, 17, 23)}  # GitHub page colours
CHROME_PATHS = (r"C:\Program Files\Google\Chrome\Application\chrome.exe", r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
                "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")

# An SVG inside <img> cannot read the page's CSS, so copy the computed style onto every element.
INLINE_STYLES = """<script>addEventListener("load", () => setTimeout(() => {
  window.seek(window.stepperDuration);
  const source = document.querySelector("svg#figure"), copy = source.cloneNode(true);
  const defaults = {"fill": "", "fill-opacity": "1", "stroke": "none", "stroke-width": "", "stroke-opacity": "1", "stroke-dasharray": "none",
    "stroke-linejoin": "miter", "stroke-linecap": "butt", "opacity": "1", "visibility": "visible"};
  const text = {"font-size": "", "font-weight": "400", "font-style": "normal", "text-anchor": "start", "dominant-baseline": "auto"};
  const copies = [...copy.querySelectorAll("*")];
  [...source.querySelectorAll("*")].forEach((element, index) => {
    const style = getComputedStyle(element), target = copies[index];
    for (const name of ["style", "class", ...Object.keys(defaults), ...Object.keys(text)]) target.removeAttribute(name);
    const wanted = /^(text|tspan)$/.test(element.tagName) ? {...defaults, ...text} : defaults;
    for (const [name, usual] of Object.entries(wanted)) {
      const value = style.getPropertyValue(name);
      if (value && value !== usual) target.setAttribute(name, value.replace(/px/g, ""));
    }
    if (style.display === "none") target.setAttribute("data-hidden", "");
  });
  copy.querySelectorAll("[data-hidden]").forEach((element) => element.remove());
  copy.removeAttribute("class"); copy.removeAttribute("style");
  copy.setAttribute("font-family", "'Segoe UI', system-ui, -apple-system, Helvetica, Arial, sans-serif");
  const output = document.createElement("pre");
  output.id = "svg-export"; output.textContent = new XMLSerializer().serializeToString(copy);
  document.body.append(output);
}, 300))</script>"""


def find_chrome() -> str:
    named = (shutil.which(name) for name in ("google-chrome", "chromium", "chromium-browser", "chrome", "msedge"))
    found = os.environ.get("CHROME_PATH") or next((path for path in (*CHROME_PATHS, *named) if path and Path(path).is_file()), None)
    return found or sys.exit("Chrome or Edge not found; set CHROME_PATH")


def export_svg(chrome: str, page: Path, out: Path, theme: str) -> Path:
    source = page.read_text(encoding="utf-8-sig")
    base = f'<base href="{page.parent.as_uri()}/">'
    source = source.replace("<head>", "<head>" + base, 1).replace("</body>", INLINE_STYLES + "</body>", 1)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        copy = Path(folder) / "page.html"
        copy.write_text(source, encoding="utf-8")
        dom = subprocess.run(
            [chrome, "--headless=new", "--no-first-run", "--allow-file-access-from-files", f"--user-data-dir={Path(folder) / 'profile'}",
             f"--blink-settings=preferredColorScheme={int(theme == 'light')}", "--window-size=1100,900", "--virtual-time-budget=4000", "--dump-dom", copy.as_uri()],
            capture_output=True, encoding="utf-8", errors="replace", timeout=60).stdout
    found = re.search(r'<pre id="svg-export">(.*?)</pre>', dom, re.S)
    if not found:
        raise RuntimeError("no SVG was exported; check that the page has <svg id=\"figure\"> and opens without errors")
    svg = html.unescape(found[1])
    ET.fromstring(svg)
    if re.search(r"<script|<foreignObject|var\(--|href=.https?:", svg):
        raise RuntimeError("the SVG is not self-contained")
    target = out.with_name(f"{out.name}-{theme}.svg")
    target.write_text(svg + "\n", encoding="utf-8", newline="\n")
    return target


def export_gif(chrome: str, page: Path, out: Path, theme: str) -> tuple[Path, list[str]]:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        shot = subprocess.run(["node", str(Path(__file__).with_name("capture.mjs")), chrome, str(page), folder, theme],
                              capture_output=True, encoding="utf-8", errors="replace", timeout=90)
        if shot.returncode:
            raise RuntimeError(shot.stderr.strip()[-600:])
        record = json.loads((Path(folder) / "frames.json").read_text(encoding="utf-8"))
        images = [Image.open(Path(folder) / frame["file"]).convert("RGB") for frame in record["frames"]]
    # One palette from every resting frame keeps colours steady between frames.
    held = [image for image, frame in zip(images, record["frames"], strict=True) if frame.get("held")]
    width, height = images[0].size
    sheet = Image.new("RGB", (width, height * len(held)))
    for index, image in enumerate(held):
        sheet.paste(image, (0, height * index))
    palette = sheet.quantize(128, method=Image.Quantize.MEDIANCUT)
    frames = [image.quantize(palette=palette, dither=Image.Dither.NONE) for image in images]
    # Quantizing shifts the background slightly, which shows as a box on the GitHub page.
    colours = frames[0].getpalette()
    for start in range(0, len(colours), 3):
        if max(abs(value - wanted) for value, wanted in zip(colours[start:start + 3], BACKGROUND[theme], strict=True)) <= 4:
            colours[start:start + 3] = BACKGROUND[theme]
    for frame in frames:
        frame.putpalette(colours)
    target = out.with_name(f"{out.name}-{theme}.gif")
    frames[0].save(target, save_all=True, append_images=frames[1:], duration=[frame["ms"] for frame in record["frames"]], loop=0, disposal=1)
    return target, record["captions"]


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__)
        return 2
    page, out, chrome = Path(argv[0]).resolve(), Path(argv[1]).resolve(), find_chrome()
    out.parent.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(2) as pool:
        svgs = [pool.submit(export_svg, chrome, page, out, theme) for theme in BACKGROUND]
        gifs = [pool.submit(export_gif, chrome, page, out, theme) for theme in BACKGROUND]
        for job in svgs:
            print(job.result().name)
        for job in gifs:
            target, captions = job.result()
            with Image.open(target) as gif:
                print(f"{target.name}: {gif.n_frames} frames, {target.stat().st_size // 1024} KB")
    print("steps, in order:", *captions, sep="\n  ")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main(sys.argv[1:]))
