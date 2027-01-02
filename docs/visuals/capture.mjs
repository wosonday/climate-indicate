// Called by export_readme.py: node capture.mjs <chrome> <page.html> <outdir> <light|dark>
// Steps through the page with window.seek and writes PNG frames plus frames.json. Needs Node 22+ (built-in WebSocket).
import { spawn } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";

const [chromePath, page, out, theme] = process.argv.slice(2);
const LAST_MS = 6000, MIN_MS = 2600, MS_PER_WORD = 230, MOVE_FRAMES = 8, MOVE_MS = 90;
const background = theme === "dark" ? "#0d1117" : "#ffffff"; // GitHub page colours
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

const chrome = spawn(chromePath, ["--headless=new", "--no-first-run", "--remote-debugging-port=0", `--user-data-dir=${path.join(out, "profile")}`,
  "--allow-file-access-from-files", "--hide-scrollbars", "about:blank"], { stdio: ["ignore", "ignore", "pipe"] });
const closed = new Promise((resolve) => chrome.on("exit", resolve));

try {
  const host = await new Promise((resolve, reject) => {
    let log = "";
    chrome.stderr.on("data", (data) => { log += data; const match = log.match(/ws:\/\/([^/]+)\//); if (match) resolve(match[1]); });
    setTimeout(() => reject(new Error("Chrome did not start")), 15000).unref();
  });
  const tab = (await (await fetch(`http://${host}/json`)).json()).find((item) => item.type === "page");
  const socket = new WebSocket(tab.webSocketDebuggerUrl);
  await new Promise((resolve) => { socket.onopen = resolve; });
  let lastId = 0;
  const waiting = new Map();
  socket.onmessage = (event) => { const message = JSON.parse(event.data); waiting.get(message.id)?.(message); waiting.delete(message.id); };
  const send = (method, params = {}) => new Promise((resolve) => { waiting.set(++lastId, resolve); socket.send(JSON.stringify({ id: lastId, method, params })); });
  const run = async (expression) => {
    const { result } = await send("Runtime.evaluate", { expression, returnByValue: true });
    if (result.exceptionDetails) throw new Error(result.exceptionDetails.exception?.description ?? result.exceptionDetails.text);
    return result.result.value;
  };

  await send("Emulation.setEmulatedMedia", { features: [{ name: "prefers-color-scheme", value: theme }] });
  await send("Emulation.setDeviceMetricsOverride", { width: 960, height: 700, deviceScaleFactor: 1.25, mobile: false });
  await send("Page.navigate", { url: pathToFileURL(path.resolve(page)).href });
  for (let tries = 0; !(await run("document.readyState === 'complete' && typeof window.seek === 'function'")); tries++) {
    if (tries > 50) throw new Error("the page has no window.seek (is Stepper mounted?)");
    await sleep(100);
  }
  // Keep only the figure and the sentence of the step, on the GitHub page colour.
  await run(`{
    const figure = document.querySelector("svg#figure"), say = document.getElementById("say");
    if (!figure || !say) throw new Error("the page needs <svg id=figure> and an element with id=say");
    const style = document.createElement("style");
    style.textContent = \`:root { --page: ${background} !important; --surface: ${background} !important }
      body { width: 960px; margin: 0 !important; background: ${background} !important }
      body * { transition: none !important; animation: none !important }
      #capture { width: 960px; background: ${background} }
      #capture svg { display: block; width: 960px !important; height: auto }
      #capture #say { margin: 0; padding: 4px 24px 14px; height: 72px; box-sizing: border-box; font: 19px/1.45 "Segoe UI", sans-serif; color: var(--ink); max-width: none; text-align: center }\`;
    document.head.append(style);
    const box = document.createElement("div");
    box.id = "capture";
    box.append(figure, say);
    document.body.prepend(box);
    for (const item of document.body.children) if (item !== box && item.tagName !== "SCRIPT") item.style.display = "none";
  }`);

  const steps = Number(await run("document.querySelector('.stepper-controls input[type=range]').max")) + 1;
  const perStep = (await run("window.stepperDuration")) / steps;
  const stepper = fs.readFileSync(path.join(path.dirname(page), await run("document.querySelector('script[src*=\"stepper.js\"]').getAttribute('src')")), "utf8");
  const moveShare = Number(stepper.match(/MOVE_SHARE = ([\d.]+)/)[1]);
  const height = await run("Math.ceil(document.getElementById('capture').getBoundingClientRect().height)");
  const frames = [], captions = [];
  let previous = null;
  const snap = async (time, ms) => {
    await run(`window.seek(${time})`);
    await sleep(30);
    const { data } = (await send("Page.captureScreenshot", { format: "png", clip: { x: 0, y: 0, width: 960, height, scale: 1 } })).result;
    if (data === previous) { frames.at(-1).ms += ms; return; }
    previous = data;
    const file = `f${String(frames.length).padStart(3, "0")}.png`;
    fs.writeFileSync(path.join(out, file), Buffer.from(data, "base64"));
    frames.push({ file, ms });
  };
  for (let step = 0; step < steps; step++) {
    // Stepper reaches step k during second k and rests there until k + 1, so the end of that span shows it finished.
    await snap((step + 1) * perStep - 0.001, 0);
    const caption = await run("document.getElementById('say').textContent");
    if (await run("(say => say.scrollHeight > say.clientHeight + 1)(document.getElementById('say'))")) throw new Error(`step ${step}: the sentence is longer than two lines`);
    captions.push(caption);
    frames.at(-1).ms += step === steps - 1 ? LAST_MS : Math.max(MIN_MS, caption.split(/\s+/).length * MS_PER_WORD);
    frames.at(-1).held = true;
    for (let part = 1; step < steps - 1 && part < MOVE_FRAMES; part++) await snap((step + 1 + moveShare * part / MOVE_FRAMES) * perStep, MOVE_MS);
  }
  fs.writeFileSync(path.join(out, "frames.json"), JSON.stringify({ frames, captions }));
  await send("Browser.close");
  await Promise.race([closed, sleep(5000)]);
} finally {
  chrome.kill();
}
