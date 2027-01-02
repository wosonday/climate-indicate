// Step-by-step player for algorithm pages. No network calls and no dynamic code.
// The page supplies trace(params) -> states and draw({ steps, position, params }).
// position is a number: 2 is step 2, 2.5 is halfway to step 3.
(function (root) {
  "use strict";

  const MOVE_SHARE = 0.4; // share of each interval spent moving; the rest holds still to be read
  const CLICK_MOVE_MS = 350;

  function clampPosition(position, count) {
    return Number.isNaN(position) ? 0 : Math.min(Math.max(position, 0), count - 1);
  }

  function positionAt(t, count, secondsPerStep) {
    const time = Math.max(t, 0) / secondsPerStep;
    const step = Math.floor(time);
    if (step === 0) return 0;
    const moved = Math.min(1, Number(((time - step) / MOVE_SHARE).toFixed(9)));
    return clampPosition(step - 1 + moved * moved * (3 - 2 * moved), count);
  }

  function readParams(element) {
    const params = {};
    element.querySelectorAll("[data-param]").forEach((input) => {
      params[input.dataset.param] = Number(input.value);
      const output = element.querySelector(`output[data-for="${input.dataset.param}"]`);
      if (output) output.textContent = input.value.replace(".", ",").replace("-", "−");
    });
    return params;
  }

  function buildControls(host) {
    host.classList.add("stepper-controls");
    host.innerHTML = `
      <button type="button" data-act="restart">Về đầu</button>
      <button type="button" data-act="back">← Trước</button>
      <button type="button" data-act="play" class="is-main">Chạy</button>
      <button type="button" data-act="next">Sau →</button>
      <input type="range" min="0" step="1" value="0" aria-label="Chọn bước">
      <span class="stepper-count"></span>`;
    return {
      button: (name) => host.querySelector(`[data-act="${name}"]`),
      slider: host.querySelector("input"),
      count: host.querySelector(".stepper-count"),
    };
  }

  function mount({ root: element, trace, draw, secondsPerStep = 1 }) {
    const controls = buildControls(element.querySelector("[data-stepper-controls]"));
    const calm = window.matchMedia("(prefers-reduced-motion: reduce)");
    let params, steps, frame = 0, position = 0, playing = false;

    function render(next) {
      position = clampPosition(next, steps.length);
      draw({ steps, position, params });
      const step = Math.round(position);
      controls.slider.value = String(step);
      controls.count.textContent = `Bước ${step} / ${steps.length - 1}`;
      controls.button("back").disabled = step === 0;
      controls.button("next").disabled = step === steps.length - 1;
    }

    function stop() {
      cancelAnimationFrame(frame);
      playing = false;
      controls.button("play").textContent = "Chạy";
    }

    // Calls at(elapsedMs) on every frame until it returns true.
    function animate(at) {
      const start = performance.now();
      const tick = (now) => {
        if (at(Math.max(0, now - start))) stop();
        else frame = requestAnimationFrame(tick);
      };
      frame = requestAnimationFrame(tick);
    }

    function goTo(step) {
      stop();
      const from = position;
      const target = clampPosition(step, steps.length);
      if (calm.matches || Math.abs(target - from) > 1) return render(target);
      animate((ms) => {
        const share = Math.min(1, ms / CLICK_MOVE_MS);
        render(share === 1 ? target : from + (target - from) * share * share * (3 - 2 * share));
        return share === 1;
      });
    }

    function play() {
      const first = Math.round(position) >= steps.length - 1 ? 0 : Math.round(position);
      render(first);
      playing = true;
      controls.button("play").textContent = "Dừng";
      animate((ms) => {
        const next = positionAt(first * secondsPerStep + secondsPerStep / 2 + ms / 1000, steps.length, secondsPerStep);
        render(calm.matches ? Math.floor(next) : next);
        return next >= steps.length - 1;
      });
    }

    function restart() {
      stop();
      params = readParams(element);
      steps = trace(params);
      controls.slider.max = String(steps.length - 1);
      window.stepperDuration = steps.length * secondsPerStep;
      render(0);
    }

    function seek(t) {
      stop();
      render(positionAt(t, steps.length, secondsPerStep));
    }

    const nearest = () => Math.round(position);
    controls.button("restart").addEventListener("click", () => { stop(); render(0); });
    controls.button("back").addEventListener("click", () => goTo(nearest() - 1));
    controls.button("next").addEventListener("click", () => goTo(nearest() + 1));
    controls.button("play").addEventListener("click", () => {
      if (playing) goTo(nearest());
      else { stop(); play(); }
    });
    controls.slider.addEventListener("input", () => { stop(); render(Number(controls.slider.value)); });
    element.querySelectorAll("[data-param]").forEach((input) => input.addEventListener("input", restart));
    document.addEventListener("keydown", (event) => {
      if (event.target.closest("input, select, textarea") || event.altKey || event.ctrlKey || event.metaKey) return;
      if (event.key === "ArrowLeft") goTo(nearest() - 1);
      if (event.key === "ArrowRight") goTo(nearest() + 1);
    });

    restart();
    window.seek = seek; // contract used by HTML-to-video tools
    return { goTo, seek, restart };
  }

  const api = { clampPosition, positionAt, mount };
  if (typeof module === "object" && module.exports) module.exports = api;
  else root.Stepper = api;
}(typeof window === "undefined" ? globalThis : window));
