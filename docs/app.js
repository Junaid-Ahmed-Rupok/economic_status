(function () {
  "use strict";
  const M = window.MODEL, $ = id => document.getElementById(id);
  const byNum = new Map(M.countries.filter(c => c.num != null).map(c => [c.num, c]));
  const onMap = new Set(window.WORLD.features.map(f => +f.id));
  const dots = M.countries.filter(c => c.num != null && !onMap.has(c.num) && c.lat != null);
  const order = M.indicators.map((_, i) => i).sort((a, b) => Math.abs(M.indicators[b].coef) - Math.abs(M.indicators[a].coef));
  let current, values, showAll = false;

  // The same calculation as the Python pipeline: impute, standardise, cap, logistic.
  function predict(x) {
    let total = M.intercept;
    M.indicators.forEach((ind, i) => {
      const z = ((x[i] == null ? ind.median : x[i]) - ind.mean) / ind.scale;
      total += ind.coef * Math.max(-M.maxAbsZ, Math.min(M.maxAbsZ, z));
    });
    return 1 / (1 + Math.exp(-total));
  }
  window.predict = predict;

  const percent = p => p < 0.01 ? "under 1%" : p > 0.99 ? "over 99%" : Math.round(p * 100) + "%";
  const number = v => v >= 100 ? v.toFixed(0) : v.toFixed(1);
  const unit = u => u.startsWith("%") ? u : " " + u;

  function verdict() {
    const p = predict(values), changed = values.some((v, i) => v !== current.x[i]);
    $("verdict").textContent = changed
      ? `With these changes, ${current.name} looks ${percent(p)} likely to be high income (was ${percent(current.p)})`
      : `${current.name} looks ${percent(p)} likely to be high income`;
    $("bar").style.width = Math.max(0.5, p * 100) + "%";
    $("bar").style.background = p >= 0.5 ? "var(--high)" : "var(--other)";
    $("reset").disabled = !changed;
    dirty = true;
  }

  function sliders() {
    $("sliders").replaceChildren(...order.slice(0, showAll ? order.length : 6).map(i => {
      const ind = M.indicators[i], li = document.createElement("li");
      const label = document.createElement("label"), out = document.createElement("output"), input = document.createElement("input");
      const show = () => { out.textContent = values[i] == null ? `no data, using ${number(ind.median)}` : number(values[i]) + unit(ind.unit); };
      label.textContent = ind.label; label.htmlFor = "s" + i;
      Object.assign(input, { type: "range", id: "s" + i, min: ind.min, max: ind.max, step: "any" });
      input.value = values[i] == null ? ind.median : values[i];
      input.oninput = () => { values[i] = +input.value; show(); verdict(); };
      show(); li.append(label, out, input); return li;
    }));
    $("more").textContent = showAll ? "Show the strongest 6" : `Show all ${order.length} indicators`;
    $("more").setAttribute("aria-expanded", showAll);
  }

  function choose(c, turn) {
    current = c; values = c.x.slice(); $("country").value = c.id;
    $("fact").textContent = `In reality: ${c.high ? "high income" : "not high income"}, $${c.gni.toLocaleString("en-US")} per person in ${M.year}. The dashed line marks 50%.`;
    sliders(); verdict();
    if (turn && c.lon != null) target = [-c.lon, -Math.max(-45, Math.min(45, c.lat))];
  }

  // Globe
  const canvas = $("globe"), ctx = canvas.getContext("2d"), still = matchMedia("(prefers-reduced-motion: reduce)");
  let rotate = [-90, -18], target = null, projection, size, phase = 0, drag = null, idleUntil = 0, dirty = true, last = 0;
  function resize() {
    size = canvas.clientWidth; const dpr = Math.min(devicePixelRatio || 1, 2);
    canvas.width = canvas.height = size * dpr; ctx.setTransform(dpr, 0, 0, dpr, 0, 0); dirty = true;
  }
  function frame(now) {
    const dt = Math.min(50, now - last); last = now;
    if (target) {
      const dx = ((target[0] - rotate[0] + 540) % 360 + 360) % 360 - 180, dy = target[1] - rotate[1];
      const ease = still.matches ? 1 : 1 - Math.exp(-dt / 220);
      rotate = [rotate[0] + dx * ease, rotate[1] + dy * ease]; dirty = true;
      if (Math.abs(dx) + Math.abs(dy) < 0.2) { target = null; idleUntil = now + 6000; }
    } else if (!drag && !still.matches && now > idleUntil) { rotate[0] += dt * 0.006; dirty = true; }
    if (!still.matches) { phase += dt * 0.00035; dirty = true; }
    if (dirty && !document.hidden) {
      dirty = false; ctx.clearRect(0, 0, size, size);
      projection = Globe.draw(ctx, { cx: size / 2, cy: size / 2, radius: size * 0.405, rotate, phase, dots, selected: current.num,
        probability: n => n === current.num ? predict(values) : byNum.has(n) ? byNum.get(n).p : null });
    }
    requestAnimationFrame(frame);
  }
  function find(e) {
    const box = canvas.getBoundingClientRect(), xy = [e.clientX - box.left, e.clientY - box.top];
    if (Math.hypot(xy[0] - size / 2, xy[1] - size / 2) > size * 0.405) return null;
    for (const c of dots) {
      if (d3.geoDistance([c.lon, c.lat], [-rotate[0], -rotate[1]]) > 1.5) continue;
      const q = projection([c.lon, c.lat]); if (Math.hypot(q[0] - xy[0], q[1] - xy[1]) < 10) return c;
    }
    const at = projection.invert(xy), hit = window.WORLD.features.find(f => d3.geoContains(f, at));
    return hit ? byNum.get(+hit.id) : null;
  }
  canvas.onpointerdown = e => { drag = { x: e.clientX, y: e.clientY, r: rotate.slice(), moved: 0 }; target = null; canvas.setPointerCapture(e.pointerId); };
  canvas.onpointermove = e => {
    if (drag) {
      const dx = e.clientX - drag.x, dy = e.clientY - drag.y; drag.moved = Math.max(drag.moved, Math.hypot(dx, dy));
      rotate = [drag.r[0] + dx * 0.3, Math.max(-70, Math.min(70, drag.r[1] - dy * 0.3))]; dirty = true; $("tip").style.opacity = 0; return;
    }
    const c = find(e), tip = $("tip"); tip.style.opacity = c ? 1 : 0;
    if (c) {
      const name = document.createElement("b"); name.textContent = c.name;
      tip.replaceChildren(name, `${percent(c.p)} likely, actually ${c.high ? "high income" : "not high income"}`);
      const box = canvas.getBoundingClientRect();
      tip.style.left = Math.min(e.clientX - box.left + 14, size - tip.offsetWidth) + "px"; tip.style.top = e.clientY - box.top + 16 + "px";
      idleUntil = performance.now() + 2500;
    }
  };
  canvas.onpointerup = e => { const click = drag && drag.moved < 5; drag = null; idleUntil = performance.now() + 4000; if (click) { const c = find(e); if (c) choose(c, true); } };
  canvas.onpointercancel = () => { drag = null; };
  canvas.onpointerleave = () => { $("tip").style.opacity = 0; };
  new ResizeObserver(resize).observe(canvas);

  $("country").append(...M.countries.slice().sort((a, b) => a.name.localeCompare(b.name)).map(c => new Option(c.name, c.id)));
  $("country").onchange = e => choose(M.countries.find(c => c.id === e.target.value), true);
  $("more").onclick = () => { showAll = !showAll; sliders(); };
  $("reset").onclick = () => choose(current, false);
  resize(); choose(M.countries.find(c => c.id === "bgd"), true); requestAnimationFrame(frame);
})();
