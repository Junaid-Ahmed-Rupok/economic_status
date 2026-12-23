// Globe with an engraved rosette, the interlaced linework printed on banknotes.
(function () {
  "use strict";
  const LOW = [60, 141, 208], MID = [81, 97, 107], HIGH = [224, 162, 58];
  const mix = (a, b, t) => a.map((v, i) => Math.round(v + (b[i] - v) * t));
  const colour = p => `rgb(${(p < 0.5 ? mix(LOW, MID, p * 2) : mix(MID, HIGH, p * 2 - 1)).join(",")})`;

  function rosette(ctx, radius, phase) {
    // Two families of hypotrochoid-like curves that drift in opposite directions.
    ctx.lineWidth = 0.8;
    for (let ring = 0; ring < 26; ring++) {
      const gold = ring % 2;
      const shift = (ring / 26) * Math.PI * 2 + (gold ? phase : -phase);
      ctx.strokeStyle = gold ? "rgba(201,138,27,.42)" : "rgba(120,176,190,.34)";
      ctx.beginPath();
      for (let k = 0; k <= 540; k++) {
        const t = (k / 540) * Math.PI * 2;
        const wave = Math.sin(12 * t + shift) * 0.062 + Math.sin(24 * t - shift * 2) * 0.018;
        const r = radius * (1.145 + wave);
        ctx[k ? "lineTo" : "moveTo"](Math.cos(t) * r, Math.sin(t) * r);
      }
      ctx.stroke();
    }
  }

  // Draw one frame centred at (cx, cy). `probability` maps a numeric ISO code to 0..1.
  function draw(ctx, o) {
    const projection = d3.geoOrthographic().translate([o.cx, o.cy]).scale(o.radius)
      .rotate(o.rotate).clipAngle(90).precision(0.4);
    const path = d3.geoPath(projection, ctx);
    ctx.save(); ctx.translate(o.cx, o.cy); rosette(ctx, o.radius, o.phase); ctx.restore();
    ctx.beginPath(); path({ type: "Sphere" }); ctx.fillStyle = "#0A1B28"; ctx.fill();
    ctx.beginPath(); path(d3.geoGraticule10()); ctx.strokeStyle = "rgba(157,180,184,.13)"; ctx.lineWidth = 0.7; ctx.stroke();
    for (const f of window.WORLD.features) {
      const p = o.probability(+f.id);
      ctx.beginPath(); path(f);
      ctx.fillStyle = p == null ? "#213A49" : colour(p); ctx.fill();
      ctx.strokeStyle = "#0A1B28"; ctx.lineWidth = 0.7; ctx.stroke();
      if (o.selected != null && +f.id === o.selected) { ctx.strokeStyle = "#EAF1EC"; ctx.lineWidth = 2; ctx.stroke(); }
    }
    // Economies too small for the map outline are drawn as dots.
    for (const c of o.dots || []) {
      if (d3.geoDistance([c.lon, c.lat], [-o.rotate[0], -o.rotate[1]]) > 1.5) continue;
      const [x, y] = projection([c.lon, c.lat]);
      ctx.beginPath(); ctx.arc(x, y, c.num === o.selected ? 6 : 3.6, 0, 7);
      ctx.fillStyle = colour(o.probability(c.num)); ctx.fill();
      ctx.strokeStyle = c.num === o.selected ? "#EAF1EC" : "#0A1B28"; ctx.lineWidth = c.num === o.selected ? 2 : 1; ctx.stroke();
    }
    ctx.beginPath(); path({ type: "Sphere" }); ctx.strokeStyle = "rgba(234,241,236,.5)"; ctx.lineWidth = 1.2; ctx.stroke();
    return projection;
  }
  window.Globe = { draw, colour };
})();
