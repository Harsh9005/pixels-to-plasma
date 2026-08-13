#!/usr/bin/env python3
"""
Build the interactive page by inlining the MEASURED data from the experiment.

The page is a viewer, not a reimplementation. Every micrograph, every plasma curve
and every prediction it draws was produced by run-experiment.py and is embedded as
data; the JavaScript does axes, hit-testing and arithmetic on numbers it was handed.
That is deliberate -- a page that recomputes the physics in JavaScript can disagree
with the repo it claims to illustrate, and nobody notices.

    /usr/local/bin/python3 figures/build-explorer.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "outputs"

data = json.loads((OUT / "explorer-data.json").read_text())
arrays = np.load(OUT / "arrays.npz")
results = json.loads((OUT / "results.json").read_text())

obs_full = arrays["plasma_obs"]
pred_full = arrays["plasma_pred"]
dt = float(arrays["time_grid"][1] - arrays["time_grid"][0])


def endpoints(curve):
    c = np.asarray(curve, float)
    return {
        "cmax": float(c.max()),
        "tmax": float(np.argmax(c) * dt),
        "auc": float((c.sum() - 0.5 * (c[0] + c[-1])) * dt),
    }


for card in data["cards"]:
    i = card["i"]
    card["e_obs"] = {k: round(v, 6) for k, v in endpoints(obs_full[i]).items()}
    card["e_pred"] = {k: round(v, 6) for k, v in endpoints(pred_full[i]).items()}
    card["e_twin"] = {k: round(v, 6) for k, v in endpoints(obs_full[card["twin"]]).items()}

data["meta"] = {
    "n_images": results["dataset"]["n_images"],
    "encoder_parameters": results["training"]["encoder_parameters"],
    "device": results["training"]["device"],
    "epochs": results["training"]["epochs"],
    "seeds": len(results["training"]["seeds"]),
    "lofo_cmax": results["lofo"]["mean_abs_pe_cmax"],
    "lofo_auc": results["lofo"]["mean_abs_pe_auc"],
    "pore_floor": results["percolation"]["pore_floor_applied"],
    "dt_h": dt,
}

payload = json.dumps(data, separators=(",", ":"))

HTML = """<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Which pores made the peak?</title>
<style>
:root{
  --bg:#ffffff; --panel:#f6f7f9; --ink:#14171a; --muted:#5b6570; --line:#dfe3e8;
  --accent:#0072B2; --warn:#D55E00; --ok:#009E73; --grid:#e8ebee;
  --pore:#14171a; --solid:#e9edf1; --obs:#14171a; --pred:#D55E00; --twin:#0072B2;
}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){
  --bg:#0f1214; --panel:#171b1f; --ink:#e8ecef; --muted:#9aa4ae; --line:#2a3138;
  --accent:#56B4E9; --warn:#E69F00; --ok:#00C08B; --grid:#232a30;
  --pore:#e8ecef; --solid:#20262c; --obs:#e8ecef; --pred:#E69F00; --twin:#56B4E9;
}}
:root[data-theme="dark"]{
  --bg:#0f1214; --panel:#171b1f; --ink:#e8ecef; --muted:#9aa4ae; --line:#2a3138;
  --accent:#56B4E9; --warn:#E69F00; --ok:#00C08B; --grid:#232a30;
  --pore:#e8ecef; --solid:#20262c; --obs:#e8ecef; --pred:#E69F00; --twin:#56B4E9;
}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);
  font:15px/1.55 ui-sans-serif,system-ui,-apple-system,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;
  padding:28px 20px 56px}
.wrap{max-width:1080px;margin:0 auto}
h1{font-size:1.5rem;line-height:1.25;margin:0 0 .35em;letter-spacing:-.01em}
.sub{color:var(--muted);margin:0 0 1.6em;max-width:68ch}
.stage{display:grid;grid-template-columns:minmax(0,1.35fr) minmax(0,1fr);gap:20px;align-items:start}
@media(max-width:860px){.stage{grid-template-columns:1fr}}
.card{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:16px}
canvas{width:100%;height:auto;display:block;border-radius:8px}
.controls{display:flex;flex-direction:column;gap:18px}
label{display:block;font-weight:600;font-size:.82rem;letter-spacing:.02em;
  text-transform:uppercase;color:var(--muted);margin-bottom:8px}
input[type=range]{width:100%;accent-color:var(--accent)}
.ticks{display:flex;justify-content:space-between;font-size:.7rem;color:var(--muted);
  font-variant-numeric:tabular-nums;margin-top:4px}
.seg{display:grid;grid-template-columns:repeat(4,1fr);gap:6px}
.seg button{padding:8px 6px;border-radius:8px;cursor:pointer;border:1px solid var(--line);
  background:transparent;color:var(--ink);font:inherit;font-size:.8rem;
  font-variant-numeric:tabular-nums}
.seg button[aria-pressed=true]{background:var(--accent);border-color:var(--accent);
  color:#fff;font-weight:600}
.seg button.ext{border-color:var(--warn);border-style:dashed}
.readout{display:grid;grid-template-columns:1fr 1fr;gap:10px}
.metric{background:var(--bg);border:1px solid var(--line);border-radius:8px;padding:10px 12px}
.metric .k{font-size:.68rem;text-transform:uppercase;letter-spacing:.04em;color:var(--muted)}
/* A symbol is not a word. text-transform:uppercase turns phi into Phi and tau
   into Tau, which are different quantities, so the symbols opt out of it. */
.sym{text-transform:none}
.metric .v{font-size:1.24rem;font-weight:650;font-variant-numeric:tabular-nums;line-height:1.3}
.verdict{font-size:.9rem;padding:11px 13px;border-radius:8px;background:var(--bg);
  border:1px solid var(--line);border-left:3px solid var(--ok)}
.verdict.bad{border-left-color:var(--warn)}
.chk label{display:inline-flex;align-items:center;gap:7px;text-transform:none;
  letter-spacing:0;font-weight:400;font-size:.88rem;margin:0;cursor:pointer;color:var(--ink)}
.legend{display:flex;gap:14px;flex-wrap:wrap;font-size:.76rem;color:var(--muted);margin-top:10px}
.legend i{display:inline-block;width:14px;height:0;border-top:2px solid;margin-right:5px;
  vertical-align:4px}
.note{color:var(--muted);font-size:.82rem;margin-top:22px;max-width:78ch}
.mono{font-variant-numeric:tabular-nums}
.imgrow{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-top:12px}
.imgrow figcaption{font-size:.74rem;color:var(--muted);margin-top:6px;
  font-variant-numeric:tabular-nums}
figure{margin:0}
</style>

<div class="wrap">
<h1>Which pores made the peak?</h1>
<p class="sub">A micrograph goes in and a plasma concentration-time curve comes out, through a
release ODE the network parameterises. The training loss touched only the plasma curve &mdash;
never the release profile, never the ODE constants. Pick a formulation, scrub through
realisations, and read the prediction error off the curve. Everything drawn here was measured by
<span class="mono">run-experiment.py</span>; nothing is recomputed in the browser.</p>

<div class="stage">
  <div class="card">
    <canvas id="chart" width="760" height="440"></canvas>
    <div class="legend">
      <span><i style="border-color:var(--obs)"></i>observed (mechanistic simulation)</span>
      <span><i style="border-color:var(--pred);border-top-style:dashed"></i>predicted from pixels</span>
      <span id="twinleg" hidden><i style="border-color:var(--twin);border-top-style:dotted"></i>plasma twin, different formulation</span>
    </div>
    <div class="imgrow">
      <figure>
        <canvas id="micro" width="256" height="256"></canvas>
        <figcaption id="microcap"></figcaption>
      </figure>
      <figure id="twinfig" hidden>
        <canvas id="microtwin" width="256" height="256"></canvas>
        <figcaption id="twincap"></figcaption>
      </figure>
    </div>
  </div>

  <div class="controls">
    <div class="card">
      <label for="seg">Formulation &mdash; nominal porosity &times; correlation length</label>
      <div class="seg" id="seg"></div>
      <div class="ticks"><span>f0</span><span id="formlabel"></span><span>f11</span></div>
    </div>

    <div class="card">
      <label for="real">Realisation, ordered by measured tortuosity</label>
      <input type="range" id="real" min="0" max="5" step="1" value="0">
      <div class="ticks"><span>lowest &tau;</span><span id="taulabel" class="mono"></span><span>highest &tau;</span></div>
    </div>

    <div class="card">
      <div class="readout">
        <div class="metric"><div class="k">porosity <span class="sym">&phi;</span></div><div class="v mono" id="m-phi"></div></div>
        <div class="metric"><div class="k">tortuosity <span class="sym">&tau;</span></div><div class="v mono" id="m-tau"></div></div>
        <div class="metric"><div class="k">C<sub>max</sub> observed</div><div class="v mono" id="m-cmax"></div></div>
        <div class="metric"><div class="k">C<sub>max</sub> predicted</div><div class="v mono" id="m-cmaxp"></div></div>
        <div class="metric"><div class="k">AUC observed</div><div class="v mono" id="m-auc"></div></div>
        <div class="metric"><div class="k">AUC predicted</div><div class="v mono" id="m-aucp"></div></div>
        <div class="metric"><div class="k">%PE C<sub>max</sub></div><div class="v mono" id="m-pec"></div></div>
        <div class="metric"><div class="k">%PE AUC</div><div class="v mono" id="m-pea"></div></div>
      </div>
      <div class="ticks"><span id="tmaxlabel"></span><span>0&ndash;72 h, dose-normalised</span></div>
    </div>

    <div class="card chk">
      <label><input type="checkbox" id="twinbox"> show the plasma twin from another formulation</label>
    </div>

    <div class="verdict" id="verdict"></div>
  </div>
</div>

<p class="note" id="footnote"></p>
</div>

<script>
const DATA = __PAYLOAD__;
const $ = s => document.querySelector(s);
let fIdx = 0, rIdx = 0, showTwin = false;

const byForm = {};
DATA.cards.forEach(c => (byForm[c.f] = byForm[c.f] || []).push(c));
Object.values(byForm).forEach(a => a.sort((p, q) => p.tau - q.tau));

function unpack(b64, n) {
  const bin = atob(b64), out = new Uint8Array(n * n);
  for (let i = 0; i < n * n; i++) out[i] = (bin.charCodeAt(i >> 3) >> (7 - (i & 7))) & 1;
  return out;
}
function css(v) { return getComputedStyle(document.documentElement).getPropertyValue(v).trim(); }

function drawMicro(cv, b64) {
  const n = DATA.grid, bits = unpack(b64, n), ctx = cv.getContext('2d');
  const off = document.createElement('canvas'); off.width = off.height = n;
  const octx = off.getContext('2d'), img = octx.createImageData(n, n);
  const pore = hexToRgb(css('--pore')), solid = hexToRgb(css('--solid'));
  for (let i = 0; i < n * n; i++) {
    const c = bits[i] ? pore : solid;
    img.data[4*i] = c[0]; img.data[4*i+1] = c[1]; img.data[4*i+2] = c[2]; img.data[4*i+3] = 255;
  }
  octx.putImageData(img, 0, 0);
  ctx.imageSmoothingEnabled = false;
  ctx.clearRect(0, 0, cv.width, cv.height);
  ctx.drawImage(off, 0, 0, cv.width, cv.height);
  const band = DATA.surface_depth / n * cv.height;
  ctx.strokeStyle = css('--warn'); ctx.lineWidth = 2;
  ctx.beginPath(); ctx.moveTo(0, band); ctx.lineTo(cv.width, band); ctx.stroke();
}
function hexToRgb(h) {
  h = h.replace('#', '');
  return [parseInt(h.slice(0,2),16), parseInt(h.slice(2,4),16), parseInt(h.slice(4,6),16)];
}

function drawChart(card) {
  const cv = $('#chart'), ctx = cv.getContext('2d');
  const W = cv.width, H = cv.height, L = 74, Rm = 18, T = 18, B = 46;
  ctx.clearRect(0, 0, W, H);
  const t = DATA.t;
  let ymax = 0;
  const sets = [card.obs, card.pred].concat(showTwin ? [card.twin_obs] : []);
  sets.forEach(s => s.forEach(v => { if (v > ymax) ymax = v; }));
  ymax *= 1.12;
  const X = v => L + (v - t[0]) / (t[t.length-1] - t[0]) * (W - L - Rm);
  const Y = v => H - B - v / ymax * (H - T - B);

  ctx.strokeStyle = css('--grid'); ctx.lineWidth = 1;
  ctx.fillStyle = css('--muted'); ctx.font = '12px ui-sans-serif,system-ui,sans-serif';
  for (let k = 0; k <= 5; k++) {
    const v = ymax * k / 5, y = Y(v);
    ctx.beginPath(); ctx.moveTo(L, y); ctx.lineTo(W - Rm, y); ctx.stroke();
    ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
    ctx.fillText(v.toExponential(1), L - 8, y);
  }
  ctx.textAlign = 'center'; ctx.textBaseline = 'top';
  for (let h = 0; h <= 72; h += 12) {
    const x = X(h);
    ctx.strokeStyle = css('--grid');
    ctx.beginPath(); ctx.moveTo(x, T); ctx.lineTo(x, H - B); ctx.stroke();
    ctx.fillStyle = css('--muted'); ctx.fillText(h + ' h', x, H - B + 8);
  }
  ctx.fillStyle = css('--muted'); ctx.textAlign = 'center';
  ctx.fillText('plasma concentration (dose-normalised, per L)  vs  time',
               (L + W - Rm) / 2, H - 18);

  const line = (arr, colour, dash, width) => {
    ctx.strokeStyle = colour; ctx.lineWidth = width; ctx.setLineDash(dash);
    ctx.beginPath();
    arr.forEach((v, i) => i ? ctx.lineTo(X(t[i]), Y(v)) : ctx.moveTo(X(t[i]), Y(v)));
    ctx.stroke(); ctx.setLineDash([]);
  };
  if (showTwin) line(card.twin_obs, css('--twin'), [2, 3], 2);
  line(card.obs, css('--obs'), [], 2.2);
  line(card.pred, css('--pred'), [7, 4], 2.2);

  const ic = card.obs.indexOf(Math.max.apply(null, card.obs));
  ctx.strokeStyle = css('--warn'); ctx.setLineDash([3, 3]); ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(X(t[ic]), Y(0)); ctx.lineTo(X(t[ic]), Y(card.obs[ic]));
  ctx.stroke(); ctx.setLineDash([]);
}

function render() {
  const card = byForm[fIdx][rIdx];
  drawChart(card);
  drawMicro($('#micro'), card.img);
  $('#microcap').textContent =
    `f${card.f} · φ ${card.phi.toFixed(3)} · τ ${card.tau.toFixed(2)}`
    + ` · near-surface pore ${card.surf.toFixed(3)}`;
  $('#twinfig').hidden = !showTwin;
  $('#twinleg').hidden = !showTwin;
  if (showTwin) {
    drawMicro($('#microtwin'), card.twin_img);
    $('#twincap').textContent =
      `twin f${card.twin_f} · φ ${card.twin_phi.toFixed(3)}`
      + ` · τ ${card.twin_tau.toFixed(2)} · curves ${card.twin_dist.toFixed(2)}% apart`;
  }
  $('#m-phi').textContent = card.phi.toFixed(3);
  $('#m-tau').textContent = card.tau.toFixed(2);
  $('#m-cmax').textContent = card.e_obs.cmax.toExponential(2);
  $('#m-cmaxp').textContent = card.e_pred.cmax.toExponential(2);
  $('#m-auc').textContent = card.e_obs.auc.toExponential(2);
  $('#m-aucp').textContent = card.e_pred.auc.toExponential(2);
  $('#tmaxlabel').textContent = 'T' + 'ₘ' + 'ₐ' + 'ₓ'
    + ' ' + card.e_obs.tmax.toFixed(2) + ' h';
  $('#m-pec').textContent = (card.pe_cmax >= 0 ? '+' : '') + card.pe_cmax.toFixed(2) + '%';
  $('#m-pea').textContent = (card.pe_auc >= 0 ? '+' : '') + card.pe_auc.toFixed(2) + '%';
  $('#taulabel').textContent = 'τ = ' + card.tau.toFixed(2);
  const f = DATA.formulations[fIdx];
  $('#formlabel').textContent =
    `f${fIdx}: φ ${f.phi.toFixed(2)}, L ${f.L.toFixed(1)} px`
    + (fIdx === DATA.external ? '  (external hold-out)' : '');

  const v = $('#verdict');
  const worst = Math.max(Math.abs(card.pe_cmax), Math.abs(card.pe_auc));
  const gate = fIdx === DATA.external ? DATA.gate.external : DATA.gate.internal;
  v.className = 'verdict' + (worst <= gate ? '' : ' bad');
  v.innerHTML = fIdx === DATA.external
    ? `This formulation was held out of every fit. Worst endpoint error on this image is
       <b>${worst.toFixed(2)}%</b> against the <b>${gate}%</b> external gate.`
    : `Worst endpoint error on this image is <b>${worst.toFixed(2)}%</b> against the
       <b>${gate}%</b> internal gate. A gate is a claim about a formulation, not an image &mdash;
       leave-one-formulation-out gives ${DATA.meta.lofo_cmax.toFixed(2)}% C<sub>max</sub> and
       ${DATA.meta.lofo_auc.toFixed(2)}% AUC.`;
}

const seg = $('#seg');
DATA.formulations.forEach(f => {
  const b = document.createElement('button');
  b.textContent = 'f' + f.i;
  b.title = `nominal porosity ${f.phi}, correlation length ${f.L} px`;
  if (f.i === DATA.external) b.classList.add('ext');
  b.onclick = () => {
    fIdx = f.i; rIdx = Math.min(rIdx, byForm[fIdx].length - 1);
    $('#real').max = byForm[fIdx].length - 1;
    [...seg.children].forEach((c, k) => c.setAttribute('aria-pressed', k === fIdx));
    render();
  };
  b.setAttribute('aria-pressed', f.i === 0);
  seg.appendChild(b);
});
$('#real').max = byForm[0].length - 1;
$('#real').oninput = e => { rIdx = +e.target.value; render(); };
$('#twinbox').onchange = e => { showTwin = e.target.checked; render(); };
window.matchMedia('(prefers-color-scheme:dark)').addEventListener('change', render);

$('#footnote').textContent =
  `${DATA.meta.n_images} micrographs across ${DATA.formulations.length} formulations; `
  + `${DATA.meta.encoder_parameters.toLocaleString()}-parameter encoder trained for `
  + `${DATA.meta.epochs} epochs on ${DATA.meta.device} across ${DATA.meta.seeds} seeds. `
  + `Porosity is pinned at or above ${DATA.meta.pore_floor} because a 2-D thresholded-GRF pore `
  + `phase does not span the image below that. The orange line on each micrograph marks the `
  + `top ${DATA.surface_depth} rows, the band whose pore fraction sets the burst. `
  + `Curves are drawn on a ${(DATA.meta.dt_h * 4).toFixed(0)} h display grid; the endpoints and `
  + `%PE values are computed on the full ${DATA.meta.dt_h} h grid.`;

render();
</script>
"""

html = HTML.replace("__PAYLOAD__", payload)
# At the repo root, not under figures/: it is the one page a reader is meant to
# open, and burying it next to the plotting scripts hides it.
target = HERE.parent / "formulation-explorer.html"
target.write_text(html)
print(f"wrote {target} ({target.stat().st_size / 1024:.0f} kB, "
      f"{len(data['cards'])} micrographs embedded, no external requests)")
