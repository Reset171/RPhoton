"""Self-contained interactive HTML report generator with Java/RPhoton swipe slider."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


def _rel(base: Path, target: str | None) -> str:
    if not target:
        return ""
    try:
        return os.path.relpath(Path(target).resolve(), base.resolve()).replace("\\", "/")
    except ValueError:
        return str(target)


def write_html_report(title: str, results: dict[str, dict[str, Any]], out_path: Path) -> Path:
    """Write standalone offline HTML report with category filter, sort, and draggable swipe viewer."""
    base = out_path.parent
    items: list[dict[str, Any]] = []
    for name, r in results.items():
        g = r["global"]
        vis = r.get("visuals") or {}
        items.append({
            "name": name,
            "category": str(r.get("category") or "general"),
            "description": str(r.get("description") or ""),
            "passed": bool(r["passed"]),
            "ssim": float(g["ssim"]),
            "flip": float(g.get("flip_mean", 0.0)),
            "de_mean": float(g["de_mean"]),
            "de_med": float(g["de_median"]),
            "area10": float(g.get("outlier_area_pct", 0.0)),
            "max_cell_de": float(r["max_cell_de"]),
            "max_dy": float(r["max_cell_abs_dy"]),
            "dy_mean": float(g.get("dy_mean", 0.0)),
            "worst_cell": r["worst_cell"],
            "failures": list(r.get("failures") or []),
            "hints": list(r.get("hints") or []),
            "ref": _rel(base, r.get("reference")),
            "cand": _rel(base, r.get("candidate")),
            "sheet": _rel(base, vis.get("contact_sheet")),
            "zoom": _rel(base, vis.get("worst_cell_zoom")),
        })

    items.sort(key=lambda x: (x["max_cell_de"], x["de_mean"]), reverse=True)
    payload = json.dumps({"title": title, "items": items}, ensure_ascii=False).replace("</", "<\\/")

    html = """<!doctype html>
<html lang="ru">
<head>
<meta charset="utf-8">
<title>RPhoton Visual Parity Report</title>
<style>
  :root { --bg:#111418; --panel:#1a1f26; --border:#2b333d; --text:#e6edf3; --muted:#9aa6b2; --ok:#2ea043; --bad:#f85149; --acc:#58a6ff; }
  * { box-sizing:border-box; }
  body { margin:0; font:14px/1.45 system-ui,-apple-system,sans-serif; background:var(--bg); color:var(--text); }
  header { padding:14px 20px; border-bottom:1px solid var(--border); background:var(--panel); display:flex; gap:16px; align-items:center; flex-wrap:wrap; }
  header h1 { margin:0; font-size:18px; }
  .pill { padding:3px 9px; border-radius:999px; font-size:12px; font-weight:600; background:#242b35; }
  .pill.ok { background:rgba(46,160,67,.2); color:#6ee787; }
  .pill.bad { background:rgba(248,81,73,.2); color:#ff8b85; }
  .layout { display:grid; grid-template-columns:360px 1fr; height:calc(100vh - 58px); }
  aside { border-right:1px solid var(--border); overflow:auto; padding:10px; background:#14181e; }
  .controls { display:flex; gap:6px; flex-wrap:wrap; margin-bottom:10px; }
  select, button { background:var(--panel); color:var(--text); border:1px solid var(--border); border-radius:6px; padding:5px 8px; cursor:pointer; font-size:12px; }
  button.active { border-color:var(--acc); color:var(--acc); }
  .row { padding:8px 10px; border:1px solid var(--border); border-radius:8px; margin-bottom:6px; cursor:pointer; background:var(--panel); }
  .row:hover, .row.sel { border-color:var(--acc); }
  .row .top { display:flex; justify-content:space-between; gap:6px; align-items:center; font-weight:600; font-size:12px; }
  .row .meta { color:var(--muted); font-size:11px; margin-top:3px; }
  main { overflow:auto; padding:16px 20px; }
  .viewer-bar { display:flex; gap:8px; align-items:center; flex-wrap:wrap; margin-bottom:10px; }
  .compare-wrap { position:relative; width:100%; max-width:1280px; overflow:hidden; border:1px solid var(--border); border-radius:8px; background:#000; user-select:none; }
  .compare-wrap img { display:block; width:100%; height:auto; pointer-events:none; }
  .compare-top { position:absolute; inset:0; overflow:hidden; }
  .compare-top img { width:100%; height:100%; object-fit:fill; }
  .divider { position:absolute; top:0; bottom:0; width:2px; background:var(--acc); pointer-events:none; }
  .tag { position:absolute; top:10px; padding:3px 8px; border-radius:4px; background:rgba(0,0,0,.65); font-size:12px; font-weight:600; }
  .tag.l { left:10px; } .tag.r { right:10px; }
  .slider-row { max-width:1280px; margin-top:8px; display:flex; align-items:center; gap:10px; }
  .slider-row input { flex:1; }
  .single-img { width:100%; max-width:1280px; border:1px solid var(--border); border-radius:8px; display:block; }
  .details { margin-top:12px; padding:12px; border:1px solid var(--border); border-radius:8px; background:var(--panel); max-width:1280px; }
  .details ul { margin:6px 0 0 18px; padding:0; }
</style>
</head>
<body>
<header>
  <h1 id="title"></h1>
  <span class="pill" id="stat-total"></span>
  <span class="pill ok" id="stat-pass"></span>
  <span class="pill bad" id="stat-fail"></span>
  <span class="pill" id="stat-avg"></span>
</header>
<div class="layout">
  <aside>
    <div class="controls">
      <select id="cat-filter"></select>
      <select id="status-filter">
        <option value="all">Все</option>
        <option value="fail">Только FAIL</option>
        <option value="pass">Только PASS</option>
      </select>
      <select id="sort-by">
        <option value="max_cell_de">max cell ΔE</option>
        <option value="flip">FLIP</option>
        <option value="de_mean">mean ΔE</option>
        <option value="ssim">SSIM (хуже выше)</option>
      </select>
    </div>
    <div id="scene-list"></div>
  </aside>
  <main>
    <div class="viewer-bar">
      <strong id="cur-name"></strong>
      <button id="m-swipe" class="active">Шторка Java / RPhoton</button>
      <button id="m-sheet">Контакт-лист 2x2</button>
      <button id="m-zoom">Зум худшего сектора</button>
    </div>
    <div id="stage"></div>
    <div class="details" id="details"></div>
  </main>
</div>
<script id="data" type="application/json">""" + payload + """</script>
<script>
const DATA = JSON.parse(document.getElementById('data').textContent);
const items = DATA.items || [];
let cur = items[0] || null;
let mode = 'swipe';
let split = 50;

document.getElementById('title').textContent = DATA.title;
const passCount = items.filter(i => i.passed).length;
document.getElementById('stat-total').textContent = `Сцен: ${items.length}`;
document.getElementById('stat-pass').textContent = `PASS: ${passCount}`;
document.getElementById('stat-fail').textContent = `FAIL: ${items.length - passCount}`;
const avgFlip = items.length ? (items.reduce((s,i)=>s+i.flip,0)/items.length).toFixed(4) : '0';
const avgDe = items.length ? (items.reduce((s,i)=>s+i.de_mean,0)/items.length).toFixed(2) : '0';
document.getElementById('stat-avg').textContent = `avg FLIP ${avgFlip} | avg ΔE ${avgDe}`;

const catSel = document.getElementById('cat-filter');
const cats = ['all', ...new Set(items.map(i => i.category))];
catSel.innerHTML = cats.map(c => `<option value="${c}">${c === 'all' ? 'Все категории' : c}</option>`).join('');

function renderList() {
  const cat = catSel.value;
  const st = document.getElementById('status-filter').value;
  const sb = document.getElementById('sort-by').value;
  let arr = items.filter(i => (cat === 'all' || i.category === cat) && (st === 'all' || (st === 'pass' ? i.passed : !i.passed)));
  arr.sort((a,b) => sb === 'ssim' ? a.ssim - b.ssim : b[sb] - a[sb]);
  const list = document.getElementById('scene-list');
  list.innerHTML = '';
  for (const it of arr) {
    const el = document.createElement('div');
    el.className = 'row' + (cur && cur.name === it.name ? ' sel' : '');
    const badge = it.passed ? '<span style="color:#6ee787">PASS</span>' : '<span style="color:#ff8b85">FAIL</span>';
    el.innerHTML = `<div class="top"><span>${it.name}</span>${badge}</div>
      <div class="meta">${it.category} | FLIP ${it.flip.toFixed(3)} | SSIM ${it.ssim.toFixed(3)} | ΔE ${it.de_mean.toFixed(1)} (cell ${it.max_cell_de.toFixed(1)})</div>`;
    el.onclick = () => { cur = it; renderList(); renderStage(); };
    list.appendChild(el);
  }
}

function renderStage() {
  const stage = document.getElementById('stage');
  const det = document.getElementById('details');
  if (!cur) { stage.innerHTML = ''; det.innerHTML = 'Нет сцен.'; return; }
  document.getElementById('cur-name').textContent = `${cur.name} [${cur.passed ? 'PASS' : 'FAIL'}]`;
  if (mode === 'swipe') {
    stage.innerHTML = `<div class="compare-wrap" id="cw">
      <img src="${cur.cand}" alt="RPhoton">
      <div class="compare-top" id="ct" style="clip-path:inset(0 ${100-split}% 0 0)"><img src="${cur.ref}" alt="Java Photon"></div>
      <div class="divider" id="dv" style="left:${split}%"></div>
      <div class="tag l">Java Photon (ref)</div><div class="tag r">RPhoton (cand)</div>
    </div>
    <div class="slider-row"><span>Java</span><input id="sl" type="range" min="0" max="100" value="${split}"><span>RPhoton</span></div>`;
    const sl = document.getElementById('sl');
    const upd = v => {
      split = v;
      document.getElementById('ct').style.clipPath = `inset(0 ${100-v}% 0 0)`;
      document.getElementById('dv').style.left = `${v}%`;
      sl.value = v;
    };
    sl.oninput = e => upd(+e.target.value);
    const cw = document.getElementById('cw');
    let drag = false;
    const setFromEvent = e => {
      const r = cw.getBoundingClientRect();
      upd(Math.max(0, Math.min(100, ((e.clientX - r.left) / r.width) * 100)));
    };
    cw.onpointerdown = e => { drag = true; setFromEvent(e); };
    window.onpointermove = e => { if (drag) setFromEvent(e); };
    window.onpointerup = () => { drag = false; };
  } else if (mode === 'sheet') {
    stage.innerHTML = `<img class="single-img" src="${cur.sheet}" alt="Contact sheet">`;
  } else {
    stage.innerHTML = `<img class="single-img" src="${cur.zoom}" alt="Worst cell zoom">`;
  }
  const f = cur.failures.length ? `<ul>${cur.failures.map(x=>`<li style="color:#ff8b85">${x}</li>`).join('')}</ul>` : '';
  const h = cur.hints.length ? `<ul>${cur.hints.map(x=>`<li>${x}</li>`).join('')}</ul>` : '';
  det.innerHTML = `<div><strong>${cur.description || cur.name}</strong></div>
    <div style="color:#9aa6b2;margin-top:4px">FLIP: ${cur.flip.toFixed(4)} | SSIM: ${cur.ssim.toFixed(4)} | mean ΔE: ${cur.de_mean.toFixed(2)} | med ΔE: ${cur.de_med.toFixed(2)} | >10ΔE: ${cur.area10.toFixed(1)}% | max cell ΔE: ${cur.max_cell_de.toFixed(2)} | dY mean: ${cur.dy_mean.toFixed(2)} | max|dY|: ${cur.max_dy.toFixed(1)}</div>${f}${h}`;
}

for (const [id, m] of [['m-swipe','swipe'],['m-sheet','sheet'],['m-zoom','zoom']]) {
  document.getElementById(id).onclick = () => {
    mode = m;
    for (const bid of ['m-swipe','m-sheet','m-zoom']) document.getElementById(bid).classList.toggle('active', bid === id);
    renderStage();
  };
}
catSel.onchange = renderList;
document.getElementById('status-filter').onchange = renderList;
document.getElementById('sort-by').onchange = renderList;
renderList();
renderStage();
</script>
</body>
</html>
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    return out_path
