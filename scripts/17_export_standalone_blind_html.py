#!/usr/bin/env python3
"""
Export a 100% self-contained, zero-leakage 200-item standalone HTML evaluation app
(data/human_eval_v2/blind_eval_rater2_standalone.html) for collaborator rater_2.
"""
import json
from pathlib import Path
from typing import Any, Dict, List

BLIND_200 = Path("data/human_eval_v2/blind_eval_200.jsonl")
OUT_HTML = Path("data/human_eval_v2/blind_eval_rater2_standalone.html")

HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Dhivehi-Bench Blind Evaluation (200 Items)</title>
<style>
  :root {
    --bg: #0b0f14; --card: #151b23; --panel: #0d1218; --border: #2d3643; --text: #f0f6fc;
    --muted: #8b949e; --accent: #58a6ff; --green: #2ea043; --warn: #d29922; --red: #f85149;
    --thaana: 'MV Waheed', 'MV Iyyu Formal', 'Faruma', 'Noto Sans Thaana', sans-serif;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; background: var(--bg); color: var(--text); }
  .topbar { position: sticky; top: 0; z-index: 20; background: var(--card); border-bottom: 1px solid var(--border); padding: 10px 18px; }
  .top-row { max-width: 1180px; margin: 0 auto; display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px; }
  .brand { font-weight: 700; font-size: 15px; color: var(--accent); }
  .prog-wrap { flex: 1; min-width: 180px; max-width: 300px; }
  .prog-text { font-size: 12px; color: var(--muted); margin-bottom: 4px; display: flex; justify-content: space-between; }
  .prog-bar { height: 7px; background: #21262d; border-radius: 999px; overflow: hidden; }
  .prog-fill { height: 100%; background: var(--green); width: 0%; transition: width .2s; }
  .controls { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
  input[type="text"] { background: var(--panel); color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 6px 10px; font-size: 13px; width: 100px; }
  button { background: #21262d; color: var(--text); border: 1px solid var(--border); padding: 7px 12px; border-radius: 6px; cursor: pointer; font-size: 13px; transition: all .12s; }
  button:hover { border-color: var(--accent); }
  button.primary { background: #238636; border-color: #2ea043; font-weight: 700; }
  button.primary:hover { background: #2ea043; }
  button.export { background: #1f6feb; border-color: #388bfd; font-weight: 600; }
  .container { max-width: 1180px; margin: 14px auto; padding: 0 16px 50px; }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; margin-bottom: 12px; }
  details.guide { background: #111923; border: 1px solid #27405e; border-radius: 10px; padding: 10px 16px; margin-bottom: 12px; }
  details.guide summary { cursor: pointer; font-weight: 700; color: var(--accent); font-size: 13.5px; }
  .guide-body { margin-top: 8px; font-size: 13px; line-height: 1.55; color: #c9d1d9; }
  .guide-body ul { margin: 6px 0; padding-left: 18px; }
  .label { font-size: 11px; text-transform: uppercase; letter-spacing: .07em; color: var(--muted); margin-bottom: 6px; font-weight: 600; }
  .rtl { direction: rtl; text-align: right; font-family: var(--thaana); font-size: 19px; line-height: 1.9; }
  .ltr { direction: ltr; text-align: left; font-size: 15px; line-height: 1.55; }
  .src-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }
  .grid2 { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }
  @media (max-width: 860px) { .src-grid, .grid2 { grid-template-columns: 1fr; } }
  .out-box { background: var(--panel); border: 1px solid var(--border); border-radius: 8px; padding: 12px 14px; min-height: 96px; max-height: 200px; overflow-y: auto; margin-bottom: 12px; word-break: break-word; }
  .tag-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; }
  @media (max-width: 520px) { .tag-grid { grid-template-columns: 1fr; } }
  .tag-btn { text-align: left; padding: 7px 10px; border-radius: 7px; font-size: 12px; border: 1px solid var(--border); background: var(--panel); color: #c9d1d9; cursor: pointer; line-height: 1.3; }
  .tag-btn:hover { border-color: var(--accent); color: #fff; }
  .tag-btn.selected { background: var(--accent); color: #0b0f14; border-color: var(--accent); font-weight: 700; }
  .tag-btn.valid.selected { background: var(--green); color: #fff; border-color: var(--green); }
  .action-bar { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }
  .pref-row { display: flex; gap: 8px; flex: 2; min-width: 280px; }
  .pref-btn { flex: 1; padding: 11px 10px; font-weight: 700; font-size: 13.5px; background: var(--panel); }
  .pref-btn.selected { background: var(--accent); color: #0b0f14; border-color: var(--accent); }
  .save-btn { flex: 1; min-width: 180px; padding: 11px 16px; font-size: 14px; }
  .nav-row { display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px; flex-wrap: wrap; gap: 8px; }
  .msg { font-size: 13px; }
  .ok { color: #3fb950; font-weight: 600; }
  .err { color: var(--red); font-weight: 600; }
</style>
</head>
<body>
<div class="topbar">
  <div class="top-row">
    <div class="brand">Dhivehi-Bench Blind Eval</div>
    <div class="prog-wrap">
      <div class="prog-text"><span id="progLabel">0 / 200 Completed</span><span id="progPct">0%</span></div>
      <div class="prog-bar"><div class="prog-fill" id="progFill"></div></div>
    </div>
    <div class="controls">
      <label style="font-size:12px;color:var(--muted)">Rater:</label>
      <input type="text" id="raterInput" value="rater_2">
      <button id="filterBtn">Pending Only</button>
      <button class="export" onclick="downloadJSONL()">Download JSONL</button>
    </div>
  </div>
</div>

<div class="container">
  <details class="guide" id="guideBox" open>
    <summary>How to Rate (Quick 1-Minute Guide)</summary>
    <div class="guide-body">
      <p><b>1. Goal:</b> Compare anonymized <b>Output A</b> and <b>Output B</b> across 200 items. Every rating auto-saves in your browser.</p>
      <p><b>2. Step 1 — Pick the Winner (Keys <code>1</code> / <code>2</code> / <code>3</code>):</b> Judge by (a) accurate meaning vs. Source + Gold Reference, (b) clean Thaana with no broken symbols or foreign words, and (c) no repetition loops.</p>
      <p><b>3. Step 2 — Tag the Primary Issue for each Output:</b></p>
      <ul>
        <li><b>Valid / Adequate:</b> Clean Thaana, accurate meaning, no loops.</li>
        <li><b>Type I — Repetition Loop:</b> Repeats words/clauses (e.g., <span dir="rtl">މިވެސްވެސް...</span>).</li>
        <li><b>Type II — Orphaned / Stacked Fili:</b> Floating vowel mark without host consonant.</li>
        <li><b>Type III — UTF-8 Corruption (&#xFFFD;):</b> Broken &#xFFFD; symbols or garbled bytes.</li>
        <li><b>Type IV — Suffix Detachment:</b> Space wrongly inserted before suffix (e.g., <span dir="rtl">ރާއްޖެ ގައި</span>).</li>
        <li><b>Type V — Cross-Script Leakage:</b> Stray English, Hindi, Tamil, or Chinese characters.</li>
        <li><b>Type VI — Semantic Drift:</b> Clean Thaana, but wrong meaning or hallucinated facts.</li>
      </ul>
      <p style="color:var(--muted);margin-bottom:0">Shortcuts: <b>1/2/3</b> = Preference | <b>&larr;/&rarr;</b> = Prev/Next | <b>Enter</b> = Save &amp; Next</p>
    </div>
  </details>

  <div id="app"></div>

  <div class="card" style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px">
    <span style="font-size:12.5px;color:var(--muted)">Auto-saved in browser. When finished, click to download <code>blind_ratings_rater_2.jsonl</code> and send it back.</span>
    <button class="export" onclick="downloadJSONL()">Download Completed File (blind_ratings_rater_2.jsonl)</button>
  </div>
</div>

<script>
const ITEMS = __ITEMS_JSON__;
const STORAGE_KEY = "dhivehi_bench_rater2_200_v1";
const TAXONOMY = [
  "Valid / Adequate Generation",
  "Type I: Oscillation / Repetition Loop",
  "Type II: Orphaned / Stacked Fili",
  "Type III: UTF-8 Byte Corruption (U+FFFD)",
  "Type IV: Morphological Suffix Detachment",
  "Type V: Cross-Script Leakage (Indic/CJK/Latin)",
  "Type VI: Semantic Drift / Hallucination"
];
const SHORT_LABELS = [
  "Valid / Adequate",
  "Type I: Repetition Loop",
  "Type II: Orphaned Fili",
  "Type III: UTF-8 (U+FFFD)",
  "Type IV: Suffix Detach",
  "Type V: Script Leakage",
  "Type VI: Semantic Drift"
];

let saved = { rater_id: "rater_2", ratings: {} };
try {
  const raw = localStorage.getItem(STORAGE_KEY);
  if (raw) saved = JSON.parse(raw);
} catch (e) {}
if (!saved.ratings) saved.ratings = {};
if (!saved.rater_id) saved.rater_id = "rater_2";

if (Object.keys(saved.ratings).length > 0) {
  document.getElementById("guideBox").removeAttribute("open");
}

let pendingOnly = true;
let curIdx = 0;
let statusMsg = "";

const raterInput = document.getElementById("raterInput");
raterInput.value = saved.rater_id;
raterInput.oninput = () => { saved.rater_id = raterInput.value.trim() || "rater_2"; persist(); };

document.getElementById("filterBtn").onclick = () => {
  pendingOnly = !pendingOnly;
  document.getElementById("filterBtn").textContent = pendingOnly ? "Pending Only" : "All Items";
  curIdx = 0;
  render();
};

function persist() {
  try { localStorage.setItem(STORAGE_KEY, JSON.stringify(saved)); } catch (e) {}
  updateProgress();
}

function updateProgress() {
  const done = Object.keys(saved.ratings).length;
  const pct = Math.round((100 * done) / ITEMS.length);
  document.getElementById("progLabel").textContent = `${done} / ${ITEMS.length} Completed`;
  document.getElementById("progPct").textContent = `${pct}%`;
  document.getElementById("progFill").style.width = `${pct}%`;
}

function esc(s) {
  return (s || "").replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");
}

function getList() {
  return pendingOnly ? ITEMS.filter(it => !saved.ratings[it.blind_id]) : ITEMS;
}

let draft = { pref: "", tag_a: TAXONOMY[0], tag_b: TAXONOMY[0] };

function renderTagButtons(side, selectedVal) {
  return TAXONOMY.map((fullName, idx) => {
    const isSel = selectedVal === fullName ? "selected" : "";
    const isValid = idx === 0 ? "valid" : "";
    const spanFull = idx === 0 ? 'style="grid-column: 1 / -1;"' : "";
    return `<button type="button" class="tag-btn ${isValid} ${isSel}" ${spanFull} onclick="setTag('${side}', ${idx})">${esc(SHORT_LABELS[idx])}</button>`;
  }).join("");
}

function render() {
  updateProgress();
  const app = document.getElementById("app");
  const list = getList();
  if (!list.length) {
    app.innerHTML = `<div class="card"><h3>All 200 items completed!</h3><p style="color:var(--muted)">Click <b>Download Completed File</b> to export your ratings.</p></div>`;
    return;
  }
  if (curIdx >= list.length) curIdx = list.length - 1;
  if (curIdx < 0) curIdx = 0;
  const item = list[curIdx];
  const existing = saved.ratings[item.blind_id];
  draft = existing
    ? { pref: existing.preference, tag_a: existing.tag_a, tag_b: existing.tag_b }
    : { pref: "", tag_a: TAXONOMY[0], tag_b: TAXONOMY[0] };

  const nav = `<div class="nav-row">
    <div><button type="button" onclick="move(-1)">&larr; Prev</button> <span style="margin:0 10px;color:var(--muted)">Item ${curIdx + 1} of ${list.length} &middot; <b>${esc(item.blind_id)}</b></span> <button type="button" onclick="move(1)">Next &rarr;</button></div>
    <div class="msg" id="msgBox">${statusMsg}</div>
  </div>`;

  app.innerHTML = nav + `
    <div class="card">
      <div class="src-grid">
        <div>
          <div class="label">${item.task === 'qa' ? 'Dhivehi Question' : 'English Source'}</div>
          <div class="${item.task === 'qa' ? 'rtl' : 'ltr'}">${esc(item.source)}</div>
        </div>
        <div>
          <div class="label">Gold Reference</div>
          <div class="rtl" style="color:#79c0ff">${esc(item.gold_ref)}</div>
        </div>
      </div>
    </div>

    <div class="grid2">
      <div class="card">
        <div class="label">Output A</div>
        <div class="out-box rtl">${esc(item.output_a)}</div>
        <div class="label">Primary Issue (Output A)</div>
        <div class="tag-grid" id="tagsA">${renderTagButtons('a', draft.tag_a)}</div>
      </div>
      <div class="card">
        <div class="label">Output B</div>
        <div class="out-box rtl">${esc(item.output_b)}</div>
        <div class="label">Primary Issue (Output B)</div>
        <div class="tag-grid" id="tagsB">${renderTagButtons('b', draft.tag_b)}</div>
      </div>
    </div>

    <div class="card">
      <div class="label">Step 1: Which output is better? (Hotkeys: 1 = A Better, 2 = Tie, 3 = B Better)</div>
      <div class="action-bar">
        <div class="pref-row">
          <button type="button" class="pref-btn ${draft.pref==='A'?'selected':''}" onclick="setPref('A')">[1] A is Better</button>
          <button type="button" class="pref-btn ${draft.pref==='Tie'?'selected':''}" onclick="setPref('Tie')">[2] Tie</button>
          <button type="button" class="pref-btn ${draft.pref==='B'?'selected':''}" onclick="setPref('B')">[3] B is Better</button>
        </div>
        <button type="button" class="primary save-btn" onclick="saveAndNext('${esc(item.blind_id)}')">Save &amp; Next (Enter)</button>
      </div>
    </div>`;
}

function move(d) { curIdx += d; statusMsg = ""; render(); }
function setPref(p) {
  draft.pref = p;
  document.querySelectorAll(".pref-btn").forEach((b, i) => {
    b.classList.toggle("selected", (i===0 && p==='A') || (i===1 && p==='Tie') || (i===2 && p==='B'));
  });
}
function setTag(side, idx) {
  const val = TAXONOMY[idx];
  if (side === 'a') draft.tag_a = val; else draft.tag_b = val;
  const cont = document.getElementById(side === 'a' ? 'tagsA' : 'tagsB');
  cont.querySelectorAll(".tag-btn").forEach((b, i) => b.classList.toggle("selected", i === idx));
}
function saveAndNext(bid) {
  if (!draft.pref) {
    statusMsg = `<span class="err">Select A, Tie, or B first.</span>`;
    document.getElementById("msgBox").innerHTML = statusMsg;
    return;
  }
  saved.ratings[bid] = {
    id: bid,
    blind_id: bid,
    rater_id: saved.rater_id,
    preference: draft.pref,
    tag_a: draft.tag_a,
    tag_b: draft.tag_b,
    updated_at: new Date().toISOString()
  };
  persist();
  statusMsg = `<span class="ok">Saved ${esc(bid)}!</span>`;
  if (!pendingOnly) curIdx += 1;
  render();
}

function downloadJSONL() {
  const lines = ITEMS.filter(it => saved.ratings[it.blind_id]).map(it => JSON.stringify(saved.ratings[it.blind_id]));
  const blob = new Blob([lines.join("\n") + (lines.length ? "\n" : "")], { type: "application/x-ndjson;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  const rid = (saved.rater_id || "rater_2").replace(/[^a-zA-Z0-9_-]/g, "_");
  a.href = url;
  a.download = `blind_ratings_${rid}.jsonl`;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

document.addEventListener("keydown", (e) => {
  if (e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA") return;
  if (e.key === "1") setPref("A");
  else if (e.key === "2") setPref("Tie");
  else if (e.key === "3") setPref("B");
  else if (e.key === "ArrowLeft") move(-1);
  else if (e.key === "ArrowRight") move(1);
  else if (e.key === "Enter") {
    e.preventDefault();
    const list = getList();
    if (list[curIdx]) saveAndNext(list[curIdx].blind_id);
  }
});

render();
</script>
</body>
</html>
"""


def main() -> None:
    raw_items = [json.loads(l) for l in open(BLIND_200, "r", encoding="utf-8") if l.strip()]
    clean_items: List[Dict[str, Any]] = []
    for r in raw_items:
        clean_items.append({
            "blind_id": r["blind_id"],
            "task": r["task"],
            "source": r["source"],
            "gold_ref": r["gold_ref"],
            "output_a": r["output_a"],
            "output_b": r["output_b"],
        })
    items_json = json.dumps(clean_items, ensure_ascii=False).replace("</", "<\\/")
    html = HTML_TEMPLATE.replace("__ITEMS_JSON__", items_json)
    OUT_HTML.write_text(html, encoding="utf-8")
    print(f"Exported {len(clean_items)} blind items -> {OUT_HTML} ({OUT_HTML.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
