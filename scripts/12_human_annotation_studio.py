#!/usr/bin/env python3
"""
PART 2 (Upgraded): Zero-Dependency Local Web Annotation Studio on 0.0.0.0:7860
Supports Gold-500 QA & Gold-500 EN->DV Translation (zero LLM prefill),
1-click archival defect tags, expandable OCR/Ref1 edit drawers, and Blind A/B + 6-Class Taxonomy.
"""
import json
import os
import threading
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List
from urllib.parse import parse_qs, urlparse

DATA_DIR = Path("data/human_eval_v2")
QA_FILE = DATA_DIR / "qa_dual_ref_500.jsonl"
TRANS_FILE = DATA_DIR / "trans_dual_ref_500.jsonl"
BLIND_FILE = DATA_DIR / "blind_eval_200.jsonl"
LOCK = threading.Lock()


def read_jsonl(p: Path) -> List[Dict[str, Any]]:
    if not p.exists():
        return []
    with open(p, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def atomic_write_jsonl(p: Path, rows: List[Dict[str, Any]]) -> None:
    tmp = p.with_suffix(".jsonl.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, p)


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Dhivehi-Bench Human Evaluation Studio (Gold-500)</title>
<style>
  :root {
    --bg: #0d1117; --card: #161b22; --border: #30363d; --text: #e6edf3;
    --muted: #8b949e; --accent: #58a6ff; --green: #3fb950; --warn: #d29922; --red: #f85149;
    --thaana: 'MV Waheed', 'MV Iyyu Formal', 'Faruma', 'Noto Sans Thaana', sans-serif;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; background: var(--bg); color: var(--text); }
  .topbar { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px; padding: 12px 20px; background: var(--card); border-bottom: 1px solid var(--border); position: sticky; top: 0; z-index: 10; }
  .brand { font-weight: 700; font-size: 16px; color: var(--accent); }
  .stats { display: flex; gap: 10px; flex-wrap: wrap; font-size: 13px; }
  .badge { background: #21262d; border: 1px solid var(--border); padding: 4px 10px; border-radius: 999px; }
  .controls { display: flex; gap: 10px; align-items: center; }
  select, button { background: #21262d; color: var(--text); border: 1px solid var(--border); padding: 7px 12px; border-radius: 6px; cursor: pointer; font-size: 13px; }
  button:hover { border-color: var(--accent); }
  button.primary { background: #238636; border-color: #2ea043; font-weight: 600; }
  button.primary:hover { background: #2ea043; }
  .tabs { display: flex; gap: 8px; padding: 12px 20px 0; border-bottom: 1px solid var(--border); background: var(--card); }
  .tab { padding: 10px 16px; cursor: pointer; border-bottom: 2px solid transparent; color: var(--muted); font-weight: 600; font-size: 14px; }
  .tab.active { color: var(--accent); border-bottom-color: var(--accent); }
  .container { max-width: 1120px; margin: 20px auto; padding: 0 20px 60px; }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 18px; margin-bottom: 16px; }
  .label { font-size: 12px; text-transform: uppercase; letter-spacing: .06em; color: var(--muted); margin-bottom: 6px; }
  .rtl { direction: rtl; text-align: right; font-family: var(--thaana); font-size: 20px; line-height: 1.9; }
  .ltr { direction: ltr; text-align: left; font-size: 16px; line-height: 1.6; }
  mark { background: rgba(210, 153, 34, 0.35); color: #fff; padding: 2px 4px; border-radius: 4px; }
  textarea { width: 100%; min-height: 92px; background: #0d1117; color: var(--text); border: 1px solid var(--border); border-radius: 8px; padding: 12px; resize: vertical; }
  textarea:focus { outline: none; border-color: var(--accent); }
  .btn-row { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 10px; align-items: center; }
  .grid2 { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }
  @media (max-width: 820px) { .grid2 { grid-template-columns: 1fr; } }
  .pill-group { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 8px; }
  .pill { padding: 5px 10px; border-radius: 999px; font-size: 12px; border: 1px solid var(--border); background: #0d1117; cursor: pointer; }
  .pill.selected { background: var(--accent); color: #0d1117; border-color: var(--accent); font-weight: 600; }
  .pill.warn.selected { background: var(--warn); color: #0d1117; border-color: var(--warn); }
  .pref-row { display: flex; gap: 10px; margin: 10px 0; }
  .pref-btn { flex: 1; padding: 10px; font-weight: 600; }
  .pref-btn.selected { background: var(--accent); color: #0d1117; border-color: var(--accent); }
  .ok { color: var(--green); font-size: 13px; }
  .err { color: var(--red); font-size: 13px; }
  .nav-row { display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px; }
  details { margin-top: 12px; border: 1px solid var(--border); border-radius: 8px; padding: 10px 14px; background: #0d1117; }
  summary { cursor: pointer; color: var(--accent); font-size: 13px; font-weight: 600; }
</style>
</head>
<body>
<div class="topbar">
  <div class="brand">Dhivehi-Bench Studio (Gold-500)</div>
  <div class="stats">
    <span class="badge" id="stat-qa">QA Gold-500: 0 / 500</span>
    <span class="badge" id="stat-trans">Trans Gold-500: 0 / 500</span>
    <span class="badge" id="stat-blind">Blind A/B: 0 / 100</span>
  </div>
  <div class="controls">
    <label style="font-size:13px;color:var(--muted)">Rater:</label>
    <select id="raterSelect">
      <option value="rater_1">rater_1 (Ubaidhullah)</option>
      <option value="rater_2">rater_2 (Collaborator 2)</option>
      <option value="rater_3">rater_3 (Reviewer)</option>
    </select>
    <button id="filterToggle">Show Needs Review + Pending</button>
  </div>
</div>

<div class="tabs">
  <div class="tab active" data-tab="qa">1. QA Gold-500 (500)</div>
  <div class="tab" data-tab="trans">2. Translation Gold-500 (500)</div>
  <div class="tab" data-tab="blind">3. Blind A/B &amp; 6-Class Taxonomy (200)</div>
</div>

<div class="container" id="app">Loading...</div>

<script>
const QA_DEFECTS = [
  ["verbose_clause_ref1", "Verbose Clause Ref 1"],
  ["ocr_defect", "OCR Noise in Passage/Ref 1"],
  ["question_typo", "Question Typo"]
];
const TR_DEFECTS = [
  ["omitted_source_detail", "Omitted Source Info (e.g. ID 429)"],
  ["extra_unmentioned_detail", "Extra Unmentioned Info (e.g. ID 378)"],
  ["title_or_name_shift", "Title / Honorific Shift (e.g. ID 275)"],
  ["stray_numbering_or_punct", "Stray Numbering / Punct"]
];
const TAXONOMY = [
  "Valid / Adequate Generation",
  "Type I: Oscillation / Repetition Loop",
  "Type II: Orphaned / Stacked Fili",
  "Type III: UTF-8 Byte Corruption (U+FFFD)",
  "Type IV: Morphological Suffix Detachment",
  "Type V: Cross-Script Leakage (Indic/CJK/Latin)",
  "Type VI: Semantic Drift / Hallucination"
];

let state = {
  tab: "qa",
  pendingOnly: true,
  rater: new URLSearchParams(location.search).get("rater") || localStorage.getItem("dv_rater") || "rater_1",
  qa: [], trans: [], blind: [], blindRatings: {},
  idx: { qa: 0, trans: 0, blind: 0 },
  curDefects: new Set(),
  msg: ""
};

document.getElementById("raterSelect").value = state.rater;
localStorage.setItem("dv_rater", state.rater);
document.getElementById("raterSelect").onchange = (e) => {
  state.rater = e.target.value;
  localStorage.setItem("dv_rater", state.rater);
  history.replaceState(null, "", `?rater=${state.rater}`);
  loadAll();
};
document.getElementById("filterToggle").onclick = () => {
  state.pendingOnly = !state.pendingOnly;
  document.getElementById("filterToggle").textContent = state.pendingOnly ? "Show Needs Review + Pending" : "Show All";
  state.idx[state.tab] = 0;
  render();
};
document.querySelectorAll(".tab").forEach(el => {
  el.onclick = () => {
    document.querySelectorAll(".tab").forEach(t => t.classList.remove("active"));
    el.classList.add("active");
    state.tab = el.dataset.tab;
    state.msg = "";
    render();
  };
});

async function loadAll() {
  const res = await fetch(`/api/state?rater=${encodeURIComponent(state.rater)}`);
  const data = await res.json();
  state.qa = data.qa;
  state.trans = data.trans;
  state.blind = data.blind;
  state.blindRatings = data.blind_ratings || {};
  updateCounters();
  render();
}

function updateCounters() {
  const qaDone = state.qa.filter(r => (r.ref2 || "").trim().length > 0 && r.status !== "needs_review").length;
  const trDone = state.trans.filter(r => (r.ref2_dv || "").trim().length > 0 && r.status !== "needs_review").length;
  const trRev = state.trans.filter(r => r.status === "needs_review").length;
  const blDone = Object.keys(state.blindRatings).length;
  document.getElementById("stat-qa").textContent = `QA Gold-500: ${qaDone} / ${state.qa.length}`;
  document.getElementById("stat-trans").textContent = `Trans Gold-500: ${trDone} / ${state.trans.length} (${trRev} to review)`;
  document.getElementById("stat-blind").textContent = `Blind A/B: ${blDone} / ${state.blind.length}`;
}

function esc(s) {
  return (s || "").replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");
}

function highlightRef(ctx, ref) {
  const c = esc(ctx), r = esc((ref || "").trim());
  if (!r) return c;
  const pos = c.indexOf(r);
  if (pos >= 0) return c.slice(0, pos) + "<mark>" + r + "</mark>" + c.slice(pos + r.length);
  return c;
}

function getFiltered(tab) {
  if (tab === "qa") return state.pendingOnly ? state.qa.filter(r => !(r.ref2 || "").trim() || r.status === "needs_review") : state.qa;
  if (tab === "trans") return state.pendingOnly ? state.trans.filter(r => !(r.ref2_dv || "").trim() || r.status === "needs_review" || r.status === "pending") : state.trans;
  return state.pendingOnly ? state.blind.filter(r => !state.blindRatings[r.blind_id]) : state.blind;
}

function toggleDefect(code, el) {
  if (state.curDefects.has(code)) state.curDefects.delete(code);
  else state.curDefects.add(code);
  el.classList.toggle("selected", state.curDefects.has(code));
}

function render() {
  const app = document.getElementById("app");
  const list = getFiltered(state.tab);
  if (!list.length) {
    app.innerHTML = `<div class="card"><h3>All items in this view are completed!</h3><p style="color:var(--muted)">Toggle "Show Pending Only" in the top right to review completed items.</p></div>`;
    return;
  }
  if (state.idx[state.tab] >= list.length) state.idx[state.tab] = list.length - 1;
  if (state.idx[state.tab] < 0) state.idx[state.tab] = 0;
  const item = list[state.idx[state.tab]];
  const nav = `<div class="nav-row">
    <div><button onclick="move(-1)">&larr; Prev</button> <span style="margin:0 10px;color:var(--muted)">Item ${state.idx[state.tab]+1} of ${list.length}</span> <button onclick="move(1)">Next &rarr;</button></div>
    <div id="statusMsg">${state.msg}</div>
  </div>`;

  if (state.tab === "qa") {
    state.curDefects = new Set(item.defect_tags || []);
    const ctxDisp = item.context_edited || item.context || "";
    const qDisp = item.question_edited || item.question || "";
    const initVal = item.ref2 || "";
    app.innerHTML = nav + `
      <div class="card">
        <div class="label">Passage Context (Gold Ref 1 highlighted) — ID: ${esc(item.id)} (${esc(item.status)})</div>
        <div class="rtl">${highlightRef(ctxDisp, item.ref1)}</div>
      </div>
      <div class="card">
        <div class="label">Question</div>
        <div class="rtl" style="margin-bottom:12px">${esc(qDisp)}</div>
        <div class="label">Gold Reference 1 (Ref 1)</div>
        <div class="rtl" style="color:#79c0ff;margin-bottom:14px">${esc(item.ref1)}</div>
        <div class="label">Defect Tag Bar (Optional 1-Click Flags)</div>
        <div class="pill-group" style="margin-bottom:12px">
          ${QA_DEFECTS.map(([k,lbl]) => `<div class="pill warn ${state.curDefects.has(k)?'selected':''}" onclick="toggleDefect('${k}', this)">${esc(lbl)}</div>`).join("")}
        </div>
        <div class="label">Human Reference 2 (Ref 2 — blank by default, no LLM prefill)</div>
        <textarea id="qaRef2" class="rtl" placeholder="Write independent Dhivehi Ref 2 here or click Copy Ref 1 to Edit...">${esc(initVal)}</textarea>
        <div class="btn-row">
          <button onclick="copyRef1('qaRef2', ${JSON.stringify(item.ref1)})">Copy Ref 1 to Edit</button>
          <button onclick="toggleCopula()">Toggle Copula އެވެ</button>
          <button class="primary" onclick="saveQA('${esc(item.id)}')">Save &amp; Next (Enter)</button>
        </div>
        <details>
          <summary>Edit Passage / Question / Ref 1 (OCR &amp; Typo Fixes)</summary>
          <div style="margin-top:10px">
            <div class="label">Cleaned Ref 1 (optional — original preserved in ref1_original)</div>
            <textarea id="qaRef1Edit" class="rtl" style="min-height:60px">${esc(item.ref1)}</textarea>
            <div class="label" style="margin-top:8px">Cleaned Question (optional)</div>
            <textarea id="qaQEdit" class="rtl" style="min-height:60px">${esc(qDisp)}</textarea>
            <div class="label" style="margin-top:8px">Cleaned Passage Context (optional)</div>
            <textarea id="qaCtxEdit" class="rtl" style="min-height:110px">${esc(ctxDisp)}</textarea>
          </div>
        </details>
      </div>`;
    const ta = document.getElementById("qaRef2");
    ta.focus();
    ta.onkeydown = (e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); saveQA(item.id); } };
  } else if (state.tab === "trans") {
    state.curDefects = new Set(item.defect_tags || []);
    const initVal = item.ref2_dv || "";
    const cleanedInit = item.ref1_dv_cleaned || "";
    app.innerHTML = nav + `
      <div class="card">
        <div class="label">English Source (${esc(item.length_bucket)}) — ID: ${esc(item.id)} (${esc(item.status)})</div>
        <div class="ltr" style="margin-bottom:14px">${esc(item.source_en)}</div>
        <div class="label">Original Archival Dhivehi Reference 1 (Ref 1)</div>
        <div class="rtl" style="color:#79c0ff;margin-bottom:14px">${esc(item.ref1_dv)}</div>
        <div class="label">Archival Ref 1 Alignment Tag Bar (1-Click Flags)</div>
        <div class="pill-group" style="margin-bottom:12px">
          ${TR_DEFECTS.map(([k,lbl]) => `<div class="pill warn ${state.curDefects.has(k)?'selected':''}" onclick="toggleDefect('${k}', this)">${esc(lbl)}</div>`).join("")}
        </div>
        <div class="label">Independent Human Reference 2 (Ref 2 — blank by default, no LLM prefill)</div>
        <textarea id="trRef2" class="rtl" oninput="checkTransBadge()" placeholder="Write fresh offline Dhivehi Ref 2 here...">${esc(initVal)}</textarea>
        <div class="btn-row">
          <button onclick="copyRef1('trRef2', ${JSON.stringify(item.ref1_dv)})">Copy Ref 1 as Base</button>
          <span id="trBadge" style="font-size:13px"></span>
          <button class="primary" onclick="saveTrans('${esc(item.id)}')">${item.status === 'needs_review' ? 'Approve &amp; Next (Enter)' : 'Save &amp; Next (Enter)'}</button>
        </div>
        <details>
          <summary>Clean Archival Ref 1 (optional — strip stray numbering/typos)</summary>
          <div style="margin-top:10px">
            <textarea id="trRef1Clean" class="rtl" style="min-height:64px" placeholder="Optional cleaned Ref 1 (leaves ref1_dv_original intact)...">${esc(cleanedInit)}</textarea>
          </div>
        </details>
      </div>`;
    checkTransBadge();
    const ta = document.getElementById("trRef2");
    ta.focus();
    ta.onkeydown = (e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); saveTrans(item.id); } };
  } else {
    const cur = state.blindRatings[item.blind_id] || { pref: "", tag_a: "Valid / Adequate Generation", tag_b: "Valid / Adequate Generation" };
    window._curBlind = { ...cur, blind_id: item.blind_id };
    app.innerHTML = nav + `
      <div class="card">
        <div class="label">Task: ${esc(item.task)} | Blind ID: ${esc(item.blind_id)}</div>
        <div class="${item.task === 'qa' ? 'rtl' : 'ltr'}" style="margin-bottom:10px">${esc(item.source)}</div>
        <div class="label">Gold Reference</div>
        <div class="rtl" style="color:#79c0ff">${esc(item.gold_ref)}</div>
      </div>
      <div class="grid2">
        <div class="card">
          <div class="label">Output A (Blinded)</div>
          <div class="rtl" style="min-height:90px;margin-bottom:10px">${esc(item.output_a)}</div>
          <div class="label">Primary Taxonomy Tag (Output A)</div>
          <div class="pill-group" id="pillsA">${TAXONOMY.map((t, idx) => `<div class="pill ${cur.tag_a===t?'selected':''}" onclick="setTag('a', ${idx})">${esc(t)}</div>`).join("")}</div>
        </div>
        <div class="card">
          <div class="label">Output B (Blinded)</div>
          <div class="rtl" style="min-height:90px;margin-bottom:10px">${esc(item.output_b)}</div>
          <div class="label">Primary Taxonomy Tag (Output B)</div>
          <div class="pill-group" id="pillsB">${TAXONOMY.map((t, idx) => `<div class="pill ${cur.tag_b===t?'selected':''}" onclick="setTag('b', ${idx})">${esc(t)}</div>`).join("")}</div>
        </div>
      </div>
      <div class="card">
        <div class="label">Step 1: Pairwise Preference (Hotkeys: 1 = A Better, 2 = Tie, 3 = B Better)</div>
        <div class="pref-row">
          <button class="pref-btn ${cur.pref==='A'?'selected':''}" onclick="setPref('A')">[1] Output A is Better</button>
          <button class="pref-btn ${cur.pref==='tie'?'selected':''}" onclick="setPref('tie')">[2] Tie / Both Similar</button>
          <button class="pref-btn ${cur.pref==='B'?'selected':''}" onclick="setPref('B')">[3] Output B is Better</button>
        </div>
        <button class="primary" style="width:100%;padding:12px" onclick="saveBlind()">Save Rating &amp; Next (Enter)</button>
      </div>`;
  }
}

function move(d) { state.idx[state.tab] += d; state.msg = ""; render(); }
function copyRef1(elId, txt) { document.getElementById(elId).value = txt; if (elId==='trRef2') checkTransBadge(); }
function toggleCopula() {
  const ta = document.getElementById("qaRef2");
  let v = ta.value.trim();
  if (v.endsWith("އެވެ.")) v = v.slice(0, -5).trim();
  else if (v.endsWith("އެވެ")) v = v.slice(0, -4).trim();
  else v = v.replace(/[.، ]+$/, "") + "އެވެ.";
  ta.value = v;
}
function checkTransBadge() {
  const ta = document.getElementById("trRef2");
  const list = getFiltered("trans");
  const it = list[state.idx.trans];
  const v = ta.value.trim();
  const diff = v.length > 0 && v !== it.ref1_dv.trim();
  document.getElementById("trBadge").innerHTML = `<span class="${diff?'ok':'err'}">${diff ? 'Ref 2 != Ref 1 OK' : 'Edit to differ from Ref 1'} | ${v.length} chars / ${v?v.split(/\s+/).length:0} words</span>`;
}
async function saveQA(id) {
  const v = document.getElementById("qaRef2").value.trim();
  const r1e = document.getElementById("qaRef1Edit").value.trim();
  const qe = document.getElementById("qaQEdit").value.trim();
  const ce = document.getElementById("qaCtxEdit").value.trim();
  const res = await fetch("/api/save_qa", {
    method:"POST", headers:{"Content-Type":"application/json"},
    body: JSON.stringify({ id, ref2: v, ref1_edited: r1e, question_edited: qe, context_edited: ce, defect_tags: Array.from(state.curDefects), rater: state.rater })
  });
  const d = await res.json();
  if (!res.ok) { state.msg = `<span class="err">${esc(d.error)}</span>`; render(); return; }
  state.msg = `<span class="ok">Saved!</span>`;
  await loadAll();
}
async function saveTrans(id) {
  const v = document.getElementById("trRef2").value.trim();
  const c1 = document.getElementById("trRef1Clean").value.trim();
  const res = await fetch("/api/save_trans", {
    method:"POST", headers:{"Content-Type":"application/json"},
    body: JSON.stringify({ id, ref2_dv: v, ref1_dv_cleaned: c1, defect_tags: Array.from(state.curDefects), rater: state.rater })
  });
  const d = await res.json();
  if (!res.ok) { state.msg = `<span class="err">${esc(d.error)}</span>`; render(); return; }
  state.msg = `<span class="ok">Saved!</span>`;
  await loadAll();
}
function setPref(p) { window._curBlind.pref = p; document.querySelectorAll(".pref-btn").forEach((b,i)=>{ b.classList.toggle("selected", (i===0&&p==='A')||(i===1&&p==='tie')||(i===2&&p==='B')); }); }
function setTag(side, idx) {
  const t = TAXONOMY[idx];
  if (side === 'a') window._curBlind.tag_a = t; else window._curBlind.tag_b = t;
  const cont = document.getElementById(side === 'a' ? 'pillsA' : 'pillsB');
  cont.querySelectorAll(".pill").forEach((p, i) => p.classList.toggle("selected", i === idx));
}
async function saveBlind() {
  if (!window._curBlind.pref) { state.msg = `<span class="err">Select preference (1/2/3) first.</span>`; document.getElementById("statusMsg").innerHTML = state.msg; return; }
  const res = await fetch("/api/save_blind", { method:"POST", headers:{"Content-Type":"application/json"}, body: JSON.stringify({ ...window._curBlind, rater: state.rater }) });
  const d = await res.json();
  if (!res.ok) { state.msg = `<span class="err">${esc(d.error)}</span>`; return; }
  state.msg = `<span class="ok">Saved blind rating!</span>`;
  await loadAll();
}
document.addEventListener("keydown", (e) => {
  if (state.tab !== "blind" || e.target.tagName === "TEXTAREA") return;
  if (e.key === "1") setPref("A");
  if (e.key === "2") setPref("tie");
  if (e.key === "3") setPref("B");
  if (e.key === "Enter") { e.preventDefault(); saveBlind(); }
});
loadAll();
</script>
</body>
</html>
"""


class StudioHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_json(self, code: int, obj: Any) -> None:
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/":
            body = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if parsed.path == "/api/state":
            qs = parse_qs(parsed.query)
            rater = (qs.get("rater") or ["rater_1"])[0]
            with LOCK:
                qa = read_jsonl(QA_FILE)
                tr = read_jsonl(TRANS_FILE)
                bl = read_jsonl(BLIND_FILE)
                br_rows = read_jsonl(DATA_DIR / f"blind_ratings_{rater}.jsonl")
                br_map = {r["blind_id"]: r for r in br_rows}
            self._send_json(200, {"qa": qa, "trans": tr, "blind": bl, "blind_ratings": br_map})
            return

        self._send_json(404, {"error": "Not found"})

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length).decode("utf-8"))
        now_iso = datetime.now(timezone.utc).isoformat()

        if self.path == "/api/save_qa":
            ref2 = str(payload.get("ref2", "")).strip()
            if not ref2:
                self._send_json(400, {"error": "Ref 2 cannot be empty."})
                return
            with LOCK:
                rows = read_jsonl(QA_FILE)
                for r in rows:
                    if str(r["id"]) == str(payload.get("id")):
                        r.setdefault("ref1_original", r["ref1"])
                        r1_edit = str(payload.get("ref1_edited", "")).strip()
                        if r1_edit and r1_edit != r["ref1"].strip():
                            r["ref1"] = r1_edit
                        if ref2 == r["ref1"].strip():
                            self._send_json(400, {"error": "Ref 2 must differ from Ref 1."})
                            return
                        q_edit = str(payload.get("question_edited", "")).strip()
                        if q_edit and q_edit != r["question"].strip():
                            r["question_edited"] = q_edit
                        c_edit = str(payload.get("context_edited", "")).strip()
                        if c_edit and c_edit != r["context"].strip():
                            r["context_edited"] = c_edit
                        r["defect_tags"] = payload.get("defect_tags", [])
                        r["ref2"] = ref2
                        r["status"] = "completed_v2"
                        r["annotator"] = payload.get("rater", "rater_1")
                        r["updated_at"] = now_iso
                        break
                atomic_write_jsonl(QA_FILE, rows)
            self._send_json(200, {"ok": True})
            return

        if self.path == "/api/save_trans":
            ref2 = str(payload.get("ref2_dv", "")).strip()
            if not ref2:
                self._send_json(400, {"error": "Ref 2 cannot be empty."})
                return
            with LOCK:
                rows = read_jsonl(TRANS_FILE)
                for r in rows:
                    if str(r["id"]) == str(payload.get("id")):
                        r.setdefault("ref1_dv_original", r["ref1_dv"])
                        if ref2 == r["ref1_dv"].strip():
                            self._send_json(400, {"error": "Ref 2 must differ from Ref 1."})
                            return
                        r["ref1_dv_cleaned"] = str(payload.get("ref1_dv_cleaned", "")).strip()
                        r["defect_tags"] = payload.get("defect_tags", [])
                        r["ref2_dv"] = ref2
                        r["status"] = "completed_v2"
                        r["annotator"] = payload.get("rater", "rater_1")
                        r["updated_at"] = now_iso
                        break
                atomic_write_jsonl(TRANS_FILE, rows)
            self._send_json(200, {"ok": True})
            return

        if self.path == "/api/save_blind":
            rater = str(payload.get("rater", "rater_1"))
            bid = str(payload.get("blind_id", ""))
            br_path = DATA_DIR / f"blind_ratings_{rater}.jsonl"
            with LOCK:
                rows = read_jsonl(br_path)
                by_id = {r["blind_id"]: r for r in rows}
                by_id[bid] = {
                    "blind_id": bid,
                    "pref": payload.get("pref"),
                    "tag_a": payload.get("tag_a"),
                    "tag_b": payload.get("tag_b"),
                    "rater": rater,
                    "updated_at": now_iso,
                }
                atomic_write_jsonl(br_path, list(by_id.values()))
            self._send_json(200, {"ok": True})
            return

        self._send_json(404, {"error": "Not found"})


def main() -> None:
    server = ThreadingHTTPServer(("0.0.0.0", 7860), StudioHandler)
    print("Dhivehi-Bench Human Annotation Studio (Gold-500) running on http://0.0.0.0:7860")
    print("Open: http://localhost:7860?rater=rater_1")
    server.serve_forever()


if __name__ == "__main__":
    main()
