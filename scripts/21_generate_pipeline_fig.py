#!/usr/bin/env python3
"""
Generate publication-grade 4-stage architecture diagram (`paper_v2/fig_pipeline.pdf`)
following the `scientific-figure-making` (figures4papers) visual design system:
  - Col 1: Dual Data Streams (Archival Comprehension + Official Bilingual Records)
  - Col 2: 3-Tier Decontamination Firewall (isolating Clean Adaptation Pool from Eval)
  - Col 3: Unified Dhivehi-Bench (N=5,220) + Explicitly Fixed 1,000-Item Dual-Reference
           Subset (500 QA + 500 MT converging dashed arrows)
  - Col 4: Downstream Scientific Pipeline (Mechanistic Diagnosis, Vocabulary Adaptation,
           Open-Weights Evaluation)

Renders pure vector SVG via headless Chrome (Playwright) to vector PDF + rasterized
PNG check for visual QA.
"""
from __future__ import annotations

import subprocess
from pathlib import Path
from playwright.sync_api import sync_playwright

ROOT = Path("/Users/ubaidhullahhameed/projects/dhivehi-bench-v2")
OUT_PDF = ROOT / "paper_v2" / "fig_pipeline.pdf"
OUT_PNG = ROOT / "paper_v2" / "fig_pipeline_pdf_check.png"
CHROME_PATH = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


def build_svg() -> str:
    # 12.4 in x 4.65 in -> 1190 x 446 SVG units (96 px/in)
    return """<svg viewBox="0 0 1190 446" width="1190" height="446" xmlns="http://www.w3.org/2000/svg"
     font-family="'Helvetica Neue', Helvetica, Arial, sans-serif">
  <defs>
    <!-- Crisp arrowheads -->
    <marker id="arr-slate" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="#4B6B94"/>
    </marker>
    <marker id="arr-teal" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="#2B7A84"/>
    </marker>
    <marker id="arr-dark" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="#4B5563"/>
    </marker>
    <marker id="arr-amber" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="#B87A1E"/>
    </marker>
  </defs>

  <!-- Pure white canvas -->
  <rect x="0" y="0" width="1190" height="446" fill="#FFFFFF"/>

  <!-- ================= STAGE COLUMN HEADERS ================= -->
  <g font-size="9.5" font-weight="700" letter-spacing="0.6" fill="#4B5563">
    <rect x="14" y="10" width="290" height="22" rx="4" fill="#F3F5F8" stroke="#DCE1E8" stroke-width="0.8"/>
    <text x="159" y="24.5" text-anchor="middle">1. DUAL DATA CURATION STREAMS</text>

    <rect x="330" y="10" width="206" height="22" rx="4" fill="#FDF2F1" stroke="#E8BFBC" stroke-width="0.8"/>
    <text x="433" y="24.5" text-anchor="middle" fill="#9E2F2E">2. DECONTAMINATION FIREWALL</text>

    <rect x="562" y="10" width="278" height="22" rx="4" fill="#F3F5F8" stroke="#DCE1E8" stroke-width="0.8"/>
    <text x="701" y="24.5" text-anchor="middle">3. BENCHMARK &amp; DUAL-REF SUBSET</text>

    <rect x="868" y="10" width="308" height="22" rx="4" fill="#F3F5F8" stroke="#DCE1E8" stroke-width="0.8"/>
    <text x="1022" y="24.5" text-anchor="middle">4. DOWNSTREAM SCIENTIFIC PIPELINE</text>
  </g>

  <!-- ================= COLUMN 1: DUAL DATA STREAMS ================= -->
  <!-- Top Stream: Archival Comprehension (Slate Blue) -->
  <g>
    <rect x="14" y="42" width="290" height="202" rx="8" fill="#F5F8FC" stroke="#A6C0DF" stroke-width="1.1"/>
    <text x="26" y="58" font-size="9.2" font-weight="700" fill="#0F4D92" letter-spacing="0.3">ARCHIVAL COMPREHENSION STREAM</text>

    <!-- Node 1a: MNU Saruna -->
    <rect x="24" y="65" width="270" height="36" rx="5" fill="#FFFFFF" stroke="#B7CCE6" stroke-width="1"/>
    <!-- Book icon -->
    <g transform="translate(33, 74)" fill="none" stroke="#0F4D92" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round">
      <path d="M2 3h5a2 2 0 0 1 2 2v10a1.5 1.5 0 0 0-1.5-1.5H2z"/>
      <path d="M16 3h-5a2 2 0 0 0-2 2v10a1.5 1.5 0 0 1 1.5-1.5H16z"/>
    </g>
    <text x="58" y="80" font-size="10.2" font-weight="700" fill="#1F2937">MNU Saruna Physical Archives</text>
    <text x="58" y="93" font-size="8.8" fill="#556070">9 archival collections, offline scanned PDFs</text>

    <!-- Arrow 1a -> 1b -->
    <line x1="159" y1="101" x2="159" y2="113" stroke="#4B6B94" stroke-width="1.3" marker-end="url(#arr-slate)"/>

    <!-- Node 1b: Viyavi OCR -->
    <rect x="24" y="114" width="270" height="36" rx="5" fill="#FFFFFF" stroke="#B7CCE6" stroke-width="1"/>
    <!-- Scan icon -->
    <g transform="translate(33, 123)" fill="none" stroke="#0F4D92" stroke-width="1.4" stroke-linecap="round">
      <path d="M2 5V2h3M13 2h3v3M16 12v3h-3M5 15H2v-3"/>
      <line x1="3" y1="8.5" x2="15" y2="8.5" stroke="#3775BA"/>
    </g>
    <text x="58" y="129" font-size="10.2" font-weight="700" fill="#1F2937">Viyavi OCR &amp; Human Post-Editing</text>
    <text x="58" y="142" font-size="8.8" fill="#556070">8.0% raw CER &#8594; 1.4% post-edited CER</text>

    <!-- Arrow 1b -> 1c -->
    <line x1="159" y1="150" x2="159" y2="162" stroke="#4B6B94" stroke-width="1.3" marker-end="url(#arr-slate)"/>

    <!-- Node 1c: 3-Annotator Consensus -->
    <rect x="24" y="163" width="270" height="40" rx="5" fill="#FFFFFF" stroke="#B7CCE6" stroke-width="1"/>
    <!-- Check-circle icon -->
    <g transform="translate(33, 174)" fill="none" stroke="#0F4D92" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round">
      <circle cx="9" cy="9" r="7"/>
      <path d="M6 9.2l2 2 4.2-4.4"/>
    </g>
    <text x="58" y="179" font-size="10.1" font-weight="700" fill="#1F2937">3-Annotator Consensus &amp; API Ensemble</text>
    <text x="58" y="193" font-size="8.7" fill="#556070">100% agreement; &#8722;23.0% MCQ / &#8722;47.5% QA</text>

    <!-- Stream 1 output pills -->
    <rect x="24" y="211" width="128" height="23" rx="4" fill="#DCE9F8" stroke="#8EB3DC" stroke-width="1"/>
    <text x="88" y="226" text-anchor="middle" font-size="9.6" font-weight="700" fill="#0F4D92">2,070 MCQ</text>

    <rect x="160" y="211" width="134" height="23" rx="4" fill="#DCE9F8" stroke="#8EB3DC" stroke-width="1"/>
    <text x="227" y="226" text-anchor="middle" font-size="9.6" font-weight="700" fill="#0F4D92">1,134 Contextual QA</text>
  </g>

  <!-- Bottom Stream: Official Bilingual Records (Sage Teal) -->
  <g>
    <rect x="14" y="256" width="290" height="176" rx="8" fill="#F2F9FA" stroke="#99C8CE" stroke-width="1.1"/>
    <text x="26" y="272" font-size="9.2" font-weight="700" fill="#1E656E" letter-spacing="0.3">OFFICIAL BILINGUAL STREAM</text>

    <!-- Node 1d: Official Sources -->
    <rect x="24" y="280" width="270" height="44" rx="5" fill="#FFFFFF" stroke="#A6D0D6" stroke-width="1"/>
    <!-- Doc icon -->
    <g transform="translate(33, 293)" fill="none" stroke="#1E656E" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round">
      <path d="M4 2h7l4 4v10a1 1 0 0 1-1 1H4a1 1 0 0 1-1-1V3a1 1 0 0 1 1-1z"/>
      <path d="M11 2v4h4"/>
      <line x1="6" y1="10" x2="12" y2="10"/>
      <line x1="6" y1="13" x2="10" y2="13"/>
    </g>
    <text x="58" y="296" font-size="10.2" font-weight="700" fill="#1F2937">Official Bilingual Sources</text>
    <text x="58" y="309" font-size="8.6" fill="#556070">1,003 Presidency News &#183; 784 Prose/Speeches</text>
    <text x="58" y="319" font-size="8.6" fill="#556070">&#183; 229 Maldivian Constitution</text>

    <!-- Arrow 1d -> 1e -->
    <line x1="159" y1="324" x2="159" y2="337" stroke="#2B7A84" stroke-width="1.3" marker-end="url(#arr-teal)"/>

    <!-- Node 1e: Alignment -->
    <rect x="24" y="338" width="270" height="38" rx="5" fill="#FFFFFF" stroke="#A6D0D6" stroke-width="1"/>
    <!-- Align arrows icon -->
    <g transform="translate(33, 349)" fill="none" stroke="#1E656E" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round">
      <path d="M2 5h14M13 2l3 3-3 3"/>
      <path d="M16 12H2M5 9l-3 3 3 3"/>
    </g>
    <text x="58" y="354" font-size="10.2" font-weight="700" fill="#1F2937">Sentence / Paragraph Alignment</text>
    <text x="58" y="367" font-size="8.8" fill="#556070">1,812 sentences + 204 paragraphs (native QC)</text>

    <!-- Stream 2 output pill -->
    <rect x="24" y="388" width="270" height="32" rx="4" fill="#D8EEF0" stroke="#7EB8BF" stroke-width="1"/>
    <text x="159" y="408" text-anchor="middle" font-size="9.8" font-weight="700" fill="#154D54">2,016 Bidirectional MT (EN &#8596; DV)</text>
  </g>

  <!-- ================= COLUMN 2: 3-TIER DECONTAMINATION FIREWALL ================= -->
  <g>
    <!-- Outer vertical dashed barrier -->
    <rect x="330" y="42" width="206" height="390" rx="8" fill="#FDF6F5" stroke="#CC6F6B" stroke-width="1.5" stroke-dasharray="6,3.5"/>

    <!-- Shield icon + Header -->
    <g transform="translate(342, 52)" fill="#F9E3E1" stroke="#B64342" stroke-width="1.5" stroke-linejoin="round">
      <path d="M9 1L2 4v5.5c0 4.2 3 7.5 7 8.8 4-1.3 7-4.6 7-8.8V4L9 1z"/>
      <path d="M6.2 9.2l2 2 3.8-4.2" fill="none" stroke="#B64342" stroke-width="1.5" stroke-linecap="round"/>
    </g>
    <text x="366" y="61" font-size="10.2" font-weight="700" fill="#8C2A29">3-Tier Decontamination</text>
    <text x="366" y="73" font-size="9.2" font-weight="600" fill="#A64240">Firewall &amp; Exposure Audit</text>

    <!-- Clean Adaptation Pool Sub-Card (Isolated Training Data) -->
    <rect x="342" y="84" width="182" height="122" rx="6" fill="#FFFFFF" stroke="#D9A7A4" stroke-width="1"/>
    <rect x="342" y="84" width="182" height="22" rx="6" fill="#F4F6F9" stroke="none"/>
    <text x="433" y="99" text-anchor="middle" font-size="9.3" font-weight="700" fill="#1F2937">Clean Adaptation Pool</text>
    <line x1="342" y1="106" x2="524" y2="106" stroke="#E5E7EB" stroke-width="0.9"/>

    <text x="352" y="123" font-size="9.1" font-weight="700" fill="#1F2937">85,417 <tspan font-weight="400" fill="#4B5563">monolingual docs</tspan></text>
    <text x="360" y="135" font-size="8.4" fill="#6B7280">(12.07M words, Stratum A+B)</text>

    <text x="352" y="154" font-size="9.1" font-weight="700" fill="#1F2937">40,000 <tspan font-weight="400" fill="#4B5563">Dhivehi-Adapt-Mix</tspan></text>
    <text x="360" y="166" font-size="8.4" fill="#6B7280">(bilingual SFT instruction mix)</text>

    <rect x="352" y="176" width="162" height="21" rx="3.5" fill="#FDECEB" stroke="#E2A4A0" stroke-width="0.9"/>
    <text x="433" y="190" text-anchor="middle" font-size="8.6" font-weight="700" fill="#9E2F2E">10,233 overlapping purged</text>

    <!-- Hard Firewall Divider -->
    <line x1="340" y1="222" x2="526" y2="222" stroke="#B64342" stroke-width="1.3" stroke-dasharray="3,2.5"/>
    <rect x="355" y="213" width="156" height="17" rx="8.5" fill="#B64342"/>
    <text x="433" y="224.5" text-anchor="middle" font-size="8" font-weight="700" fill="#FFFFFF" letter-spacing="0.4">ZERO BENCHMARK LEAKAGE</text>

    <!-- Firewall Verification Badges -->
    <rect x="342" y="242" width="182" height="178" rx="6" fill="#FFFFFF" stroke="#D9A7A4" stroke-width="1"/>
    <text x="433" y="260" text-anchor="middle" font-size="9.3" font-weight="700" fill="#8C2A29">Verification Gates &amp; Audits</text>

    <!-- Badge 1 -->
    <rect x="352" y="270" width="162" height="32" rx="4" fill="#FDF6F5" stroke="#E4B3AF" stroke-width="0.9"/>
    <text x="433" y="284" text-anchor="middle" font-size="8.9" font-weight="700" fill="#1F2937">Exact Hash + MinHash</text>
    <text x="433" y="296" text-anchor="middle" font-size="8.3" fill="#556070">+ 13-gram &amp; chrF &gt; 70 filter</text>

    <!-- Badge 2 -->
    <rect x="352" y="310" width="162" height="30" rx="4" fill="#FDF6F5" stroke="#E4B3AF" stroke-width="0.9"/>
    <text x="433" y="324" text-anchor="middle" font-size="8.9" font-weight="700" fill="#1F2937">Min-20% Log-Prob Audit</text>
    <text x="433" y="335" text-anchor="middle" font-size="8.2" fill="#556070">Const. vs. offline Saruna scans</text>

    <!-- Badge 3 -->
    <rect x="352" y="348" width="162" height="30" rx="4" fill="#FDF6F5" stroke="#E4B3AF" stroke-width="0.9"/>
    <text x="433" y="362" text-anchor="middle" font-size="8.9" font-weight="700" fill="#1F2937">infini-gram Open-Crawl</text>
    <text x="433" y="373" text-anchor="middle" font-size="8.2" fill="#556070">0.67% hit rate (1 / 150 passages)</text>

    <text x="433" y="398" text-anchor="middle" font-size="8.2" font-style="italic" fill="#6B7280">Strictly isolates adaptation corpora</text>
    <text x="433" y="409" text-anchor="middle" font-size="8.2" font-style="italic" fill="#6B7280">from all 5,220 evaluation items</text>
  </g>

  <!-- ================= COLUMN 3: UNIFIED DHIVEHI-BENCH & DUAL-REF SUBSET ================= -->
  <!-- Main Benchmark Card -->
  <g>
    <rect x="562" y="42" width="278" height="148" rx="8" fill="#F7F9FC" stroke="#8FA8C8" stroke-width="1.4"/>
    <rect x="562" y="42" width="278" height="34" rx="8" fill="#0F4D92"/>
    <rect x="562" y="64" width="278" height="12" fill="#0F4D92"/>
    <text x="701" y="59" text-anchor="middle" font-size="11.5" font-weight="700" fill="#FFFFFF">DHIVEHI-BENCH</text>
    <text x="701" y="71.5" text-anchor="middle" font-size="8.8" fill="#DCE9F8">N = 5,220 Items  |  280,091 Words</text>

    <text x="701" y="96" text-anchor="middle" font-size="8.6" fill="#4B5563">Exact 25.0% A&#8211;D balance &#183; Extractive spans &#183; EN&#8596;DV</text>

    <!-- Three clean mini-pills sitting cleanly at bottom of card (zero arrow crossing) -->
    <rect x="574" y="112" width="76" height="58" rx="5" fill="#E3EEF9" stroke="#8EB3DC" stroke-width="1"/>
    <text x="612" y="137" text-anchor="middle" font-size="11.5" font-weight="700" fill="#0F4D92">2,070</text>
    <text x="612" y="153" text-anchor="middle" font-size="8.9" font-weight="600" fill="#2A5685">MCQ</text>

    <rect x="660" y="112" width="80" height="58" rx="5" fill="#E3EEF9" stroke="#8EB3DC" stroke-width="1.2"/>
    <text x="700" y="137" text-anchor="middle" font-size="11.5" font-weight="700" fill="#0F4D92">1,134</text>
    <text x="700" y="153" text-anchor="middle" font-size="8.9" font-weight="600" fill="#2A5685">Context QA</text>

    <rect x="750" y="112" width="78" height="58" rx="5" fill="#DCF0F2" stroke="#7EB8BF" stroke-width="1.2"/>
    <text x="789" y="137" text-anchor="middle" font-size="11.5" font-weight="700" fill="#154D54">2,016</text>
    <text x="789" y="153" text-anchor="middle" font-size="8.9" font-weight="600" fill="#1E656E">Bidir. MT</text>
  </g>

  <!-- Converging Dashed Arrows (500 QA + 500 MT -> 1,000-Item Dual-Reference Subset) -->
  <g>
    <!-- Arrow from 1,134 Context QA (x=700, y=170) down-left to Dual-Ref (x=658, y=248) -->
    <path d="M 700 170 L 700 198 C 700 218, 658 214, 658 248" fill="none" stroke="#3775BA" stroke-width="1.8" stroke-dasharray="4.5,3" marker-end="url(#arr-slate)"/>
    <rect x="626" y="206" width="58" height="19" rx="9.5" fill="#E3EEF9" stroke="#3775BA" stroke-width="1"/>
    <text x="655" y="218.5" text-anchor="middle" font-size="9" font-weight="700" fill="#0F4D92">500 QA</text>

    <!-- Arrow from 2,016 Bidir. MT (x=789, y=170) down-left to Dual-Ref (x=744, y=248) -->
    <path d="M 789 170 L 789 198 C 789 218, 744 214, 744 248" fill="none" stroke="#2B7A84" stroke-width="1.8" stroke-dasharray="4.5,3" marker-end="url(#arr-teal)"/>
    <rect x="738" y="206" width="58" height="19" rx="9.5" fill="#DCF0F2" stroke="#2B7A84" stroke-width="1"/>
    <text x="767" y="218.5" text-anchor="middle" font-size="9" font-weight="700" fill="#154D54">500 MT</text>
  </g>

  <!-- Highlighted Dual-Reference Callout Card -->
  <g>
    <rect x="562" y="252" width="278" height="180" rx="8" fill="#FEF9EE" stroke="#D19A3C" stroke-width="1.6"/>
    <rect x="562" y="252" width="278" height="28" rx="8" fill="#F8E7C2"/>
    <rect x="562" y="270" width="278" height="10" fill="#F8E7C2"/>
    <text x="701" y="270" text-anchor="middle" font-size="10.3" font-weight="700" fill="#784B0A">1,000-Item Dual-Reference Subset</text>

    <!-- Explicit 500 QA + 500 MT = 1,000 visual pill equation -->
    <rect x="578" y="290" width="70" height="22" rx="4" fill="#E3EEF9" stroke="#8EB3DC" stroke-width="1"/>
    <text x="613" y="304.5" text-anchor="middle" font-size="9.2" font-weight="700" fill="#0F4D92">500 QA</text>

    <text x="659" y="305" text-anchor="middle" font-size="11" font-weight="700" fill="#784B0A">+</text>

    <rect x="670" y="290" width="70" height="22" rx="4" fill="#DCF0F2" stroke="#7EB8BF" stroke-width="1"/>
    <text x="705" y="304.5" text-anchor="middle" font-size="9.2" font-weight="700" fill="#154D54">500 MT</text>

    <text x="751" y="305" text-anchor="middle" font-size="11" font-weight="700" fill="#784B0A">=</text>

    <rect x="762" y="290" width="62" height="22" rx="4" fill="#B87A1E"/>
    <text x="793" y="304.5" text-anchor="middle" font-size="9.2" font-weight="700" fill="#FFFFFF">1,000</text>

    <!-- Details -->
    <g font-size="9" fill="#374151">
      <circle cx="578" cy="333" r="2.3" fill="#B87A1E"/>
      <text x="586" y="336.5"><tspan font-weight="700" fill="#1F2937">Fresh Nov 2026 Offline Human Ref 2</tspan></text>
      <text x="586" y="348.5" font-size="8.3" fill="#6B7280">Zero web exposure; blocks memorized Ref 1 strings</text>

      <circle cx="578" cy="368" r="2.3" fill="#B87A1E"/>
      <text x="586" y="371.5"><tspan font-weight="700" fill="#1F2937">Dhivehi-NormF1</tspan> (morpheme-normalized QA)</text>

      <circle cx="578" cy="390" r="2.3" fill="#B87A1E"/>
      <text x="586" y="393.5"><tspan font-weight="700" fill="#1F2937">Harmonized chrF++</tspan> &amp; paired bootstrap CIs</text>

      <circle cx="578" cy="412" r="2.3" fill="#B87A1E"/>
      <text x="586" y="415.5">Inter-reference agreement: <tspan font-weight="600">80.01 NF1 / 49.16 chrF++</tspan></text>
    </g>
  </g>

  <!-- ================= COLUMN 4: DOWNSTREAM SCIENTIFIC PIPELINE ================= -->
  <!-- Card A: Mechanistic Diagnosis (Muted Violet) -->
  <g>
    <rect x="868" y="42" width="308" height="118" rx="8" fill="#F8F3FA" stroke="#B696C4" stroke-width="1.2"/>
    <!-- Layers icon -->
    <g transform="translate(880, 54)" fill="none" stroke="#6E3F82" stroke-width="1.4" stroke-linejoin="round">
      <polygon points="9,1 17,5 9,9 1,5"/>
      <polyline points="1,9 9,13 17,9"/>
      <polyline points="1,13 9,17 17,13"/>
    </g>
    <text x="905" y="63" font-size="10.6" font-weight="700" fill="#532C63">A. Mechanistic Diagnosis</text>
    <text x="905" y="76" font-size="8.7" font-weight="600" fill="#7D588C">Qwen2.5-3B &amp; Llama-3.1-8B (4-Pillar Probing)</text>

    <g font-size="8.9" fill="#374151">
      <text x="880" y="96">&#8226; Logit-lens byte fragmentation &amp; decoding stall</text>
      <text x="880" y="111">&#8226; Early-layer attention entropy collapse (L8&#8211;13)</text>
      <text x="880" y="126">&#8226; Cosine anisotropy &amp; cross-lingual CKA alignment</text>
      <text x="880" y="144" font-size="8.4" font-weight="600" fill="#6E3F82">Explains Regime I (byte) vs. Regime II (char) failure</text>
    </g>
  </g>

  <!-- Card B: Vocabulary Adaptation (Accent Teal) -->
  <g>
    <rect x="868" y="176" width="308" height="120" rx="8" fill="#EFF8F9" stroke="#69ADB5" stroke-width="1.3"/>
    <!-- Tokenizer pills icon -->
    <g transform="translate(880, 189)" fill="none" stroke="#1E656E" stroke-width="1.3">
      <rect x="1" y="2" width="7" height="6" rx="1.5" fill="#D5ECEF"/>
      <rect x="10" y="2" width="7" height="6" rx="1.5" fill="#DDF3DE"/>
      <rect x="1" y="10" width="16" height="6" rx="1.5" fill="#D5ECEF"/>
    </g>
    <text x="905" y="197" font-size="10.6" font-weight="700" fill="#154D54">B. Vocabulary Adaptation</text>
    <text x="905" y="210" font-size="8.7" font-weight="600" fill="#2B7A84">Thaana-GraphemeBPE (+8k) + FOCUS + SFT</text>

    <g font-size="8.9" fill="#374151">
      <text x="880" y="230">&#8226; Training-time PUA ligature binding &#8594; NFC UTF-8</text>
      <text x="880" y="245">&#8226; 2-stage QLoRA + bilingual SFT (40k Adapt-Mix)</text>
      <rect x="880" y="258" width="284" height="25" rx="4" fill="#D8EEF0" stroke="#7EB8BF" stroke-width="0.9"/>
      <text x="1022" y="274" text-anchor="middle" font-size="9.1" font-weight="700" fill="#154D54">17.19&#215; &#8594; 1.90&#215; fertility  &#183;  0% induced orphans</text>
    </g>
  </g>

  <!-- Card C: Open-Weights Evaluation (Anchor Blue) -->
  <g>
    <rect x="868" y="312" width="308" height="120" rx="8" fill="#F2F6FC" stroke="#85A9D6" stroke-width="1.2"/>
    <!-- Bar chart icon -->
    <g transform="translate(880, 324)" fill="#0F4D92">
      <rect x="1" y="9" width="4" height="7" rx="0.8"/>
      <rect x="7" y="4" width="4" height="12" rx="0.8"/>
      <rect x="13" y="1" width="4" height="15" rx="0.8"/>
    </g>
    <text x="905" y="333" font-size="10.6" font-weight="700" fill="#0F4D92">C. Open-Weights Evaluation</text>
    <text x="905" y="346" font-size="8.7" font-weight="600" fill="#3775BA">18 Evaluated QA &amp; MT Configs (2B&#8211;72B)</text>

    <g font-size="8.9" fill="#374151">
      <text x="880" y="366">&#8226; Adapted 2B&#8211;3B beats 27B&#8211;72B on EN&#8594;DV</text>
      <text x="880" y="381">&#8226; 6-class error taxonomy across 12,564 outputs</text>
      <text x="880" y="396">&#8226; Blind native human evaluation &amp; reliability audit</text>
      <text x="880" y="415" font-size="8.4" font-weight="600" fill="#0F4D92">Holm-Bonferroni paired bootstrap (<tspan font-style="italic">p</tspan><tspan dy="2" font-size="6.8">adj</tspan><tspan dy="-2"> = 0.018)</tspan></text>
    </g>
  </g>

  <!-- ================= INTER-COLUMN CONNECTORS ================= -->
  <!-- Col 1 -> Col 2 (Streams enter Firewall) -->
  <path d="M 304 145 L 328 145" fill="none" stroke="#4B6B94" stroke-width="1.6" marker-end="url(#arr-slate)"/>
  <path d="M 304 344 L 328 344" fill="none" stroke="#2B7A84" stroke-width="1.6" marker-end="url(#arr-teal)"/>

  <!-- Col 2 -> Col 3 (Firewall releases verified items into Dhivehi-Bench) -->
  <path d="M 536 116 L 560 116" fill="none" stroke="#4B5563" stroke-width="1.6" marker-end="url(#arr-dark)"/>
  <path d="M 536 340 L 560 340" fill="none" stroke="#B87A1E" stroke-width="1.5" stroke-dasharray="4,3" marker-end="url(#arr-amber)"/>

  <!-- Col 3 -> Col 4 (Unified Benchmark & Dual-Ref feed all 3 scientific cards via clean bus) -->
  <line x1="840" y1="116" x2="854" y2="116" stroke="#4B5563" stroke-width="1.5"/>
  <line x1="840" y1="342" x2="854" y2="342" stroke="#B87A1E" stroke-width="1.5"/>
  <!-- Vertical bus at x=854 -->
  <line x1="854" y1="101" x2="854" y2="372" stroke="#4B5563" stroke-width="1.5"/>
  <!-- Taps into Cards A, B, C -->
  <line x1="854" y1="101" x2="866" y2="101" stroke="#4B5563" stroke-width="1.5" marker-end="url(#arr-dark)"/>
  <line x1="854" y1="236" x2="866" y2="236" stroke="#2B7A84" stroke-width="1.5" marker-end="url(#arr-teal)"/>
  <line x1="854" y1="372" x2="866" y2="372" stroke="#4B6B94" stroke-width="1.5" marker-end="url(#arr-slate)"/>
</svg>"""


def main():
    svg = build_svg()
    html_str = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8"/>
<style>
  @page {{ size: 12.4in 4.65in; margin: 0; }}
  * {{ margin: 0; padding: 0; box-sizing: border-box; }}
  html, body {{ width: 12.4in; height: 4.65in; background: #FFFFFF; overflow: hidden; }}
  svg {{ display: block; width: 100%; height: 100%; }}
</style>
</head>
<body>{svg}</body>
</html>"""

    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=CHROME_PATH)
        page = browser.new_page(viewport={"width": 1190, "height": 446})
        page.set_content(html_str, wait_until="networkidle")
        page.pdf(
            path=str(OUT_PDF),
            width="12.4in",
            height="4.65in",
            page_ranges="1",
            print_background=True,
            margin={"top": "0", "right": "0", "bottom": "0", "left": "0"},
        )
        browser.close()

    subprocess.run(
        ["sips", "-s", "format", "png", "-Z", "3000", str(OUT_PDF), "--out", str(OUT_PNG)],
        check=True,
        capture_output=True,
    )
    print(f"Wrote vector PDF: {OUT_PDF} ({OUT_PDF.stat().st_size:,} bytes)")
    print(f"Wrote PDF-rasterized check PNG: {OUT_PNG} ({OUT_PNG.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
