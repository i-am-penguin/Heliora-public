"""Self-contained HTML & Markdown report renderers for Heliora full simulation suite."""
from __future__ import annotations

import html
import json
from typing import Any


def render_batch_markdown(report: dict[str, Any]) -> str:
  lines: list[str] = []
  meta = report["meta"]
  s = report["summary"]
  bt = chr(96)
  pass_rate = (100.0 * s["passed"] / s["total"]) if s["total"] else 0.0
  lines.append(f"# Heliora Full Simulation Report — {bt}{meta['branch']}{bt}")
  lines.append("")
  lines.append(f"- **Timestamp**: {meta['timestamp']}")
  lines.append(f"- **Commit**: {bt}{meta['git']['commit']}{bt} — {meta['git']['subject']}")
  lines.append(f"- **Backend**: {bt}{meta['backend']}{bt} (fidelity: {meta['fidelity']})")
  lines.append(f"- **2026 Model Y Juniper AWD EPS FW Recognized**: {bt}{meta['juniper_fw_recognized']}{bt}")
  feat_str = ", ".join(meta["detected_features"]) if meta["detected_features"] else "None (stock baseline)"
  lines.append(f"- **Detected Branch Features**: {feat_str}")
  lines.append(f"- **CameraOffset**: {bt}{meta['camera_offset_supported']}{bt} | **Lateral Buffer**: {bt}{meta['lateral_buffer_active']}{bt}")
  lines.append(
    f"- **Summary**: **{s['passed']} PASS ({pass_rate:.1f}%)**, **{s['warned']} WARN**, **{s['failed']} FAIL** "
    f"/ {s['total']} scenarios (runtime: {meta['runtime_s']:.2f} s)"
  )
  lines.append("")
  lines.append("## Category Breakdown")
  lines.append("")
  lines.append("| Category | Total | PASS | WARN | FAIL | Pass Rate | Mean Lat RMS (m) | Max Lat Dev (m) | Lane Dep. | Collisions |")
  lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
  for cat, cs in sorted(report.get("by_category", {}).items()):
    rate = (100.0 * cs["passed"] / cs["total"]) if cs["total"] else 0.0
    lines.append(
      f"| {bt}{cat}{bt} | {cs['total']} | {cs['passed']} | {cs['warned']} | {cs['failed']} | "
      f"{rate:.1f}% | {cs['mean_lat_rms_m']:.3f} | {cs['worst_lat_max_m']:.3f} | {cs['lane_departures']} | {cs['collisions']} |"
    )
  lines.append("")

  failures = [r for r in report["results"] if r["status"] != "PASS"]
  lines.append(f"## Non-Passing Scenarios ({len(failures)} total, showing up to 50)")
  lines.append("")
  if not failures:
    lines.append("All scenarios passed.")
  else:
    lines.append("| Scenario | Category | Speed (km/h) | Lat RMS (m) | Lat Max (m) | Lane Dep. | Min Gap (m) | Status | Notes |")
    lines.append("|---|---|---:|---:|---:|---:|---:|:---:|---|")
    for r in failures[:50]:
      gap_str = f"{r['min_gap_m']:.2f}" if r.get("min_gap_m") is not None else "—"
      lines.append(
        f"| {bt}{r['scenario']}{bt} | {bt}{r.get('category', 'core')}{bt} | {r['v_cruise_kph']:.0f} | "
        f"{r['lat_dev_rms_m']:.3f} | {r['lat_dev_max_m']:.3f} | {r['lane_departures']} | {gap_str} | **{r['status']}** | {r['notes']} |"
      )
  lines.append("")
  return "\n".join(lines)


def render_batch_html(report: dict[str, Any]) -> str:
  meta = report["meta"]
  s = report["summary"]
  total = max(1, s["total"])
  pass_pct = 100.0 * s["passed"] / total
  warn_pct = 100.0 * s["warned"] / total
  fail_pct = 100.0 * s["failed"] / total

  cat_rows = []
  for cat, cs in sorted(report.get("by_category", {}).items()):
    ct = max(1, cs["total"])
    p_w = 100.0 * cs["passed"] / ct
    w_w = 100.0 * cs["warned"] / ct
    f_w = 100.0 * cs["failed"] / ct
    cat_rows.append(
      f"<tr><td><code>{html.escape(cat)}</code></td>"
      f"<td>{cs['total']}</td><td class='ok'>{cs['passed']}</td><td class='warn'>{cs['warned']}</td><td class='fail'>{cs['failed']}</td>"
      f"<td><div class='bar'><span class='b-ok' style='width:{p_w:.1f}%'></span>"
      f"<span class='b-warn' style='width:{w_w:.1f}%'></span><span class='b-fail' style='width:{f_w:.1f}%'></span></div></td>"
      f"<td>{cs['mean_lat_rms_m']:.3f}</td><td>{cs['worst_lat_max_m']:.3f}</td><td>{cs['lane_departures']}</td><td>{cs['collisions']}</td></tr>"
    )

  compact_results = [
    {
      "s": r["scenario"],
      "c": r.get("category", "core_suite"),
      "v": r["v_cruise_kph"],
      "rms": r["lat_dev_rms_m"],
      "mx": r["lat_dev_max_m"],
      "ld": r["lane_departures"],
      "gap": r.get("min_gap_m"),
      "buf": r.get("max_lateral_buffer_m", 0.0),
      "st": r["status"],
      "n": r["notes"],
    }
    for r in report["results"]
  ]
  results_json = json.dumps(compact_results)

  return (
    "<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\"/>"
    f"<title>Heliora Sim Report — {html.escape(meta['branch'])}</title>"
    "<style>"
    "body{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;margin:24px;background:#0f172a;color:#e2e8f0;}"
    "h1,h2{color:#f8fafc;} code{background:#1e293b;padding:2px 6px;border-radius:4px;color:#38bdf8;}"
    ".grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin:16px 0;}"
    ".card{background:#1e293b;border:1px solid #334155;border-radius:10px;padding:14px;}"
    ".card .lbl{font-size:12px;color:#94a3b8;text-transform:uppercase;} .card .val{font-size:26px;font-weight:700;margin-top:4px;}"
    ".ok{color:#4ade80;} .warn{color:#facc15;} .fail{color:#f87171;}"
    "table{width:100%;border-collapse:collapse;margin:12px 0 24px;background:#1e293b;border-radius:8px;overflow:hidden;font-size:13px;}"
    "th,td{padding:8px 10px;border-bottom:1px solid #334155;text-align:left;} th{background:#0b1220;color:#94a3b8;font-weight:600;}"
    ".bar{display:flex;height:10px;width:140px;background:#334155;border-radius:5px;overflow:hidden;}"
    ".b-ok{background:#22c55e;} .b-warn{background:#eab308;} .b-fail{background:#ef4444;}"
    ".controls{display:flex;gap:10px;margin:12px 0;flex-wrap:wrap;}"
    "input,select{background:#1e293b;color:#f8fafc;border:1px solid #475569;border-radius:6px;padding:6px 10px;}"
    ".pill{display:inline-block;padding:2px 8px;border-radius:999px;font-weight:700;font-size:11px;}"
    ".p-PASS{background:#14532d;color:#86efac;} .p-WARN{background:#713f12;color:#fde047;} .p-FAIL{background:#7f1d1d;color:#fca5a5;}"
    "</style></head><body>"
    f"<h1>Heliora Full Simulation Report — <code>{html.escape(meta['branch'])}</code></h1>"
    f"<p>Commit <code>{html.escape(meta['git']['commit'])}</code> — {html.escape(meta['git']['subject'])} | "
    f"Backend: <code>{html.escape(meta['backend'])}</code> | Runtime: <b>{meta['runtime_s']:.2f}s</b> | {html.escape(meta['timestamp'])}</p>"
    "<div class=\"grid\">"
    f"<div class=\"card\"><div class=\"lbl\">Total Scenarios</div><div class=\"val\">{s['total']}</div></div>"
    f"<div class=\"card\"><div class=\"lbl\">PASS</div><div class=\"val ok\">{s['passed']} ({pass_pct:.1f}%)</div></div>"
    f"<div class=\"card\"><div class=\"lbl\">WARN</div><div class=\"val warn\">{s['warned']} ({warn_pct:.1f}%)</div></div>"
    f"<div class=\"card\"><div class=\"lbl\">FAIL</div><div class=\"val fail\">{s['failed']} ({fail_pct:.1f}%)</div></div>"
    f"<div class=\"card\"><div class=\"lbl\">CameraOffset</div><div class=\"val\">{meta['camera_offset_supported']}</div></div>"
    f"<div class=\"card\"><div class=\"lbl\">Lateral Buffer</div><div class=\"val\">{meta['lateral_buffer_active']}</div></div>"
    "</div><h2>Category Breakdown</h2><table><thead><tr><th>Category</th><th>Total</th><th>PASS</th><th>WARN</th><th>FAIL</th><th>Distribution</th><th>Mean Lat RMS</th><th>Worst Lat Max</th><th>Lane Dep.</th><th>Collisions</th></tr></thead>"
    f"<tbody>{''.join(cat_rows)}</tbody></table>"
    "<h2>Scenarios (Interactive Filter)</h2><div class=\"controls\">"
    "<input id=\"q\" type=\"text\" placeholder=\"Search scenario / notes...\" oninput=\"render()\"/>"
    "<select id=\"st\" onchange=\"render()\"><option value=\"ALL\">All statuses</option><option value=\"FAIL\">FAIL only</option><option value=\"WARN\">WARN only</option><option value=\"PASS\">PASS only</option></select>"
    "<select id=\"cat\" onchange=\"render()\"><option value=\"ALL\">All categories</option></select>"
    "<span id=\"shown\" style=\"align-self:center;color:#94a3b8;font-size:13px;\"></span></div>"
    "<table><thead><tr><th>Scenario</th><th>Category</th><th>Speed</th><th>Lat RMS</th><th>Lat Max</th><th>Lane Dep</th><th>Min Gap</th><th>Lat Buf</th><th>Status</th><th>Notes</th></tr></thead><tbody id=\"rows\"></tbody></table>"
    f"<script>const DATA={results_json};"
    "const catSel=document.getElementById('cat');"
    "[...new Set(DATA.map(d=>d.c))].sort().forEach(c=>{const o=document.createElement('option');o.value=c;o.textContent=c;catSel.appendChild(o);});"
    "function esc(s){return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;');}"
    "function render(){const q=document.getElementById('q').value.toLowerCase();const st=document.getElementById('st').value;const cat=catSel.value;"
    "const f=DATA.filter(d=>(st==='ALL'||d.st===st)&&(cat==='ALL'||d.c===cat)&&(!q||d.s.toLowerCase().includes(q)||d.n.toLowerCase().includes(q)));"
    "document.getElementById('shown').textContent='Showing '+Math.min(f.length,250)+' of '+f.length+' matched ('+DATA.length+' total)';"
    "document.getElementById('rows').innerHTML=f.slice(0,250).map(d=>'<tr><td><code>'+esc(d.s)+'</code></td><td><code>'+esc(d.c)+'</code></td><td>'+d.v+'</td><td>'+d.rms.toFixed(3)+'</td><td>'+d.mx.toFixed(3)+'</td><td>'+d.ld+'</td><td>'+(d.gap===null?'—':d.gap.toFixed(2))+'</td><td>'+d.buf.toFixed(2)+'</td><td><span class=\"pill p-'+d.st+'\">'+d.st+'</span></td><td>'+esc(d.n)+'</td></tr>').join('');}"
    "render();</script></body></html>"
  )


def render_comparison_markdown(base: dict[str, Any], cand: dict[str, Any]) -> str:
  bt = chr(96)
  b_name = base["meta"]["branch"]
  c_name = cand["meta"]["branch"]
  bs = base["summary"]
  cs = cand["summary"]
  lines = [
    f"# Heliora Branch Comparison — {bt}{b_name}{bt} vs {bt}{c_name}{bt}",
    "",
    f"| Metric | {bt}{b_name}{bt} | {bt}{c_name}{bt} | Delta |",
    "|---|---:|---:|---:|",
    f"| Total Scenarios | {bs['total']} | {cs['total']} | {cs['total'] - bs['total']:+d} |",
    f"| PASS | {bs['passed']} ({100*bs['passed']/max(1,bs['total']):.1f}%) | {cs['passed']} ({100*cs['passed']/max(1,cs['total']):.1f}%) | {cs['passed'] - bs['passed']:+d} |",
    f"| WARN | {bs['warned']} | {cs['warned']} | {cs['warned'] - bs['warned']:+d} |",
    f"| FAIL | {bs['failed']} | {cs['failed']} | {cs['failed'] - bs['failed']:+d} |",
    "",
    "## Category Comparison",
    "",
    f"| Category | {bt}{b_name}{bt} PASS | {bt}{c_name}{bt} PASS | PASS Delta | {bt}{b_name}{bt} Mean Lat RMS | {bt}{c_name}{bt} Mean Lat RMS |",
    "|---|---:|---:|---:|---:|---:|",
  ]
  all_cats = sorted(set(base.get("by_category", {}).keys()) | set(cand.get("by_category", {}).keys()))
  for cat in all_cats:
    bc = base.get("by_category", {}).get(cat, {"passed": 0, "total": 0, "mean_lat_rms_m": 0.0})
    cc = cand.get("by_category", {}).get(cat, {"passed": 0, "total": 0, "mean_lat_rms_m": 0.0})
    lines.append(
      f"| {bt}{cat}{bt} | {bc['passed']}/{bc['total']} | {cc['passed']}/{cc['total']} | "
      f"{cc['passed'] - bc['passed']:+d} | {bc['mean_lat_rms_m']:.3f} m | {cc['mean_lat_rms_m']:.3f} m |"
    )

  b_map = {r["scenario"]: r for r in base["results"]}
  c_map = {r["scenario"]: r for r in cand["results"]}
  rank = {"FAIL": 0, "WARN": 1, "PASS": 2}
  improved = []
  regressed = []
  for sid, cr in c_map.items():
    br = b_map.get(sid)
    if br is None:
      continue
    if rank[cr["status"]] > rank[br["status"]]:
      improved.append((sid, br, cr))
    elif rank[cr["status"]] < rank[br["status"]]:
      regressed.append((sid, br, cr))

  lines.append("")
  lines.append(f"## Scenario Status Transitions: **{len(improved)} improved**, **{len(regressed)} regressed**")
  lines.append("")
  if regressed:
    lines.append("### Regressions (showing up to 25)")
    for sid, br, cr in regressed[:25]:
      lines.append(f"- {bt}{sid}{bt}: {br['status']} -> **{cr['status']}** (lat_max {br['lat_dev_max_m']:.3f} -> {cr['lat_dev_max_m']:.3f} m; {cr['notes']})")
    lines.append("")
  if improved:
    lines.append("### Improvements (showing up to 25)")
    for sid, br, cr in improved[:25]:
      lines.append(f"- {bt}{sid}{bt}: {br['status']} -> **{cr['status']}** (lat_max {br['lat_dev_max_m']:.3f} -> {cr['lat_dev_max_m']:.3f} m; buf={cr.get('max_lateral_buffer_m', 0):.2f} m)")
    lines.append("")
  return "\n".join(lines)
