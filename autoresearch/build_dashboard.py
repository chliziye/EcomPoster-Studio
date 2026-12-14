"""Build EcomGenRender-AutoResearch Interactive Visual Evolution Dashboard HTML."""

from __future__ import annotations

import argparse
import csv
import html
import json
from pathlib import Path
from typing import Any, Dict, List


def _read_tsv(tsv_path: Path) -> List[Dict[str, str]]:
    if not tsv_path.exists():
        return []
    with tsv_path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def _svg_trajectory(rows: List[Dict[str, str]]) -> str:
    if not rows:
        return "<div class='meta'>暂无迭代数据</div>"
    w, h, pad_l, pad_r, pad_t, pad_b = 760, 210, 52, 52, 24, 34
    scores = [float(r["research_score"]) for r in rows]
    lats = [float(r["mean_latency_s"]) for r in rows]
    s_min, s_max = min(scores) - 3.0, max(scores) + 4.0
    l_min, l_max = max(0.0, min(lats) - 10.0), max(lats) + 12.0
    n = len(rows)

    def _x(i: int) -> float:
        return pad_l + (0.5 if n == 1 else i / float(n - 1)) * (w - pad_l - pad_r)

    def _ys(v: float) -> float:
        return h - pad_b - ((v - s_min) / max(1e-3, s_max - s_min)) * (h - pad_t - pad_b)

    def _yl(v: float) -> float:
        return h - pad_b - ((v - l_min) / max(1e-3, l_max - l_min)) * (h - pad_t - pad_b)

    pts_s = " ".join(f"{_x(i):.1f},{_ys(v):.1f}" for i, v in enumerate(scores))
    pts_l = " ".join(f"{_x(i):.1f},{_yl(v):.1f}" for i, v in enumerate(lats))

    circles = []
    for i, r in enumerate(rows):
        x, ys, yl = _x(i), _ys(scores[i]), _yl(lats[i])
        st = r["status"]
        col = "#4ade80" if st == "KEEP" else ("#f87171" if st == "DISCARD" else "#38bdf8")
        circles.append(
            f"<circle cx='{x:.1f}' cy='{ys:.1f}' r='6' fill='{col}' stroke='#0b1222' stroke-width='2'/>"
            f"<text x='{x:.1f}' y='{ys-11:.1f}' fill='#f8fafc' font-size='11' font-weight='700' text-anchor='middle'>{scores[i]:.2f}</text>"
            f"<circle cx='{x:.1f}' cy='{yl:.1f}' r='4.5' fill='#fbbf24' stroke='#0b1222' stroke-width='1.5'/>"
            f"<text x='{x:.1f}' y='{yl+16:.1f}' fill='#fbbf24' font-size='10.5' text-anchor='middle'>{lats[i]:.1f}s</text>"
            f"<text x='{x:.1f}' y='{h-10}' fill='#94a3b8' font-size='11' text-anchor='middle'>{html.escape(r['iter_id'])}</text>"
        )

    return (
        f"<svg viewBox='0 0 {w} {h}' style='width:100%;max-width:820px;height:auto;background:#0b1222;border:1px solid #1e2d48;border-radius:10px;'>"
        f"<line x1='{pad_l}' y1='{h-pad_b}' x2='{w-pad_r}' y2='{h-pad_b}' stroke='#263656'/>"
        f"<polyline fill='none' stroke='#38bdf8' stroke-width='2.8' points='{pts_s}'/>"
        f"<polyline fill='none' stroke='#fbbf24' stroke-width='2' stroke-dasharray='5,4' points='{pts_l}'/>"
        + "".join(circles)
        + "<text x='14' y='18' fill='#38bdf8' font-size='11' font-weight='700'>— Pareto Research Score</text>"
        + f"<text x='{w-170}' y='18' fill='#fbbf24' font-size='11' font-weight='700'>-- 均值耗时 (s)</text></svg>"
    )


def build_dashboard(local_root: Path, results_tsv: Path, out_html: Path) -> None:
    rows = _read_tsv(results_tsv)
    iters: List[Dict[str, Any]] = []
    for r in rows:
        iid = r["iter_id"]
        idir = local_root / iid
        mpath = idir / f"{iid}_metrics.json"
        if not mpath.exists():
            continue
        metrics = json.loads(mpath.read_text(encoding="utf-8"))
        cpath = idir / "council" / "council_summary.json"
        council = json.loads(cpath.read_text(encoding="utf-8")) if cpath.exists() else None
        dpath = idir / "decision_note.json"
        decision = json.loads(dpath.read_text(encoding="utf-8")) if dpath.exists() else None
        iters.append({"ledger": r, "metrics": metrics, "council": council, "decision": decision})

    base_s = float(rows[0]["research_score"]) if rows else 0.0
    base_l = float(rows[0]["mean_latency_s"]) if rows else 0.0
    kept_rows = [r for r in rows if r["status"] in ("BASELINE", "KEEP")]
    best_row = max(kept_rows, key=lambda x: float(x["research_score"])) if kept_rows else (rows[0] if rows else None)
    best_s = float(best_row["research_score"]) if best_row else 0.0
    best_l = float(best_row["mean_latency_s"]) if best_row else 0.0
    lat_drop_pct = 100.0 * (base_l - best_l) / max(1.0, base_l)

    tab_btns = []
    tab_panes = []
    for idx, it in enumerate(iters):
        r = it["ledger"]
        iid = r["iter_id"]
        st = r["status"]
        act = "active" if idx == len(iters) - 1 else ""
        tab_btns.append(f"<button class='tab {act}' onclick=\"showTab('pane_{iid}', this)\">{html.escape(iid)} · {html.escape(st)} ({r['research_score']})</button>")

        summ = it["metrics"]["summary"]
        dec_html = ""
        if it["decision"]:
            d = it["decision"]
            dec_html = (
                "<div class='card'><h3>本轮采纳假设（Council 共识决策）</h3>"
                f"<p><b>假设</b>：{html.escape(d.get('hypothesis', ''))}</p>"
                f"<p class='meta'><b>修改明细</b>：{html.escape(json.dumps(d.get('config_diff', {}), ensure_ascii=False))}</p>"
                f"<p class='meta'><b>理性依据</b>：{html.escape(d.get('rationale', ''))}</p></div>"
            )

        sku_cards = []
        for sidx, sr in enumerate(it["metrics"]["per_sku"], 1):
            rl = sr["relight"]
            qa = sr["qa"]
            st_cls = "ok" if (qa["hard_pass"] and sr["thumb256"]["thumb256_price_hit"]) else "fail"
            st_txt = "HARD PASS" if st_cls == "ok" else "FAIL"
            val_rel = f"{iid}/images/{sr['sample_id']}_val.jpg"
            s1_rel = f"{iid}/images/{sr['sample_id']}_s1.jpg"
            sku_cards.append(
                "<div class='sku-card'>"
                f"<div class='sku-head'><span>#{sidx} {html.escape(sr['product_title'])}</span><span class='{st_cls}'>{st_txt}</span></div>"
                f"<div class='sku-imgs'>"
                f"<img src='{html.escape(s1_rel)}' onclick=\"openLb(this.src)\" title='Stage-1'>"
                f"<img src='{html.escape(val_rel)}' onclick=\"openLb(this.src)\" title='Final 1:1'>"
                "</div>"
                "<div class='meta'>"
                f"<span class='tag'>{html.escape(sr['material_tier'])}</span>"
                f"<span class='tag'>{html.escape(sr['lighting_id'])}</span>"
                f"<br>QA: <b>{qa['qa_score']:.1f}</b> · DINO: <b>{sr['dino']:.4f}</b> · L_sep: <b>{qa['l_sep']:.1f}</b> · Cands: <b>{qa['num_candidates_tried']}</b> · Time: <b>{sr['latency_s']:.1f}s</b>"
                f"<br>Relight deI={rl['intrinsic_de00_p95']:.2f} deF={rl['fusion_delta_e']:.2f} · Seam={rl['rim_seam_before']:.2f}→{rl['rim_seam_after']:.2f} · 256pxOCR={sr['thumb256']['thumb256_price_hit']}"
                "</div></div>"
            )

        council_html = "<div class='card'><h3>多模态视觉研究委员会（该轮完成后触发 / 如本轮已跑）</h3>"
        if it["council"]:
            for m in it["council"]["models"]:
                ok_cls = "ok" if m["ok"] else "fail"
                council_html += (
                    "<details class='council-box' open>"
                    f"<summary><b>{html.escape(m['model'])}</b> <span class='{ok_cls}'>{'OK' if m['ok'] else 'ERR'}</span> · {m['elapsed_s']}s · {m['chars']} chars</summary>"
                    f"<pre class='council-pre'>{html.escape(m.get('text', ''))}</pre>"
                    "</details>"
                )
        else:
            council_html += "<p class='meta'>该轮评估完成后的后续 Council 尚未运行（或本轮作为闭环终点收官展示）。</p>"
        council_html += "</div>"

        compare_col = ""
        if iid != "iter_000":
            compare_col = (
                "<div class='col-half'><div class='meta'>对照组：<b>iter_000 (Baseline)</b></div>"
                "<img class='collage' src='iter_000/iter_000_collage.jpg' onclick=\"openLb(this.src)\"></div>"
            )

        tab_panes.append(
            f"<div id='pane_{iid}' class='pane {act}'>"
            f"{dec_html}"
            "<div class='card'><h3>3×2 Hard Canary 视觉拼图对比（点击放大像素级审计）</h3>"
            "<div class='collage-row'>"
            f"<div class='col-half'><div class='meta'>当前轮：<b>{html.escape(iid)}</b> (Score={summ['research_score']}, Time={summ['mean_latency_s']}s)</div>"
            f"<img class='collage' src='{html.escape(iid)}/{html.escape(iid)}_collage.jpg' onclick=\"openLb(this.src)\"></div>"
            f"{compare_col}</div></div>"
            f"<h3>逐 SKU 产物与遥测 ({len(it['metrics']['per_sku'])} SKUs)</h3>"
            f"<div class='sku-grid'>{''.join(sku_cards)}</div>"
            f"{council_html}"
            "</div>"
        )

    ledger_rows_html = []
    for r in rows:
        st = r["status"]
        cls = "ok" if st == "KEEP" else ("fail" if st == "DISCARD" else "tag")
        badge = f"<span class='{cls}'>{html.escape(st)}</span>"
        ledger_rows_html.append(
            f"<tr><td><b>{html.escape(r['iter_id'])}</b></td><td><code>{html.escape(r['git_commit'][:8])}</code></td>"
            f"<td>{badge}</td><td><b>{html.escape(r['research_score'])}</b></td><td>{html.escape(r['hard_pass'])}</td>"
            f"<td>{html.escape(r['mean_qa'])}</td><td>{html.escape(r['mean_dino'])}</td><td>{html.escape(r['mean_fusion_de'])}</td>"
            f"<td>{html.escape(r['mean_rim_seam'])}</td><td><b>{html.escape(r['mean_latency_s'])}s</b></td><td>{html.escape(r['mean_cands'])}</td>"
            f"<td>{html.escape(r['ocr_256px'])}</td><td>{html.escape(r['qty_drift'])}</td><td>{html.escape(r['hypothesis'])}</td></tr>"
        )

    html_doc = f"""<!doctype html>
<html lang='zh-CN'><head><meta charset='utf-8'>
<title>EcomGenRender-AutoResearch 多模态视觉自研进化看板</title>
<style>
*{{box-sizing:border-box;}}
body{{font-family:-apple-system,BlinkMacSystemFont,'PingFang SC',sans-serif;background:#090d16;color:#e2e8f0;margin:0;padding:24px 28px;}}
h1{{margin:0 0 6px;font-size:24px;}} h2{{margin:20px 0 10px;font-size:18px;}} h3{{margin:14px 0 10px;font-size:15.5px;color:#f8fafc;}}
.sub{{color:#94a3b8;font-size:13.5px;line-height:1.6;margin:0 0 18px;}}
.kpi-grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(185px,1fr));gap:12px;margin:14px 0 20px;}}
.kpi{{background:#111a2e;border:1px solid #223250;border-radius:10px;padding:12px 14px;}}
.kpi .l{{font-size:11.5px;color:#94a3b8;}} .kpi .v{{font-size:21px;font-weight:800;margin:4px 0;color:#f8fafc;}}
.card{{background:#111a2e;border:1px solid #223250;border-radius:12px;padding:15px;margin-bottom:18px;}}
table{{border-collapse:collapse;width:100%;font-size:12px;margin-bottom:18px;}} th,td{{border:1px solid #1f2d47;padding:8px;text-align:left;vertical-align:top;}}
th{{background:#111a2e;color:#cbd5e1;}}
.tabs{{display:flex;gap:10px;flex-wrap:wrap;margin:16px 0;}}
.tab{{background:#131c31;color:#cbd5e1;border:1px solid #263656;padding:9px 15px;border-radius:9px;cursor:pointer;font-weight:600;}}
.tab.active{{background:#2563eb;color:#fff;border-color:#3b82f6;}}
.pane{{display:none;}} .pane.active{{display:block;}}
.collage-row{{display:flex;gap:16px;flex-wrap:wrap;}} .col-half{{flex:1;min-width:340px;}}
img.collage{{width:100%;border-radius:8px;border:1px solid #263656;cursor:zoom-in;display:block;margin-top:6px;}}
.sku-grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:14px;margin-bottom:18px;}}
.sku-card{{background:#0d1526;border:1px solid #223250;border-radius:10px;padding:12px;}}
.sku-head{{display:flex;justify-content:space-between;font-weight:700;font-size:13.5px;margin-bottom:8px;}}
.sku-imgs{{display:flex;gap:8px;margin-bottom:8px;}} .sku-imgs img{{width:49%;border-radius:6px;cursor:zoom-in;}}
.meta{{font-size:11.8px;color:#94a3b8;line-height:1.55;}}
.ok{{color:#4ade80;font-weight:700;}} .fail{{color:#f87171;font-weight:700;}}
.tag{{display:inline-block;background:#17233b;color:#38bdf8;font-size:11px;padding:2px 7px;border-radius:4px;margin-right:4px;border:1px solid #263a5e;}}
.council-box{{background:#0b1222;border:1px solid #1e2d48;border-radius:8px;padding:10px 12px;margin-top:10px;}}
.council-pre{{white-space:pre-wrap;font-family:-apple-system,BlinkMacSystemFont,'PingFang SC',monospace;font-size:12px;color:#cbd5e1;line-height:1.55;max-height:420px;overflow:auto;margin:8px 0 0;}}
#lb{{display:none;position:fixed;inset:0;background:rgba(4,7,14,.92);z-index:999;align-items:center;justify-content:center;padding:24px;}}
#lb img{{max-width:94vw;max-height:94vh;border-radius:6px;}}
</style></head><body>
<h1>EcomGenRender-AutoResearch 多模态闭环自研进化看板</h1>
<p class='sub'>基于 <code>karpathy/autoresearch</code> 范式升级：锁定 6-SKU Hard Canary（含未见开集 Vox AC30 吉他音箱，零泄漏至 <code>sealed_test_80</code>）× <b>GPT (gpt-6-astra) + Qoder (Qwen4-Max / GLM-5.4 / DeepSeek-V4-Pro) 四模型视觉研究委员会</b> × 7 项商业红线 × Git Keep/Discard 自动棘轮进化。</p>

<div class='kpi-grid'>
  <div class='kpi'><div class='l'>最优 Pareto 研究分</div><div class='v ok'>{best_s:.3f}</div><div class='l'>基线 {base_s:.3f} (提升 {best_s-base_s:+.3f})</div></div>
  <div class='kpi'><div class='l'>最优单图平均耗时</div><div class='v ok'>{best_l:.2f}s</div><div class='l'>基线 {base_l:.2f}s (提速 {lat_drop_pct:+.1f}%)</div></div>
  <div class='kpi'><div class='l'>累计迭代轮数</div><div class='v'>{len(rows)} 轮</div><div class='l'>KEEP: {sum(1 for r in rows if r['status']=='KEEP')} · DISCARD: {sum(1 for r in rows if r['status']=='DISCARD')}</div></div>
  <div class='kpi'><div class='l'>最优版本</div><div class='v'>{html.escape(best_row['iter_id']) if best_row else '-'}</div><div class='l'>Commit {html.escape(best_row['git_commit'][:8]) if best_row else '-'}</div></div>
</div>

<div class='card'>
  <h3>Pareto Research Score & 单图耗时进化曲线</h3>
  {_svg_trajectory(rows)}
</div>

<div class='card'>
  <h3>实验总账本 (`autoresearch/results.tsv`)</h3>
  <table>
    <thead><tr><th>Iter</th><th>Git</th><th>Verdict</th><th>Score</th><th>HardPass</th><th>QA</th><th>DINO</th><th>deF</th><th>Seam</th><th>Time</th><th>Cands</th><th>256pxOCR</th><th>QtyDrift</th><th>Hypothesis</th></tr></thead>
    <tbody>{''.join(ledger_rows_html)}</tbody>
  </table>
</div>

<h2>各轮详情与 GPT + Qoder 视觉诊断记录</h2>
<div class='tabs'>{''.join(tab_btns)}</div>
{''.join(tab_panes)}

<div id='lb' onclick="this.style.display='none'"><img id='lbimg'></div>
<script>
function showTab(id,btn){{document.querySelectorAll('.pane').forEach(e=>e.classList.remove('active'));
document.querySelectorAll('.tab').forEach(e=>e.classList.remove('active'));
document.getElementById(id).classList.add('active');btn.classList.add('active');}}
function openLb(src){{document.getElementById('lbimg').src=src;document.getElementById('lb').style.display='flex';}}
</script></body></html>"""

    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(html_doc, encoding="utf-8")
    print(f"[DASHBOARD READY] {out_html}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--local-root",
        default="./outputs/ecom_autoresearch",
    )
    parser.add_argument("--results-tsv", default="autoresearch/results.tsv")
    parser.add_argument(
        "--out-html",
        default="./outputs/ecom_autoresearch/autoresearch_dashboard.html",
    )
    args = parser.parse_args()
    build_dashboard(Path(args.local_root), Path(args.results_tsv), Path(args.out_html))


if __name__ == "__main__":
    main()
