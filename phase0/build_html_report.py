"""Generate a self-contained visual HTML report from Phase 0 benchmark results."""

from __future__ import annotations

import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
OUTPUTS_DIR = BASE_DIR / "outputs"
REPORT_JSON = OUTPUTS_DIR / "benchmark_report.json"
REPORT_HTML = OUTPUTS_DIR / "report.html"

MEMBERS = ["YUNAH", "MINJU", "MOKA", "WONHEE", "IROHA"]
MODEL_LABELS = {
    "sc_mbf": "det_500m + w600k_mbf (15.4 MB)",
    "l_mbf": "det_10g + w600k_mbf (29.0 MB)",
    "sc_r50": "det_500m + w600k_r50 (168 MB FP32)",
    "l_r50": "det_10g + w600k_r50 (182 MB FP32)",
}


def render_confusion_table(cm: list[list[int]]) -> str:
    rows = []
    header = "<tr><th>GT \\ Pred</th>" + "".join(f"<th>{m}</th>" for m in MEMBERS) + "<th>Acc</th></tr>"
    rows.append(header)
    for i, m in enumerate(MEMBERS):
        tot = sum(cm[i]) or 1
        acc = cm[i][i] / tot * 100
        cells = []
        for j in range(len(MEMBERS)):
            val = cm[i][j]
            cls = "diag" if i == j else ("err" if val > 0 else "zero")
            cells.append(f'<td class="{cls}">{val}</td>')
        rows.append(f"<tr><th>{m}</th>{''.join(cells)}<td><b>{acc:.1f}%</b></td></tr>")
    return f'<table class="cm">{"".join(rows)}</table>'


def main():
    data = json.loads(REPORT_JSON.read_text(encoding="utf-8"))
    track_a = data["track_a"]
    track_b = data["track_b"]

    # Summary comparison rows
    summary_rows = []
    for key, res in track_a.items():
        best_s = max(res["strategies"].items(), key=lambda kv: kv[1]["acc_on_detected"])
        cent = res["strategies"]["centroid"]
        top3 = res["strategies"]["all_top3_mean"]
        km5 = res["strategies"]["kmeans_5_max"]
        summary_rows.append(
            f"""<tr>
              <td><b>{key}</b><br><span class="muted">{MODEL_LABELS.get(key, key)}</span></td>
              <td>{res['detected_frames']}/{res['total_frames']} ({res['detection_rate']*100:.1f}%)</td>
              <td>{cent['acc_on_detected']*100:.1f}%</td>
              <td>{km5['acc_on_detected']*100:.1f}%</td>
              <td><b>{top3['acc_on_detected']*100:.1f}%</b></td>
              <td>{best_s[0]} ({best_s[1]['acc_on_detected']*100:.1f}%)</td>
              <td>{top3['mean_pos_sim']:.3f} / {top3['mean_hard_neg_sim']:.3f} (<b>{top3['mean_margin']:+.3f}</b>)</td>
              <td>{res['mean_det_ms']:.0f} + {res['mean_rec_ms']:.0f} ms</td>
            </tr>"""
        )

    # Confusion matrices for sc_mbf vs l_r50
    cm_blocks = []
    for key in ["sc_mbf", "sc_r50", "l_r50"]:
        if key not in track_a:
            continue
        sr = track_a[key]["strategies"]["all_top3_mean"]
        cm_blocks.append(
            f"""<div class="card">
              <h3>{key} — {MODEL_LABELS[key]} (all_top3_mean: {sr['acc_on_detected']*100:.1f}%)</h3>
              {render_confusion_table(sr['confusion_matrix'])}
            </div>"""
        )

    # Error contact sheets
    err_imgs = sorted((OUTPUTS_DIR / "error_cases").glob("*.jpg"))
    err_html = "".join(
        f'<div class="card"><h4>{p.name}</h4><img src="error_cases/{p.name}" loading="lazy"></div>'
        for p in err_imgs
    )

    # Group visual comparisons
    group_sections = []
    for tier, stats in track_b.items():
        tier_dir = OUTPUTS_DIR / "group_vis" / tier
        imgs = sorted(tier_dir.glob("*_compare.jpg")) if tier_dir.exists() else []
        img_tags = "".join(
            f'<div class="vis-item"><div class="caption">{p.name}</div><img src="group_vis/{tier}/{p.name}" loading="lazy"></div>'
            for p in imgs
        )
        stat_rows = "".join(
            f"<tr><td>{k}</td><td>{v['total_faces']}</td><td>{v['assigned_faces']}</td>"
            f"<td>{v['greedy_duplicate_frames']}/{v['frames']}</td>"
            f"<td>{v['mean_assigned_score']:.3f}</td><td>{v['mean_latency_ms']:.0f} ms</td></tr>"
            for k, v in stats.items()
        )
        group_sections.append(
            f"""<section>
              <h2>Track B — {tier}</h2>
              <table>
                <tr><th>Model</th><th>Detected Faces</th><th>Assigned (≥0.28)</th><th>Greedy Dup Frames Saved</th><th>Avg Sim</th><th>Latency/Frame</th></tr>
                {stat_rows}
              </table>
              <div class="vis-grid">{img_tags}</div>
            </section>"""
        )

    html = f"""<!doctype html>
<html lang="zh-Hant">
<head>
  <meta charset="utf-8">
  <title>BiasCheck Phase 0 — ILLIT Accuracy Benchmark</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #0f1117; color: #e6edf3; margin: 0; padding: 28px; }}
    h1, h2, h3 {{ margin-top: 0; }}
    .muted {{ color: #8b949e; font-size: 12px; }}
    table {{ border-collapse: collapse; width: 100%; margin: 14px 0 24px; background: #161b22; border-radius: 8px; overflow: hidden; }}
    th, td {{ border: 1px solid #30363d; padding: 8px 12px; text-align: left; font-size: 14px; }}
    th {{ background: #21262d; }}
    .cm td {{ text-align: center; }}
    .cm td.diag {{ background: #133a24; color: #7ee787; font-weight: 700; }}
    .cm td.err {{ background: #491a1e; color: #ff7b72; font-weight: 700; }}
    .cm td.zero {{ color: #484f58; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(420px, 1fr)); gap: 18px; }}
    .card {{ background: #161b22; border: 1px solid #30363d; border-radius: 10px; padding: 16px; margin-bottom: 18px; }}
    img {{ max-width: 100%; border-radius: 6px; display: block; }}
    .vis-item {{ margin: 16px 0; background: #161b22; border: 1px solid #30363d; border-radius: 10px; padding: 10px; }}
    .caption {{ font-size: 13px; color: #8b949e; margin-bottom: 6px; }}
    section {{ margin-top: 36px; }}
  </style>
</head>
<body>
  <h1>BiasCheck Phase 0 — ILLIT Cross-Era Accuracy Benchmark</h1>
  <p class="muted">Zero-leakage split: Ref Gallery = Era A (Magnetic + Lucky Girl Syndrome, 2 stages/member) → Test = Era B (Cherish My Love, ~7 months later) + Multi-Face Group Videos.</p>

  <h2>Track A — Automated Cross-Era Solo Accuracy (150 Ground-Truth Frames)</h2>
  <table>
    <tr>
      <th>Model Combo</th>
      <th>Detection</th>
      <th>Centroid</th>
      <th>KMeans-5</th>
      <th>Top3-Mean</th>
      <th>Best Strategy</th>
      <th>Pos / Hard-Neg (Margin)</th>
      <th>CPU Latency (Det + Rec)</th>
    </tr>
    {''.join(summary_rows)}
  </table>

  <h2>Confusion Matrices (all_top3_mean)</h2>
  <div class="grid">{''.join(cm_blocks)}</div>

  <h2>Track A Failure Cases (Aligned 112×112 Crops)</h2>
  {err_html}

  {''.join(group_sections)}
</body>
</html>
"""
    REPORT_HTML.write_text(html, encoding="utf-8")
    print(f"Generated HTML report -> {REPORT_HTML}")


if __name__ == "__main__":
    main()
