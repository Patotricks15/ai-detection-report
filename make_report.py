"""Builds the cross-modal figures from results.json and renders REPORT.md to REPORT.pdf.

    python make_report.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).parent
FIG = ROOT / "figures"
R = json.loads((ROOT / "results.json").read_text())

plt.rcParams.update({"figure.dpi": 130, "axes.grid": True, "grid.alpha": .3, "font.size": 9})


def summary_figure() -> None:
    """AUC per modality: fixed rules vs calibrated explainable vs learned baseline vs +shortcuts."""
    rows = [
        ("Images\n(Wikimedia)", R["image"]["rules"], R["image"]["calibrated_explainable"], np.nan,
         R["image"]["with_metadata_or_shortcuts"]),
        ("Speech\n(WaveFake)", R["speech"]["rules"]["wavefake"], R["speech"]["calibrated_explainable"]["wavefake"],
         R["speech"]["learned_baseline"]["wavefake"], R["speech"]["with_metadata_or_shortcuts"]["wavefake"]),
        ("Speech\n(ASVspoof 19)", R["speech"]["rules"]["asvspoof"], R["speech"]["calibrated_explainable"]["asvspoof"],
         R["speech"]["learned_baseline"]["asvspoof"], R["speech"]["with_metadata_or_shortcuts"]["asvspoof"]),
        ("Music\n(SONICS vs FMA,\nformat-matched)", R["music"]["rules"], R["music"]["calibrated_explainable"],
         R["music"]["learned_baseline"]["auc"], R["music"]["with_metadata_or_shortcuts"]),
        ("Text\n(RAID, clean)", R["text"]["rules"], R["text"]["calibrated_explainable"],
         R["text"]["zero_shot_best"]["auc"], R["text"]["with_metadata_or_shortcuts"]),
    ]
    labels = ["fixed rules (priors)", "calibrated explainable signals",
              "reference baseline (LFCC / best zero-shot LM score)", "+ shortcuts / metadata"]
    colors = ["#bbbbbb", "#2b8cbe", "#41ab5d", "#de2d26"]
    x = np.arange(len(rows))
    w = 0.2
    fig, ax = plt.subplots(figsize=(10, 4.2))
    for j in range(4):
        vals = [r[j + 1] for r in rows]
        bars = ax.bar(x + (j - 1.5) * w, vals, w, label=labels[j], color=colors[j],
                      hatch="//" if j == 3 else None, edgecolor="white" if j != 3 else "#7f0000")
        for b, v in zip(bars, vals):
            if np.isfinite(v):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=7)
    ax.axhline(0.5, c="k", ls=":", lw=1)
    ax.set_xticks(x, [r[0] for r in rows])
    ax.set_ylim(0.2, 1.06)
    ax.set_ylabel("AUC (out-of-sample)")
    ax.legend(fontsize=7, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.2), frameon=False)
    ax.set_title("Artefact rules ≈ chance (text LM statistics are the exception); calibration helps; shortcuts inflate")
    fig.tight_layout()
    fig.savefig(FIG / "cross_modal_auc.png", bbox_inches="tight")
    plt.close(fig)


def robustness_figure() -> None:
    """Clean (in-domain CV) vs train-clean → test-degraded AUC for the explainable signals."""
    rows = [
        ("Images", R["image"]["calibrated_explainable"], R["image"]["train_clean_test_robust"], R["image"]["robustness_label"]),
        ("Speech · WaveFake", R["speech"]["calibrated_explainable"]["wavefake"],
         R["speech"]["train_clean_test_robust"]["explainable"]["wavefake"], R["speech"]["robustness_label"]),
        ("Speech · ASVspoof", R["speech"]["calibrated_explainable"]["asvspoof"],
         R["speech"]["train_clean_test_robust"]["explainable"]["asvspoof"], R["speech"]["robustness_label"]),
        ("Music", R["music"]["calibrated_explainable"], R["music"]["train_clean_test_robust"]["explainable"],
         R["music"]["robustness_label"]),
        ("Text · worst RAID attack", R["text"]["calibrated_explainable"], R["text"]["worst_attack"]["auc"],
         f"RAID '{R['text']['worst_attack']['name']}' attack"),
        ("Text · cross-generator", R["text"]["calibrated_explainable"], R["text"]["leave_one_generator_out"]["explainable"],
         "leave-one-generator-out"),
    ]
    fig, ax = plt.subplots(figsize=(9, 3.8))
    y = np.arange(len(rows))[::-1]
    for yi, (name, a, b, lab) in zip(y, rows):
        ax.plot([a, b], [yi, yi], c="gray", lw=2, zorder=1)
        ax.scatter([a], [yi], c="#2b8cbe", s=50, zorder=2, label="in-domain CV" if yi == y[0] else None)
        ax.scatter([b], [yi], c="#de2d26", s=50, zorder=2, label="degraded / shifted test" if yi == y[0] else None)
        ax.text(1.005, yi, lab, va="center", fontsize=7)
    ax.axvline(0.5, c="k", ls=":")
    ax.set_yticks(y, [r[0] for r in rows])
    ax.set_xlim(0.25, 1.0)
    ax.set_xlabel("AUC (calibrated explainable signals)")
    ax.legend(fontsize=7, loc="lower left")
    ax.set_title("Distribution shift: what survives re-encoding, attacks and unseen generators")
    fig.tight_layout()
    fig.savefig(FIG / "robustness.png", bbox_inches="tight")
    plt.close(fig)


def render_pdf() -> None:
    import pypandoc
    import weasyprint
    css = """
    @page { size: A4; margin: 18mm 16mm; @bottom-center { content: counter(page); font-size: 9pt; color: #666; } }
    body { font-family: 'DejaVu Serif', Georgia, serif; font-size: 10pt; line-height: 1.38; max-width: none; }
    h1 { font-size: 17pt; text-align: center; margin-bottom: 4pt; } h2 { font-size: 13pt; margin-top: 16pt; border-bottom: 1px solid #ddd; }
    h3 { font-size: 11pt; } table { border-collapse: collapse; font-size: 8.5pt; margin: 6pt 0; width: 100%; }
    th, td { border: 1px solid #ccc; padding: 2pt 4pt; } th { background: #f2f2f2; }
    img { max-width: 100%; display: block; margin: 6pt auto; } figure { margin: 6pt 0; } figcaption { font-size: 8.5pt; color: #444; text-align: center; }
    code { font-size: 8.5pt; } pre { font-size: 8pt; background: #f7f7f7; padding: 4pt; white-space: pre-wrap; }
    .author { text-align: center; color: #444; } blockquote { color: #333; border-left: 3px solid #ccc; margin-left: 0; padding-left: 8pt; }
    """
    html = pypandoc.convert_file(str(ROOT / "REPORT.md"), "html5",
                                 extra_args=["--standalone", "--mathml", "--metadata", "pagetitle=AI-content detection audit"])
    html = html.replace("</head>", f"<style>{css}</style></head>")
    weasyprint.HTML(string=html, base_url=str(ROOT)).write_pdf(ROOT / "REPORT.pdf")


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True)
    summary_figure()
    robustness_figure()
    render_pdf()
    print("figures + REPORT.pdf written")
