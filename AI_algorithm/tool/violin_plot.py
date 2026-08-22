"""
manual.md §5 (Algorithm Performance Comparison) —— 真值 vs Transformer 得分分布小提琴图。

复用 compare_en_metrics.py 的公平协议：均匀发牌 deal_cards_tool + 递归现算 max_score，
strategy_TrueScore 得模型实际得分（必 ≤ max_score）。产出配对 (true, pred) 分数数组并画 violin。

用法：
  .venv/Scripts/python.exe -m AI_algorithm.tool.violin_plot --n 2000 --seed 42
"""
import argparse
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(os.path.dirname(BASE))
sys.path.insert(0, PROJECT)

from AI_algorithm.tool.compare_en_metrics import make_tr_predictor, run

# poscls2m 配置（与 server.py / compare_en_metrics 默认一致）
MODEL_PATH = os.path.join(PROJECT, "trained", "exp_poscls2m.pth")
OUT_SVG = os.path.join(PROJECT, "docs", "score_violin.svg")
OUT_NPY = os.path.join(PROJECT, "docs", "score_violin_data.npz")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    print(f"Loading poscls2m from {MODEL_PATH}")
    predict = make_tr_predictor(MODEL_PATH, preset="v2", input_dim=6,
                                canonicalize=True, pos_cls=True)

    algos = {"Transformer": predict}
    print(f"Fair protocol: {args.n} hands, seed={args.seed}")
    scores, true_scores, _ = run(algos, args.n, args.seed)
    pred = scores["Transformer"]

    np.savez(OUT_NPY, true=true_scores, pred=pred)
    print(f"Saved paired scores to {OUT_NPY}")
    print(f"  true: mean={true_scores.mean():.2f} median={np.median(true_scores):.0f} std={true_scores.std():.2f}")
    print(f"  pred: mean={pred.mean():.2f} median={np.median(pred):.0f} std={pred.std():.2f}")

    # ---- violin plot ----
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    data = [true_scores, pred]
    parts = ax.violinplot(data, showmeans=True, showmedians=True, showextrema=True)
    for body, color in zip(parts["bodies"], ["#4C72B0", "#DD8452"]):
        body.set_facecolor(color)
        body.set_edgecolor("black")
        body.set_alpha(0.55)
    for key in ("cmeans", "cmedians", "cmaxes", "cmins", "cbars"):
        if key in parts:
            parts[key].set_color("black")
            parts[key].set_linewidth(1.0)
    ax.set_xticks([1, 2])
    ax.set_xticklabels(["Ground Truth\n(recursive max_score)", "Transformer\n(predicted strategy)"])
    ax.set_ylabel("Score")
    ax.set_title("Ground Truth vs Transformer — score distribution")
    fig.text(0.5, 0.915, f"n={args.n} hands, fair protocol (uniform deal + recursive truth)",
             ha="center", fontsize=8.5, color="#555555")
    ymax = int(np.ceil(max(true_scores.max(), pred.max()) / 10) * 10 + 10)
    ax.set_ylim(0, ymax)
    ax.yaxis.set_major_locator(plt.MultipleLocator(10))
    ax.grid(axis="y", linestyle=":", alpha=0.5)

    # 图例：mean vs median 线型
    from matplotlib.lines import Line2D
    legend = [Line2D([0], [0], color="black", lw=1.0, linestyle="--", label="median"),
              Line2D([0], [0], color="black", lw=1.0, label="mean")]
    ax.legend(handles=legend, loc="upper left", fontsize=9, framealpha=0.9)

    fig.tight_layout()
    fig.savefig(OUT_SVG, format="svg")
    print(f"Saved violin plot to {OUT_SVG}")


if __name__ == "__main__":
    main()
