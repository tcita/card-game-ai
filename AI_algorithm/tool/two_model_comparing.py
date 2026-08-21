"""
公平的模型评测脚本（修正版，替代旧的 biased 评测）

关键修正：
  1. 测试集：每轮 deal_cards_tool() 均匀抽取新手牌，绝不使用存储的生成数据
     （data_GA_skip.json / permutation_dataset.json 等继承生成器标签偏见，(2,1,0)=0%）
  2. 真值：每轮 recursive_StrategyAndScore 现算真 max_score（暴力递归）
  3. 主指标：tie-aware 准确率（预测策略实际得分 == max_score 占比，平局顺序也算对）
     + 归一化得分 achieved/true + 平均偏差 + MSE
  4. 诊断指标：失败分解（order 错误 vs pos 错误）
     - order 错误：模型的 order 即便配最佳 pos 也够不到 max_score
     - pos 错误：模型的 order 可达最优，但 pos 选差了
  5. 静默输出：不再逐手打印 A/B/得分

用法：
  python two_model_comparing.py [model1_path] [model2_path] [--preset1 v1] [--preset2 v2]
      [--rounds 2000] [--decomp 400] [--plot out.png] [--ga]
"""
import argparse
import itertools
import os
import random
import sys
import time

import numpy as np
import torch

BASE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(os.path.dirname(BASE))
sys.path.insert(0, PROJECT)

import AI_algorithm.Trans as _T
from AI_algorithm.Trans import TransformerMovePredictor, build_enhanced_features, sort_order
from AI_algorithm.brute_force import recursive_StrategyAndScore
from AI_algorithm.tool.tool import deal_cards_tool, strategy_TrueScore

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

ARCH_PRESETS = {
    "v1": dict(d_model=256, nhead=4, num_encoder_layers=3, dim_feedforward=512),
    "v2": dict(d_model=512, nhead=8, num_encoder_layers=6, dim_feedforward=2048),
}


def make_predictor(model_path, preset, input_dim=7, canonicalize=None, pos_cls=False):
    """从模型文件构造 (A,B) -> moves 的预测函数。
    canonicalize: None=跟随全局 _T.canonicalize_inference；True/False=强制开关。
    pos_cls: 模型是否用 pos 分类头（影响解码）。"""
    cfg = ARCH_PRESETS[preset]
    model = TransformerMovePredictor(input_dim=input_dim, num_a=6, num_b=3, dropout=0.1,
                                     pos_cls=pos_cls, **cfg)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device).eval()
    canon = canonicalize  # 闭包捕获；None 在 predict 里回退到全局
    from AI_algorithm.Trans import decode_pos_cls

    def predict(A, B):
        # 输入规范化：B 升序后喂特征，输出 unsort 回调用方 B 空间（结构置换不变）
        do_canon = canon if canon is not None else _T.canonicalize_inference
        sigma = None
        if do_canon:
            sigma = _T.canonical_sigma(B)
            B = [B[s] for s in sigma]
        feat = build_enhanced_features(A, B, 6, 3)
        if input_dim < feat.shape[1]:
            feat = feat[:, :input_dim]
        inp = torch.FloatTensor(feat).unsqueeze(0).to(device)
        with torch.no_grad():
            order_logits, pos_preds = model(inp)
        order = sort_order(order_logits).squeeze(0).cpu().numpy()
        if model.pos_cls:
            pos = decode_pos_cls(pos_preds, 6, 3).squeeze(0).cpu().numpy().tolist()
        else:
            pos_raw = pos_preds.squeeze(0).cpu().numpy()
            pos = [int(np.clip(pos_raw[k], 0, 6 + k)) for k in range(3)]
        moves = [[int(order[k]), pos[k]] for k in range(3)]
        if sigma is not None:
            moves = [[int(sigma[m[0]]), m[1]] for m in moves]
        return moves

    return predict


def make_ga_predictor(genome_path):
    """构造 GA 预测函数（可选）。"""
    from AI_algorithm.GA import GA_Strategy
    from AI_algorithm.tool.tool import load_best_genome

    genome = load_best_genome(genome_path)

    def predict(A, B):
        return GA_Strategy(genome, A, B)

    return predict


def best_score_with_order(A, B, order):
    """给定 order，枚举全部插入位置组合，返回该 order 能达到的最高分。"""
    best = -1
    pos_ranges = [range(len(A) + k + 1) for k in range(len(B))]
    for positions in itertools.product(*pos_ranges):
        strategy = [[int(order[k]), pos] for k, pos in enumerate(positions)]
        s = strategy_TrueScore(A, B, strategy)
        if s > best:
            best = s
    return best


def run_evaluation(model_fns, labels, rounds=2000, decomp_n=400):
    """在相同的新手牌上并行评测多个模型。

    返回 (results, true_scores, tied_sizes, achieved_arrays)
    """
    n_models = len(model_fns)
    hit = np.zeros(n_models, dtype=int)
    achieved_list = [[] for _ in range(n_models)]
    true_list = []
    order_err = np.zeros(n_models, dtype=int)
    pos_err = np.zeros(n_models, dtype=int)
    order_gap = [[] for _ in range(n_models)]
    pos_gap = [[] for _ in range(n_models)]
    tied_sizes = []
    times = [[] for _ in range(n_models)]

    t0 = time.time()
    for i in range(rounds):
        A, B = deal_cards_tool()
        max_score, _ = recursive_StrategyAndScore(A, B)
        # 滤平凡 0 分样本（任意策略都得 0 分，无最优解；与训练数据生成协议一致）
        if max_score == 0:
            continue
        true_list.append(max_score)

        moves_list = []
        for j, fn in enumerate(model_fns):
            t = time.time()
            moves = fn(A.copy(), B.copy())
            times[j].append(time.time() - t)
            moves_list.append(moves)
            s = strategy_TrueScore(A, B, moves)
            achieved_list[j].append(s)
            if s == max_score:
                hit[j] += 1

        # 失败分解（最优集合每手只算一次，与模型数量无关）
        if i < decomp_n:
            opt_orders = {}
            for order in itertools.permutations(range(len(B))):
                opt_orders[order] = (best_score_with_order(A, B, order) == max_score)
            tied_sizes.append(sum(opt_orders.values()))
            for j, moves in enumerate(moves_list):
                if achieved_list[j][-1] == max_score:
                    continue
                order = tuple(m[0] for m in moves)
                if not opt_orders.get(order, False):
                    order_err[j] += 1
                    order_gap[j].append(max_score - best_score_with_order(A, B, order))
                else:
                    pos_err[j] += 1
                    pos_gap[j].append(max_score - achieved_list[j][-1])

    results = {}
    for j in range(n_models):
        ach = np.array(achieved_list[j])
        true = np.array(true_list)
        results[labels[j]] = {
            "tie_aware_acc": hit[j] / rounds,
            "mean_achieved": float(ach.mean()),
            "mean_true": float(true.mean()),
            "normalized": float(ach.mean() / true.mean()),
            "mean_bias": float(np.mean(true - ach)),
            "mse": float(np.mean((true - ach) ** 2)),
            "max_bias": float(np.max(true - ach)),
            "order_err": order_err[j] / decomp_n if decomp_n else 0.0,
            "pos_err": pos_err[j] / decomp_n if decomp_n else 0.0,
            "order_gap_mean": float(np.mean(order_gap[j])) if order_gap[j] else 0.0,
            "pos_gap_mean": float(np.mean(pos_gap[j])) if pos_gap[j] else 0.0,
            "time_per_hand": float(np.mean(times[j])),
        }
    print(f"评测完成，用时 {time.time() - t0:.1f}s")
    return results, np.array(true_list), np.array(tied_sizes), [np.array(x) for x in achieved_list]


def print_report(results, decomp_n, tied_sizes):
    print("\n=== 评测报告（均匀新手牌 + 递归现算真值 max_score）===")
    for name, r in results.items():
        print(f"\n  [{name}]")
        print(f"    tie-aware 准确率 (achieved==max_score) : {r['tie_aware_acc']:.4f}")
        print(f"    归一化得分 (achieved/true)             : {r['normalized']:.4f}")
        print(f"    平均得分 {r['mean_achieved']:.2f} / 真值 {r['mean_true']:.2f} | "
              f"平均偏差 {r['mean_bias']:.2f} | MSE {r['mse']:.2f} | 最大偏差 {r['max_bias']:.1f}")
        print(f"    失败分解 (n={decomp_n}): "
              f"order 错误 {r['order_err']:.1%} (均差 {r['order_gap_mean']:.1f}) | "
              f"pos 错误 {r['pos_err']:.1%} (均差 {r['pos_gap_mean']:.1f})")
        print(f"    平均单手推理时间: {r['time_per_hand'] * 1000:.2f} ms")
    if len(tied_sizes):
        print(f"\n  最优集合大小: 平均 {tied_sizes.mean():.2f} | "
              f"含>=2个最优order占比 {(tied_sizes >= 2).mean():.1%}")


def plot_results(results, labels, true_scores, achieved_arrays, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({'font.size': 12})
    fig, axs = plt.subplots(1, 2, figsize=(20, 8))
    colors = ['tab:blue', 'tab:green', 'tab:orange']

    # 左图：得分分布小提琴图
    datasets = [true_scores] + achieved_arrays
    violin_parts = axs[0].violinplot(datasets, showmeans=True, showmedians=False)
    axs[0].set_title('Score Distribution Violin Plot')
    axs[0].set_ylabel('Score')
    axs[0].set_xticks(list(range(1, len(datasets) + 1)))
    axs[0].set_xticklabels(['Ground Truth'] + labels, rotation=15, ha='right')
    axs[0].grid(True, linestyle='--', alpha=0.6, axis='y')

    # 右图：按真值区间分的平均偏差条形图
    interval_width = 5
    overall_min = min(np.min(true_scores), *[np.min(a) for a in achieved_arrays])
    overall_max = max(np.max(true_scores), *[np.max(a) for a in achieved_arrays])
    min_score = int(np.floor(overall_min / interval_width) * interval_width)
    max_score = int(np.ceil(overall_max / interval_width) * interval_width)
    if max_score <= min_score:
        max_score = min_score + interval_width
    intervals = list(range(min_score, max_score + interval_width, interval_width))
    centers = np.array(intervals[:-1]) + interval_width / 2.0

    interval_errs = [[] for _ in achieved_arrays]
    for i, true_val in enumerate(true_scores):
        bin_idx = int((true_val - min_score) // interval_width)
        if not (0 <= bin_idx < len(centers)):
            continue
        for j in range(len(achieved_arrays)):
            interval_errs[j].append(achieved_arrays[j][i] - true_val)

    means = [np.array([np.mean(g) if g else 0.0 for g in groups]) for groups in interval_errs]
    counts = np.array([len(g) for g in interval_errs[0]])
    bar_h = interval_width * 0.7
    n_models = len(achieved_arrays)
    step = bar_h / n_models

    for j in range(n_models):
        offset = (j - (n_models - 1) / 2) * step
        axs[1].barh(centers + offset, means[j], height=step * 0.9,
                    label=labels[j], color=colors[j % len(colors)], alpha=0.8)

    axs[1].set_ylim(min_score, max_score)
    axs[1].set_yticks(intervals)
    axs[1].axvline(x=0, color='red', linestyle='--', linewidth=1)
    axs[1].set_title('Mean Prediction Bias by True Score Interval')
    axs[1].set_xlabel('Mean Bias (Predicted - True)')
    axs[1].set_ylabel('True Score')
    axs[1].legend(fontsize=10)
    axs[1].grid(True, linestyle='--', alpha=0.6, axis='x')

    for c, n in zip(centers, counts):
        axs[1].text(0.02, c, f'n={n}', transform=axs[1].get_yaxis_transform(),
                    ha='left', va='center', fontsize=8, color='dimgray')

    fig.suptitle('Algorithm Performance Comparison: Score Distribution & Prediction Bias')
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(out_path, dpi=120)
    plt.close('all')
    print(f"图已保存至 {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model1", nargs="?",
                    default=os.path.join(PROJECT, "trained", "transformer_move_predictor_6x3.pth"))
    ap.add_argument("model2", nargs="?",
                    default=os.path.join(PROJECT, "trained", "transformer_move_predictor_6x3_v2.pth"))
    ap.add_argument("--preset1", default="v1")
    ap.add_argument("--preset2", default="v2")
    ap.add_argument("--dim1", type=int, default=7, help="模型1输入特征维度（旧模型6，新特征7）")
    ap.add_argument("--dim2", type=int, default=7, help="模型2输入特征维度（旧模型6，新特征7）")
    ap.add_argument("--future-score", action="store_true",
                    help="使用含 future_score 的特征（旧模型 v1/tie2m 训练时用）")
    ap.add_argument("--canonicalize1", action="store_true",
                    help="模型1推理时把 B 规范化为升序（训练 canonicalize_b 的模型配套）")
    ap.add_argument("--canonicalize2", action="store_true",
                    help="模型2推理时把 B 规范化为升序（训练 canonicalize_b 的模型配套）")
    ap.add_argument("--rounds", type=int, default=2000)
    ap.add_argument("--decomp", type=int, default=400)
    ap.add_argument("--ga", action="store_true", help="额外加入 GA 对比")
    ap.add_argument("--plot", nargs="?", const="compare.png", default=None, help="保存对比图")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    _T.use_future_score = args.future_score

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    print("device:", device)
    model_fns = []
    labels = []

    if os.path.exists(args.model1):
        model_fns.append(make_predictor(args.model1, args.preset1, input_dim=args.dim1,
                                        canonicalize=args.canonicalize1))
        labels.append(f"{os.path.basename(args.model1)} ({args.preset1}, dim={args.dim1}"
                      f"{', canon' if args.canonicalize1 else ''})")
    else:
        print(f"[skip] 模型不存在: {args.model1}")

    if os.path.exists(args.model2) and args.model2 != args.model1:
        model_fns.append(make_predictor(args.model2, args.preset2, input_dim=args.dim2,
                                        canonicalize=args.canonicalize2))
        labels.append(f"{os.path.basename(args.model2)} ({args.preset2}, dim={args.dim2}"
                      f"{', canon' if args.canonicalize2 else ''})")
    else:
        print(f"[skip] 模型不存在: {args.model2}")

    if args.ga:
        genome = os.path.join(PROJECT, "trained", "best_genome.pkl")
        if os.path.exists(genome):
            model_fns.append(make_ga_predictor(genome))
            labels.append("GA (best_genome)")
        else:
            print(f"[skip] GA 基因组不存在: {genome}")

    if not model_fns:
        print("没有可评测的模型")
        return

    results, true_scores, tied_sizes, achieved_arrays = run_evaluation(
        model_fns, labels, rounds=args.rounds, decomp_n=args.decomp)
    print_report(results, args.decomp, tied_sizes)

    if args.plot:
        plot_results(results, labels, true_scores, achieved_arrays, args.plot)


if __name__ == "__main__":
    main()
