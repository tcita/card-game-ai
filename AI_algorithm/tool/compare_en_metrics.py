"""
manual.md §8 Algorithm Performance Comparison —— 公平协议复刻

用 manual.md 第8节的三张表指标（性能/偏差/统计检验）+ Table4 置换不变性，在公平协议下
对比两个 transformer 模型（默认 v1 vs canon2m）+ Ground Truth (暴力递归 max_score)。

注：GA 已从仓库移除。v1（6维+future_score）与 canon2m（7维）在 future_score 清理、
特征 7→6 维后评测失效，需重训后才能得到有效数字。本脚本结构保留，重训后可直接用。

公平协议（相对 manual.md 原始统计的修正）：
  manual.md 原统计基于生成器存储的 best_moves（有偏：pos 单条任选、order 偏分布），
  评测分布与生成器分布重合 → 指标虚高。本脚本改为：
    1. 测试集：每轮 deal_cards_tool() 均匀抽取新手牌
    2. 真值：每轮 recursive_StrategyAndScore 现算 max_score
    3. 各算法得分：strategy_TrueScore(A, B, predicted_moves) —— 必 ≤ max_score
  bias 恒 = truth - predicted ≥ 0（插入模拟得分必 ≤ 理论最优）。

用法：
  python compare_en_metrics.py [--n 2000] [--seed 42]
  python compare_en_metrics.py --m1 exp_poscls2m.pth --m2 exp_canon2m.pth --dim1 6 --dim2 6
"""
import argparse
import os
import sys
import time

import numpy as np
import torch
from scipy import stats

BASE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(os.path.dirname(BASE))
sys.path.insert(0, PROJECT)

import AI_algorithm.Trans as _T
from AI_algorithm.Trans import TransformerMovePredictor, build_enhanced_features, sort_order, canonical_sigma
from AI_algorithm.brute_force import recursive_StrategyAndScore
from AI_algorithm.tool.tool import deal_cards_tool, strategy_TrueScore

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

ARCH = {
    "v1": dict(d_model=256, nhead=4, num_encoder_layers=3, dim_feedforward=512),
    "v2": dict(d_model=512, nhead=8, num_encoder_layers=6, dim_feedforward=2048),
}


def make_tr_predictor(model_path, preset, input_dim=6, canonicalize=False, pos_cls=False):
    """构造 (A,B) -> moves 的 transformer 预测函数。
    canonicalize 按模型训练时的配置设定（canon2m/poscls 系列训练时用 canonicalize_b）。
    每个 predictor 在 predict 时强制设回自己的 canonicalize_inference 配置，
    避免多模型同进程全局开关互相污染。"""
    cfg = ARCH[preset]
    model = TransformerMovePredictor(input_dim=input_dim, num_a=6, num_b=3, dropout=0.1,
                                     pos_cls=pos_cls, **cfg)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device).eval()

    def predict(A, B):
        _T.canonicalize_inference = canonicalize
        sigma = None
        if canonicalize:
            sigma = canonical_sigma(B)
            B = [B[s] for s in sigma]
        feat = build_enhanced_features(A, B, 6, 3)
        if input_dim < feat.shape[1]:
            feat = feat[:, :input_dim]
        inp = torch.FloatTensor(feat).unsqueeze(0).to(device)
        with torch.no_grad():
            order_logits, pos_preds = model(inp)
        order = sort_order(order_logits).squeeze(0).cpu().numpy()
        if getattr(model, 'pos_cls', False):
            from AI_algorithm.Trans import decode_pos_cls
            pos = decode_pos_cls(pos_preds, 6, 3).squeeze(0).cpu().numpy().tolist()
        else:
            pos_raw = pos_preds.squeeze(0).cpu().numpy()
            pos = [int(np.clip(pos_raw[k], 0, 6 + k)) for k in range(3)]
        moves = [[int(order[k]), pos[k]] for k in range(3)]
        if sigma is not None:
            moves = [[int(sigma[m[0]]), m[1]] for m in moves]
        return moves

    return predict


def run(algos, n, seed):
    # deal_cards_tool 用 Python 的 random.shuffle，必须 seed random 模块，
    # 否则每次发牌都不同（旧代码建了 np.random.RandomState 但从未接入 deal_cards_tool，无效）。
    import random as _random
    _random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    scores = {name: [] for name in algos}
    times = {name: [] for name in algos}
    true_scores = []

    counted = 0
    while counted < n:
        A, B = deal_cards_tool()
        max_score, _ = recursive_StrategyAndScore(A, B)
        if max_score == 0:  # 滤平凡 0 分样本，与训练协议一致
            continue
        true_scores.append(max_score)
        for name, fn in algos.items():
            t0 = time.perf_counter()
            moves = fn(A.copy(), B.copy())
            times[name].append(time.perf_counter() - t0)
            s = strategy_TrueScore(A, B, moves)
            scores[name].append(s)
        counted += 1
        if counted % 200 == 0:
            print(f"  ... {counted}/{n}")

    return {name: np.array(v) for name, v in scores.items()}, np.array(true_scores), times


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--m1", default="transformer_move_predictor_6x3.pth",
                    help="模型1路径（默认 v1；注：v1 训练时用 future_score，现已移除，评测失效）")
    ap.add_argument("--m2", default="exp_canon2m.pth",
                    help="模型2路径（默认 canon2m；注：7维训练，特征改6维后需重训）")
    ap.add_argument("--preset1", default="v1")
    ap.add_argument("--preset2", default="v2")
    ap.add_argument("--dim1", type=int, default=6, help="模型1输入维度")
    ap.add_argument("--dim2", type=int, default=6, help="模型2输入维度")
    ap.add_argument("--canonicalize1", action="store_true")
    ap.add_argument("--canonicalize2", action="store_true")
    ap.add_argument("--pos-cls1", action="store_true")
    ap.add_argument("--pos-cls2", action="store_true")
    args = ap.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    TR = os.path.join(PROJECT, "trained")
    algos = {}
    if os.path.exists(os.path.join(TR, args.m1)):
        algos["m1"] = make_tr_predictor(os.path.join(TR, args.m1), args.preset1,
                                        input_dim=args.dim1, canonicalize=args.canonicalize1,
                                        pos_cls=args.pos_cls1)
    if os.path.exists(os.path.join(TR, args.m2)) and args.m2 != args.m1:
        algos["m2"] = make_tr_predictor(os.path.join(TR, args.m2), args.preset2,
                                        input_dim=args.dim2, canonicalize=args.canonicalize2,
                                        pos_cls=args.pos_cls2)
    if len(algos) < 2:
        print(f"[注意] 仅加载到 {len(algos)} 个模型。旧模型（v1/canon2m）在 future_score 移除、"
              f"特征 7→6 维后评测失效，需重训后才能对比。")

    print(f"device: {device} | n={args.n} | 算法: {list(algos.keys())}")
    print("公平协议：均匀发牌 deal_cards_tool + 递归现算 max_score")
    scores, true_scores, times = run(algos, args.n, args.seed)
    r = {name: s for name, s in scores.items()}
    tt = true_scores
    keys = list(algos.keys())

    print("\n=== Table 1: Performance Metrics ===")
    print(f"{'Metric':<22}" + "".join(f"{k:>14}" for k in keys) + f"{'GroundTruth':>14}")
    print(f"{'Average Score':<22}" + "".join(f"{r[k].mean():>14.2f}" for k in keys) + f"{tt.mean():>14.2f}")
    print(f"{'Median Score':<22}" + "".join(f"{np.median(r[k]):>14.2f}" for k in keys) + f"{np.median(tt):>14.2f}")
    print(f"{'Score Std Dev':<22}" + "".join(f"{r[k].std():>14.2f}" for k in keys) + f"{tt.std():>14.2f}")
    print(f"{'Minimum Score':<22}" + "".join(f"{r[k].min():>14}" for k in keys) + f"{tt.min():>14}")
    print(f"{'Maximum Score':<22}" + "".join(f"{r[k].max():>14}" for k in keys) + f"{tt.max():>14}")
    print(f"{'Runtime (seconds)':<22}" + "".join(f"{np.sum(times[k]):>14.2f}" for k in keys) + f"{'-':>14}")
    print(f"{'MSE':<22}" + "".join(f"{np.mean((tt-r[k])**2):>14.2f}" for k in keys) + f"{'-':>14}")

    biases = {name: tt - s for name, s in r.items()}
    print("\n=== Table 2: Bias Analysis (Ground Truth - Predicted) ===")
    print(f"{'Metric':<22}" + "".join(f"{k:>14}" for k in keys))
    print(f"{'Mean Bias':<22}" + "".join(f"{biases[k].mean():>14.2f}" for k in keys))
    print(f"{'Median Bias':<22}" + "".join(f"{np.median(biases[k]):>14.2f}" for k in keys))
    print(f"{'Std Dev Bias':<22}" + "".join(f"{biases[k].std():>14.2f}" for k in keys))
    print(f"{'Minimum Bias':<22}" + "".join(f"{biases[k].min():>14}" for k in keys))
    print(f"{'Maximum Bias':<22}" + "".join(f"{biases[k].max():>14}" for k in keys))

    print("\n=== Table 3: Statistical Tests and Effect Size ===")
    print(f"{'Metric':<26}" + "".join(f"{k:>16}" for k in keys))
    n = args.n
    def triplet(b):
        mb, sb = b.mean(), b.std(ddof=1)
        t_stat = mb / (sb / np.sqrt(n)) if sb > 0 else float('inf')
        p = 2 * stats.t.sf(abs(t_stat), df=n - 1)
        d = mb / sb if sb > 0 else float('inf')
        return t_stat, p, d
    trips = {k: triplet(biases[k]) for k in keys}
    print(f"{'t-statistic':<26}" + "".join(f"{trips[k][0]:>16.3f}" for k in keys))
    print(f"{'p-value':<26}" + "".join(f"{trips[k][1]:>16.3e}" for k in keys))
    print(f"{'Cohen d':<26}" + "".join(f"{trips[k][2]:>16.3f}" for k in keys))
    print("\n注：bias = 真值 - 预测 ≥ 0（strategy_TrueScore 必 ≤ max_score）；")
    print("    公平协议（均匀发牌+递归真值），不继承生成器标签偏见。")

    # === Table 4: 置换不变性（manual.md §8 指标看不到的关键维度）===
    print("\n=== Table 4: Permutation Invariance (排列敏感性) ===")
    print("（每手牌遍历 B 全部 6 种值排列；n_perm 手）")
    import itertools as _it
    n_perm = min(300, args.n)
    perm_results = {}
    for name, fn in algos.items():
        full_inv = 0
        total_p = 0
        hit_p = 0
        counted = 0
        while counted < n_perm:
            A, B = deal_cards_tool()
            ms, _ = recursive_StrategyAndScore(A, B)
            if ms == 0:
                continue
            perms = list({tuple(p) for p in _it.permutations(B)})
            hit = 0
            for pB in perms:
                mv = fn(A.copy(), list(pB))
                if strategy_TrueScore(A, list(pB), mv) == ms:
                    hit += 1
            total_p += len(perms)
            hit_p += hit
            if hit == len(perms):
                full_inv += 1
            counted += 1
        perm_results[name] = (full_inv / n_perm, hit_p / total_p if total_p else 0.0)
    print(f"{'Metric':<32}" + "".join(f"{k:>14}" for k in keys))
    print(f"{'全排列达最优占比':<24}" + "".join(f"{perm_results[k][0]:>14.3f}" for k in keys))
    print(f"{'达最优的排列占比':<24}" + "".join(f"{perm_results[k][1]:>14.3f}" for k in keys))
    print("\n解读：单次得分质量（Table1-3）看不到排列敏感性。")
    print("      Table4 才是衡量模型是否真正学到策略（而非背分布）的关键维度。")


if __name__ == "__main__":
    main()
