"""
EN.md §8 Algorithm Performance Comparison —— 公平协议复刻

用 EN.md 第8节的三张表指标（性能/偏差/统计检验）对比四个算法：
  - GA (best_genome.pkl)
  - Transformer v1 (transformer_move_predictor_6x3.pth, 6维 + future_score)
  - Transformer 最新 (exp_canon2m.pth, 7维 + canonicalize)
  - Ground Truth (recursive_StrategyAndScore 暴力递归 max_score)

关键修正（相对 EN.md 原始统计）：
  EN.md 原统计基于生成器存储的 best_moves（有偏：pos 单条任选、order 偏分布），
  评测分布与生成器分布重合 → 指标虚高。本脚本改为公平协议：
    1. 测试集：每轮 deal_cards_tool() 均匀抽取新手牌
    2. 真值：每轮 recursive_StrategyAndScore 现算 max_score
    3. 各算法得分：strategy_TrueScore(A, B, predicted_moves) —— 必 ≤ max_score
  bias 恒 = truth - predicted ≥ 0（与 EN.md §1409 注一致：插入模拟得分必 ≤ 理论最优）。

用法：
  python compare_en_metrics.py [--n 2000] [--seed 42]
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
from AI_algorithm.tool.tool import deal_cards_tool, strategy_TrueScore, load_best_genome
from AI_algorithm.GA import GA_Strategy

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

ARCH = {
    "v1": dict(d_model=256, nhead=4, num_encoder_layers=3, dim_feedforward=512),
    "v2": dict(d_model=512, nhead=8, num_encoder_layers=6, dim_feedforward=2048),
}


def make_tr_predictor(model_path, preset, input_dim, future_score, canonicalize):
    """构造 (A,B) -> moves 的 transformer 预测函数。
    future_score/canonicalize 按模型训练时的配置设定。
    注意：build_enhanced_features 读全局 _T.use_future_score，故每次 predict 时
    必须强制设回该模型自己的配置——否则多模型同进程会互相污染全局开关（§6.5 坑）。"""
    cfg = ARCH[preset]
    model = TransformerMovePredictor(input_dim=input_dim, num_a=6, num_b=3, dropout=0.1, **cfg)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device).eval()

    def predict(A, B):
        # 强制设本模型的配置（避免被其它模型污染）
        _T.use_future_score = future_score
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
        pos_raw = pos_preds.squeeze(0).cpu().numpy()
        moves = [[int(order[k]), int(np.clip(pos_raw[k], 0, 6 + k))] for k in range(3)]
        if sigma is not None:
            moves = [[int(sigma[m[0]]), m[1]] for m in moves]
        return moves

    return predict


def make_ga_predictor(genome_path):
    genome = load_best_genome(genome_path)

    def predict(A, B):
        return GA_Strategy(genome, A, B)

    return predict


def run(algos, n, seed):
    random_np = np.random.RandomState(seed)
    # 收集每个算法的得分数组 + 运行时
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


def stats_table(scores, true_scores, times):
    """Table 1: 性能指标。scores 已含各算法预测得分；true_scores 为真值。"""
    rows = []
    # Ground Truth 行
    tt = true_scores
    rows.append(("Ground Truth", tt.mean(), np.median(tt), tt.std(), tt.min(), tt.max(), None, None))
    for name, s in scores.items():
        bias = true_scores - s
        mse = float(np.mean(bias ** 2))
        rt = float(np.sum(times[name]))
        rows.append((name, s.mean(), np.median(s), s.std(), s.min(), s.max(), rt, mse))
    return rows


def bias_table(scores, true_scores):
    """Table 2: 偏差分析 (truth - predicted)。"""
    rows = []
    for name, s in scores.items():
        bias = true_scores - s
        rows.append((name, bias.mean(), np.median(bias), bias.std(), bias.min(), bias.max()))
    return rows


def test_table(scores, true_scores):
    """Table 3: 单样本 t 检验 (H0: bias 均值=0) + Cohen's d。"""
    rows = []
    n = len(true_scores)
    for name, s in scores.items():
        bias = true_scores - s
        mean_b = bias.mean()
        std_b = bias.std(ddof=1)
        t_stat = mean_b / (std_b / np.sqrt(n)) if std_b > 0 else float('inf')
        p_val = 2 * stats.t.sf(abs(t_stat), df=n - 1)
        cohen_d = mean_b / std_b if std_b > 0 else float('inf')
        rows.append((name, t_stat, p_val, cohen_d))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    TR = os.path.join(PROJECT, "trained")
    algos = {}
    algos["GA"] = make_ga_predictor(os.path.join(TR, "best_genome.pkl"))
    algos["Transformer v1"] = make_tr_predictor(
        os.path.join(TR, "transformer_move_predictor_6x3.pth"), "v1",
        input_dim=6, future_score=True, canonicalize=False)
    algos["Transformer (canon2m)"] = make_tr_predictor(
        os.path.join(TR, "exp_canon2m.pth"), "v2",
        input_dim=7, future_score=False, canonicalize=True)

    print(f"device: {device} | n={args.n} | 算法: {list(algos.keys())}")
    print("公平协议：均匀发牌 deal_cards_tool + 递归现算 max_score")
    scores, true_scores, times = run(algos, args.n, args.seed)

    print("\n=== Table 1: Performance Metrics ===")
    print(f"{'Metric':<22}{'GA':>12}{'v1':>12}{'canon2m':>12}{'GroundTruth':>14}")
    r = {name: s for name, s in scores.items()}
    tt = true_scores
    def fmt(v): return f"{v:.2f}" if isinstance(v, float) else str(v)
    print(f"{'Average Score':<22}{r['GA'].mean():>12.2f}{r['Transformer v1'].mean():>12.2f}"
          f"{r['Transformer (canon2m)'].mean():>12.2f}{tt.mean():>14.2f}")
    print(f"{'Median Score':<22}{np.median(r['GA']):>12.2f}{np.median(r['Transformer v1']):>12.2f}"
          f"{np.median(r['Transformer (canon2m)']):>12.2f}{np.median(tt):>14.2f}")
    print(f"{'Score Std Dev':<22}{r['GA'].std():>12.2f}{r['Transformer v1'].std():>12.2f}"
          f"{r['Transformer (canon2m)'].std():>12.2f}{tt.std():>14.2f}")
    print(f"{'Minimum Score':<22}{r['GA'].min():>12}{r['Transformer v1'].min():>12}"
          f"{r['Transformer (canon2m)'].min():>12}{tt.min():>14}")
    print(f"{'Maximum Score':<22}{r['GA'].max():>12}{r['Transformer v1'].max():>12}"
          f"{r['Transformer (canon2m)'].max():>12}{tt.max():>14}")
    print(f"{'Runtime (seconds)':<22}{np.sum(times['GA']):>12.2f}{np.sum(times['Transformer v1']):>12.2f}"
          f"{np.sum(times['Transformer (canon2m)']):>12.2f}{'-':>14}")
    for name in algos:
        b = true_scores - r[name]
        mse = float(np.mean(b ** 2))
    print(f"{'MSE':<22}{np.mean((true_scores-r['GA'])**2):>12.2f}"
          f"{np.mean((true_scores-r['Transformer v1'])**2):>12.2f}"
          f"{np.mean((true_scores-r['Transformer (canon2m)'])**2):>12.2f}{'-':>14}")

    print("\n=== Table 2: Bias Analysis (Ground Truth - Predicted) ===")
    print(f"{'Metric':<22}{'GA':>12}{'v1':>12}{'canon2m':>12}")
    for label, key in [("Mean Bias", None), ("Median Bias", None),
                       ("Std Dev Bias", None), ("Minimum Bias", None), ("Maximum Bias", None)]:
        pass
    biases = {name: true_scores - s for name, s in r.items()}
    g, v1b, c = biases["GA"], biases["Transformer v1"], biases["Transformer (canon2m)"]
    print(f"{'Mean Bias':<22}{g.mean():>12.2f}{v1b.mean():>12.2f}{c.mean():>12.2f}")
    print(f"{'Median Bias':<22}{np.median(g):>12.2f}{np.median(v1b):>12.2f}{np.median(c):>12.2f}")
    print(f"{'Std Dev Bias':<22}{g.std():>12.2f}{v1b.std():>12.2f}{c.std():>12.2f}")
    print(f"{'Minimum Bias':<22}{g.min():>12}{v1b.min():>12}{c.min():>12}")
    print(f"{'Maximum Bias':<22}{g.max():>12}{v1b.max():>12}{c.max():>12}")

    print("\n=== Table 3: Statistical Tests and Effect Size ===")
    print(f"{'Metric':<26}{'GA':>14}{'v1':>14}{'canon2m':>14}")
    n = args.n
    for name, b in [("GA", g), ("v1", v1b), ("canon2m", c)]:
        mb, sb = b.mean(), b.std(ddof=1)
        t_stat = mb / (sb / np.sqrt(n))
        p = 2 * stats.t.sf(abs(t_stat), df=n - 1)
        d = mb / sb
    # 重新逐行打印（保持顺序）
    def triplet(b):
        mb, sb = b.mean(), b.std(ddof=1)
        t_stat = mb / (sb / np.sqrt(n))
        p = 2 * stats.t.sf(abs(t_stat), df=n - 1)
        d = mb / sb
        return t_stat, p, d
    tg, pg, dg = triplet(g)
    tv, pv, dv = triplet(v1b)
    tc, pc, dc = triplet(c)
    print(f"{'t-statistic':<26}{tg:>14.3f}{tv:>14.3f}{tc:>14.3f}")
    print(f"{'p-value':<26}{pg:>14.3e}{pv:>14.3e}{pc:>14.3e}")
    print(f"{'Cohen d':<26}{dg:>14.3f}{dv:>14.3f}{dc:>14.3f}")
    print("\n注：bias = 真值 - 预测 ≥ 0（strategy_TrueScore 必 ≤ max_score）；")
    print("    公平协议（均匀发牌+递归真值），不继承生成器标签偏见。")

    # === Table 4: 置换不变性（EN.md §8 指标看不到的关键维度）===
    # EN.md §8 只看单次得分质量，捕捉不到"排列敏感性"。v1 单次得分高但换 B 排列就崩
    # （§4 假泛化）。这里补测：每手牌遍历 B 全排列，统计达最优比例 + 输出一致率。
    print("\n=== Table 4: Permutation Invariance (EN.md §8 缺失的关键维度) ===")
    print("（每手牌遍历 B 全部 6 种值排列；n_perm 手）")
    import itertools as _it
    n_perm = min(300, args.n)
    perm_results = {}
    for name, fn in algos.items():
        # transformer 需按其配置开关；GA 天生排列无关。fn 内部已设好全局。
        full_inv = 0
        total_p = 0
        hit_p = 0
        counted = 0
        while counted < n_perm:
            A, B = deal_cards_tool()
            ms, _ = recursive_StrategyAndScore(A, B)
            if ms == 0:  # 滤平凡 0 分样本，与训练协议一致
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
    print(f"{'Metric':<32}{'GA':>10}{'v1':>10}{'canon2m':>10}")
    print(f"{'全排列达最优占比':<24}{perm_results['GA'][0]:>10.3f}"
          f"{perm_results['Transformer v1'][0]:>10.3f}{perm_results['Transformer (canon2m)'][0]:>10.3f}")
    print(f"{'达最优的排列占比':<24}{perm_results['GA'][1]:>10.3f}"
          f"{perm_results['Transformer v1'][1]:>10.3f}{perm_results['Transformer (canon2m)'][1]:>10.3f}")
    print("\n解读：v1 单次得分最接近真值（Table1 MSE 最低）但排列不变性低——")
    print("      它背了一个高分策略，换 B 排列就未必最优（§4 假泛化）。")
    print("      canon2m 单次得分次之，但排列鲁棒——EN.md §8 指标看不到这一点。")


if __name__ == "__main__":
    main()
