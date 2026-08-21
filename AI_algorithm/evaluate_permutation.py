"""
tie-aware 评估脚本（置换不变性 + 得分准确率 vs 递归真值）

用途：
  1. score-based 准确率：预测策略经 strategy_TrueScore 得到的实际得分 == 递归真值 max_score 的比例
     （平局顺序同样最优也算对，即 tie-aware，避免生成器标签偏见污染指标）
  2. 置换不变性测试：同一手牌 (A, B)，遍历 B 的所有值排列，统计模型在多少个排列下仍能达到 max_score

用法：
  python evaluate_permutation.py [model1_path] [model2_path] [--n N] [--perm_n M]

模型架构预设：
  v1: d_model=256  nhead=4  layers=3  ff=512     (transformer_move_predictor_6x3.pth)
  v2: d_model=512  nhead=8  layers=6  ff=2048    (transformer_move_predictor_6x3_v2.pth)
"""
import argparse
import itertools
import sys
import os

import numpy as np
import torch

BASE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(BASE)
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


def load_model(path, preset, input_dim=7, pos_cls=False):
    cfg = ARCH_PRESETS[preset]
    model = TransformerMovePredictor(input_dim=input_dim, num_a=6, num_b=3, dropout=0.1,
                                     pos_cls=pos_cls, **cfg)
    model.load_state_dict(torch.load(path, map_location=device))
    model.to(device).eval()
    return model


def predict_strategy(model, A, B, num_a=6, num_b=3, input_dim=7):
    """与 Transformer_predict 相同的解码逻辑（无 GA、无快速路径打印）。"""
    model.eval()
    # 输入规范化：B 升序后喂特征，输出 unsort 回调用方 B 空间（结构置换不变）
    sigma = None
    if _T.canonicalize_inference:
        sigma = _T.canonical_sigma(B)
        B = [B[s] for s in sigma]
    feat = build_enhanced_features(A, B, num_a, num_b)
    if input_dim < feat.shape[1]:
        feat = feat[:, :input_dim]
    inp = torch.FloatTensor(feat).unsqueeze(0).to(device)
    with torch.no_grad():
        order_logits, pos_preds = model(inp)
    order = sort_order(order_logits).squeeze(0).cpu().numpy()
    if getattr(model, 'pos_cls', False):
        from AI_algorithm.Trans import decode_pos_cls
        pos = decode_pos_cls(pos_preds, num_a, num_b).squeeze(0).cpu().numpy().tolist()
    else:
        pos_raw = pos_preds.squeeze(0).cpu().numpy()
        pos_base = len(A)
        pos = [int(np.clip(pos_raw[k], 0, pos_base + k)) for k in range(num_b)]
    moves = [[int(order[k]), pos[k]] for k in range(num_b)]
    if sigma is not None:
        moves = [[int(sigma[m[0]]), m[1]] for m in moves]
    return moves


def true_max_score(A, B):
    max_score, _ = recursive_StrategyAndScore(A, B)
    return max_score


def score_accuracy(model, n_hands, tag="", input_dim=7):
    """返回 (tie_aware_accuracy, mean_achieved, mean_bias, mse)"""
    hits = 0
    achieved_list = []
    bias_list = []
    counted = 0
    while counted < n_hands:
        A, B = deal_cards_tool()
        max_score = true_max_score(A, B)
        if max_score == 0:  # 滤平凡 0 分样本，与训练协议一致
            continue
        moves = predict_strategy(model, A, B, input_dim=input_dim)
        achieved = strategy_TrueScore(A, B, moves)
        achieved_list.append(achieved)
        bias_list.append(max_score - achieved)
        if achieved == max_score:
            hits += 1
        counted += 1
    acc = hits / n_hands
    return {
        "tie_aware_acc": acc,
        "mean_achieved": float(np.mean(achieved_list)),
        "mean_bias": float(np.mean(bias_list)),
        "mse": float(np.mean(np.square(bias_list))),
        "max_bias": float(np.max(bias_list)),
    }


def permutation_invariance(model, n_hands, tag="", input_dim=7):
    """
    对每手牌遍历 B 的所有值排列（去重），统计：
      - 全排列都达到 max_score 的手牌占比 (full_invariance)
      - 平均每手达到 max_score 的排列数 / 总排列数 (perm_hit_ratio)
    """
    full_hit = 0
    total_perms = 0
    hit_perms = 0
    counted = 0
    while counted < n_hands:
        A, B = deal_cards_tool()
        max_score = true_max_score(A, B)
        if max_score == 0:  # 滤平凡 0 分样本，与训练协议一致
            continue
        perms = list({tuple(p) for p in itertools.permutations(B)})  # 去重
        hit = 0
        for pB in perms:
            moves = predict_strategy(model, A, list(pB), input_dim=input_dim)
            if strategy_TrueScore(A, list(pB), moves) == max_score:
                hit += 1
        total_perms += len(perms)
        hit_perms += hit
        if hit == len(perms):
            full_hit += 1
        counted += 1
    return {
        "full_invariance": full_hit / n_hands,
        "perm_hit_ratio": hit_perms / total_perms if total_perms else 0.0,
    }


def print_report(name, acc, inv):
    print(f"  {name}:")
    print(f"    tie-aware 准确率 (达到 max_score 占比) : {acc['tie_aware_acc']:.4f}")
    print(f"    平均实际得分 / 平均偏差 / MSE           : {acc['mean_achieved']:.2f} / {acc['mean_bias']:.2f} / {acc['mse']:.2f}")
    print(f"    最大偏差 (真值-预测)                  : {acc['max_bias']:.1f}")
    print(f"    置换不变性 (全排列达最优占比)          : {inv['full_invariance']:.4f}")
    print(f"    置换命中率 (达到最优的排列占比)        : {inv['perm_hit_ratio']:.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model1", nargs="?", default=os.path.join(PROJECT, "trained", "transformer_move_predictor_6x3.pth"))
    ap.add_argument("model2", nargs="?", default=os.path.join(PROJECT, "trained", "transformer_move_predictor_6x3_v2.pth"))
    ap.add_argument("--preset1", default="v1")
    ap.add_argument("--preset2", default="v2")
    ap.add_argument("--n", type=int, default=2000, help="准确率测试手牌数")
    ap.add_argument("--perm_n", type=int, default=400, help="置换不变性测试手牌数")
    ap.add_argument("--dim1", type=int, default=7, help="模型1输入特征维度（旧模型6，新特征7）")
    ap.add_argument("--dim2", type=int, default=7, help="模型2输入特征维度（旧模型6，新特征7）")
    ap.add_argument("--future-score", action="store_true",
                    help="使用含 future_score 的特征（旧模型 v1/tie2m 训练时用）")
    ap.add_argument("--canonicalize", action="store_true",
                    help="推理时把 B 规范化为升序（训练 canonicalize_b 的模型配套；结构置换不变）")
    ap.add_argument("--pos-cls", action="store_true",
                    help="模型用 pos 分类头（加载 pos_cls 训练的模型时配套）")
    args = ap.parse_args()

    _T.use_future_score = args.future_score
    _T.canonicalize_inference = args.canonicalize

    print("device:", device)
    print("model1:", args.model1, "preset=", args.preset1, "dim=", args.dim1)
    print("model2:", args.model2, "preset=", args.preset2, "dim=", args.dim2)

    if os.path.exists(args.model1):
        m1 = load_model(args.model1, args.preset1, input_dim=args.dim1, pos_cls=args.pos_cls)
        acc1 = score_accuracy(m1, args.n, "model1", input_dim=args.dim1)
        inv1 = permutation_invariance(m1, args.perm_n, "model1", input_dim=args.dim1)
        print_report("model1", acc1, inv1)
    else:
        print(f"[skip] model1 不存在: {args.model1}")

    if os.path.exists(args.model2) and args.model2 != args.model1:
        m2 = load_model(args.model2, args.preset2, input_dim=args.dim2, pos_cls=False)
        acc2 = score_accuracy(m2, args.n, "model2", input_dim=args.dim2)
        inv2 = permutation_invariance(m2, args.perm_n, "model2", input_dim=args.dim2)
        print_report("model2", acc2, inv2)
    else:
        print(f"[skip] model2 不存在: {args.model2}")


if __name__ == "__main__":
    main()
