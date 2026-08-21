"""
失败模式分析（方案 A）：把 tie-aware 失败拆成 order 错误 vs pos 错误

对每手牌：
  - 枚举全部 6 种 B 处理顺序，每种再枚举所有插入位置组合，求"该顺序可达的最高分"
    => 得到最优 order 集合（tie 集合大小）与 max_score
  - 模型输出 decode 成 (order, pos)，计算 achieved 得分
  - 分类：
      命中      : achieved == max_score
      order错误 : 模型的 order 即便配最佳 pos 也够不到 max_score
      pos错误   : 模型的 order 可达最优，但它的 pos 选差了

用法：
  python failure_mode_analysis.py [model_path] [--preset v2] [--n 300]
"""
import argparse
import itertools
import os
import sys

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


def load_model(path, preset, input_dim=7):
    cfg = ARCH_PRESETS[preset]
    model = TransformerMovePredictor(input_dim=input_dim, num_a=6, num_b=3, dropout=0.1, **cfg)
    model.load_state_dict(torch.load(path, map_location=device))
    model.to(device).eval()
    return model


def predict_order_pos(model, A, B, num_a=6, num_b=3, input_dim=7):
    model.eval()
    feat = build_enhanced_features(A, B, num_a, num_b)
    if input_dim < feat.shape[1]:
        feat = feat[:, :input_dim]
    inp = torch.FloatTensor(feat).unsqueeze(0).to(device)
    with torch.no_grad():
        order_logits, pos_preds = model(inp)
    order = sort_order(order_logits).squeeze(0).cpu().numpy()
    pos_raw = pos_preds.squeeze(0).cpu().numpy()
    return order, pos_raw


def best_score_with_order(A, B, order):
    """给定 order，枚举所有插入位置组合，返回该 order 能达到的最高分。"""
    best = -1
    pos_ranges = [range(len(A) + k + 1) for k in range(len(B))]
    for positions in itertools.product(*pos_ranges):
        strategy = [[int(order[k]), pos] for k, pos in enumerate(positions)]
        s = strategy_TrueScore(A, B, strategy)
        if s > best:
            best = s
    return best


def analyze(model, n_hands, tag="", input_dim=7):
    hits = order_errors = pos_errors = 0
    tied_size_list = []
    order_gap_list = []
    pos_gap_list = []
    achieved_list = []
    max_score_list = []
    for _ in range(n_hands):
        A, B = deal_cards_tool()
        max_score, _ = recursive_StrategyAndScore(A, B)
        max_score_list.append(max_score)

        best_orders = []
        for order in itertools.permutations(range(len(B))):
            if best_score_with_order(A, B, order) == max_score:
                best_orders.append(order)
        tied_size_list.append(len(best_orders))

        order, pos_raw = predict_order_pos(model, A, B, input_dim=input_dim)
        moves = [[int(order[k]), int(np.clip(pos_raw[k], 0, len(A) + k))] for k in range(len(B))]
        achieved = strategy_TrueScore(A, B, moves)
        achieved_list.append(achieved)

        if achieved == max_score:
            hits += 1
            continue
        best_with_model_order = best_score_with_order(A, B, order)
        if best_with_model_order < max_score:
            order_errors += 1
            order_gap_list.append(max_score - best_with_model_order)
        else:
            pos_errors += 1
            pos_gap_list.append(max_score - achieved)

    n = n_hands
    tied = np.array(tied_size_list)
    print(f"  {tag}: n={n}")
    print(f"    命中 (达到 max_score)          : {hits} ({hits / n:.1%})")
    print(f"    order 错误 (最佳pos也够不到)   : {order_errors} ({order_errors / n:.1%})  平均分差 "
          f"{np.mean(order_gap_list) if order_gap_list else 0.0:.2f}")
    print(f"    pos 错误  (order可达但pos选错)  : {pos_errors} ({pos_errors / n:.1%})  平均分差 "
          f"{np.mean(pos_gap_list) if pos_gap_list else 0.0:.2f}")
    print(f"    平局最优集合大小: 平均 {tied.mean():.2f} | 含>=2个最优order占比 {(tied >= 2).mean():.1%}")
    print(f"    平均得分 {np.mean(achieved_list):.2f} / 真值 {np.mean(max_score_list):.2f} "
          f"(归一化 {np.mean(achieved_list) / np.mean(max_score_list):.3f})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", nargs="?", default=os.path.join(PROJECT, "trained", "transformer_move_predictor_6x3_v2.pth"))
    ap.add_argument("--preset", default="v2")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--dim", type=int, default=7, help="输入特征维度（旧模型6，新特征7）")
    ap.add_argument("--future-score", action="store_true",
                    help="使用含 future_score 的特征（旧模型 v1/tie2m 训练时用）")
    args = ap.parse_args()

    _T.use_future_score = args.future_score

    print("device:", device)
    print("model:", args.model, "preset=", args.preset, "dim=", args.dim)
    if not os.path.exists(args.model):
        print(f"[skip] 模型不存在: {args.model}")
        return
    model = load_model(args.model, args.preset, input_dim=args.dim)
    analyze(model, args.n, args.model, input_dim=args.dim)


if __name__ == "__main__":
    main()
