"""
TTA（测试时增强）评测：对同一手牌遍历 B 的所有排列做推理取平均，再评估
tie-aware 准确率 + 置换不变性。

对比：
  普通预测（predict_strategy）vs TTA 预测（Transformer_predict_TTA）

用法：
  python eval_tta.py [model_path] [--preset v2] [--n 2000] [--perm_n 400]
"""
import argparse
import itertools
import os
import sys

import numpy as np
import torch

BASE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(os.path.dirname(BASE))
sys.path.insert(0, PROJECT)

import AI_algorithm.Trans as _T
from AI_algorithm.Trans import (TransformerMovePredictor, Transformer_predict_TTA,
                                build_enhanced_features, sort_order)
from AI_algorithm.brute_force import recursive_StrategyAndScore
from AI_algorithm.tool.tool import deal_cards_tool, strategy_TrueScore

import itertools as _itertools

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

ARCH_PRESETS = {
    "v1": dict(d_model=256, nhead=4, num_encoder_layers=3, dim_feedforward=512),
    "v2": dict(d_model=512, nhead=8, num_encoder_layers=6, dim_feedforward=2048),
}


def load_model(path, preset, input_dim=7, shared_pos=False, set_pool=False):
    cfg = ARCH_PRESETS[preset]
    model = TransformerMovePredictor(input_dim=input_dim, num_a=6, num_b=3, dropout=0.1,
                                     b_shared_pos=shared_pos, b_set_pool=set_pool, **cfg)
    model.load_state_dict(torch.load(path, map_location=device))
    model.to(device).eval()
    return model


def predict_plain(model, A, B, input_dim=7):
    feat = build_enhanced_features(A, B, 6, 3)
    if input_dim < feat.shape[1]:
        feat = feat[:, :input_dim]
    inp = torch.FloatTensor(feat).unsqueeze(0).to(device)
    with torch.no_grad():
        order_logits, pos_preds = model(inp)
    order = sort_order(order_logits).squeeze(0).cpu().numpy()
    pos_raw = pos_preds.squeeze(0).cpu().numpy()
    return [[int(order[k]), int(np.clip(pos_raw[k], 0, 6 + k))] for k in range(3)]


def predict_tta(model, A, B):
    return Transformer_predict_TTA(A, B, model, num_a=6, num_b=3)


def predict_vote(model, A, B, num_a=6, num_b=3, input_dim=7):
    """测试时投票：6 种 B 排列各自出完整策略，逆映射回原始 B 索引空间，
    用 strategy_TrueScore（便宜模拟，非穷举）算真实得分，选得分最高的。"""
    best_moves = None
    best_score = -1
    for perm in _itertools.permutations(range(num_b)):
        pB = [B[i] for i in perm]
        moves = predict_plain(model, A, pB, input_dim)  # 相对 pB 索引空间
        # 逆映射回原始 B 索引空间：order 是 pB 内的索引 -> B 的原始索引
        moves_orig = [[perm[m[0]], m[1]] for m in moves]
        s = strategy_TrueScore(A, B, moves_orig)
        if s > best_score:
            best_score = s
            best_moves = moves_orig
    return best_moves


def _predict(model, mode, A, B, input_dim=7):
    if mode == "tta":
        return predict_tta(model, A, B)
    if mode == "vote":
        return predict_vote(model, A, B, input_dim=input_dim)
    return predict_plain(model, A, B, input_dim)


def run_eval(model, n_hands, mode, tag="", input_dim=7):
    hits = 0
    achieved_list = []
    bias_list = []
    for _ in range(n_hands):
        A, B = deal_cards_tool()
        max_score, _ = recursive_StrategyAndScore(A, B)
        moves = _predict(model, mode, A, B, input_dim)
        achieved = strategy_TrueScore(A, B, moves)
        achieved_list.append(achieved)
        bias_list.append(max_score - achieved)
        if achieved == max_score:
            hits += 1
    return {
        "tie_aware_acc": hits / n_hands,
        "mean_achieved": float(np.mean(achieved_list)),
        "mean_bias": float(np.mean(bias_list)),
        "mse": float(np.mean(np.square(bias_list))),
        "max_bias": float(np.max(bias_list)),
    }


def run_perm(model, n_hands, mode, tag="", input_dim=7):
    full_hit = 0
    total_perms = 0
    hit_perms = 0
    for _ in range(n_hands):
        A, B = deal_cards_tool()
        max_score, _ = recursive_StrategyAndScore(A, B)
        perms = list({tuple(p) for p in itertools.permutations(B)})
        hit = 0
        for pB in perms:
            moves = _predict(model, mode, A, list(pB), input_dim)
            if strategy_TrueScore(A, list(pB), moves) == max_score:
                hit += 1
        total_perms += len(perms)
        hit_perms += hit
        if hit == len(perms):
            full_hit += 1
    return {
        "full_invariance": full_hit / n_hands,
        "perm_hit_ratio": hit_perms / total_perms if total_perms else 0.0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", nargs="?", default=os.path.join(PROJECT, "trained", "exp_tie2m.pth"))
    ap.add_argument("--preset", default="v2")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--perm_n", type=int, default=400)
    ap.add_argument("--dim", type=int, default=7, help="输入特征维度（旧模型6维，新特征7维）")
    ap.add_argument("--future-score", action="store_true",
                    help="使用含 future_score 的特征（旧模型 v1/tie2m 训练时用；新实验 nofs/id7 不用）")
    ap.add_argument("--shared-pos", action="store_true", help="B 行共享位置编码的架构")
    ap.add_argument("--set-pool", action="store_true", help="方案B：B 行集合池化架构")
    args = ap.parse_args()

    _T.use_future_score = args.future_score

    if not os.path.exists(args.model):
        print(f"[skip] 模型不存在: {args.model}")
        return

    print("device:", device)
    print("model:", args.model, "preset=", args.preset)
    model = load_model(args.model, args.preset, input_dim=args.dim, shared_pos=args.shared_pos,
                       set_pool=args.set_pool)

    for mode in ("plain", "tta", "vote"):
        acc = run_eval(model, args.n, mode, input_dim=args.dim)
        inv = run_perm(model, args.perm_n, mode, input_dim=args.dim)
        print(f"\n  [{mode}]")
        print(f"    tie-aware 准确率   : {acc['tie_aware_acc']:.4f}")
        print(f"    平均得分/偏差/MSE  : {acc['mean_achieved']:.2f} / {acc['mean_bias']:.2f} / {acc['mse']:.2f}")
        print(f"    最大偏差           : {acc['max_bias']:.1f}")
        print(f"    置换不变性(全排列) : {inv['full_invariance']:.4f}")
        print(f"    置换命中率         : {inv['perm_hit_ratio']:.4f}")


if __name__ == "__main__":
    main()
