"""
超快置换一致性测试（无真值、纯前向）

置换不变性的本质：同一手牌 (A, B)，B 换任意排列，模型输出（逆映射回原始
B 索引空间后）应完全一致。本脚本不调用递归真值，只对每手牌的 6 种排列做
批量前向推理，统计输出一致性。

指标：
  - full_consistency : 全部排列输出（逆映射后）完全一致的手牌占比
  - avg_consistency  : 平均每手"一致的排列对数 / 总排列对数"

用法：
  python perm_consistency.py [model_path] [--preset v2] [--n 200]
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
from AI_algorithm.Trans import TransformerMovePredictor, build_enhanced_features
from AI_algorithm.tool.tool import deal_cards_tool
from AI_algorithm.brute_force import recursive_StrategyAndScore

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

ARCH_PRESETS = {
    "v1": dict(d_model=256, nhead=4, num_encoder_layers=3, dim_feedforward=512),
    "v2": dict(d_model=512, nhead=8, num_encoder_layers=6, dim_feedforward=2048),
}


def load_model(path, preset, input_dim=7, shared_pos=False, set_pool=False, pos_cls=False):
    cfg = ARCH_PRESETS[preset]
    model = TransformerMovePredictor(input_dim=input_dim, num_a=6, num_b=3, dropout=0.1,
                                     b_shared_pos=shared_pos, b_set_pool=set_pool, pos_cls=pos_cls, **cfg)
    model.load_state_dict(torch.load(path, map_location=device))
    model.to(device).eval()
    return model


def predict_moves(model, A, B, input_dim=7):
    """单样本推理 -> moves（相对 B 当前列表的索引 + 绝对插入位置）"""
    # 输入规范化：B 升序后喂特征，输出 unsort 回调用方 B 空间（结构置换不变）
    sigma = None
    if _T.canonicalize_inference:
        sigma = _T.canonical_sigma(B)
        B = [B[s] for s in sigma]
    feat = build_enhanced_features(A, B, 6, 3)
    if input_dim < feat.shape[1]:
        feat = feat[:, :input_dim]  # 兼容旧 6 维模型
    inp = torch.FloatTensor(feat).unsqueeze(0).to(device)
    with torch.no_grad():
        order_logits, pos_preds = model(inp)
    order = torch.argsort(order_logits.squeeze(0)[:, 0], descending=True).cpu().numpy()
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


def normalize_to_original(moves, perm):
    """把相对 perm 列表索引的输出，逆映射回原始 B 索引空间。perm 是原始索引的排列。"""
    order = [perm[m[0]] for m in moves]
    pos = [m[1] for m in moves]
    return (tuple(order), tuple(pos))


def measure_consistency(model, n, input_dim=7):
    """对 n 手牌，每手遍历 B 的 6 种索引排列，统计输出（逆映射回原始 B 索引空间后）
    的一致性。返回 (full_consistency, avg_consistency)。

    注：一致性在 moves 层比较。若模型 logits 近并列，sort_order 的随机回退会引入
    解码噪声——这真实反映了模型缺陷，非 wrapper bug（canonicalize 的结构性保证
    在 logits 层成立）。"""
    full_consist = 0
    total_pairs = 0
    consist_pairs = 0
    counted = 0
    while counted < n:
        A, B = deal_cards_tool()
        max_score, _ = recursive_StrategyAndScore(A, B)
        if max_score == 0:  # 滤平凡 0 分样本，与训练/评测协议一致
            continue
        perms = list({tuple(p) for p in itertools.permutations(range(3))})  # 6 种索引排列
        outputs = []
        for perm in perms:
            pB = [B[i] for i in perm]
            moves = predict_moves(model, A, pB, input_dim)
            outputs.append(normalize_to_original(moves, perm))

        k = len(outputs)
        pair_ok = 0
        for i in range(k):
            for j in range(i + 1, k):
                total_pairs += 1
                if outputs[i] == outputs[j]:
                    consist_pairs += 1
                    pair_ok += 1
        if pair_ok == k * (k - 1) // 2:
            full_consist += 1
        counted += 1
    full = full_consist / n if n else 0.0
    avg = consist_pairs / total_pairs if total_pairs else 0.0
    return full, avg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", nargs="?", default=os.path.join(PROJECT, "trained", "exp_tie2m.pth"))
    ap.add_argument("--preset", default="v2")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--dim", type=int, default=7, help="输入特征维度（旧模型6维，新特征7维）")
    ap.add_argument("--future-score", action="store_true",
                    help="使用含 future_score 的特征（旧模型 v1/tie2m 训练时用；新实验不用）")
    ap.add_argument("--shared-pos", action="store_true", help="B 行共享位置编码的架构")
    ap.add_argument("--set-pool", action="store_true", help="方案B：B 行集合池化架构")
    ap.add_argument("--canonicalize", action="store_true",
                    help="推理时把 B 规范化为升序（训练 canonicalize_b 的模型配套；结构置换不变）")
    ap.add_argument("--pos-cls", action="store_true",
                    help="模型用 pos 分类头（加载 pos_cls 训练的模型时配套）")
    args = ap.parse_args()

    _T.use_future_score = args.future_score
    _T.canonicalize_inference = args.canonicalize

    if not os.path.exists(args.model):
        print(f"[skip] 模型不存在: {args.model}")
        return

    model = load_model(args.model, args.preset, input_dim=args.dim, shared_pos=args.shared_pos,
                       set_pool=args.set_pool, pos_cls=args.pos_cls)
    print("device:", device, "| model:", os.path.basename(args.model), "| preset:", args.preset, "| n:", args.n)

    full, avg = measure_consistency(model, args.n, input_dim=args.dim)
    print(f"\n  完全一致 (全部排列输出相同) 的手牌占比 : {full:.4f}")
    print(f"  排列输出一致率 (一致对/总对)          : {avg:.4f}")


if __name__ == "__main__":
    main()
