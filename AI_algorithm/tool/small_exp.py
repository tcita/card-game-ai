"""
小样本方向验证实验（替代百万级全量跑）

设计意图：
  - 用 30 万样本 + 少量 epochs 快速验证某个训练方向是否值得上全量
  - 每个方向 ~15 分钟，跑完立刻与基线 v2.pth（当前 tie-aware 0.380）对比
  - 只有明显好于基线（见 --min-gain）才值得跑百万级全量

用法：
  # 方向 1：pos_weight 回到 1.0（对照组，确认 order 头恢复）
  python small_exp.py --tag posw1 --n 300000 --epochs 15 --pos-weight 1.0

  # 方向 2：tie-aware pos 目标（主攻，需要先用 prep_tie_pos.py 生成数据）
  python small_exp.py --tag tiepos --n 300000 --epochs 15 --pos-weight 1.0 \
      --data AI_algorithm/json/data_tie_300k.jsonl --tie-pos

参数：
  --tag         实验标识，模型存到 trained/exp_<tag>.pth，日志存到 logs/<tag>.log
  --data        训练数据（默认 2m 数据前 N 条）
  --n           样本数
  --epochs      epochs
  --pos-weight  pos 损失权重
  --tie-pos     使用 tie-aware pos 目标（需数据里带 pos_ties 字段）
  --baseline    基线模型路径（默认 v2.pth）
  --rounds      评测手数
  --decomp      失败分解手数
  --min-gain    tie-aware 相对基线的最小提升，达到才判定"值得上全量"
"""
import argparse
import json
import os
import random
import sys
import time

import numpy as np
import torch

BASE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(os.path.dirname(BASE))
sys.path.insert(0, PROJECT)

import AI_algorithm.Trans as T
from AI_algorithm.tool.two_model_comparing import (
    make_predictor, run_evaluation, print_report)
from AI_algorithm.evaluate_permutation import load_model as load_eval_model, permutation_invariance
from AI_algorithm.tool.perm_consistency import measure_consistency

LOG_DIR = os.path.join(PROJECT, "logs")
MODEL_DIR = os.path.join(PROJECT, "trained")


def load_n_samples(path, n):
    samples = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            samples.append(json.loads(line))
            if len(samples) >= n:
                break
    return samples


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--data", default=os.path.join(PROJECT, "AI_algorithm", "json", "data_Trans_fill_2m.jsonl"))
    ap.add_argument("--n", type=int, default=300000)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--pos-weight", type=float, default=1.0)
    ap.add_argument("--tie-pos", action="store_true")
    ap.add_argument("--tie-order", action="store_true")
    ap.add_argument("--shared-pos", action="store_true",
                    help="B 行共享位置编码（架构层置换不变）")
    ap.add_argument("--set-pool", action="store_true",
                    help="方案B：B 行集合池化（架构上强制排列不变）")
    ap.add_argument("--consist", type=float, default=0.0,
                    help="置换一致性正则权重 λ（同一(A,B)两排列输出逆映射后一致），前2个epoch只用监督项")
    ap.add_argument("--consist-ramp", type=int, default=2,
                    help="一致性正则开始生效的 epoch（默认2，此前只用监督项）")
    ap.add_argument("--canonicalize", action="store_true",
                    help="输入规范化：训练+推理都把 B 确定性升序（结构置换不变，保留原架构表达力）")
    ap.add_argument("--pos-cls", action="store_true",
                    help="pos 分类头：每元素输出 9 个插入位置类别 + tie-aware soft target，从根消除取整落空")
    ap.add_argument("--perm-n", type=int, default=200,
                    help="置换不变性/一致率测试手牌数")
    ap.add_argument("--baseline", default=os.path.join(PROJECT, "trained", "transformer_move_predictor_6x3_v2.pth"))
    ap.add_argument("--baseline-dim", type=int, default=7,
                    help="基线模型输入特征维度（旧 6 维模型如 tiepos/tie2m 传 6）")
    ap.add_argument("--rounds", type=int, default=800)
    ap.add_argument("--decomp", type=int, default=300)
    ap.add_argument("--min-gain", type=float, default=0.05,
                    help="tie-aware 相对基线的最小提升，达到才判定值得上全量")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    os.makedirs(LOG_DIR, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)
    tag = args.tag
    model_path = os.path.join(MODEL_DIR, f"exp_{tag}.pth")
    log_file = os.path.join(LOG_DIR, f"{tag}.log")

    t0 = time.time()
    print(f"[{tag}] 加载数据 {args.data} 前 {args.n} 条...")
    train_data = load_n_samples(args.data, args.n)
    if args.tie_pos and not any("pos_ties" in s for s in train_data[:10]):
        print("错误: --tie-pos 需要数据带 pos_ties 字段（先用 prep_tie_pos.py 生成）")
        sys.exit(1)
    if args.tie_order and not any("best_orders" in s for s in train_data[:10]):
        print("错误: --tie-order 需要数据带 best_orders 字段（用 prep_tie_pos.py --full 生成）")
        sys.exit(1)
    print(f"[{tag}] 加载 {len(train_data)} 条，用时 {time.time() - t0:.1f}s")

    # canonicalize 与 permute_b 互斥：前者确定性升序、后者随机
    use_permute = not args.canonicalize
    print(f"[{tag}] 开始训练: epochs={args.epochs}, pos_weight={args.pos_weight}, "
          f"tie_pos={args.tie_pos}, tie_order={args.tie_order}, "
          f"permute_b={use_permute}, canonicalize_b={args.canonicalize}")
    T.train_model(
        train_data,
        epochs=args.epochs,
        batch_size=2048,
        model_path=model_path,
        num_a=6, num_b=3,
        warmup_epochs=5, lr_max=0.0003, lr_min=0.0000001,
        patience=12, min_delta=0.005,
        permute_b=use_permute,
        pos_weight=args.pos_weight,
        log_file=log_file,
        b_shared_pos=args.shared_pos,
        b_set_pool=args.set_pool,
        consist_lambda=args.consist,
        consist_ramp_epochs=args.consist_ramp,
        canonicalize_b=args.canonicalize,
        pos_cls=args.pos_cls,
    )

    # 推理开关：候选按 canonicalize 设置，基线恒为 False（训练时未规范）
    T.canonicalize_inference = args.canonicalize

    # 评估：候选模型 vs 基线（候选按 canonicalize，基线恒关、按其训练维度加载）
    print(f"[{tag}] 评测（rounds={args.rounds}, decomp={args.decomp}）...")
    model_fns = [make_predictor(model_path, "v2", input_dim=7, canonicalize=args.canonicalize,
                                pos_cls=args.pos_cls)]
    labels = [f"exp_{tag}"]
    if os.path.exists(args.baseline):
        model_fns.append(make_predictor(args.baseline, "v2", input_dim=args.baseline_dim,
                                        canonicalize=False, pos_cls=False))
        labels.append(f"baseline({os.path.basename(args.baseline)})")
    results, true_scores, tied_sizes, achieved = run_evaluation(
        model_fns, labels, rounds=args.rounds, decomp_n=args.decomp)
    print_report(results, args.decomp, tied_sizes)

    # 置换不变性 + 输出一致率（候选模型；实验焦点）
    print(f"[{tag}] 置换不变性 + 输出一致率（perm_n={args.perm_n}）...")
    cand_model = load_eval_model(model_path, "v2", pos_cls=args.pos_cls)
    inv = permutation_invariance(cand_model, args.perm_n, input_dim=7)
    consist_full, consist_ratio = measure_consistency(cand_model, args.perm_n, input_dim=7)
    print(f"\n=== 置换指标（exp_{tag}）===")
    print(f"  置换不变性 (全排列达最优占比) : {inv['full_invariance']:.4f}")
    print(f"  置换命中率 (达最优的排列占比) : {inv['perm_hit_ratio']:.4f}")
    print(f"  完全一致 (全排列输出相同)    : {consist_full:.4f}")
    print(f"  输出一致率 (一致对/总对)      : {consist_ratio:.4f}")

    # 判定
    cand = results[f"exp_{tag}"]
    if "baseline(" in labels[1]:
        base = results[labels[1]]
        gain = cand["tie_aware_acc"] - base["tie_aware_acc"]
        verdict = "值得上全量" if gain >= args.min_gain else "不值得（未明显超越基线）"
        print(f"\n=== 判定 ===")
        print(f"  候选 tie-aware {cand['tie_aware_acc']:.3f} vs 基线 {base['tie_aware_acc']:.3f}")
        print(f"  提升 {gain:+.3f}（阈值 {args.min_gain}）-> {verdict}")
    else:
        print(f"\n=== 判定 ===（未提供基线）候选 tie-aware {cand['tie_aware_acc']:.3f}")

    # 方向达标判定（tie-aware ≥ 0.45 且 输出一致率 ≥ 0.7 同时成立）
    pass_quality = cand["tie_aware_acc"] >= 0.45
    pass_consist = consist_ratio >= 0.7
    print(f"  方向达标: tie-aware≥0.45 [{('✓' if pass_quality else '✗')}] & 一致率≥0.7 "
          f"[{('✓' if pass_consist else '✗')}] -> "
          f"{'达标，值得上 2M 全量' if (pass_quality and pass_consist) else '未同时达标'}")


if __name__ == "__main__":
    main()
