"""
为小样本实验预计算 tie-aware pos 目标（方案 B 主攻方向）

对每个训练样本，固定它自己的 order（best_moves 的排列顺序），枚举所有插入位置
组合（7*8*9=504 种），找出该 order 能达到的最高分，并把达到该分数的所有位置元组
收集为 pos_ties。训练时 pos 头用 min-MSE 朝"最近的一个合法位置元组"回归，避免
被单条任意平局位置标签带偏。

输出：一个新 jsonl，每个样本在原字段基础上追加 "pos_ties": [[p0,p1,p2], ...]。

用法：
  python prep_tie_pos.py --data data_Trans_fill_2m.jsonl --n 300000 --out data_tie_300k.jsonl [--workers 8]
"""
import argparse
import itertools
import json
import multiprocessing as mp
import os
import sys
import time

BASE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(os.path.dirname(BASE))
sys.path.insert(0, PROJECT)

from AI_algorithm.tool.tool import strategy_TrueScore


def tie_positions_for_sample(sample):
    """固定 sample 的 order，枚举全部位置组合，收集达到该 order 最高分的位置元组。"""
    A, B = sample["A"], sample["B"]
    order = tuple(m[0] for m in sample["best_moves"])
    if len(order) != 3:
        return None
    pos_ranges = [range(len(A) + k + 1) for k in range(len(B))]
    best = -1
    ties = []
    for pos_tup in itertools.product(*pos_ranges):
        strategy = [[order[k], pos_tup[k]] for k in range(len(B))]
        s = strategy_TrueScore(A, B, strategy)
        if s > best:
            best = s
            ties = [list(pos_tup)]
        elif s == best:
            ties.append(list(pos_tup))
    sample["pos_ties"] = ties
    sample["order_best"] = best
    return sample


def tie_full_sample(sample):
    """枚举全部 6 种 order（每种再枚举所有位置），得到所有最优 order 及各自的 pos_ties。

    输出字段：
      best_orders : 达到 max_score 的全部 order 列表 [[o0,o1,o2], ...]
      pos_map     : {order_tuple: [[p0,p1,p2], ...]} 每个最优 order 的合法位置集
    """
    A, B = sample["A"], sample["B"]
    max_score = sample.get("max_score")
    pos_ranges = [range(len(A) + k + 1) for k in range(len(B))]
    best_orders = []
    pos_map = {}
    for order in itertools.permutations(range(len(B))):
        best = -1
        ties = []
        for pos_tup in itertools.product(*pos_ranges):
            strategy = [[order[k], pos_tup[k]] for k in range(len(B))]
            s = strategy_TrueScore(A, B, strategy)
            if s > best:
                best = s
                ties = [list(pos_tup)]
            elif s == best:
                ties.append(list(pos_tup))
        if best == max_score:
            best_orders.append(list(order))
            pos_map[tuple(order)] = ties
    sample["best_orders"] = best_orders
    # JSON 无法序列化 tuple key，转成 "0,2,1" 字符串 key
    sample["pos_map"] = {",".join(str(o) for o in order): ties for order, ties in pos_map.items()}
    return sample


def worker(chunk):
    out = []
    for s in chunk:
        r = tie_positions_for_sample(s)
        if r is not None:
            out.append(r)
    return out


def worker_full(chunk):
    out = []
    for s in chunk:
        r = tie_full_sample(s)
        if r is not None:
            out.append(r)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(PROJECT, "AI_algorithm", "json", "data_Trans_fill_2m.jsonl"))
    ap.add_argument("--n", type=int, default=300000)
    ap.add_argument("--out", default=os.path.join(PROJECT, "AI_algorithm", "json", "data_tie_300k.jsonl"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--full", action="store_true",
                    help="同时计算全部最优 order（best_orders + pos_map），用于采样式 tie-aware order")
    args = ap.parse_args()

    t0 = time.time()
    samples = []
    with open(args.data, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            samples.append(json.loads(line))
            if len(samples) >= args.n:
                break
    print(f"读取 {len(samples)} 个样本，用时 {time.time() - t0:.1f}s")

    # 用 chunk 划分，保留单进程路径（进程数=1 时直接循环）
    n_workers = min(args.workers, len(samples))
    chunks = [samples[i::n_workers] for i in range(n_workers)]
    work_fn = worker_full if args.full else worker

    if n_workers > 1:
        with mp.Pool(n_workers) as pool:
            results = pool.map(work_fn, chunks)
        samples = [s for chunk in results for s in chunk]
    else:
        samples = work_fn(chunks[0])

    print(f"预计算完成，共 {len(samples)} 个样本，用时 {time.time() - t0:.1f}s")
    import numpy as np
    if args.full:
        order_sizes = [len(s.get("best_orders", [])) for s in samples]
        tie_sizes = [len(next(iter(s.get("pos_map", {}).values()), [0])) for s in samples]
        print(f"best_orders 平均数量: {np.mean(order_sizes):.2f} | 最大: {max(order_sizes)}")
        print(f"pos_ties(首order) 平均数量: {np.mean(tie_sizes):.2f}")
    else:
        tie_sizes = [len(s.get("pos_ties", [])) for s in samples]
        print(f"pos_ties 平均数量: {np.mean(tie_sizes):.2f} | 最大: {max(tie_sizes)}")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    print(f"已写入 {args.out}")


if __name__ == "__main__":
    main()
