"""
训练数据生成器：全随机发牌 + 递归真值 + 滤 max_score==0 的平凡样本。

发牌：deal_cards_tool（全随机，A 6 distinct、B 3 张可重复/可不与 A 相交）。
过滤：max_score==0 的手牌（A∩B=∅ 且 B 无重复）任意策略都得 0 分，
      无最优解可言，是平凡样本——不加入训练集（避免标签噪声）。
      这是客观的游戏规则判定，非启发式先验。
标签：best_moves（递归最优策略），补齐到 3 步（递归在"再出牌也不得分"时
      会少返回 move，用 [i,0] 占位）。

输出 jsonl，每行一个样本：{"A","B","max_score","best_moves"}。
后续 prep_tie_pos.py 在此基础上追加 pos_ties 字段。

用法：
  python Get_trainingset.py --n 2000000 --out json/data_uniform_2m.jsonl
"""
import argparse
import json
import os
import sys
import time

BASE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(BASE)
sys.path.insert(0, PROJECT)

from AI_algorithm.tool.tool import deal_cards_tool
from AI_algorithm.brute_force import recursive_StrategyAndScore


def generate_training_data(num_samples, out_path, log_every=10000):
    dataset = []
    attempts = 0
    skipped_zero = 0
    t0 = time.time()

    while len(dataset) < num_samples:
        attempts += 1
        A, B = deal_cards_tool()
        max_score, best_moves = recursive_StrategyAndScore(A, B)

        # 滤 max_score==0 的平凡样本（任意策略都得 0 分，无最优解）
        if max_score == 0:
            skipped_zero += 1
            continue

        # 补齐 best_moves 到 3 步（递归在"再出牌也不得分"时会少返回 move）
        whole = [0, 1, 2]
        current_rows = set(move[0] for move in best_moves)
        remaining = [i for i in whole if i not in current_rows]
        for i in remaining:
            if len(best_moves) < 3:
                best_moves.append([i, 0])

        dataset.append({"A": A, "B": B, "max_score": max_score, "best_moves": best_moves})

        if len(dataset) % log_every == 0:
            elapsed = time.time() - t0
            rate = len(dataset) / elapsed
            eta = (num_samples - len(dataset)) / rate
            print(f"  {len(dataset)}/{num_samples} (尝试 {attempts}, 滤0分 {skipped_zero}, "
                  f"{rate:.0f}/s, ETA {eta/60:.0f}min)")

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for s in dataset:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")

    elapsed = time.time() - t0
    print(f"\n完成：{len(dataset)} 样本（尝试 {attempts} 次，滤掉 0 分 {skipped_zero} 次）")
    print(f"  0 分占比：{skipped_zero/attempts:.2%}")
    print(f"  总用时：{elapsed/60:.1f}min")
    print(f"  已写入：{out_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000000, help="目标样本数（滤0分后）")
    ap.add_argument("--out", default=os.path.join(BASE, "json", "data_uniform_2m.jsonl"))
    ap.add_argument("--log-every", type=int, default=10000)
    args = ap.parse_args()
    print(f"生成 {args.n} 样本（全随机发牌 + 滤 max_score==0）-> {args.out}")
    generate_training_data(args.n, args.out, args.log_every)
