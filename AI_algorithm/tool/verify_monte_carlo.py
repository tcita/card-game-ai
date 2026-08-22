"""
重跑蒙特卡洛（manual.md §470 协议）对比两种发牌，并量化 0 分样本。

协议：随机选 B 一张 + 随机位置插入，记录插入后 A 长度分布（A1）。
  - deal_cards_tool：B[0] 强制与 A 相交（当前实现）
  - deal_uniform：全随机 B（新协议，待替换 deal_cards_tool）

同时统计全随机下 max_score==0 的占比（生成器要滤掉的平凡样本）。

不碰 best_moves/标签，只测结构量 + 递归真值，不受生成器标签偏见影响。
"""
import random
import sys
import os
from collections import Counter

BASE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(os.path.dirname(BASE))
sys.path.insert(0, PROJECT)

from AI_algorithm.tool.tool import simulate_insertion_tool, init_deck_tool, deal_cards_tool
from AI_algorithm.brute_force import recursive_StrategyAndScore


def deal_uniform(rnd):
    """全随机发牌：A 6 张 distinct，B 3 张独立随机（可重复、可不与 A 相交）。"""
    deck = init_deck_tool()
    rnd.shuffle(deck)
    au = set()
    A = []
    while len(A) < 6:
        c = deck.pop()
        if c not in au:
            au.add(c)
            A.append(c)
    B = [deck.pop() for _ in range(3)]
    return A, B


def monte_carlo_length(deal_fn, trials, seed=0):
    """manual.md §470 协议：随机选 B 一张、随机位置插入，记录 A1 长度分布 + 期望。"""
    rnd = random.Random(seed)
    counts = Counter()
    total = 0
    for _ in range(trials):
        A, B = deal_fn(rnd)
        card = rnd.choice(B)
        pos = rnd.randint(0, len(A))
        _, _, new_len, _, _ = simulate_insertion_tool(A, card, pos)
        counts[new_len] += 1
        total += new_len
    return counts, total / trials


def zero_score_ratio(deal_fn, trials, seed=0):
    """统计 max_score==0 的占比（生成器要滤掉的平凡样本）。"""
    rnd = random.Random(seed)
    zero = 0
    for _ in range(trials):
        A, B = deal_fn(rnd)
        ms, _ = recursive_StrategyAndScore(A, B)
        if ms == 0:
            zero += 1
    return zero / trials


def main():
    N_LEN = 2_000_000      # 长度分布蒙特卡洛（§470 对标 20M，2M 已稳定）
    N_ZERO = 100_000       # 0 分占比（递归较慢，10万足够）

    print(f"=== 蒙特卡洛 A1 长度分布 (N={N_LEN}) ===")
    for name, fn in [("deal_cards_tool(B[0]相交)", deal_cards_tool_seeded),
                     ("deal_uniform(全随机)", deal_uniform)]:
        counts, exp = monte_carlo_length(fn, N_LEN, seed=0)
        dist = {k: f"{counts[k]/N_LEN:.2%}" for k in sorted(counts)}
        print(f"  {name}: E[length(A1)]={exp:.4f}  len=7占比={counts.get(7,0)/N_LEN:.4f}")
        print(f"    分布: {dist}")

    print(f"\n=== max_score==0 占比 (N={N_ZERO}) ===")
    r1 = zero_score_ratio(deal_cards_tool_seeded, N_ZERO, seed=0)
    r2 = zero_score_ratio(deal_uniform, N_ZERO, seed=0)
    print(f"  deal_cards_tool(B[0]相交): {r1:.2%}")
    print(f"  deal_uniform(全随机):      {r2:.2%}")
    print(f"  全随机多出的0分样本(要滤掉): {r2-r1:.2%}")


# deal_cards_tool 用全局 random，包一层用传入 seed 的 rnd
def deal_cards_tool_seeded(rnd):
    """用传入 rnd 复刻 deal_cards_tool 逻辑（B[0] 强制相交）。"""
    deck = init_deck_tool()
    rnd.shuffle(deck)
    au = set()
    A = []
    while len(A) < 6:
        c = deck.pop()
        if c not in au:
            au.add(c)
            A.append(c)
    avail = [c for c in deck if c in au]
    sel = rnd.choice(avail)
    deck.remove(sel)
    B = [sel]
    for _ in range(2):
        B.append(deck.pop())
    return A, B


if __name__ == "__main__":
    main()
