"""测量 memoized recursive_StrategyAndScore 的状态数随 |B| 的增长。

背景：EN.md §Steady-State 原先声称带 memo 的总搜索成本是 Θ(n^{3/2})
（mean-field 外推）。本脚本实测推翻之：状态数随 |B| 指数增长 ~7.4^|B|，
而非多项式。原因——cache key 是 (tuple(A), sorted(B_remaining))，每次
匹配把 A 改写成具体的新列表，A 的内容多样性侵蚀 cache 命中率，
mean-field 只看 A 长度、忽略内容多样性。

用法：
    PYTHONPATH=. python -u AI_algorithm/tool/measure_dp_states.py

输出：固定 |A|=6，|B|=1..6 各 20 手随机手牌（滤掉 0 分），
      记录 cache 大小（=访问的 distinct 状态数）和耗时。
"""
import time
import statistics

from AI_algorithm.brute_force import recursive_StrategyAndScore
from AI_algorithm.tool.tool import deal_cards_tool


def main(num_a=6, max_b=6, trials=20):
    print(f"{'|A|':>4} {'|B|':>4} {'n':>4} {'avg_states':>12} "
          f"{'avg_ms':>10} {'samples':>8}")
    for num_b in range(1, max_b + 1):
        states_list = []
        times_list = []
        for _ in range(trials):
            A, B = deal_cards_tool(num_a=num_a, num_b=num_b)
            cache = {}
            t0 = time.perf_counter()
            ms, _ = recursive_StrategyAndScore(A, B, cache=cache)
            t1 = time.perf_counter()
            if ms == 0:  # 跳过 0 分手牌（无最优解，状态少）
                continue
            states_list.append(len(cache))
            times_list.append((t1 - t0) * 1000)
        if states_list:
            print(f"{num_a:>4} {num_b:>4} {num_a + num_b:>4} "
                  f"{statistics.mean(states_list):>12.1f} "
                  f"{statistics.mean(times_list):>10.2f} "
                  f"{len(states_list):>8}")


if __name__ == "__main__":
    main()
