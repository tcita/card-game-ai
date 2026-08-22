"""测量 memoized recursive_StrategyAndScore 的状态数随 |B| 的增长，
并分解状态组成（按 B_remaining 层 × A 长度）。

背景：manual.md §Search Cost。带 memo 的总搜索成本 = distinct 状态数。
本脚本实测之：状态数随 |B| 指数增长 ~7^|B|，而非 mean-field 推导的 Θ(n^{3/2})。
原因——cache key 是 (tuple(A), sorted(B_remaining))，A 的内容多样性
（不只长度）驱动状态数，mean-field 只看长度。

解析分解：状态 = (A 列表, B 剩余多重集)。两维——
  - B_remaining 维：B 的子多重集数 = ∏(c_i+1) ≤ 2^|B|（解析，闭式）
  - A 维：可达 A 列表数（由匹配动力学定义，无闭式，实测）
本脚本记录每个 cache 状态的 (len(A), len(B_remaining))，输出按层×长度的分解，
把实测状态数拆成两维的贡献，比纯 ~7^|B| 透明。

用法：
    PYTHONPATH=. python -u AI_algorithm/tool/measure_dp_states.py
    PYTHONPATH=. python -u AI_algorithm/tool/measure_dp_states.py --decompose 3
"""
import sys
import time
import statistics
from collections import defaultdict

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


def decompose(num_a=6, num_b=3, trials=20):
    """分解 |B|=3 的状态组成：按 B_remaining 层 × A 长度。

    解析：B_remaining 维 = B 子多重集数 = ∏(c_i+1)（闭式）。
    A 维 = 该 B_rem 层下的可达 A 列表数（实测，遍历 cache）。
    输出每个 (B_rem 大小, A 长度) 桶的状态数，以及 B 维解析上界。
    """
    # 收集多手平均的 (B_rem, len_A) -> count
    bucket_sum = defaultdict(int)  # (b_rem, len_a) -> 累计状态数
    hand_count = 0
    b_dim_analytic_list = []  # 每手的 B 子多重集数（解析）

    for _ in range(trials):
        A, B = deal_cards_tool(num_a=num_a, num_b=num_b)
        cache = {}
        ms, _ = recursive_StrategyAndScore(A, B, cache=cache)
        if ms == 0:
            continue
        hand_count += 1

        # B 维解析：子多重集数 = ∏(c_i+1)
        from collections import Counter
        counts = Counter(B)
        b_submultisets = 1
        for c in counts.values():
            b_submultisets *= (c + 1)
        b_dim_analytic_list.append(b_submultisets)

        # 遍历 cache，分解每个状态
        for key in cache:
            tuple_a, sorted_b_rem = key
            bucket_sum[(len(sorted_b_rem), len(tuple_a))] += 1

    if hand_count == 0:
        print("无有效手牌")
        return

    avg_states = sum(bucket_sum.values()) / hand_count
    avg_b_dim = statistics.mean(b_dim_analytic_list)

    print(f"\n=== 状态分解 (|A|={num_a}, |B|={num_b}, {hand_count} 手平均) ===")
    print(f"平均总状态数: {avg_states:.1f}")
    print(f"B 维解析上界 (子多重集数 ∏(c_i+1)): {avg_b_dim:.2f}")
    print(f"A 维实测贡献 (总状态 / B维): {avg_states / avg_b_dim:.1f}")
    print(f"\n按 B_remaining 大小 × A 长度 的状态数分布（每手平均）:")
    print(f"{'B_rem':>6} {'A_len':>6} {'count':>10} {'占比':>8}")
    for (b_rem, len_a) in sorted(bucket_sum.keys()):
        cnt = bucket_sum[(b_rem, len_a)] / hand_count
        pct = cnt / avg_states * 100
        print(f"{b_rem:>6} {len_a:>6} {cnt:>10.2f} {pct:>7.1f}%")

    # 按层汇总
    print(f"\n按 B_remaining 层汇总:")
    layer = defaultdict(float)
    for (b_rem, len_a), cnt in bucket_sum.items():
        layer[b_rem] += cnt / hand_count
    print(f"{'B_rem':>6} {'states':>10} {'占比':>8}")
    for b_rem in sorted(layer.keys()):
        print(f"{b_rem:>6} {layer[b_rem]:>10.2f} {layer[b_rem]/avg_states*100:>7.1f}%")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--decompose":
        nb = int(sys.argv[2]) if len(sys.argv) > 2 else 3
        decompose(num_b=nb)
    else:
        main()
