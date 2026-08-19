



from collections import defaultdict
from copy import copy

from AI_algorithm.tool.tool import simulate_insertion_tool


# 返回的bestmoves中的位置是基于变化后的A（simulate_insertion处理过）的索引
# 返回值bestmoves的长度未必都是3  当再出牌也不能得分时  递归不会加入移动

# 比如A=[1,2,3,4,5,6]  B =[1,2,1]
# 已启用记忆化（memoization）：缓存键为 (tuple(A), tuple(sorted(B)))。
# 同一 (A, 剩余B多重集) 状态只会被计算一次，得分分布与原版完全一致，
# 不同插入顺序收敛到同一状态时结果被复用（n=3 时约 6x 加速）。
def recursive_StrategyAndScore(A, B, original_indices=None, used_indices=None, cache=None):
    if original_indices is None:
        original_indices = defaultdict(list)
        for idx, value in enumerate(B):
            original_indices[value].append(idx)
    if used_indices is None:
        used_indices = defaultdict(int)  # 初始为0
    if cache is None:
        cache = {}

    key = (tuple(A), tuple(sorted(B)))
    if key in cache:
        return cache[key]

    if not B:
        cache[key] = (0, [])  # 基础情况返回当前路径
        return cache[key]

    max_score = 0
    best_moves = []

    for b in dict.fromkeys(B):  # 对相同值的重复位置去重，避免探索等价子树
        # 使用当前used_indices的拷贝
        current_used = copy(used_indices)
        if current_used[b] < len(original_indices[b]):
            index_b = original_indices[b][current_used[b]]
            current_used[b] += 1  # 递增当前元素的计数

            for a in range(0, len(A) + 1):
                insertscore, _, _, _, AA = simulate_insertion_tool(A, b, a)
                B_new = B.copy()
                B_new.remove(b)  # 移除一个该值的副本

                # 递归调用，传递拷贝后的used_indices
                score, moves = recursive_StrategyAndScore(
                    AA, B_new, original_indices,
                    current_used, cache
                )

                new_score = score + insertscore
                if new_score > max_score:
                    max_score = new_score
                    # 确保新的插入操作 (index_b, a) 是在 moves 的前面，而不是后面
                    best_moves = [[index_b, a]] + moves

    cache[key] = (max_score, best_moves)
    return max_score, best_moves



def recursive_Strategy(A, B):
     _,move=recursive_StrategyAndScore(A,B)
     return move

if __name__ == "__main__":
    A= [9, 2, 7, 13, 6, 10]
    B= [9, 110, 1300]
    # print(recursive(A,B))
    s,st=recursive_StrategyAndScore(A, B)
    print(s)
    print(st)
