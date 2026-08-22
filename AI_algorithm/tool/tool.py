import os
import random
import numpy as np
import torch

def strategy_TrueScore(A, B, strategy):
    try:
        # 第一步插入
        score1, _, _, _, A = simulate_insertion_tool(
            A,
            B[strategy[0][0]],
            min(len(A), strategy[0][1]))

        # print(f"1. 将 {B[strategy[0][0]]} 插入A<{strategy[0][1]}>号位  得分: {score1}    A变为{A}")

        # 第二步插入
        score2, _, _, _, A = simulate_insertion_tool(
            A,
            B[strategy[1][0]],
            min(len(A),strategy[1][1])
        )
        # print(f"2. 将 {B[strategy[1][0]]} 插入A<{strategy[1][1]}>号位  得分: {score2}    A变为{A}")

        # 第三步插入
        score3, _, _, _, A = simulate_insertion_tool(
            A,
            B[strategy[2][0]],
           min(len(A),strategy[2][1]))

        # print(f"3. 将 {B[strategy[2][0]]} 插入A<{strategy[2][1]}>号位  得分: {score3}    A变为{A}")

        return score1 + score2 + score3

    except IndexError as e:

        print("相关变量的值：")
        print(f"strategy: {strategy}")
        print(f"A: {A}")
        print(f"B: {B}")
def simulate_insertion_tool(A, b, pos):
    """
    将元素b插入到列表A的指定位置pos，并处理可能发生的匹配情况。

    参数:
        A: list - 当前的牌列表(动态变化)
        b: int - 要插入的元素(来自B列表)
        pos: int - b要插入到A中的位置索引

    返回值:
        tuple - 包含5个元素:
            1. int: 本次操作产生的得分
            2. int: 被移除的匹配序列长度
            3. int: 操作后A的长度
            4. int: 是否产生匹配(1=是，0=否)
            5. list: 操作后的A列表
    """
    # 创建A的副本避免修改原始列表
    copy_A = A.copy()

    # 当A为空时,直接往A中插入b,这时候不产生匹配
    if len(copy_A) == 0:
        copy_A.append(b)

        return 0, 0, 1, 0, copy_A

    try:
        # 使用列表的insert函数插入b到A的pos位置
        copy_A.insert(pos, b)

        # 向左右分别寻找b是否与当前列表A中已经存在的数值相同

        left_idx, right_idx = None, None

        # 从插入位置pos的左侧向左遍历列表copy_A，寻找与插入值b相等的最近的元素的索引
        for i in range(pos - 1, -1, -1):
            if copy_A[i] == b:
                left_idx = i
                break

        # 从插入位置pos的右侧向右遍历列表copy_A，寻找与插入值b相等的最近的元素的索引
        for j in range(pos + 1, len(copy_A)):
            if copy_A[j] == b:
                right_idx = j
                break

        # 无论向左还是向右都找不到匹配
        if left_idx is None and right_idx is None:
            return 0, 0, len(copy_A), 0, copy_A

        # 计算插入位置pos与匹配元素的索引(left_idx, right_idx)之间的距离
        # 如果没有匹配的元素，则将距离设置为正无穷大
        left_distance = pos - left_idx if left_idx is not None else float('inf')
        right_distance = right_idx - pos if right_idx is not None else float('inf')

        # 确定匹配发生在哪一侧（左侧或右侧）获取匹配序列的起始和结束索引
        if left_distance < right_distance:

            start, end = left_idx, pos
        elif right_distance < left_distance:

            start, end = pos, right_idx
        else:
            # 两侧距离相等但都不是无穷大（即两侧都有匹配），这种情况不会出现,这是由A在初始化时元素不可重复保证的
            # 如果左右距离都是无穷大，说明没有匹配 根据 IEEE 754 浮点数标准，所有正无穷大 (float('inf')) 被视为相等
            return 0, 0, len(copy_A), 0, copy_A

        # 通过索引获取匹配序列
        removal_interval = copy_A[start:end + 1]
        # 计分
        score = sum(removal_interval)
        # 将A中的匹配序列进行移除
        new_A = copy_A[:start] + copy_A[end + 1:]

        return score, len(removal_interval), len(new_A), 1, new_A

    except Exception as e:
        print(f"当将 {b} 插入到当前A：{A}的位置 {pos} 时发生错误。")
        print(f"Error message: {str(e)}")
        raise
def init_deck_tool():
    return [i for i in range(1, 14) for _ in range(4)]


def deal_cards_tool(num_a=6, num_b=3):
    """均匀发牌：A num_a 张 distinct，B num_b 张从剩余牌堆随机抽（可重复、可与 A 无交集）。

    历史上本函数曾强制 B[0] ∈ A 以"保证有得分机会"，但那会系统性低估
    B 内部重复但与 A 无交集的高价值样本（两张同值牌可消掉整个 A，见
    EXPERIMENT_NOTES §6.11），且与 manual.md §78-86 的规则描述（全随机发牌）不符。
    现改为全随机发牌。max_score==0 的平凡样本（A∩B=∅ 且 B 无重复）由
    数据生成器/评测脚本在调用后过滤（递归算真值后丢弃 max_score==0），
    而非在此处设启发式约束。"""
    deck = init_deck_tool()
    random.shuffle(deck)
    a_unique = set()
    A = []
    while len(A) < num_a:
        card = deck.pop()
        if card not in a_unique:
            a_unique.add(card)
            A.append(card)
    # B 都从剩余牌堆随机抽（不强制与 A 相交）
    B = [deck.pop() for _ in range(num_b)]
    return A, B

def complete_best_moves(best_moves):

    if len(best_moves) == 3:
        return best_moves
    # 提取已有的第一个元素
    existing_first_elements = {move[0] for move in best_moves}

    # 需要填充的第一个元素（确保 0, 1, 2 都存在）
    missing_first_elements = [x for x in [0, 1, 2] if x not in existing_first_elements]

    # 填充 best_moves 至少 3 个子数组
    while len(best_moves) < 3:
        first_element = missing_first_elements.pop(0)
        best_moves.append([first_element, 0])
    return best_moves


# 像玩家一样做决策

def get_best_insertion_score(A, card):
    max_score = -float('inf')
    best_pos = -1

    # 遍历所有可能的插入位置 (从位置0开始)
    for pos in range(0, len(A) + 1):
        score, _, _, _, _ = simulate_insertion_tool(A, card, pos)

        # 找到最大的得分
        if score > max_score:
            max_score = score
            best_pos = pos

    return best_pos, max_score


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")



# if __name__ == '__main__':
#
#     A= [13, 8, 11, 4, 6, 7]
#     B= [13, 7, 10]
#     score1, _, _, _,A1  = simulate_insertion_tool(A, B[1], 1)
#     print(A1)
#     print(score1)
#     score2, _, _, _,A2  = simulate_insertion_tool(A1, B[2], 1)
#     print(A2)
#     print(score2)
#     score3, _, _, _,A3  = simulate_insertion_tool(A2, B[0], 3)
#     print(A3)
#     print(score3)

# 备用测试代码
# def test_simulate_insertion():
#     A = [1, 2, 3, 3, 2, 1]
#     x = 1
#     for pos in range(1, len(A) + 1):
#         score, removed_len, new_len, match_found, updated_A = simulate_insertion_tool(A, x, pos)
#         if match_found:
#             print(f"插入位置: {pos}")
#             print(f"被移除的数组长度: {removed_len}")
#             print(f"更新后的数组: {updated_A}")
#             print("-" * 30)
#
# def test_simulate_insertion2():
#     B = [4,7,5,3,7,1]
#     x = 7
#     for pos in range(1, len(B) + 1):
#         score, removed_len, new_len, match_found, updated_A = simulate_insertion_tool(B, x, pos)
#         if match_found:
#             print(f"插入位置: {pos}")
#             print(f"被移除的数组长度: {removed_len}")
#             print(f"更新后的数组: {updated_A}")
#             print("-" * 30)
#
# def test_simulate_insertion3():
#     B = [2,8,1]
#     x = 8
#     for pos in range(1, len(B) + 1):
#         score, removed_len, new_len, match_found, updated_A = simulate_insertion_tool(B, x, pos)
#         if match_found:
#             print(f"插入位置: {pos}")
#             print(f"被移除的数组长度: {removed_len}")
#             print(f"更新后的数组: {updated_A}")
#             print("-" * 30)
