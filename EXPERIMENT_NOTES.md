# 实验笔记（card-game-ai）

> 记录 v2 系列训练改进实验的过程、数据与结论。评测协议统一为：
> **均匀新手牌 + 递归现算真值 max_score + tie-aware 判定**（预测策略实际得分 == max_score 即算对）。
> 置换不变性：同一手牌遍历 B 全部排列，统计仍能命中最优的比例。
>
> **当前最佳模型：poscls2m**（2M canonicalize + pos_cls，§6.15）。
>
> ⚠️ **勘误（2026-08-23）**：上方的 tie-aware 0.726 / 置换不变性 0.850 是训练期 small_exp.py（rounds=800）的旧测量，对不上 shipped checkpoint。用修好 seeding 的 compare_en_metrics.py / two_model_comparing.py 重测（n=2000, seed=42）：
> - tie-aware **~0.845**（compare_en_metrics）/ **0.848**（two_model_comparing，修了分母 bug：原 hit/rounds 含被滤掉的 max_score==0 平凡手，低估 ~0.846×）
> - 置换不变性（全排列达最优）**0.823**，达最优排列占比 **0.826**
> - order 错误 **0.0%**，pos 错误 **~15.4%**（均差 20.1）——文档原 13% 同源 stale
> - mean bias 2.91、MSE 72.59、Cohen's d 0.364
> §6.15 的 0.726/0.850/13% 及"2M 红利≈0"叙事均基于旧测量，**不应再引用**；2M→30万 的 scaling 对比因 poscls01（7维+future_score）已无法重测，结论作废。manual.md 已改用验证后数字。
>
> Section 15 置换不变性问题已由 canonicalize 方向解决；pos 分类头（§6.13/§6.15）是提升 tie-aware 的有效杠杆。
> **注：** GA 与 future_score 已全仓库移除（§6.14），特征 7→6 维。canon2m/poscls01（7维）评测失效，已被 poscls2m（6维）取代。
> **已完成：** poscls2m 训练 + 评测；manual.md 文档重构；mean-field Θ(n^{3/2}) 证伪 + 指数分析（§8.2）；compare_en_metrics/two_model_comparing seeding 与分母 bug 修复。

---

## 1. 背景与动机

- 任务：A=6 张牌、B=3 张牌，决定 B 的处理顺序（order）与插入位置（pos），使总分最大（组合优化，非"游戏"）。
- 生成器（Get_trainingset.py）用递归枚举求 `max_score` + 一条随机最优解 `best_moves`，但有**标签偏见**：
  - (2,1,0) 顺序恒为 0%，(1,0,2)/(2,0,1) 仅 ~0.4%（5M 文件）或 ~4.5%（重新生成的 10k 测试集）。
  - pos 标签 = 504 种位置组合里随机挑的一条，平均每手有 ~48 条等分位置。
- 目标（对应 docs/manual.md Section 15）：解决**置换不变性**（B 排列变化时模型仍应给出等价最优策略）与长尾问题。

---

## 2. 模型与评测脚本

| 模型 | 路径 | 配置 |
|---|---|---|
| v1 | `trained/transformer_move_predictor_6x3.pth` | d_model=256, 3层, ff=512 |
| v2 基线 | `trained/transformer_move_predictor_6x3_v2.pth` | d_model=512, 6层, ff=2048 |

评测脚本：
- `AI_algorithm/tool/two_model_comparing.py`：公平评测（tie-aware/归一化/MSE/失败分解/可选 GA）
- `AI_algorithm/evaluate_permutation.py`：置换不变性（全排列 + 置换命中率）
- `AI_algorithm/tool/eval_tta.py`：TTA vs 普通预测的置换对比
- `AI_algorithm/failure_mode_analysis.py`：失败分解（order 错 vs pos 错）

---

## 3. 已修复/已确认的事实

### 3.1 v1 LR bug 取证（reflog）
- v1 时代每 batch `new_lr = scheduler_cosine.get_lr()[0]` 写回 param_group，`step()` 只在 epoch 末调用。
- torch 2.11 的 `get_lr()` 是迭代乘法式（读当前 group['lr']），→ epoch 内逐 batch 上漂（复现：epoch6 b1=5.0001e-4 → b243=5.343e-4）。
- 文档"Epoch 12 LR=1e-7"在该代码下不可能（epoch12 余弦≈4.9e-4），是记录错误；实际 epoch 12 来自 patience=2 早停。
- **v1 的 0.04 分来自中等漂移 LR + 偏见数据 + 早停，不是小 LR。**

### 3.2 测试集重生成
- 重生成 10k 手确认 (2,1,0)=0%，pos 目标偏位置 0（54%）。

---

## 4. 模型全景对比（n=2000 / decomp=300~400）

| 模型 | tie-aware | 归一化 | MSE | order 错 | pos 错 | 置换不变性 | 置换命中率 |
|---|---|---|---|---|---|---|---|
| **v1** | **0.9565** | 0.9894 | 12.6 | **0%** | 4.8% | 0.228 | 0.649 |
| v2 基线 | 0.376 | 0.775 | 356 | 13-14% | 51.7% | 0.083 | 0.312 |

**关键洞察：v1 的 0.9565 是"背生成器分布"的假泛化**
- v1 在正常读牌顺序下命中率极高，但同一手牌换 B 排列，只有 22.8% 仍命中最优。
- v1 记住了"生成器怎么摆顺序"，不是学会了策略；评测分布与生成器分布重合所以虚高。

---

## 5. v2 训练改进实验（核心）

### 5.1 pos_weight=2.0（失败）
- 5M 数据 + permute_b + pos_weight=2.0 + patience=12。
- 中断前 best（~epoch11）：tie-aware 35.5%、order 18.3%、pos 48.7% —— **比 2M 旧版还差**。
- loss 提前停在 ~2.42（信息地板：order 熵地板 ≈1.2 + 2×pos），patience 计数爬升。
- **结论：pos_weight=2.0 偷了 order 头梯度（order 10.3→18.3%），没救 pos（46.7→48.7%）。假设证伪。**

### 5.2 小样本快速验证协议（确立）
- 用 30万样本 + 15 epochs + tie-aware 评测，~6-8 分钟/次，快速验证方向。
- `AI_algorithm/tool/small_exp.py`：训练 + 评测 + 判定（阈值 tie-aware 提升 0.05）。
- `AI_algorithm/tool/prep_tie_pos.py`：预计算 tie-aware pos 目标。

### 5.3 方向 1：pos_weight=1.0（对照）
- 30万·15ep：tie-aware 0.371、pos 错误 40%（vs 基线 50.7%）。
- **结论：权重回 1.0 本身就能降 pos 错误，2.0 是负优化。**

### 5.4 方向 2：tie-aware pos 目标（主攻，成功）
- 对每个样本固定它自己的 order，枚举 504 种位置组合，把全部达到该 order 最高分的位置元组存为 `pos_ties`（平均 48 条）。
- loss 从 `MSE(单条位置)` 改成 `min-MSE(全部合法位置集合)`。
- 结果（30万·15ep）：**tie-aware 0.503、pos 错误 25.7%（减半）、order 20.3%**。对比 5M v2 基线 0.344。
- **结论：pos 瓶颈根源是标签歧义（单条任选位置），tie-aware 集合目标解决之。**

### 5.5 方向 3：tie-aware order（tieorder，失败/反噬）
- 每步从全部最优 order 随机采样一个做标签，配自己的 pos_map。
- 完整 15ep：tie-aware 0.394、**order 错误 34.3%（暴涨）**、pos 29.0%。
- **结论：order 与 pos 强耦合，随机换 order 让 pos 目标每步跳转互斥集合，共享主干被噪声带崩。与 permute_b（解决输入表示）无关，是目标选择矛盾 + 训练/推理错位。**

### 5.6 数据规模实验（2M）
- 2M tiepos 全量（100ep 设置，早停）：tie-aware 0.563、order 18.8%、pos 25.5%。
- vs 30万 tiepos 0.5285：6.6 倍数据只 +0.035。
- loss 在 ~1.167 停滞，耐心计数爬升。
- **结论：数据红利快速衰减，5M 大概率不值得跑。**

### 5.7 TTA 测试（失败）
- 对 B 全部排列推理，平均 order_logits/pos_preds 再解码。
- tie2m：0.583 → **0.083**（崩）；v1：0.946 → 0.195（崩）。
- **结论：回归值平均不保证落在合法集合内；TTA 对该架构破坏性。**

---

## 6. 置换不变性专项（当前焦点）

### 6.1 诊断
- 特征工程对排列"内容不变、只换行序"（实证 B=[10,2,7] 等：排列仅交换 B 行）。
- 但 `future_score_ratio` 列（`calculate_future_score_default(A, B[i+1:])`）**内容级依赖书写顺序**：同一值 7，future_score 可为 0/46/56。
  - 注：`future_score` 本是递归/GA 的剪枝启发式估计（manual.md §611，估"剩余 B 还能贡献多少分"），按当前 B 书写顺序的 `B[i+1:]` 累积计算。它被误用成了"区分 B 元素身份的信号"——同一张牌因在 B 中行位置不同而得到不同特征值。这能解释 nofs（去掉它）无效：模型会改走别的位置捷径；也指向 canonicalize（规范化输入顺序）能直接消灭病根。
- 模型把"行位置/书写顺序"当信息：同一手牌 `(9,13,7)` 解码 order=[0,2,1]，`(9,7,13)` 解码 order=[1,0,2]——自相矛盾。
- 设计依据（manual.md §414）：pos 是相对**当前** A 的插入索引，与 B 索引无关，故 B 排列变化时 pos 目标不变。因此任何 B 重排（permute_b/canonicalize）的标签 remap 只改 order 行、pos 不动。

### 6.2 特征层修复实验（3 组，均无效）

| 实验 | 特征改动 | tie-aware | 置换命中率 | 置换不变性 |
|---|---|---|---|---|
| tiepos | 原 6 维 | 0.502 | 0.487 | 0.168 |
| nofs | 去掉 future_score | 0.505 | 0.480 | 0.150 |
| id7 | 加值身份列（val/13）→ 7 维 | 0.474 | 0.501 | 0.170 |

- **结论：置换不变性卡在 0.15~0.17，病根不在特征工程。** 特征等价时模型仍走"位置编码捷径"，需在架构/目标层解决。

### 6.3 测试时投票（验证"选最优结果"可行）
- 不平均 logits（TTA 已证崩），而是 6 种 B 排列各自出完整策略 → 用 `strategy_TrueScore`（便宜模拟，非穷举）算真实得分 → 选得分最高者。
- `AI_algorithm/tool/eval_tta.py` 新增 `--vote` 模式。

| 模型 | 方式 | tie-aware | 置换不变性 | 置换命中率 |
|---|---|---|---|---|
| tie2m | plain | 0.577 | 0.143 | 0.560 |
| tie2m | vote | **0.782** | **0.773** | **0.802** |
| v1 | vote | 0.818 | 0.810 | 0.842 |

- **结论：投票是"缩水版穷举"（6 次尝试 vs 3024 次），结构性排列不变，但没有修复模型缺陷**——模型单次推理仍置换敏感（plain 不变性 0.14）。代价是推理 ×6，上限被"模型每次给策略的质量"卡住（~0.78-0.82）。只能当工程兜底，不是 Section 15 的答案。

### 6.4 架构层：B 行共享位置编码（方案 A）
- 原理：`PositionalEncoding` 给 B 三行统一用位置 num_a 处的编码，使模型无法靠绝对位置区分 B 元素。
- `TransformerMovePredictor(b_shared_pos=True)`，训练/评测脚本均有 `--shared-pos` 开关。

| 模型 (30万) | tie-aware | 置换不变性 | 置换命中率 | 输出一致率 |
|---|---|---|---|---|
| tiepos（原架构） | 0.502 | 0.168 | 0.487 | 0.340 |
| **shpos（共享位置编码）** | 0.535 | 0.210 | 0.579 | 0.229 |

- **结论：共享位置编码仅微弱改善（不变性 0.168→0.210），且输出一致率反而降（0.229），未真正学到排列不变**。需更强的架构方案（B 行集合池化，结构上强制排列不变）。

### 6.5 注意：future_score 特征开关
- `use_future_score` 是全局开关，影响特征第 2 列。旧模型（v1/tie2m）训练时用含 future_score 的特征，评测必须 `--future-score`，否则特征错位（v1 plain 会从 0.965 掉到 0.575）。

### 6.6 架构层：B 行集合池化（方案 B，`b_set_pool=True`）
- 目标：结构上强制排列不变——B 元素不进"绝对位置区分"路径，输出用排列等变 head。
- 排错过程中**澄清了 order_logits 语义**：`(B,3,3)` 中 **dim1=B 元素、dim2=步**（CrossEntropyLoss 通道维=元素选择），逆映射 order 用行、pos 用行。
- **坑 1**：`b_final.reshape(batch,-1)` 展平喂单层 `order_head` **破坏排列等变**（展平段序=B 输入序）。必须**逐行共享权重**（不能展平）。
- **坑 2**：head 用单线性层 `step_attn([q,attr])` 时 score 三列几乎相同（步 q 主导、元素区分被淹没），改用**点积注意力** `bmm(step_q_proj, attr_proj)/sqrt(d)`。
- 演进 4 版（均 30万·15ep、permute_b=True、tiepos 数据）：

| 版本 | B 位置 | head | tie-aware | 完全一致 | 一致率 |
|---|---|---|---|---|---|
| setpool-v1 | 共享位置(全池化1token) | 展平+线性 | 0.246 | 0.735 | 0.785 |
| setpool-v2 | 共享位置(3token) | 点积等变 | 0.246 | 0.745 | 0.825 |
| setpool-v3 | **值排序位置** | 点积等变 | 0.264 | 0.685 | 0.735 |
| setpool-v4 | 值排序位置+中心化 | 点积等变+attr-mean | 0.280 | 0.775 | 0.796 |

- 值排序位置：`argsort(argsort(val/13))`，由内容决定 → 排列不变，且 B 元素可区分；B 内部无重复值故安全。
- **核心 trade-off（强规律）**：位置独立↑→质量↑（0.246→0.503）、排列一致性↓（0.79→0.34）；位置共享↑→反之。位于"B 元素如何进 transformer"同一根架构。

| 架构 (30万) | tie-aware | 置换不变性 | 置换命中率 | 输出一致率 |
|---|---|---|---|---|
| tiepos（原架构，独立位置） | 0.503 | 0.168 | 0.487 | 0.340 |
| **setpool-v4** | 0.280 | 0.273 | 0.300 | 0.796 |
| setpool-v3 | 0.264 | 0.240 | 0.292 | 0.735 |

- **结论：方案 B 实现了"输出一致率 0.78"（结构性排列不变），但质量掉到 0.28**。loss 卡在 ~1.68 是表达力天花板，head 细节（中心化）只 +0.016。set-pool 不是 Section 15 的完整答案。

### 6.7 方向 C：输入规范化 canonicalize（当前主攻）
- **原理**：训练+推理都把 B 按 `argsort` 确定性升序后再喂特征工程，输出 order 用 `sigma=argsort(B)` unsort 回调用方 B 空间。任意 B 排列→同一升序输入→同一输出，**结构性置换不变**（与 setpool 同级硬保证），但保留原架构全部表达力（无 1.68 loss 天花板）。`future_score` 随之在升序顺序上算 → §6.1 病根（特征内容级依赖书写顺序）直接消失。推理零成本（排 3 个数）。
- **unsort 数学**：pos 相对当前 A、不随 B 排列变化（manual.md §414），故只 remap order 行：`moves[k] = [sigma[order[k]], pos[k]]`。
- **测试脚本验证（套在 tie2m 上，未训练，仅验证 wrapper 正确性）**：
  - logits 层：升序输入下跨 6 种 B 排列，`(order_logits, pos_preds)` 完全一致 0/39 手 → **结构性保证在 logits 层硬成立**。
  - moves 层一致率：tie2m 原始 0.29 → 套 canonicalize 0.87（n=60）。未到 1.0 的两个原因：(a) B 允许重复值（manual.md §84），stable argsort 对同值元素的相对序随输入排列变化 → 重复 B 手牌 full=0；(b) tie2m 在升序输入下 logits 近并列（0.41/0.48/0.60），`sort_order` 贪心解码出非法 order（如 [2,0,2]）触发 `randperm` 随机回退 → 解码层噪声。
- **关键坑（解码器随机性）**：`sort_order` 对非法 order 用 `torch.randperm` 随机替换，使**同一输入两次调用给不同 moves**。这不影响 tie-aware 质量评测（测"策略好不好"），但会向置换一致率注入纯噪声。canonicalize 训练的新模型若 logits 分得开，非法 order 消失，该噪声自消——故 moves 层一致率对新模型是公平指标，无需改解码器。
- **与 consist 的关系**：consist 是"逼模型内部克服位置捷径"（软约束，可能沿 §6.6 trade-off 曲线下滑）；canonicalize 是"让捷径不存在"（硬消除病根，不碰 trade-off）。两者互斥（确定性 vs 随机排列）。

### 6.8 方向 C 结果：canonicalize 30万·15ep（exp_canon01）✅ 达标
- 配置：data_tie_300k（pos_ties）+ canonicalize_b=True + permute_b=False + 7 维特征（use_future_score=False）+ pos_weight=1.0。loss 收敛至 1.101（tiepos 基线 1.167，无 setpool 的 1.68 天花板 → 表达力保住）。

| 指标 | tiepos 基线 | tie2m | **canon01** | 达标线 |
|---|---|---|---|---|
| tie-aware | 0.475 | 0.563 | **0.556** | ≥0.45 ✓ |
| 置换不变性(全排列达最优) | 0.168 | 0.143 | **0.455** | — |
| 置换命中率 | 0.487 | — | 0.566 | — |
| 输出一致率(一致对/总对) | 0.340 | 0.29 | **0.925** | ≥0.7 ✓ |

- **判定：达标**——tie-aware 0.556（≥0.45）且 输出一致率 0.925（≥0.7）**同时成立**。这是所有方向中第一个同时达标的：setpool 一致率 0.78 但质量崩到 0.28；tiepos 质量 0.50 但一致率 0.34。canonicalize 消除病根（§6.1 future_score 书写顺序依赖）而非牺牲表达力，绕开了 §6.6 trade-off 曲线。
- 对照（开关有效性）：canon01 不开 canonicalize 一致率 0.167，开 0.925。
- 注：置换不变性 0.455 < 一致率 0.925，差距来自"输出一致但非最优"——模型对所有排列给同一策略（一致），但该策略未必达 max_score（质量上限被 30万数据/15ep 卡住，非排列问题）。上 2M 全量应同时拉升两者（参考 tiepos 30万 0.503 → 2M 0.563 的 +0.06 数据红利）。
- **下一步：上 2M 全量（data_tiefull 或 tiepos 同源 2M 数据 + canonicalize_b），预期 tie-aware ~0.60、一致率维持 ~0.9。**

### 6.9 方向 C 终局：canonicalize 2M·100ep（exp_canon2m）✅ 历史最佳
- 配置：data_tie_2m（200万 pos_ties）+ canonicalize_b=True + 7 维 + pos_weight=1.0。warmup5 + patience12 早停，epoch23 触发早停（最佳 epoch11，loss 1.1140；tie2m 同规模 loss 1.167）。

| 指标 | tiepos基线 | tie2m | canon01(30万) | **canon2m(2M)** | 达标线 |
|---|---|---|---|---|---|
| tie-aware | 0.472 | 0.563 | 0.556 | **0.588** | ≥0.45 ✓ |
| 置换不变性(全排列达最优) | 0.168 | 0.143 | 0.455 | **0.543** | — |
| 置换命中率 | 0.487 | — | 0.566 | 0.603 | — |
| 输出一致率(一致对/总对) | 0.340 | 0.29 | 0.925 | **0.880** | ≥0.7 ✓ |
| order 错误 | 27.0% | 18.8% | 23.7% | **11.5%** | — |
| pos 错误 | 25.5% | 25.5% | 25.3% | 33.5% | — |

- **判定：达标且历史最佳。** tie-aware 0.588 超越 tie2m(0.563)成新最佳真实模型；置换不变性 0.543、一致率 0.880 双双远超所有历史方向。order 错误从 27% 暴降到 11.5%（canonicalize 消除排列歧义后 order 头学得更准）。
- 数据红利（30万→2M，6.6×）：tie-aware +0.032、置换不变性 +0.088——红利主要体现在置换不变性（更多排列→更稳升序策略），质量红利小（印证 §5.6 数据收益衰减快）。
- pos 错误 33.5% 升高是相对占比变化（order 学准后"order对pos错"分母放大），pos 均差 19.0 与 tiepos 20.0 相当，非退化；pos 头仍余提升空间。
- **一致率 0.880 略低于 canon01 的 0.925**：2M 模型 logits 分得更开、更多样本学到"不同排列给不同但都合法的策略"（非结构性破坏，结构性保证仍在 logits 层成立），属正常波动。
- **结论：canonicalize 是 Section 15 置换不变性问题的答案。** 消除 §6.1 病根（future_score 书写顺序依赖）而非牺牲表达力，绕开 §6.6 trade-off，2M 规模下同时拿下质量与排列一致性。推理零成本（排 3 个数），严格优于 vote 兜底（6×成本、~0.78）。

### 6.10 manual.md §8 指标复刻（公平协议）+ 指标体系本身的缺陷
- 用 manual.md §8 三张表指标（性能/偏差/t检验/Cohen's d）在公平协议下对比 GA / v1 / canon2m / 暴力递归真值（`AI_algorithm/tool/compare_en_metrics.py`，n=2000）：

| 指标 | v1 | canon2m | 真值 |
|---|---|---|---|
| 平均得分 | 58.6 | 49.9 | 59.1 |
| MSE | **9.3** | 263 | — |
| 平均偏差 | **0.55** | 9.25 | — |
| Cohen's d | **0.18(极小)** | 0.70(中) | — |
| 全排列达最优占比 | 0.210 | **0.553** | — |

- **核心发现：manual.md §8 指标体系会误导。** 单看 Table1-3，v1 是赢家（MSE 9.3、偏差 0.55、Cohen's d 极小，与 manual.md 原文结论一致）；canon2m 反而显得差（MSE 263）。但 v1 的 0.55 偏差是假象——它对"生成器习惯的 B 排列"给高分策略，换排列只有 21% 命中最优（§4 假泛化）。
- **manual.md §8 只测"单次得分好不好"，看不到排列敏感性。** 必须补 Table4（置换不变性）才有意义：canon2m 全排列达最优 0.553，是 v1(0.210) 的 2.6 倍。canon2m 的价值在 Table4，不在 Table1-3。
- **坑（已修）：** `compare_en_metrics.py` 多 transformer 同进程时，`canonicalize_inference` 全局开关会互相污染。修法：每个 predictor 的 predict 函数在调用前强制设回自己的配置。
- **注：** v1（6维+future_score）与 canon2m（7维）在 future_score 清理、特征 7→6 维后评测失效，上述数字为清理前记录。待 poscls2m 重训后用 6 维新模型重跑。

### 6.11 future_score 价值质疑与清理（2026-08-22）

**质疑：future_score 作为 transformer 特征是否合理？**
- `future_score` 本是递归的剪枝启发式（估"剩余 B 还能贡献多少分"），价值模型基于"B=3 小规模非递归启发式优化"。
- 两个层面的不合理：
  1. **病根层**（§6.1 已述）：它按 B 书写顺序的 `B[i+1:]` 累积算，内容级依赖排列 → 成了置换病根。canonicalize 已绕开（canon2m 训练时该列恒为 0）。
  2. **价值模型盲区层**：future_score 的隐含假设是"只有与 A 相交的 B 牌才有价值"。但实证证明这个假设漏了 B 内部重复的高价值模式——两张同值牌（哪怕不在 A 里）一张插头、一张插尾，匹配后消掉整个 A，得 A 总和 + 2×该值（B=[5,5,9]、A=[1,2,3,7,4,6] 时 max_score=42）。future_score 会把这些牌估成低价值，与真实高价值系统性背离。**且 `calculate_future_score_default` 有死代码 bug：B 重复+与A无交集的修正分支被早退 return 挡住，永远执行不到。**

**方向 B 的排除（重要）：**
- 讨论中提出"把启发式先验换成显式策略逻辑"（A∩B 时怎么打、B 重复时怎么打）。
- **否决理由**：这等于针对 B=3 小规模写专用解法，使 transformer 和递归都失去意义——整个 surrogate modeling 前提坍塌。方向 B 不在候选内。
- 正确归属：future_score 的去留是**纯特征清理**问题，不涉及策略逻辑编码。

**最终决策：全仓库移除 future_score。**
- 与 GA 一起清理（GA 是 future_score 的发源地，GA 删后 future_score 无存在理由）。
- 特征 7→6 维：A 行去 `intersection_size/num_a`（对 A 行是死特征，整个 A∩B 大小对 A 行间无区分度），B 行去 `future_score_ratio`。A/B 均为 6 维 `[val/sum, is_extreme, z_score/rel_pos, min_max, ..., val/13]`。
- `calculate_future_score_default`/`calculate_future_score_new`/`_future_score_cache`/`calculate_score_by_strategy`/`load_best_genome` 全部从 tool.py 删除。
- 代价：canon2m/poscls01（7维训练）评测失效，需 6 维重训（poscls2m）。可接受——新模型会替代。

### 6.12 发牌协议改为全随机 + 滤 0 分（2026-08-22）

**问题：** `deal_cards_tool` 强制 B[0]∈A（L136-139），本意"保证有得分机会"，但：
1. 与 manual.md §78-86 规则描述（全随机发牌）不符。
2. 系统性低估 B 内部重复但与 A 无交集的高价值样本（§6.11：两张同值牌可消掉整个 A，B=[5,5,9] 实测 42 分）——旧分布下这类只 4.27%，全随机下应占 ~17%。
3. 蒙特卡洛（§470）的分支因子估计因此偏低（受限分布匹配多→A 短→分支少）。

**决策：直接替换 deal_cards_tool 为全随机（不设任何启发式约束）。** 0 分样本（A∩B=∅ 且 B 无重复，max_score==0，任意策略都得 0 分、无最优解）由生成器/评测脚本在递归算真值后滤掉——这是客观的游戏规则判定，非启发式先验。滤 0 分是训练数据层面的事（避免标签噪声），蒙特卡洛不滤（测随机策略的真实状态分布，"无匹配→A 变长"是分布的合法部分）。

**实证（新 deal_cards_tool，2万手）：** 0 分 17.25%、B 重复 17.35%（旧受限分布 0 分=0%、B 重复 18%）。

**已改代码：**
- `tool.py:deal_cards_tool` → 全随机（删 B[0]∈A 约束）。
- `Get_trainingset.py` → 重写：全随机 + 滤 max_score==0 + jsonl 输出 + --n/--out 参数。
- 评测脚本全部加 0 分过滤（与训练协议一致）：`two_model_comparing.run_evaluation`、`evaluate_permutation.score_accuracy/permutation_invariance`、`perm_consistency.measure_consistency`、`compare_en_metrics.run` + Table4。

**manual.md 修正：**
- §470 蒙特卡洛：开头正文写明"为什么用全随机"（测真实游戏分布）；数据全换全随机（E[A1]=5.6241、E[A2]=5.2544，三种子各 200万次稳定到三位小数）；分支因子 211.5→290.1；删注解式补丁。
- §217-388 mean-field 分析：末尾加"适用域声明"——E[d]=(m+5)/3 是条件期望（给定匹配）；p/O(n^{3/2}) 是大 M 渐近（假设 p>0）；15.95% 平凡 0 分手不在适用域、被训练滤掉。
- §443 静态上界：加澄清"此上界与发牌分布无关，是忽略匹配时所有 (A,B) 组合的理论上限"。
- §613-617 Caching/DP：标题改 Top-Down/Why Not Bottom-Up（非对立），正文理顺"memoization 即 DP 自顶向下实现"。

### 6.13 pos 分类头验证（exp_poscls01，30万·15ep）✅ 大成功
- **背景**：canon2m pos 错误 33.5% 是短板。诊断（§7 待办）证明 pos 预测值离合法位置仅 0.09，但 `int()` 取整落在非法整数 → 是**解码缺陷**而非模型不会。方案：pos 从回归（MSE）改成分类头（每元素 9 个位置类，argmax + 非法位置掩码）。
- **配置**：data_tie_300k（旧分布，pos_ties）+ canonicalize_b=True + pos_cls=True + 7 维 + pos_weight=1.0。loss 收敛至 1.846（pos_cls 的 CE 损失地板天然高于 MSE，不可与 canon 的 1.1 直接比）。

| 指标 | canon01基线(MSE pos) | **poscls01(pos_cls)** | canon2m(2M MSE pos) |
|---|---|---|---|
| tie-aware | 0.5375 | **0.7275** | 0.588 |
| 归一化得分 | 0.826 | 0.920 | — |
| order 错误 | 9.7% | 7.7% | 11.5% |
| **pos 错误** | **40.3%** | **20.0%** | 33.5% |
| pos 均差 | 20.4 | 16.3 | 19.0 |
| 置换不变性 | — | 0.710 | 0.543 |
| 输出一致率 | — | 0.892 | 0.880 |

- **判定：达标且值得上全量**（tie-aware 0.728≥0.45 ✓，一致率 0.892≥0.7 ✓，提升 +0.19 远超阈值 0.05）。
- **诊断成立**：pos 分类头消灭"取整落非法位置"缺陷，pos 错误从 40.3% 砍到 20.0%（减半），tie-aware 从 0.54 跳到 0.73。同时 order 错误也降（7.7%，pos 不再拖累 order 头学习）。
- **关键**：poscls01 仅用 30万 就已超越 2M canon2m（tie-aware 0.728 > 0.588）——pos 分类头是比数据规模更高效的提升杠杆。
- **下一步**：上 2M 全量 + 全随机新数据（canonicalize + pos_cls），预期 tie-aware ~0.75+、pos 错误进一步降。

### 6.15 poscls2m 全量结果（exp_poscls2m，2M·100ep，早停 epoch24）✅ 新最佳
- **配置**：data_uniform_tie_2m（200万全随机，pos_ties）+ canonicalize_b=True + pos_cls=True + 6 维 + pos_weight=1.0 + permute_b=False。warmup5 + patience12，epoch24 触发早停（最佳 epoch12，loss ~1.94；poscls01 同结构 30万 loss 1.846）。pos_cls loss 已向量化（index_put_，9.5× 提速，76→8 min/epoch）。
- **评测**（rounds=800，decomp=300，均匀新手牌+递归真值）：

| 指标 | **poscls2m(2M)** | poscls01(30万) | canon2m(2M MSE pos) |
|---|---|---|---|
| **tie-aware** | **0.726** | 0.728 | 0.588 |
| 归一化得分 | 0.946 | 0.920 | — |
| order 错误 | **0.0%** | 7.7% | 11.5% |
| **pos 错误** | **13.0%** | 20.0% | 33.5% |
| pos 均差 | 21.0 | 16.3 | 19.0 |
| 平均偏差 | 3.22 | — | 9.25 |
| MSE | 82.13 | — | 263 |
| 置换不变性 | **0.850** | 0.710 | 0.543 |
| 置换命中率 | 0.864 | — | 0.603 |
| 输出一致率 | 0.904 | 0.892 | 0.880 |
| 推理时间 | 2.76 ms | — | — |

- **判定：新最佳真实模型**（tie-aware 0.726，远超 canon2m 0.588；置换不变性 0.850、一致率 0.904 双双历史最高；order 错误降到 0.0%）。
- **2M 数据红利≈0（核心发现）**：tie-aware 0.728(30万) → 0.726(2M)，6.6× 数据量**未带来质量提升**，坐实 §5.6"数据收益衰减快"。**pos_cls 是比数据规模更高效的提升杠杆**——§6.13 的判断成立。
- **数据红利只体现在置换不变性**：0.710→0.850（+0.14），更多排列→更稳升序策略；但策略质量没提升——说明 2M 让模型在升序输入下更稳，没让它学更好策略。
- **pos 错误从 20% 降到 13%**：2M 数据对 pos 头有帮助（更多样本→更准分类），但 tie-aware 没涨说明 pos 改善被其它瓶颈抵消。
- **order 错误 0.0%**：canonicalize + pos_cls 组合让 order 完全学对——pos_cls 不再拖累 order 头（§6.13 的耦合诊断），canonicalize 消除排列歧义。
- **剩余短板**：pos 错误 13% 是唯一短板（pos 均差 21，比 poscls01 的 16.3 还高——大样本下 pos 预测更分散）。tie-aware 上限被 pos 卡。
- **结论**：poscls2m 是当前主线最佳模型，替代 canon2m。下一步若要突破 0.73，需改 pos 头架构（如更大 pos_cls 容量、或 pos/order 联合解码），非堆数据。
- **注**：评测末尾 small_exp.py 有 `IndexError: labels[1]`（baseline 标签缺失的小 bug，本次 `--baseline /nonexistent`），不影响评测——所有指标已打印完才报错，exit code 0。

> ⚠️ **验证后勘误（2026-08-23，shipped checkpoint 重测）**：上表的 poscls2m 列是训练期 small_exp.py（rounds=800，全局未 seed 的 `random.shuffle`）测量，**对不上 shipped `exp_poscls2m.pth`**。两个评测脚本各有 bug，修后用同一 reproducible 协议（n=2000, seed=42）重测：
>
> | 指标 | 上表（stale） | 验证后（shipped） | 备注 |
> |---|---|---|---|
> | tie-aware | 0.726 | **~0.845** | compare_en_metrics |
> | 置换不变性 | 0.850 | **0.823** | 全排列达最优；≈tie-aware（canonicalize 下二者同源） |
> | pos 错误 | 13.0% | **~15.4%** | 均差 20.1 |
> | 平均偏差 | 3.22 | 2.91 | |
> | MSE | 82.13 | 72.59 | |
>
> **两个 bug**：
> 1. `compare_en_metrics.run` 建了 `np.random.RandomState(seed)` 但从未接入 `deal_cards_tool`（后者用 Python `random.shuffle`），seeding 无效 → 每次跑数字飘。已补 `_random.seed(seed)`。
> 2. `two_model_comparing.run_evaluation` 的 tie-aware 分母是 `rounds`（含被滤掉的 max_score==0 平凡手，~16%），被低估 ~0.846×（0.845→0.715）。pos_err 同源。已改用 `counted`（非平凡手数）。
>
> 两个 predictor 在相同 seed 发牌序列上预测 100% 一致（500/500），差异纯来自分母，非模型。poscls01（7维+future_score，§6.13）已无法重测，其 0.7275 保持原值但不可比。"2M 红利≈0"叙事依赖 stale 的 0.728→0.726 对比，**作废**（见 header 勘误）。order 0.0% 由 canonicalize 结构保证，不受影响。

**决策：移除 GA + future_score + 依赖它们的死变体，仓库收敛为单 transformer 叙事。**

**GA 移除理由：**
- GA 作为研究对象已死：2维重训后平均 41.74 / tie-aware 0.013，比 canon2m（50.23 / 0.597）差一大截，且无低成本变好路径（加前瞻=递归、加规则=已排除的方向B）。
- 生产兜底失效：GA 对 canon2m 几乎永不赢，`Transformer_predict_batch_plus_GA` 的"取更优者"集成是死重。
- future_score 是 GA 的剪枝启发式，已渗透成 Trans.py 的死列（`use_future_score=False`），且有死代码盲区。GA 删后 future_score 无存在理由。

**GA 特征工程冗余分析（保留作教训）：** per-card Z-score 标准化下，GA 的 6 维特征里 `new_length`（= const - removal_length）、`sum_new_A`（= const - score）是线性负冗余，`B_card_proportion` 同一张牌恒定→死特征。只有 `[score, removal_length]` 是独立信号方向。future_score 不是死特征（随 pos 变），但有盲区。这证明 GA 的 genome 搜索空间被冗余特征稀释——但即便精简到 2 维，GA 的贪心次优仍是架构本质，无法靠特征工程弥补。

**清理范围：**
- 删文件：`GA.py`、`TAA_Trans.py`、`Enhanced_Trans.py`、`AttentionMap_Trans.py`、`transformer_score.py`（4 个无活跃 import 的死变体）、`unit_test/new_future_score_test.py`、`data_GA_*.json`、`best_genome*.pkl`。
- `tool.py`：删 `calculate_future_score_default/new`、`_future_score_cache`、`calculate_score_by_strategy`、`load_best_genome`。
- `Trans.py`：删 GA import / hybrid 函数，新增纯 `Transformer_predict_batch`；future_score 死列移除（7→6 维，A 行去 `intersection_size/num_a`，B 行去 `future_score_ratio`）；`use_future_score` 全局开关删除。
- `server.py`：纯 transformer 推理（指向 canon2m + v2 架构 + canonicalize，待 poscls2m 重训后更新）。
- 评测脚本：删 GA 对比、`--future-score` 开关、`--dim` 默认 7→6。
- 文档：manual.md 删 GA 段落（§2/§3/§7-14 集成/§15/PartIII），README/.gitignore 同步。

**代价：** canon2m/poscls01（7维）评测失效，v1/tie2m（依赖 future_score）评测失效。待 poscls2m（6维）重训后恢复评测能力。

---

**待做：**
- [ ] 用新生成器跑 2M 全随机数据（data_uniform_2m.jsonl）。
- [ ] 重训（canonicalize + pos_cls + 全随机新数据，2M，6维特征）。poscls01 已验证 pos_cls 有效（§6.13）。

---

## 7. 结论与待办

### 已验证结论
1. **poscls2m（2M canonicalize + pos_cls）是当前已发布最佳真实模型**：shipped checkpoint 验证后 tie-aware ~0.845、置换不变性 0.823、输出一致率 0.904、order 错误 0.0%、pos 错误 ~15.4%。详见 §6.15（含勘误）。前身 canon2m（tie-aware 0.588、置换不变性 0.543）已被超越，详见 §6.9。
2. pos 标签歧义已解决（tie-aware 集合目标）；order tie-aware 方向已证伪。
3. 数据规模收益：**未做 controlled scaling sweep，不声称结论**。"2M 红利≈0"旧叙事依赖 stale 测量 + poscls01（7维，无法重测），已作废（见 header / §6.15 勘误）。
4. **置换不变性是真难题**：v1（0.228）> tie2m（0.143~0.170）> shpos（0.210），全部不达标——**直到 canonicalize 才达标**。
5. **特征层三次修复无效**（nofs/id7）；**TTA 平均 logits 崩盘**（0.007）；**投票可到 0.77~0.81 但只是工程兜底**；**共享位置编码仅微弱改善（0.21）**。
6. **方案 B（set-pool）结构性排列不变（一致率 0.78~0.82）但质量 0.28**；位置独立↔质量、共享↔排列不变是强 trade-off。
7. **方向 C（canonicalize）是 Section 15 置换不变性问题的答案**：2M·100ep（exp_canon2m）历史最佳——tie-aware 0.588（超 tie2m 0.563）、置换不变性 0.543、输出一致率 0.880，两项判定标准同时达标。消除 §6.1 病根（future_score 书写顺序依赖）而非牺牲表达力，绕开 §6.6 trade-off。推理零成本（排 3 个数），严格优于 vote 兜底（6×成本、~0.78）。详见 §6.8/§6.9。
8. **manual.md §8 指标体系本身有缺陷**（§6.10）：只测单次得分质量，看不到排列敏感性。v1 在 §8 指标下最优（MSE 9.3、Cohen's d 0.18）但那是 §4 假泛化；canon2m 的价值在置换不变性（Table4），§8 指标反而显示它"差"。公平协议对比须补 Table4。

### 未解决的置换不变性候选方向（剩余优先级）
1. **输入规范化 canonicalize（当前主攻）**：训练+推理都把 B 确定性升序（argsort），输出 unsort 回原索引。任意 B 排列→同一升序输入→同一输出，结构性置换不变；保留原架构全部表达力（无 setpool 的 1.68 loss 天花板）；推理零成本（排 3 个数），严格优于 vote 兜底。**测试验证（套在 tie2m 上，未训练）**：logits 层结构性 1.0（升序输入跨排列输出 0/39 不一致），moves 层一致率 0.29→0.87（受 tie2m logits 并列 + 重复 B 拖累，详见 §6.7）。待从头训练验证。
2. **显式置换一致性正则（已实现，待跑）**：`train_model` 已加 `consist_lambda`/`consist_ramp_epochs`，batch 内两排列逆映射后对称 KL + pos smooth-L1。代码就绪，首次运行（exp_consist01）中断于 epoch2 无结论。与 canonicalize 互斥。
3. set-pool 2M 数据对照：用 tie2m 同等规模训练 set-pool，验证质量是否追得上（说明是数据还是表达力）。
4. （兜底）测试时投票已可用，接受 6 倍成本换 ~0.78。

### 待办（下一步要做的事）
- [x] 实现**置换一致性正则**：`train_model` 已加 consist_lambda/consist_ramp_epochs（逆映射+对称KL+pos smooth-L1），small_exp --consist 接好。
- [x] 修 harness bug1：small_exp 评测后追加置换不变性+一致率（复用 perm_consistency.measure_consistency）。
- [x] 修 harness bug2：train_model header 补 consist_lambda/consist_ramp/canonicalize_b/b_shared_pos/b_set_pool。
- [x] 实现 canonicalize（训练侧 prepare_data + 推理侧 predict + 评测脚本 --canonicalize）。
- [x] 跑 canonicalize 30万·15ep（exp_canon01）：达标（tie-aware 0.556、一致率 0.925）。详见 §6.8。
- [x] 上 2M 全量（exp_canon2m）：达标且历史最佳（tie-aware 0.588、置换不变性 0.543、一致率 0.880）。详见 §6.9。
- [x] manual.md §8 公平协议复刻 + Table4 置换不变性（compare_en_metrics.py）。详见 §6.10。
- [x] **pos 头优化**：pos 分类头（exp_poscls01，30万）大成功——pos 错误 40.3%→20.0%、tie-aware 0.54→0.73，诊断（取整落空是解码缺陷）成立。详见 §6.13。待上 2M 全量。
- [x] **发牌协议改全随机+滤0分**（§6.12）：代码已改完，待跑 2M 新数据 + 重训。
- [x] **GA 与 future_score 全仓库移除**（§6.14）：代码 + 文档清理完成，特征 7→6 维。
- [x] **文档结构重构 manual.md**（§8.1）：padding ablation 删、§12 搬到§2、可视化删、特征列6维、C4 SVG、章节合并重编号。Table 1-5 + §6/§7 数字已填并经 shipped checkpoint 验证（见 §6.15 勘误）。
- [x] 评测脚本 --dim 默认已改 6；旧模型（v1/canon2m）评测失效（future_score/7维），poscls2m 已重训替代。
- [x] **poscls2m 训练完成**（2M 全随机 + canonicalize + pos_cls + 6维，pos_cls loss 向量化 9.5×）：shipped checkpoint 验证后 tie-aware ~0.845、置换不变性 0.823、order 0.0%、pos ~15.4%。server.py MODEL_PATH 已指向 exp_poscls2m.pth。
- [x] **harness bug 修复**（§6.15 勘误）：compare_en_metrics seeding 无效（未 seed random）、two_model_comparing tie-aware 分母含被滤平凡手。修后 reproducible（seed=42, n=2000）。

### 脚本清单
- `AI_algorithm/tool/small_exp.py`：小样本方向验证（--tie-pos / --tie-order / --shared-pos / --set-pool / --consist / --canonicalize / --tag；训完自动出 tie-aware+失败分解+置换不变性+一致率+达标判定）
- `AI_algorithm/tool/prep_tie_pos.py`：预计算 pos_ties（--full 生成 best_orders+pos_map）
- `AI_algorithm/tool/two_model_comparing.py`：公平评测（make_predictor 支持 canonicalize 参数）
- `AI_algorithm/evaluate_permutation.py`：置换不变性（--canonicalize）
- `AI_algorithm/tool/eval_tta.py`：plain / TTA / vote 三方式对比（--dim / --shared-pos / --set-pool）
- `AI_algorithm/tool/perm_consistency.py`：秒级置换一致性（纯前向、无真值，--dim / --set-pool / --canonicalize；导出 measure_consistency 供 small_exp 复用）
- `AI_algorithm/Trans.py`：`build_enhanced_features`（6 维：删 future_score 死列 + A 行 intersection 死特征），`TransformerMovePredictor(b_shared_pos / b_set_pool / 值排序位置 / pos_cls)`，`train_model`（pos_weight、tie-aware min-MSE/分类、log_file、consist_lambda、canonicalize_b），`canonical_sigma`/`canonicalize_inference` 推理开关，`Transformer_predict_batch`（纯 transformer 批预测，替代已删的 GA 混合）

### 训练日志
- 训练进度/损失写入 `logs/<tag>.log`（small_exp）或 `training.log`（run_train_transformer，gitignored）。

---

## 8. 文档决策：GA 移除与 manual.md 重构（2026-08-22）

### 背景
- manual.md 是一年前写的，§3 以下数据基于旧的有偏生成器 + 3050 显卡，不可信。
- GA 在 5060 上重训过，2维全随机后平均 41.74 / tie-aware 0.013，比 canon2m 差一大截。
- 病根已定位（§6.1 future_score 书写顺序依赖）并用 canonicalize 解决（§6.9）。

### 决策（最终）：全仓库移除 GA + future_score
此前曾考虑"GA 不删、降级 + 刷新数据"，但进一步分析后改判为完全移除：
1. **GA 作为研究对象已死**：2维重训后 tie-aware 0.013，无低成本变好路径（加前瞻=递归、加规则=已排除的方向B）。
2. **生产兜底失效**：canon2m tie-aware 0.588 vs GA ~0.13，GA 几乎永不赢，"取更优者"集成是死重。
3. **future_score 是 GA 的剪枝启发式**，已渗透成 transformer 死列且有死代码盲区。GA 删后 future_score 无存在理由，两侧一起清理。
4. **叙事不需要 GA 活跃代码**：surrogate modeling 动机由"穷举不可行→递归→transformer 替代"支撑，future_score 因果线由实验笔记记录（§6.1/§6.11/§6.14），不需要 GA.py 作为物证。

### manual.md 重构方向
- **§8 旧三表**（3050+有偏生成器）→ 换 compare_en_metrics 公平协议四表（含 Table4 置换不变性）。
- **置换/泛化旧补丁讨论** → 换 canonicalize 结果（§6.7-6.10）。
- **GA 段落**（§2 实现、§3 future_score、§7-14 对比/集成、§15、PartIII）→ 全删，文档收敛为单 transformer 叙事。

### §8.1 manual.md 结构重构（2026-08-22，已完成）
GA 段落删除之外，本轮进一步把 Part II 收敛为"单 transformer 叙事 + 公平协议待填表"，删除所有过时调查叙事与孤儿图：

- **padding/skipping ablation 删除**：§5 标题改"Dataset Preprocessing"，删 train/compare 过渡 + GA 残留（"generate training sets for both Genetic Algorithm and Transformer"）+ §11 整节（Skip vs Pad 三表 + Figure 3）。前半（L709）6 行 trade-off 指针换成一句"选 padding 的理由"——保留那 10% 部分得分样本的前两步信号（旧"padding 引入0分识别"在 §6.12 filter max_score==0 流水线下已不成立）。
- **§12 Order Sensitivity 整章删除**：v1 的 66vs45 置换测试、"开放问题"框架、future_score 泛化担忧、set-pool 失败叙事、AttentionMap.png 全删。**canonicalize + set-pool 的设计辩护搬到 §2 Feature Engineering** 后新增 `### Canonicalization` 段（机制：argsort 升序规范化 + unsort 回原索引；为何不用 set-transformer：set-pool 失败丢关系推理精度）——文档从"调查开放问题"改为"陈述当前架构决策来由"。
- **可视化章节删除**：原 §4（violin/bias bar 设计介绍 stub）+ §8（实际图+解读，含过时 v1 数字）整删；删 `Figure_1.png`/`Figure_3.png`/`AttentionMap.png` 三个孤儿图。Violin 与 Table 1 冗余，bias 分段信息 §7 文字已覆盖。
- **特征列表更新为当前 6 维**：§2 Feature Engineering 列表去掉 future_score_ratio、dead intersection_size/num_a，补 val/13（值身份列，支撑 B 行共享位置编码）。A/B 均为 6 维。
- **章节合并重编号**：§6+§7 合并为 `## 5. Algorithm Performance Comparison`（空 stub 并入，加公平协议配置行）；新增 Table 4（置换不变性，占位）+ Table 5（泛化 |A|=9，占位）。Part II 现 §1–§7 连续。
- **C4 图 PNG → SVG + DSL 去 GA**：`C2.dsl`/`C3.dsl` 去掉 GA/双模型措辞；`c1/c2/c3.png` 三个位图换为 `SystemContext/Containers/ComponentDiagram.svg`（矢量、可 diff、去 structurizr 时间戳水印）。Part III 内容本身不过时（架构/Docker/设计模式/Demo 截图），保留不动。
- **Duplicate-count asymmetry 注记**：§2 Transformer_predict fast-path 后补一条——B 有 2 张同值（+第3张 y）可夹住 A 得满分 sum(A)+sum(B)；3 张同值因匹配两端同消只能配 1 对，封顶 sum(A)+sum(B)−x。匹配规则结构性性质，解释 fast-path 用"零重复"精确守卫。

**剩余待 poscls2m 完成后填**：Table 1–5 数字（_pending_）；§6 综合分析 + §7 结论里引用旧 v1 数字的段落（58.71/MSE 14.24/Cohen's d -0.189 等）待公平协议新表替换。

### 指标体系教训（§6.10 延伸，保留）
manual.md §8 三表（性能/偏差/t检验）只测单次得分质量，看不到排列敏感性。v1 在这套指标下最优（MSE 9.3）但那是 §4 假泛化；canon2m 的价值在 Table4 置换不变性。**任何模型对比必须补 Table4，否则结论会错。**

### §8.2 mean-field 复杂度证伪 + 正确分析（2026-08-22）

**发现：manual.md 原先声称带 memo 的递归搜索成本是 Θ(n^{3/2})（mean-field 外推）。实测推翻之。**

实测（`AI_algorithm/tool/measure_dp_states.py`，固定 |A|=6，变 |B|，各 20 手随机手牌，量 `recursive_StrategyAndScore` 的 `len(cache)` = distinct 状态数）：

| \|B\| | 状态数 | 耗时 | 相邻比 |
|---|---|---|---|
| 1 | 7 | 0.01ms | — |
| 2 | 42 | 0.12ms | 6.0× |
| 3 | 249 | 1.04ms | 5.9× |
| 4 | 1,759 | 10.8ms | 7.1× |
| 5 | 12,600 | 93ms | 7.2× |
| 6 | 46,646 | 524ms | 3.7× |

状态数随 |B| **指数增长 ~7^|B|**，非多项式。|B|=3 便宜（~249 状态/1ms）只因指数底数小还没炸；|B|=6 已 ~47k 状态/0.5s。

**mean-field 错因**：它用 A 的*长度* M≈√n 估单步分支 × n 步 → n^{3/2}。但带 memo 的总状态数由*可达 A 列表数*决定，不是 A 长度——长度管单步分支，**内容多样性**（多少 distinct A 可达）管总状态数，那是被漏掉的指数因子。

**正确分析**（已写入 manual.md §Search Cost）：cache key `(tuple(A), sorted(B_remaining))` 两维都指数——
- B_remaining 维：B 的子多重集，≤ 2^|B|
- A 维：A 始终 distinct（匹配成对移除同值、无匹配插入不在 A 中的值，已验证 `simulate_insertion_tool`），元素取自 V=A₀∪B（≤6+|B| 值），可达 A 列表数是 |V| 的组合 → 指数
- 乘积 → 总状态指数；~7^|B| 是经验底数，精确值依赖值域重叠，不强行闭式

**文档改动**：
- 删 mean-field 三节（Expected Length E[d]=(m+5)/3、Expected Matching Probability、State Evolution Model 的 M 递推式）——定量产物唯一用途是喂已证伪的 T，定性洞察（负反馈稳定）压成一段 `## Match Dynamics: Negative Feedback`。
- `## Steady-State Length and the Failure of the Polynomial Bound` 重写为 `## Search Cost: Exponential in |B|`——状态分解（为什么指数）+ 实测表 + 结论。不再介绍 n^{3/2} 再证伪，直接给正确分析。
- 全文档 7 处引用同步：~237→~249、~7.4^|B|→~7^|B|、§Steady-State→§Search Cost、删所有"mean-field Θ(n^{3/2}) refuted"回指。
- Project Highlights / §NP-complete 衔接 / Q&A：动机从"polynomial affordable"改为"exponential, cheap only because |B| small"——surrogate 动机更扎实（指数才是真理由，非多项式恰好便宜）。
- Q&A 精简：Q1 诚实直答（本规模穷举便宜，AI 非性能必需，这是 surrogate 可行性研究）；Q3 删 hybrid/greedy 死方向（已移除的 GA 集成 + 客户端贪心兜底），保留 RL 远期展望。
- `deal_cards_tool` 参数化（num_a/num_b 默认 6/3，向后兼容），measure 脚本直接调用它复现。

**教训**：mean-field 的 M≈√n 定性可能对（A 有稳态长度），但把"单步访问成本"累加成"总状态数"是范畴错误——分支结构 ≠ 路径长度。理论声称必须实测验证，尤其当它驱动整个项目动机时。
