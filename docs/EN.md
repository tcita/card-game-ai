# An Exploration Sparked by a Card Game: From Problem Modeling to an AI Surrogate Model (A Personal Exploration)




## Overview

From an engineering perspective, I designed and implemented a turn-based *P v E* card game using the Unity engine. The game features simple rules yet requires both luck and strategic decision-making. The computer opponent’s strategy is powered by a locally deployed server running a trained Transformer model.

Theoretically, I abstracted the game mechanics into a subsequence selection and score maximization problem governed by specific rules. Through in-depth analysis, I found that the decision space grows combinatorically with the number of moves. At the chosen scale (|A|=6, |B|=3), memoized exhaustive search is in fact cheap (~1 ms, ~249 distinct states after collapsing ~1360 decision paths) — but only because |B| is small; the state count is **exponential in |B|** (~7^|B|, see §Search Cost). So this is not a performance optimization: at (|A|=6, |B|=3) you simply do not need the AI. Rather, the work is a small, self-contained **feasibility study of surrogate modeling**: using a special case where ground truth is cheap and exact to ask whether a learned model can replace the search, and to develop the surrounding workflow (truth generation, tie-aware training, fair-protocol evaluation). As a byproduct of the complexity analysis, I proved that the exact-score decision variant of the problem (whether a strategy can achieve a total score exactly equal to a given value K) is NP-complete, by reducing the Subset Sum problem to it; the complexity class of the optimization problem itself remains an open question.

The combinatorial explosion lives in the decision paths, which memoization collapses via overlapping subproblems — but that collapse relies on cache hits that degrade as A's content diversifies with larger |B|. The cost is exponential in |B|, so the crossover where exact search becomes painful is reached within a few extra cards; the surrogate is meant to probe that regime.

This document is not a formal academic paper, nor does it claim to present rigorously validated academic contributions. Rather, it functions as a  personal portfolio piece within a carefully designed sandbox environment.

## Project Highlights

- **Abstraction and Implementation of Problem Modeling**

- **Rigorous Algorithmic Analysis**

- **Proof of NP-Completeness for the Exact-Score Decision Variant of a Custom-Designed Problem, with Discussion of Its Scope**

- **Comprehensive AI Model Evaluation Framework**

- **Design, Implementation, and Analysis of a Surrogate Model, including Discussions on Generalization and Robustness**

- **Batch Processing Optimizations for Transformer Inference**

- **Custom Development and Extension of a Relatively Complex Game Framework**

- **End-to-End System Design and Implementation**

- **Discussion of a Tree-Based Representation Well-Suited for Expressing Combinatorial Problems (Appendix)**

>  Note: The specific implementation of the code is available in the [source code of this project](https://github.com/tcita/card-game-ai.git). The dataset itself is not uploaded, but the code used to generate the dataset is included.  

## Document Structure

This document is divided into four main sections:

### 1. Game Rules and Algorithmic Analysis  
This section provides a detailed description of the game rules and their programmatic implementation, including:  
- **Game Rules**  
- **Algorithmic Analysis**  
- **Proof of NP-Completeness for the Exact-Score Decision Variant**  
- **Discussion on Algorithmic Optimizations and the Proposal of an AI Surrogate Model**

### 2. AI Technical Details  
This section delves into the inner workings of the AI system used in the game and its core implementation, covering:  
- **AI Model Implementation**  
- **Model Training**  
- **Dataset Preprocessing**  
- **Model Evaluation**

### 3. Server Deployment and Game Architecture  
This section presents the Unity client architecture and live gameplay demonstration, including:  
- **AI Model Server Setup**  
- **Client-Side Game Architecture**  
- **Live Gameplay Demonstration**

### 4. Appendix, Author’s Self-Reflection (Q&A), and Other Supplementary Materials





# Part I: Game Rules and Algorithmic Analysis



## Game Rules and Gameplay Example

The game rules are somewhat similar to **"Tile Matching"** (card game). Players score points by pairing cards to eliminate them. When it's the computer's turn, the current game state is captured, and the dynamic card layout data is sent to a local AI server. The AI returns its predicted optimal move, which is then automatically executed and displayed to the user on the client side. After three rounds, the player with the higher total score wins.

**Initial Setup**

1. The system creates a list **P** containing  *52*  numbers, where each integer from 1 to 13 appears exactly four times (13 × 4 = 52 elements in total).
2. **Six distinct elements** are randomly drawn from list **P** to form list **A**.
    * **Example:** Suppose we obtain **A = {1, 2, 3, 7, 4, 6}**.
    * **(Note)** In this specific study, the number of elements in **A** is fixed at 6.
3. Then, **three elements (allowing duplicates)** are randomly drawn from the remaining elements of **P** to form list **B**.
    * **Example:** Suppose we obtain **B = {4, 3, 9}**.
    * **(Note)** In this specific study, the number of elements in **B** is fixed at 3.

**Insertion Positions**

* Valid insertion positions include all gaps between elements of **A** as well as both ends.
* For the example **A = {1, 2, 3, 7, 4, 6}**, the insertion positions (numbered) are:
    ① 1 ② 2 ③ 3 ④ 7 ⑤ 4 ⑥ 6 ⑦
* There are a total of 6 + 1 = 7 possible insertion positions.

**Start of a Turn**

* On their turn, a player selects one card from **B** and inserts it into one of the valid insertion positions in **A**.
* Once selected and inserted, the card is removed from **B** and added to **A**.



**Example Turn Sequence**

**First Move**

1. The player chooses to take the card `3` from **B** and insert it into position ① of **A** (i.e., before **A[0]**).
2. **A** and **B** are updated:
    * **A** becomes **{3, 1, 2, 3, 7, 4, 6}**
    * **B** becomes **{4, 9}**

**Matching Rule**

* After insertion, examine the newly inserted card (`3`). Search **A** for any other element with the same numerical value.
* **Example:** The newly inserted card is `3`. In **{3, 1, 2, 3, 7, 4, 6}**, **A[3]** also equals `3`, forming a match with the newly inserted `3`.
* **(Note)** At most one matching element exists in **A** for any newly inserted card. This is guaranteed because **A** initially contains only unique values.

**Scoring and Removal (First Move)**

1. Upon finding a match, define a sequence starting from the newly inserted card up to (and including) the matched element.
    * **Example:** The new `3` is at **A[0]**, and the matched `3` is at **A[3]**. The sequence is **A[0]** through **A[3]**: **{3, 1, 2, 3}**.
2. This matched sequence is removed from **A**.
3. Score is calculated as the sum of all values in the sequence.
    * **Example:** Score₁ = 3 + 1 + 2 + 3 = 10.
4. **A** is dynamically updated:
    * After removing **{3, 1, 2, 3}**, **A** becomes **{7, 4, 6}**.
    * **B** remains unchanged as **{4, 9}**.
5. Insertion positions are updated accordingly: for **A = {7, 4, 6}**, valid positions become ① 7 ② 4 ③ 6 ④.

**Second Move**

1. The player chooses to take the card `9` from **B** and insert it into position ④ of **A**.
2. **A** and **B** are updated:
    * **A** becomes **{7, 4, 6, 9}**.
    * **B** becomes **{4}**.
3. Check for matches: the newly inserted card is `9`. In **{7, 4, 6, 9}**, no other element equals `9`.
4. No match occurs, so Score₂ = 0.
5. **A** and **B** remain in their current states.
6. Insertion positions become ① 7 ② 4 ③ 6 ④ 9 ⑤.

**Third Move**

1. The player takes the last remaining card `4` from **B** and inserts it into position ⑤ of **A**.
2. **A** and **B** are updated:
    * **A** becomes **{7, 4, 6, 9, 4}**.
    * **B** becomes **{}** (empty).
3. Check for matches: the newly inserted card is `4`. In **{7, 4, 6, 9, 4}**, **A[1]** also equals `4`, matching the newly inserted **A[4]**.
4. The matched sequence is from **A[1]** to **A[4]**: **{4, 6, 9, 4}**.
5. Score is recorded: Score₃ = 4 + 6 + 9 + 4 = 23.
6. After removing **{4, 6, 9, 4}**, **A** becomes **{7}**.
7. **B** is already empty (**{}**).

**End of Turn**

* All players (in this example, just the human player) have played three cards, and all elements from **B** have been inserted into **A**.
* The turn ends.

**Total Score**

* The total score is the sum of all scores obtained during the turn.
* **Example:** Total Score = Score₁ + Score₂ + Score₃ = 10 + 0 + 23 = 33.


## Exhaustive Recursive Algorithm Analysis

To compute the optimal strategy for a given pair of lists **A** and **B**, we first clarify the following key concepts:

***Given A and B***:  
- **A** is an integer list of length *m*, with all elements distinct, each in the range 1 to *K*.  
- **B** is an integer list of length *n*, with elements allowed to repeat, each also in the range 1 to *K*.

***Strategy***:  
In this context, a *strategy* specifies **both**:  

1. The **order** in which elements from **B** are inserted, and  
2. The **insertion positions** in **A** where each selected element is placed.  

Thus, a complete strategy fully determines the sequence of moves: for each element taken from **B**, we decide *when* (in which turn) to play it and *where* (at which valid position) to insert it into the current **A**.

***Matching***:  
Immediately after selecting a card from **B** and inserting it into a specific position in **A**, we perform the following check:  
① Whether the value of the newly inserted card matches the value of **any pre-existing card** already present in **A**.  
② If such a matching card exists in **A**, we say a **"match"** has occurred.

***Match Sequence*** and ***Removal***:  
When a match occurs, a **"match sequence"** is identified. This sequence includes:  
① The newly inserted card,  
② The pre-existing card in **A** with the same value, and  
③ All cards located **between** these two cards in the current list **A**.  

This entire contiguous subsequence is then **removed** from **A**.

***Score***:  
The score for this move equals the **sum of all values** in the removed match sequence.

***No Match and Zero Score***:  
If the value of the newly inserted card does **not** appear anywhere else in the current **A**, then **no match** occurs. In this case, the match sequence is empty, nothing is removed from **A**, and the score for this move is **0**.

***Total Score***:  
Applying a given strategy means sequentially inserting all elements of **B** into **A** according to the specified order and positions. Each insertion triggers a match check, yields a score (possibly zero), and potentially modifies **A**. The **total score** is the sum of the scores from all *n* insertions (in our specific problem, *n* = 3).

***Best Strategy***:  
The **best strategy** is the one that **maximizes the total score** over all possible strategies.

First, we perform a generalized mathematical analysis of the problem:

---

## Strategy Evaluation Complexity:  
This computes the time complexity required to determine the outcome—according to the game rules—given arrays A and B and a specified insertion position(strategy).

For each element in **B**, the algorithm attempts to insert it into every possible position in the current **A**, then recursively processes the remaining elements. Suppose **|B| = n** and **|A| = m**. In the first step, there are **n** choices for which element to insert, and for each such choice, there are **m+1** possible insertion positions. Thus, there are $n \cdot (m+1)$possible  paths at the first level.

After inserting an element at an arbitrary position, let **p** denote the probability that a match occurs.

---

## Match Dynamics: Negative Feedback

Two qualitative facts about a single insertion govern how the system evolves:

- **When a match occurs**, a contiguous subsequence around the matched value is removed, so **A shrinks** — and the removed span includes the matched value itself, so the number of elements in A that share a value with the remaining B tends to drop. Both effects lower the chance that the *next* insertion finds a match.
- **When no match occurs**, the inserted element stays in A (which grows by one) and may itself become a future match target, so the chance that a later insertion matches **rises**.

This is a **negative feedback loop**: a successful match makes the next match less likely; a failed one makes it more likely. Consequently A neither grows without bound nor collapses to zero — it fluctuates around a modest equilibrium length, which is what keeps the recursive search small at |B|=3. (The *total* search cost, however, is governed by state diversity, not A's length — see §Search Cost.)

## Search Cost: Exponential in |B|

The negative feedback above keeps **A** at a modest equilibrium length, which is why the recursive search at $|B|=3$ is cheap. But the *total* search cost is governed by the number of distinct cached states, and that state count is exponential in $|B|$.

### Why the state count is exponential

The cache key is `(tuple(A), tuple(sorted(B_remaining)))` — a state is determined by two things, and both contribute a dimension that grows with $|B|$:

- **B_remaining (the multiset of unplayed B cards).** Each step consumes one B card, so `B_remaining` ranges over the sub-multisets of B. If B has $d$ distinct values with multiplicities $c_i$, the number of sub-multisets is $\prod_i (c_i + 1) \le 2^{|B|}$ — exponential in $|B|$ (base $\le 2$).

- **A (the current list).** A is always a **distinct** sequence: a match removes a matched pair (both copies of the value) along with the span between them, so it cannot leave duplicates; a non-match inserts a value not already in A. Its elements are drawn from $V = A_0 \cup B$'s distinct values, with $|V| \le 6 + d \le 6 + |B|$. At each step the choice of (which B value, which insertion position) rewrites A into a *different* distinct sequence — same length or not — and each distinct A is a separate cache key. The number of reachable A-lists is therefore combinatorial in $|V|$, hence in $|B|$.

The total state count is the product of these two factors, both exponential in $|B|$, so the whole is exponential. The measurement below ($\approx 7^{|B|}$) is the empirical characterization of that product; the exact base depends on value-overlap and match density and is not worth fitting to a closed form.

Empirical measurement (`measure_dp_states.py`, |A|=6 fixed, |B| varied, 20 fresh random hands each, memoized `recursive_StrategyAndScore`, cache size = distinct states visited):

| `|B|` | `n = |A|+|B|` | avg states | avg time | ratio to prev |
|:---:|:---:|---:|---:|:---:|
| 1 | 7 | 7 | 0.01 ms | — |
| 2 | 8 | 42 | 0.12 ms | 6.0× |
| 3 | 9 | 249 | 1.04 ms | 5.9× |
| 4 | 10 | 1,759 | 10.8 ms | 7.1× |
| 5 | 11 | 12,600 | 93 ms | 7.2× |
| 6 | 12 | 46,646 | 524 ms | 3.7× |

The state count grows **exponentially in |B|** (roughly $7^{|B|}$; the last ratio dips from sample variance at large |B|, but the trend is clear). At $|B|=3$ this is still small (~249 states, ~1 ms) only because the base has not yet compounded; by $|B|=6$ it is ~47k states and ~0.5 s, and each further card multiplies the cost several-fold.

So: **exact search is cheap at the chosen scale because |B| is small, not because the complexity is favorable.** The cost is exponential in |B|, and that is the real motivation for a surrogate — the crossover to painful is reached within a few extra cards.

> **Applicability note.** Under fully uniform dealing, ~15.95% of hands are trivially zero-score (A∩B = ∅ and B has no duplicates); these fall outside the analysis (no match is ever possible) and are filtered from training.
## Research on a Specific Instance of the Original Problem

***In order to obtain concrete data for training AI and implementing a Unity game, we investigate a specific instance of the original problem where array A has length 6, array B has length 3, and K = 13.***

### Problem Modeling

First, we develop the `simulate_insertion_tool()` function capable of handling the insertion process and scoring. Since array A dynamically changes due to insertions and subsequent matches, when this function is called, the input length of A is no longer the initial length of 6, but rather ranges from 0 to 8 (as A can only be in the range 0–8 when `insertion` might be called—A cannot be negative, and when A reaches length 9, B becomes empty and no further elements can be inserted from B). After insertion and any resulting matches, A's length will be in the range 0–9.

We define the function **`simulate_insertion_tool(A, b, pos)`** ([source code](https://github.com/tcita/card-game-ai/blob/master/AI_algorithm/tool/tool.py#L41)), which performs the insertion and handles any resulting match.

The function returns: `[score, length_removed_due_to_matching, new_length_of_A, match_occurred (0 or 1), new_A]`.

One key challenge in this problem is designing an appropriate data structure to represent insertion strategies.

The strategy structure I use is a 3×2 two-dimensional matrix (or list), which we refer to as `move`. Each row of this matrix represents one insertion operation, with two columns:

- The first column indicates the index of the element in array B;
- The second column specifies the position in the current array A where this element should be inserted.

Importantly, the "insertion position" is always relative to the most up-to-date state of A, not the initial A.

For example:

```
B = [1, 2, 3]
move = [[1, 6], [0, 3], [2, 0]]
```

This strategy means:

- Step 1: Insert B[1] (i.e., element 2) into the current A at index position 6;
- Step 2: Insert B[0] (i.e., element 1) into the updated A at index position 3;
- Step 3: Insert B[2] (i.e., element 3) into the A (updated again) at index position 0.

Each step operates on the current version of A, and every insertion of B[i] causes A to be updated due to both the insertion itself and any subsequent matching.

Thus, we can design a recursive algorithm:

`Recursive_StrategyAndScore(A, B)` (memoized; implementation available at [source code](https://github.com/tcita/card-game-ai/blob/master/AI_algorithm/brute_force.py#L16))

which returns: **the theoretical maximum score** and **the corresponding sequence of moves that achieves this maximum score**.



### Estimating the Scale of Exhaustive Search for Optimal Decision Paths under the Specific Instance

We compute the total number of possible final static configurations when inserting all elements of B into A, assuming no specific values for A and B are given and **no matching or elimination occurs at all**. Note that this count represents only the number of distinct *final static arrangements*, not the full decision process. Through static modeling, we estimate the theoretical upper bound on the number of possible final hand combinations.

Consider the scenario where we insert all elements of B (an array of length 3) into A (an array of length 6), ignoring the actual numeric values (i.e., treating cards only as belonging to group A or group B). This becomes a multiset permutation problem: how many distinct length-9 arrays can be formed by arranging the multiset {A, A, A, A, A, A, B, B, B}?

The answer is:
$$
\binom{9}{6} \cdot \binom{3}{3} = \binom{9}{6} = \binom{9}{3}
$$

Now, we assign actual numeric values (from 1 to 13) to these placeholders:

- Each of the 6 A-cards must have **distinct** values from 1 to 13, so the number of ways to assign values to A is the number of permutations: $P(13,6) = \frac{13!}{(13-6)!}$.
- Each of the 3 B-cards can take **any** value from 1 to 13, with repetitions allowed, giving $13^3$ possible assignments.

Therefore, the total number of possible final configurations (under the no-matching assumption) is:
$$
\binom{9}{3} \cdot \frac{13!}{(13-6)!} \cdot 13^3 = 228{,}012{,}744{,}960
$$

Assuming each sample requires approximately 10 bytes of storage, the total data size would exceed **2,000 GB**—an enormous amount.

> **Important Caveats**:  
> This is only a rough estimate. As noted earlier, in the actual game, each insertion may trigger matching and removal, dynamically altering the length and content of A. Consequently, the state of A changes after each insertion, meaning that the order of insertions matters significantly.  
>
> For example, inserting **b_1** at position 1 followed by **b_2** at position 2 can yield a different outcome than inserting **b_2** at position 2 first and then **b_1** at position 1—due to intermediate matching effects. Thus, these are two distinct decision paths.  
>
> Moreover, our calculation assumes **no matches occur**, which also implies that some insertion sequences might be invalid in practice (e.g., attempting to insert at a position beyond the current length of A). Matching not only changes A’s length but also introduces complex state dependencies. It remains unclear whether matching ultimately increases or decreases the total number of feasible decision paths—but it certainly makes the true search space highly non-trivial and far more intricate than this static upper bound suggests.


### A Better Estimate of Data Scale via Monte Carlo Simulation

To estimate the real impact of matching, we employed probabilistic statistical analysis—specifically, Monte Carlo simulation—for the specific case where `length(A) = 6` and `length(B) = 3`.

**Why fully uniform dealing.** The game rules (§Game Rules) define the deal as: draw 6 distinct values for A and 3 values for B (repetitions allowed), all uniformly from the 52-card deck. The Monte Carlo simulation must sample from this *actual game distribution* so that the branching factor it estimates describes the real decision tree the player faces. An earlier version of this analysis used a constrained dealer that forced B[0] ∈ A (intended to avoid trivially zero-score hands); that distribution does **not** match the rules, and it shifts probability mass toward shorter A (because B[0] is guaranteed matchable), underestimating the tree size. The simulation now uses fully uniform dealing. Note that under fully uniform dealing, 15.95% of hands have `max_score == 0` (A∩B = ∅ **and** B has no internal duplicates → no match is ever possible → any strategy scores 0); these are trivially zero-score hands with no optimal strategy. They are **excluded from the training dataset** (the generator filters `max_score == 0` to avoid feeding the model label noise from hands where every strategy is equally "correct"), but they are **kept in this Monte Carlo simulation** — the simulation measures the raw probability distribution of A's length under random play, and the "no match" outcome (A grows to length 7) is a legitimate part of that distribution, not noise to be filtered.

In each trial:
- Random arrays A (length 6, distinct) and B (length 3, repetitions allowed) are generated via `deal_cards_tool`, now performing fully uniform dealing (no A∩B constraint).
- One card is randomly selected from B (without replacement) and inserted at a random valid position in A.
- The `simulate_insertion_tool` function is called to perform the insertion and handle any resulting matches.

- This process is repeated **twice**: the second insertion operates on the updated A and reduced B from the first step.
- We record the third return value of `simulate_insertion_tool`—the new length of A after matching.

This entire procedure was repeated **2 million times** per seed across three seeds (6M trials total) for statistical robustness; the results below are stable to three decimal places across seeds. Below is the Python-like pseudocode used:

```python
{
    A, B = deal_cards_tool()   # A: 6 distinct; B: 3 cards, fully uniform

    card = random.choice(B)
    pos = random.randint(0, 6)
    _, _, new_length1, _, newA = simulate_insertion_tool(A, card, pos)
    all_lengths1.append(new_length1)

    B.remove(card)
    card = random.choice(B)
    pos = random.randint(0, len(newA))
    _, _, new_length2, _, newA = simulate_insertion_tool(newA, card, pos)
    all_lengths2.append(new_length2)
}
```

#### Simulation Results (fully uniform dealer, 2M trials × 3 seeds):

**Distribution of A's length after the first insertion (`A1`):**
- `length(A1) = 0`: 1.79%  
- `length(A1) = 1`: 3.58%  
- `length(A1) = 2`: 5.36%  
- `length(A1) = 3`: 7.15%  
- `length(A1) = 4`: 8.89%  
- `length(A1) = 5`: 10.74%  
- `length(A1) = 7`: 62.48%  

**Expected value of `length(A1)`: 5.6241**

**Distribution of A's length after the second insertion (`A2`):**
- `length(A2) = 0`: 2.16%  
- `length(A2) = 1`: 5.66%  
- `length(A2) = 2`: 8.42%  
- `length(A2) = 3`: 10.52%  
- `length(A2) = 4`: 11.93%  
- `length(A2) = 5`: 12.69%  
- `length(A2) = 6`: 14.36%  
- `length(A2) = 8`: 34.26%  

**Expected value of `length(A2)`: 5.2544**

> **Note**: We only perform **two** `simulate_insertion_tool` calls per trial because:
> - After the first insertion, B has 2 elements left.
> - After the second insertion, B has 1 element left.
> - The third (final) insertion would occur next, but since our focus is on estimating the *branching factor* of the decision tree, and because after the third insertion B becomes empty (terminating the process), we model the decision space using the first two steps to estimate average branching.

The number of insertion positions available at each step depends on the current length of A:
- First insertion: `length(A) + 1 = 6 + 1 = 7` possible positions.
- Second insertion: on average `E[length(A1)] + 1 = 5.6241 + 1 = 6.6241` positions.
- Third insertion: on average `E[length(A2)] + 1 = 5.2544 + 1 = 6.2544` positions.

Thus, the estimated **total number of decision paths** (i.e., sequences of insertion choices) is approximately:

$$
\left( ( \text{length}(A) + 1 ) \cdot \left( E[\text{length}(A_1)] + 1 \right) \cdot \left( E[\text{length}(A_2)] + 1 \right) \right) \cdot P(13, 6) \cdot 13^3
$$

Plugging in the values: (7 * 6.62 * 6.25) ≈ 290.1

> **Note:** The factors in the product above capture only the *insertion-position* choices at each level; they do **not** include the *card-selection* factor (which B card to play first). Moreover, they rely on the mean-field replacement $E[(l_1+1)(l_2+1)] \approx (E[l_1]+1)(E[l_2]+1)$, which underestimates the true count because shorter $A_1$ also implies fewer positions at the next level (positive correlation). Exhaustively counting all decision sequences with the actual matching simulation (2,000 random instances under the earlier constrained dealer) yielded an average of ≈ **1,360 decision paths per instance**—several times larger than the position-only estimate; under fully uniform dealing the position-only estimate rises to ≈ 290 (from 211.5 under the constrained dealer), and the exhaustive count is expected to rise proportionally, though it has not been re-measured at scale under the new distribution.

Compare this to the static no-matching case, which had $\binom{9}{3} = 84$ final arrangements. The ratio is:
1,360/84 ≈ 16

This means the **number of decision paths is roughly 16 times larger** than the number of "final static combinations" under the no-matching assumption—far larger than a naive position-only estimate would suggest.

> **Crucially**, this estimate does **not** count final card combinations—it counts **decision sequences** (i.e., dynamic strategies). Because the simulation accounts for matching rules and the order-dependent nature of insertions (e.g., inserting B[0] then B[1] can yield a different outcome than the reverse), it captures the true **dynamic combinatorial complexity** of the game.

Consequently, the exhaustive recursive search (`Recursive_StrategyAndScore`) memoizes on `(tuple(A), tuple(sorted(B_remaining)))`, collapsing the ~1360 *decision paths* per hand into ~249 distinct states — which is what makes the search tractable at (6, 3). But this state count is **exponential in |B|** (~7^|B|, see §Search Cost), because each match rewrites A into a new concrete list and the cache hit rate erodes as A's content diversifies. A single "matching" operation fundamentally alters **A**, coupling every decision to all subsequent ones (a long-range dependency reminiscent of TSP). Exact search is cheap at (6, 3) (~1 ms) only because |B| is small; each extra B card multiplies the cost several-fold, so the crossover to painful is reached within a few cards — which is the gap the surrogate model is meant to probe.

### NP-completeness Proof for the Exact-Score Decision Variant

We prove that the exact-score decision variant `CARD_GAME_DEC_EQ` — "does a strategy exist whose total score exactly equals K?" — is NP-complete, via a Karp reduction from **Subset Sum** (a classic NP-complete problem, restricted to distinct positive integers).

#### Reduction

Given a Subset Sum instance $(S, T)$, choose an integer $X > \text{sum}(S)$ (representable in $O(\log(\text{sum}(S)))$ bits) and construct:

$$A = [X], \qquad B = [X] + S, \qquad K = 2X + T$$

This construction is clearly polynomial-time.

#### Correctness

**(⇒)** If some subset $S' \subseteq S$ sums to $T$, play the cards of $S'$ between the two $X$'s, yielding a match `[X, S', X]` with score $2X + \text{sum}(S') = 2X + T = K$. The remaining cards $S \setminus S'$ are distinct and cannot score, so the total is exactly $K$.

**(⇐)** In this gadget the **only** matchable pair is the two $X$'s. To score $K = 2X + T$, they must match with a subset $S_{\text{mid}} \subseteq S$ sandwiched between them; the score is $2X + \text{sum}(S_{\text{mid}})$, so $\text{sum}(S_{\text{mid}}) = T$ gives the required subset.

Since the reduction is sound in both directions and polynomial-time, and membership in NP holds (any strategy is simulated and verified in polynomial time), **`CARD_GAME_DEC_EQ` is NP-complete**. Note that this concerns the exact-equality variant only; the complexity class of the optimization problem and of the "score ≥ K" decision problem remains an open question.

### Relationship Between Optimization Problem, Decision Problem, and Their Variants

Now we explore the intrinsic connections between three problems:

- **Variant Decision Problem**: As proven above, "Does there exist a strategy such that the total score exactly equals a given value K?" (proven to be NP-complete)

- **Decision Problem**: Directly corresponding to the optimization problem, "Does there exist a strategy such that the total score is at least a given value K?" (∃ strategy_score ≥ K)

- **Optimization Problem**: The core problem studied in the project, "Maximize the total game score."

These three have tight computational complexity connections:

1. We proved that the "score = K" variant decision problem (`CARD_GAME_DEC_EQ`) is NP-complete. This reveals the inherent computational difficulty of the game rules—even precisely achieving a specific score is theoretically challenging.

2. This does **not** directly imply anything about the "score ≥ K" decision problem or the optimization problem. $L_{=K}$ and $L_{\geq K}$ are two **distinct decision languages** that can produce **different answers on the same input** $(A, B, K)$: if the set of achievable scores is $\{0, 5, 10\}$ and $K = 3$, then $L_{\geq K}$ answers YES (since $10 \geq 3$) while $L_{=K}$ answers NO. Therefore, the NP-completeness of the "score = K" variant leaves the complexity class of the "score ≥ K" decision problem, and hence of the optimization problem, **open**. The only bridge established so far is the Turing equivalence between these last two problems (Conclusion iii below).

### Equivalence of Optimization Problem and Its Decision Problem (Turing Equivalence)

The "score maximization" optimization problem and its directly corresponding "∃ strategy_score ≥ K?" decision problem are Turing equivalent in polynomial time. This means that if we have an "oracle" that can solve either problem, we can solve the other in polynomial time.

- **(Optimization ⇒ Decision):** If we can solve the optimization problem, we obtain the maximum score max_score.
  
  Compare max_score with K:
  
  - If max_score ≥ K, then since max_score is a strategy_score, there exists a strategy with strategy_score ≥ K, so the decision result is true.
  
  - If max_score < K, then ∀strategy_score ≤ max_score < K, yielding ∀strategy_score < K, so the decision result is false.
  
  Thus we can answer (∃ strategy_score ≥ K?) in constant time.

- **(Decision ⇒ Optimization):** If we can solve the "score ≥ K?" decision problem, we can perform binary search over all possible score ranges with time complexity O(log n), and after logarithmic oracle calls, precisely find max_score.

***Conclusion iii: From a computational difficulty perspective, these two problems are equivalent. Proving the NP-hardness of the "score ≥ K" decision problem is equivalent to proving the NP-hardness of the original optimization problem.***

The exact-score decision variant `CARD_GAME_DEC_EQ` is NP-complete, which already illustrates the theoretical difficulty of precisely achieving a target score. In contrast, whether the optimization problem (and its "score ≥ K" decision version) is NP-hard remains an **open question**. At the chosen scale, memoized exhaustive search is cheap (~249 states, ~1 ms) — but only because |B| is small; the state count is exponential in |B| (§Search Cost), so the NP-completeness and the measured exponential growth together are the real context for why a surrogate is worth studying. The approach below is a feasibility study: it probes whether a learned model can replace the search in a regime where the truth is still affordable, as a step toward scales where it is not.

### Discussion on Algorithm Optimization / Proposal of Surrogate Modeling

**Top-Down: Memoization:**
The combinatorial explosion of the decision space leads to an extremely large search space. We have already demonstrated that even for a small-scale instance with `length(A) = 6` and `length(B) = 3`, the decision space (measured as the number of decision paths, ~1360 per hand) remains enormous. However, this does **not** imply that caching is ineffective: the number of decision paths and the number of distinct search states are two different quantities. The recursive search is therefore memoized on the key `(tuple(A), tuple(sorted(B)))`, which collapses many insertion orders that converge to the same state. Memoization is the top-down implementation of dynamic programming—it caches each computed state on demand and reuses it the next time the same state is reached. Experimental validation (10⁴ random instances) shows the score distribution and the returned optimal strategies are **identical** to the non-memoized version, while the number of visited states drops to ~249 per hand at (6,3) (a ~5× reduction from the ~1360 decision paths). The gain grows with the length of B — but, as measured in §Search Cost, the *state count itself* grows exponentially (~7^|B|), so memoization delays but does not defeat the combinatorial explosion.

**Why Not Bottom-Up: Tabulation:**
The state after a sequence of insertions is `(A, B_remaining)`; overlapping subproblems do exist (as the memoization gains above confirm), so dynamic programming is applicable. The question is only which implementation direction. An explicit bottom-up DP table (tabulation) is impractical here: the state is a concrete list `A` with `B`'s remaining cards, whose space is huge and lacks a natural enumeration order, so a full bottom-up pass would have to fill an astronomically large table—most of it corresponding to states no real input ever reaches. The recursive search therefore adopts the top-down direction instead, which explores only the reachable states and pays nothing for the unreachable ones.

**Pruning / Heuristic Methods:**  
Based on our understanding of the matching rules employed in `simulate_insertion_tool`, heuristic methods can in principle be leveraged to prune recursive branches at certain scales. However, hand-crafted heuristics risk encoding biases that conflict with learning a general surrogate, so this line was not pursued; the memoized exhaustive search above is sufficient at the tractable scale and serves as the ground-truth generator for the surrogate model.

***Surrogate Modeling:***  
During this process, the `Recursive_StrategyAndScore` algorithm generates output data, which is then used as a training set to train an AI model. Once trained, the AI model learns the behavioral patterns of the original algorithm and can, within an acceptable margin of error, predict the algorithm’s output for new inputs—without actually executing the original (computationally expensive) algorithm. This surrogate modeling approach is the central focus of this discussion.


# Part II: AI Technical Details

## Software and Hardware Specifications

**Hardware:**

- CPU: AMD Ryzen 9 8945HX (16 Cores, 32 Threads)  
- GPU: NVIDIA GeForce RTX 5060 Laptop (8 GB VRAM)  
- RAM: 32 GB  

**Software:**

- Operating System (OS): Windows 11  
- Version Control: Git  
- Environment Management: uv  
- Python Version: 3.13.14  

> **Note:** For the problem scale addressed in this work, the 8 GB of GPU memory is not a bottleneck. Although it did influence my choices regarding model hyperparameter configuration, the available hardware is sufficient for the models discussed in this paper.


## Model Selection

I selected the **Transformer** as the surrogate model to explore this problem.

The **Transformer** was chosen because of the interdependent nature of the decisions. In this problem, the three-card playing strategy involves sequential actions where each play dynamically modifies list A, thereby influencing subsequent decisions. The Transformer’s self-attention mechanism can effectively capture long-range dependencies and interactions between any two elements in the sequence—for example, how the first insertion affects the second and third strategic choices. This capability is crucial for deriving a high-scoring playing strategy.

Additionally, there is a practical hardware consideration: Transformer inference and training are GPU-intensive, whereas Genetic Algorithms are primarily CPU-intensive. By integrating both approaches, we can achieve hardware-level parallelism—leveraging both the CPU and GPU simultaneously during offline computation to maximize hardware utilization.

I used a recursive exhaustive search algorithm to generate a training dataset, which was then used to train the Transformer model. The trained Transformer serves as the surrogate model.

## 1. Training Data Acquisition and Preprocessing

I experimented with datasets of various sizes. 

For the Transformer, larger datasets generally lead to better model performance. Due to constraints on training time and hardware resources, the model is trained on **2 million samples**.

The **Transformer model** directly leverages the full training data: it learns from the triplets **(A, B, best_moves)**. By observing a large number of such examples, the Transformer attempts to learn the underlying mapping  
$$
(A, B) \longmapsto \text{best\_moves}.
$$
It does **not perform any explicit enumeration or search**. Instead, it approximates the optimal strategy implicitly through pattern recognition. It is possible that the learned mapping effectively replicates the behavior of the original exhaustive recursive algorithm—or perhaps discovers an equally effective but more efficient implicit strategy. However, due to the complexity and opacity of deep neural networks, it is difficult to determine exactly what computation the model has internalized. 

Dataset generation function:

```python
generate_training_data(num_samples=10000)  
```
(implementation available at [source code](https://github.com/tcita/card-game-ai/blob/master/AI_algorithm/Get_trainingset.py#L15))

> **Tie-breaking bias — the generator is not tie-aware.**  
> `recursive_StrategyAndScore` returns a *single* `best_moves` per `(A, B)`, even
> though most hands admit several strategies that all reach the same `max_score`
> (ties). The recursion resolves ties deterministically (strict `>` comparison
> combined with its internal iteration order), so the emitted label is **one
> arbitrary member of the tied-optimal set**, not "the unique optimum". Empirically
> this skews the label distribution badly: the order `(2,1,0)` never appears, while
> `(1,2,0)` / `(0,1,2)` / `(0,2,1)` cover roughly 90% of samples. Consequences:
>
> - **The label is not tie-aware**: an equally-optimal strategy that differs from the
>   emitted `best_moves` would be marked wrong by an exact-match evaluator. Any
>   evaluation must therefore compute the true `max_score` by brute force and compare
>   by *score equality* (tie-aware accuracy), not by label matching.
> - **It biases what the model learns**: a model trained on this data picks up the
>   tie-break pattern instead of the true set of optimal strategies, which surfaces as
>   the order sensitivity that canonicalization was designed to eliminate (see
>   **Canonicalization** under Feature Engineering).
> - **Training must be made permutation-aware**: canonicalizing `B` to a single
>   deterministic order (`canonicalize_b=True`, see **Canonicalization** under
>   Feature Engineering) collapses every tied-optimal order to the same canonical
>   input. The cost is a higher, unavoidable cross-entropy floor (≈ the log of the
>   average tied-set size, ~3.4 for this problem), so total loss can no longer be
>   used as the success metric — score-based, tie-aware evaluation is the criterion
>   that matters. (An earlier random-permutation augmentation, `permute_b`, was
>   tried and found ineffective — random permutations expose the model to many
>   orders but do not collapse them to one, so order sensitivity persisted.)

Here is a key point:

The length of `best_moves` is not always 3. This occurs when, after playing two cards from hand B, the remaining card cannot form any scoring combination with hand A—i.e., no further points can be earned regardless of how the remaining card is played. In such cases, `recursive_StrategyAndScore` does not include that move in the strategy. Upon inspecting the generated `best_moves`, we found that approximately 10% of the samples exhibit this behavior (i.e., have fewer than 3 moves).

***We choose padding.*** These samples still carry genuine scoring signal in their first two moves — they have `max_score > 0`; only the final card is unmatchable. Skipping them would discard that signal wholesale; padding appends a placeholder third move whose real semantics is "no valid placement," preserving the sample while marking the inert step.

Since A and B are randomly generated using the `deal_cards_tool`, the dataset needs to be deduplicated via Python's `set`, followed by format inspection and exception handling ([source code](https://github.com/tcita/card-game-ai/blob/master/AI_algorithm/json/dedpu.py#L4)).

Finally, we obtain the training dataset, `data_uniform_tie_2m.jsonl`, containing the generated samples. Here is an example sample:

```json
{
    "A": [10, 3, 4, 2, 12, 9],
    "B": [3, 8, 4],
    "max_score": 55,
    "best_moves": [[0, 0], [1, 1], [2, 5]]
}
```

The dataset is generated by [`Get_trainingset.py`](https://github.com/tcita/card-game-ai/blob/master/AI_algorithm/Get_trainingset.py): fully uniform dealing, recursive truth, filtering of `max_score == 0` hands, streaming JSONL output. The `pos_ties` (all tied-optimal position tuples) are precomputed separately by `prep_tie_pos.py` for the `pos_cls` training target.

## 2. Implementation of the Transformer Model Algorithm

I employed a standard Transformer model. During training, the inputs are **A**, **B**, and $best\_moves$ as the supervised target (the order head learns the play sequence, the position head learns the insertion indices). During inference, only **A** and **B** are needed; the model outputs the predicted strategy directly.

Initially, I attempted a more streamlined implementation of this Transformer training, but encountered issues such as slow convergence, gradient explosion, and the inability to flexibly terminate training manually. Consequently, in addition to early stopping and gradient clipping, I incorporated learning rate warm-up, cosine annealing, and graceful shutdown with signal handling to accelerate training without compromising performance.

> *: Graceful shutdown proved especially helpful during the initial exploration phase for roughly estimating the training parameter ranges. For instance, once the loss became sufficiently small, I could manually stop training—continuing would not only waste time but also risk gradient explosion. At that point, obtaining a reasonably good temporary model allowed further analysis to infer better parameter ranges. Although once the optimal training parameters were largely determined, manual interruption became unnecessary and graceful shutdown lost its utility.*

### Key Functions

Source: [`AI_algorithm/Trans.py`](https://github.com/tcita/card-game-ai/blob/master/AI_algorithm/Trans.py).

The model and its data pipeline are conventional; only the design choices specific to this task are called out below.

**Two-head output.** `TransformerMovePredictor` produces two predictions per hand: the **order** in which to play the three B cards, and the **position** in A to insert each. The order head predicts, step by step, which B element to play next (3-way cross-entropy per step, decoded into a permutation); the position head is either an `MSELoss` over insertion indices (regression) or a 9-way classification head with an illegal-position mask (`pos_cls=True`, the current setting — regression was prone to rounding onto illegal integer positions).

**Inference fast-path.** `Transformer_predict` short-circuits the trivially zero-score hands - when $A \cap B = \emptyset$ and **B** has no duplicates, no match can ever form, so any strategy scores 0 and a default move is returned without running the model. (Such hands are already filtered from training data; the guard exists for inference on raw deals.)

**Duplicate-count asymmetry.** Because a match removes *both* endpoints of the matched interval, the number of duplicate copies in **B** matters asymmetrically. When $A \cap B = \emptyset$: two copies of value $x$ (plus a third card $y$) can still reach the full $\text{sum}(A)+\text{sum}(B)$ by sandwiching $y$ between the two $x$'s so the bracket removes $[x, A, y, x]$; but three copies of $x$ can form only one pair, wasting the third, capping the score at $\text{sum}(A)+\text{sum}(B)-x$. This is a property of the matching rule itself (no special handling is applied); it only motivates the fast-path's exact "no duplicates" guard rather than a weaker check.

### Feature Engineering 

Features for Sequence A (Target Sequence)

```
For each element a (number) in A:
[
  Ratio of a to the sum of all elements in A,
  Whether it is an extreme value (min/max),
  Standardized value of a (z-score),
  Relative position of a in A,
  Min-max scaled value of a,
  Ratio of a to 13 (deck maximum)
]
```

**Standardized Value**: Reflects the difference between the value of **a** and the mean of **A**

**Relative Position**: The index of **a** in **A** divided by the length of **A**, i.e., $i / |A|$, reflecting where in **A** the element sits

**Min-max Scaled Value**: $(a - \min A)/(\max A - \min A) \in [0,1]$, the position of **a** within **A**'s value range

**Ratio to 13**: $a/13$, the card value normalized by the deck maximum (K=13); this value-identity column is what lets the model share one positional encoding across all B elements (see Canonicalization below)

Features for Sequence B (Insertion Sequence)

For each element **b** in B:
```
[
  Ratio of b to the sum of all elements in B,
  Whether b exists in A (intersection),
  Relative position of b in A (if no intersection, -0.1),
  Ratio of duplicate elements in B to all B elements,
  Whether it is an extreme value (min/max),
  Ratio of b to 13 (deck maximum)
]
```

Output Results

After training, a `.pth` file is generated containing the trained weights of the `TransformerMovePredictor` model, which can be used for subsequent strategy prediction.

Here, features are computed only once for the initial A and B. This is a **one-shot prediction**.

---

### Canonicalization: Making the Model Permutation-Invariant

The optimal score for a hand is independent of the order of **B** — any permutation of **B** admits the same maximum. A naive Transformer violates this: positional encoding and self-attention both make the output depend on input order, so the same hand presented under different **B** permutations yields different predictions. Two design choices resolve this.

**Why not modify the architecture (set-based pooling).** The first idea was to treat **B** as an unordered set — strip **B**'s positional encoding and aggregate with a permutation-invariant pooling function, à la Set Transformer. This *did* achieve permutation invariance, but at a clear cost in accuracy. The task is not pure set processing: the final decision — which **B** element to insert at which position in **A** — is a relational reasoning problem that depends on $B_i$ vs $A_j$ and $B_i$ vs the *ordered* structure of **A**. Premature set-level abstraction collapses the per-element detail that precise placement needs. Both extremes — fully ordered and fully set-based — are wrong here.

**Canonicalize the input instead.** Rather than fight the architecture, the model keeps its standard ordered Transformer (positional encoding intact, **A** processed in order) but is forced to see **B** in a single canonical order regardless of how it was dealt. At inference, $\sigma = \mathrm{argsort}(B)$ (stable ascending sort) is applied: **B** is reordered to $B_\text{in} = [B[\sigma_k]]$, the model predicts an order relative to $B_\text{in}$, and the output indices are mapped back via $\sigma$ to the caller's original **B** indexing. The same canonicalization is applied during training (`canonicalize_b=True`), so every **B** permutation reduces to the same canonical input. The model is permutation-invariant *by construction* — not because it learned to ignore order, but because it never sees a non-canonical order. (This is distinct from, and mutually exclusive with, the earlier `permute_b` random-permutation augmentation, which was tried and found ineffective — random permutations expose the model to many orders but do not collapse them to one, so order sensitivity persisted.)

The value-identity column ($b/13$) above is what makes this work with a *shared* positional encoding for **B**: since every **B** row carries its raw value, the model can distinguish elements even when they share one position. This is the "middle ground" the set-pool failure pointed to — keep the ordered machinery, but collapse **B**'s order freedom at the input boundary.

---

### Training

Training is driven by `train_model` in [`AI_algorithm/Trans.py`](https://github.com/tcita/card-game-ai/blob/master/AI_algorithm/Trans.py): AdamW + linear warmup + cosine annealing, gradient clipping, early stopping on a patience window, and graceful Ctrl+C shutdown that checkpoints state. The total loss is the order cross-entropy plus the position loss (MSE or, with `pos_cls`, soft-target cross-entropy over the tied position set). Under canonicalization the loss has a higher unavoidable floor (~the log of the average tied-set size), so total loss is not the success metric - tie-aware score evaluation (§5) is.

Current configuration: 2M samples, batch 2048, lr_max 3e-4, warmup 5, patience 12, d_model 512 / 6 layers / ff 2048, 6-dim features, canonicalize + pos_cls. Early stopping typically triggers around epoch 20.

## 3. Evaluation Process Introduction

The model is evaluated against exhaustive ground truth under a **fair protocol**, implemented in [`compare_en_metrics.py`](https://github.com/tcita/card-game-ai/blob/master/AI_algorithm/tool/compare_en_metrics.py). The protocol is designed so that the evaluation distribution matches the real game rules and the success criterion reflects true optimality, not label-matching.

### Fair protocol

- **Test hands**: generated fresh each round by `deal_cards_tool()` (fully uniform dealing, no constraint forcing B into A). Hands with `max_score == 0` (A∩B = ∅ and B has no duplicates) are filtered out, consistent with training — they have no optimal strategy and would inject label noise.
- **Ground truth**: for each hand, `recursive_StrategyAndScore()` computes the true `max_score` by exhaustive recursive search. This is recomputed at evaluation time, **not** read from training labels — so the evaluation is not biased by the generator's tie-breaking.
- **Model output → score**: the model returns only a strategy (`move`), never a score. The achieved score is computed by actually simulating the moves via `strategy_TrueScore(A, B, move)`. Since a simulation can only score ≤ the optimal, the bias (truth − achieved) is always ≥ 0.
- **Tie-aware accuracy**: a hand is counted as correct when the achieved score **equals** `max_score`, not when the predicted move matches the training label. Most hands admit several tied-optimal strategies (§1); an exact-match criterion would wrongly penalize equally-optimal alternatives.

### Metrics

Descriptive statistics (mean/median/std/min/max), MSE vs `max_score`, bias analysis, and a paired t-test with Cohen's d are computed over the achieved-score vs true-score lists — Tables 1–3 in §5. Crucially, these single-shot metrics **cannot detect order sensitivity**: a model can score well on average yet give different predictions for permutations of the same hand. A fourth table (Table 4) exhausts all value-distinct permutations of B per hand and measures whether each reaches `max_score` — this is the metric that distinguishes a model that learned the strategy from one that memorized the generator's distribution (single-shot tables can score a memorized-distribution model as optimal, since the test hands are drawn from the same distribution it memorized).
## 4. Dataset Preprocessing

We pad `best_moves` shorter than 3 to length 3 (see the decision in §1): the missing move indices are filled with placeholder `[i, 0]` entries. The generator ([`Get_trainingset.py`](https://github.com/tcita/card-game-ai/blob/master/AI_algorithm/Get_trainingset.py)) does fully uniform dealing, computes the recursive `max_score`, filters out `max_score == 0` hands, and streams the padded samples to JSONL.

Since the (A, B) space is large relative to the sample count, duplicate instances across random samples are rare (sub-percent); the dataset is deduplicated via Python's `set` ([`dedpu.py`](https://github.com/tcita/card-game-ai/blob/master/AI_algorithm/json/dedpu.py)) before training. Note that this instance-level duplication rate — the same `(A, B)` occurring across independent random samples — is a different quantity from the memoization hit rate *within* a single recursive search; the two should not be conflated.

## 5. Algorithm Performance Comparison

**Test Configuration:** under the fair protocol (uniform dealing via `deal_cards_tool` + recursive ground-truth `max_score`), tie-aware score equality.
**Comparison Objects:** Transformer vs Ground Truth

### Table 1: Performance Metrics

| Metric                  | Transformer | Ground Truth |
|--------------------------|-------------|--------------|
| **Average Score**       | 58.71       | 59.41        |
| **Median Score**        | 59.00       | 59.00        |
| **Score Std Dev**       | 11.76       | 11.27        |
| **Minimum Score**       | 2           | 23           |
| **Maximum Score**       | 96          | 96           |
| **Runtime (seconds)**   | 80.71       | -            |
| **MSE**                 | 14.24       | -            |

### Table 2: Bias Analysis (Ground Truth - Predicted Value)

| Metric                     | Transformer |
|---------------------------|-------------|
| **Mean Bias**              | -0.70       |
| **Median Bias**            | 0.00        |
| **Std Dev Bias**           | 3.71        |
| **Minimum Score Bias**     | -53         |
| **Maximum Score Bias**     | 0           |

### Table 3: Statistical Tests and Effect Size Analysis

| Metric                     | Transformer |
|---------------------------|-------------|
| **t-statistic**            | -26.784     |
| **p-value**                | 2.679e-155  |
| **Statistical Significance**| Significant (p < 0.05) |
| **Cohen's d**              | -0.189      |
| **Effect Size**            | Very Small  |

*All biases are calculated as corresponding ground truth data minus corresponding predicted value data.

### Table 4: Permutation Invariance

A single-shot score (Tables 1–3) cannot detect order sensitivity — a model can score well on average yet still give different predictions for permutations of the same hand. This table exhausts all value-distinct permutations of **B** per hand and measures whether each reaches the optimal `max_score` (generated by `compare_en_metrics.py`).

| Metric | Transformer | Ground Truth |
|------------------------|-------------|--------------|
| **All-permutations optimal (ratio)** | _pending_ | 1.000 |
| **Optimal permutations (ratio)** | _pending_ | 1.000 |

The Transformer column is expected to reach ~1.000 by construction under canonicalization (see **Canonicalization** under Feature Engineering); deviations would indicate a canonicalization bug rather than a learned limitation.

---

## 6. Comprehensive Performance Analysis

From the experimental data, the **Transformer** aligns well with the ground-truth maximum score across the key metrics, particularly in prediction accuracy and bias control.

### Prediction Accuracy and Error

- **Mean Squared Error (MSE)**: Transformer's MSE is **14.24**, indicating that its predictions are close to ground truth with high accuracy.
- **Bias analysis** supports this: Transformer's mean bias is only **-0.70**, and its median bias is **0.00**, indicating that the distribution center of its predictions is aligned with ground truth.

### Computational Efficiency

- The Transformer's average runtime is **80.71 seconds** for the evaluated batch.

### Statistical Significance and Effect Size

- Cohen's d is **-0.189**, a very small effect size, indicating only a minor deviation between predictions and ground truth.

### Extreme Value Handling

- In predicting **minimum scores**, the Transformer shows some deviation, with a minimum-score bias reaching **-53**. This may indicate that the Transformer still needs improvement in extreme value prediction. However, it has **0 bias** for maximum score predictions, suggesting strong performance in the high-score range.

## 7. Overall Conclusion

The Transformer's prediction results align well with ground truth across all core metrics with small errors, making it a sound surrogate for the exhaustive search.

**Common weakness:** The Transformer has suboptimal extreme-value predictions. I believe this is due to the proportion of extreme value points at the distribution edges in the training set, and it's possible that certain score ranges with high bias encountered out-of-distribution samples.

---

# Part III: Server Development and Game Architecture

In the game's PVE scenario, the strategy is real-time, and even with a lower-performance serial implementation, the AI's computation time per request is short enough (63/20000=0.00315s=3.15ms). Therefore, we use the Transformer model directly, as it is suitable for building our game's local server.

The server will exchange data with the Unity game (client). The client sends A and B, the server makes predictions based on the received A and B, returns the strategy (best_move), and then returns the prediction results to the client for automated computer player operations.

The web framework used here is Flask.

Code implementation can be found at: [source code](https://github.com/tcita/card-game-ai/blob/master/AI_algorithm/server.py)

Then Docker is used to containerize the server. This packages it with its runtime environment, allowing it to run independently of the original development environment. After testing, the packaged server runs normally.



## Unity Project Architecture

### Server Containerization

The server ships as a Docker image for portability. The `Dockerfile`,
`requirements.txt`, and `.dockerignore` are committed in the repo root;
the image builds a CPU-only PyTorch server (non-root user, port 5000).

**Build the image (development machine):**
```
docker build -t gameserver:1.0 .
```

For air-gapped deployment (e.g. WSL2 without a registry), transfer the
image as a tar:
```
docker save -o gameserver_v1.tar gameserver:1.0   # export
docker load -i gameserver_v1.tar                  # import on target
```

**Run:**
```
docker run -p 5000:5000 --name gameserver gameserver:1.0   # first start
docker start gameserver                                    # subsequent
```

### Unity Frontend Architecture

Unity's programming paradigm differs significantly from general software development. Unity's C# script code is deeply coupled with Unity's own components. To fully understand the functionality of a piece of code, one must first have a certain understanding of the Unity engine itself.

I developed based on the Unity community framework, where the key points at the code level are: understanding the logic and complex inheritance relationships of the framework APIs, and how to use various APIs combined with Unity components for programming to achieve the desired functionality. This is difficult to describe in words and somewhat disconnected from the main theme of this document. Therefore, I present C4 model diagrams of the Unity architecture I designed and implemented to explain this Unity client, focusing our attention on the software architecture:

Using draw.io to create C4 model drafts, then writing DSL scripts and rendering them as SVG format images:

### C4 Model Architecture Diagrams

<style>
  /* This is CSS styling that tells the PDF renderer how to handle images */
  img {
    page-break-inside: avoid; /* Core rule: prohibit page breaks inside images */
    max-width: 100%;          /* Ensure images don't exceed page width */
    display: block;           /* Make images block-level elements for easier margin setting */
    margin-top: 20px;         /* Leave some space above the image */
    margin-bottom: 20px;      /* Leave some space below the image */
    margin-left: auto;        /* Together with the next line, center the image horizontally */
    margin-right: auto;
  }
</style>

<img src="SystemContext.svg" alt="Context Diagram">

#### Context Diagram

<img src="Containers.svg" alt="Container Diagram">

#### Container Diagram

<img src="ComponentDiagram.svg" alt="Component Diagram">

#### Component Diagram

Here are some examples of design patterns used in this Unity client:

**Singleton Pattern **
Objects of classes responsible for module functionality (such as TurnsManager, CardManager, etc.) have one and only one global instance, avoiding duplicate resource initialization.

**Adapter Pattern **
Inside the client, the computer's action strategy is an array, but the action strategy obtained after requesting the server is a JSON format object. Here, ServerManager is needed to parse the JSON object for adaptation.

**Observer Pattern **
At the beginning and end of a turn, or after a scoring situation occurs (called a "match" in our project), a publish-subscribe mechanism is used to publish state change signals, notifying all observers subscribed to the event to perform corresponding logical behaviors.

**Prototype Pattern **
In the game, there exists a visual, reusable card prefab component that defines the most basic framework of a card (model, material, scripts, collision box, etc.). Each card in the card game scene is efficiently cloned based on this prefab component and then customized. This prefab is the prototype object for all cards (The Prototype).

**State Pattern **
In the game scene, the operational logic of cards needs to change according to different states.

For example:
- Whether it is the player's hand card (the player cannot move the computer's hand cards)
- Whether it is in the discard pile (cards in the discard pile cannot be operated on anymore)

### Game Demo Demonstration

![Game Demo 1](1.png)

enter `docker start gameserver` in the Debian terminal running on WSL2 to start the server.

***
![Game Demo 2](2.png)

Starting the game in Unity project's development interface, the cards in the middle of the screen are the cards on the field, a total of 6 cards (A in the card game optimal strategy problem).
The 3 cards below are the player's hand cards (B in the card game optimal strategy problem).
(
The text in the transparent dialog box above is randomly generated greetings I called using the Qwen API online. I set several initial personalities:
{
      "Absent-minded", "Graceful", "Impatient", "Emotionally fragile",
      "Pessimistic", "Gentle", "Competitive", "Vain", "Shy", "Nervous"
      ,"relaxed","anxious"
}
One is randomly selected locally (the reason for using local randomization rather than letting the LLM randomize is that, through my testing, before this document was completed, Qwen had a tendency to favor positive personality choices), used as one of the Prompts, combined with other prompts to have the LLM generate a sentence to greet the player. This time the randomly selected personality was Pessimistic.

![Game Demo 3](3.png)

First is the player's turn. I played 3 cards. Note that the first two cards did not cause a match, but the last card's value is the same as the first card on the field, both are 2, so it matches all cards and scores.

The player's score will be updated to the sum of all card values.
>The values of J, Q, K are considered as 11, 12, 13
***
![Game Demo 4](4.png)

The player's score is updated to 52, the player ends their turn, entering the computer's turn.
The computer's hand is initialized to [K,J,3] (or [13,3,11]), the cards on the field are initialized to [2,5,7,4,K,8] (or [2,5,7,4,13,8])
>Here the computer's hand card sorting method [K,J,3] is based on the order in which the computer received the cards

The computer inserts K from its hand to the front of the cards on the field. It matches and scores, and is eliminated. The cards on the field become [8], the computer scores 44.
***
![Game Demo 5](5.png)
It can no longer score, but the computer follows the strategy to insert the card at the front of the remaining cards on the field.
***
![Game Demo 6](6.png)
Opening the server log, we can observe that the computer's actual card-playing strategy is consistent with the data sent and received by the server (the output above the highlighted part of the log is the fixed communication check when the server is initialized).



# Part IV: Appendix, Author's Self-Reflection (Q&A), and Other Supplementary Materials

## Appendix:

**Special Tree Structure :**

When thinking about optimization methods, I tried using a tree to intuitively represent this problem to obtain a better algorithm. During this process, I discovered such a tree structure:

A tree of depth k, with root node value 0, all leaves at the k-th level. The value of each non-root node is a positive integer between 1 and n. For any path from root to leaf, node values are strictly increasing. This tree contains and only contains all paths satisfying the above conditions. The question is: how many leaf nodes does this tree have?

Each path from root node to leaf needs to have a number, which is equivalent to P(n, k). The condition of being strictly increasing strictly stipulates that after the numbers are determined, there is one and only one order on the path, which cannot be permuted, so the result is P(n, k)/k!, which is C(n, k). Moreover, each path intuitively shows every case of the combination number.

Consider the multiset problem discussed in algorithm analysis: from the set composed of {A,A,A,A,A,A,B,B,B}, elements are taken out without replacement and all placed in a one-dimensional array. How many different arrays of length 9 can be formed? The solution to this problem is C(9,3)*C(6,6).

For convenient demonstration, we reduce the scale to observe. Assume the multiset is {A,A,A,B,B}.

This corresponds to k=3, n=5. After assigning sequence numbers [1~5] to these elements,

A tree can be generated:
![Tree Structure Diagram](tree1.png)

For each path:
Connect an ascending linked list composed of the remaining unselected (n-k) elements to the leaf node (ascending can be extended to any bijection rule).

According to C(n, k) = C(n, n-k), each root-to-leaf path (ignoring the root value 0) corresponds to a non-repeating array possibility, and the array set composed of values on each path corresponds one-to-one with each array in the problem.

Based on the tree's rules, the above diagram can be extended to:
![Tree Structure Diagram](tree2.png)

Of course, there is still a certain difference between the current tree structure and the card insertion score maximization problem we are studying. It also includes adding "card values" (1~13) to nodes, distinguishing "type values" of A and B, then adding matching rule operations (after considering matching rules it becomes very complex, requiring the design of many operation functions for this tree; to achieve these goals, the tree structure may need to undergo huge changes), etc. However, due to space limitations, we will not discuss further.

Observing this tree in another way, and because the root of this tree has n-k+1 child nodes
(because the path length from root to leaf needs to be k, and the numbers on nodes ≤n, so the child node values of the tree must be ≤n-k+1, otherwise a path of length k cannot be formed)

Consider each child node of the root:

When the value is 1, the nodes on the path from it to the leaf still have (n-1) choices, and (k-1) more need to be selected, so there are C(n-1,k-1) combinations, meaning this node is the ancestor node of C(n-1,k-1) nodes.
When the value is 2, the nodes on the path from it to the leaf still have (n-2) choices, and (k-2) more need to be selected, so there are C(n-2,k-1) combinations, ......

Child node with value (n-k+1): Still need to select (k-1) numbers from {n-k+2,...,n}, there are C(k-1,k-1)=1 path.

$$
\binom{n-1}{k-1} + \binom{n-2}{k-1} + \dots + \binom{n-k+1}{k-1}
$$
Or
$$
\sum_{i=1}^{n-k+1} \binom{n-i}{k-1}
$$

And this sum equals the total number of leaves, so

$$
\sum_{i=1}^{n-k+1} \binom{n-i}{k-1} = \binom{n}{k}
$$

This is the hockey-stick identity (can be proven by continuously recursively expanding the last term based on Pascal's triangle relationship (n k) = (n-1 k) + (n-1 k-1)). This tree cleverly connects data structures and combinatorial problems.



## Author's Q&A 

**Q: Since the special case discussed in this paper can be completely solved by exhaustive search, why use AI?**

**A:** At this scale, memoized exhaustive search is in fact cheap — the recursive search visits ~249 states per hand, runs in ~1 ms. But it is cheap only because |B| is small: the state count is **exponential in |B|** (~7^|B|, see §Search Cost). So this is not a performance optimization: at (|A|=6, |B|=3) you simply do not need the AI. The work is a **feasibility study of surrogate modeling** — taking a small special case where ground truth is cheap and exact, and asking whether a learned model can replace the search. It does not claim to have produced something broadly useful; it is a small, self-contained test of one workflow.

**Q: Why is the scale of the special case so small?**

**A:** Precisely so that exhaustive search can generate accurate ground truth and verify the surrogate against it. The scale is large enough to expose the real difficulties of the task (permutation invariance, tie-aware labels, position legality), yet small enough that the truth is cheap. The workflow — truth generation, tie-aware training, fair-protocol evaluation — is the transferable part; the specific conclusions are tied to this scale.

**Q: What directions are there for further research?**

**A:** The honest answer is that this is a small first step and the ceiling is unknown. Two observations stand out:

- The combinatorial explosion lives in the *decision paths* (~1360), which memoization collapses to *states* (~249 at |B|=3). But the state count itself grows exponentially (~7^|B|, §Search Cost) — memoization delays the explosion, it does not remove it. The crossover where exact search becomes painful is reached within a few extra B cards.
- Everything here is supervised, bounded by training sets from exhaustive search and by hand-defined features. If the surrogate approach is to scale beyond where ground truth is cheap, it would likely need reinforcement learning (self-play / planning without an exact teacher) rather than more of the same supervised recipe.

This is my project's source code link: [**...**](https://github.com/tcita/card-game-ai/)

Because the Unity version control system is an invitation-only private system, I cannot directly make it public for everyone to access my Unity client project source files. Its architecture and demo screenshots have been described in detail in the main body of the text.



