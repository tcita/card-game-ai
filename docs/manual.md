# An Exploration Sparked by a Card Game: From Problem Modeling to an AI Surrogate Model (A Personal Exploration)




## Overview

From an engineering perspective, I designed and implemented a turn-based *P v E* card game using the Unity engine. The game features simple rules yet requires both luck and strategic decision-making. The computer opponent’s strategy is powered by a locally deployed server running a trained Transformer model.

Theoretically, I abstracted the game mechanics into a subsequence selection and score maximization problem governed by specific rules. Through in-depth analysis, I found that the decision space grows combinatorically with the number of moves. At the chosen scale (|A|=6, |B|=3), memoized exhaustive search is in fact cheap (~1 ms, ~250 distinct states) — but only because |B| is small; the state count is **exponential in |B|** (see §Search Cost). So this is not a performance optimization: at (|A|=6, |B|=3) you simply do not need the AI. Rather, the work is a small, self-contained **feasibility study of surrogate modeling**: using a special case where ground truth is cheap and exact to ask whether a learned model can replace the search, and to develop the surrounding workflow (truth generation, tie-aware training, fair-protocol evaluation). As a byproduct of the complexity analysis, I proved that the exact-score decision variant of the problem (whether a strategy can achieve a total score exactly equal to a given value K) is NP-complete, by reducing the Subset Sum problem to it; the complexity class of the optimization problem itself remains an open question.

The combinatorial explosion lives in the decision paths, which memoization collapses via overlapping subproblems — but that collapse relies on cache hits that degrade as A's content diversifies with larger |B|. The cost is exponential in |B|, so the crossover where exact search becomes painful is reached within a few extra cards; the surrogate is meant to probe that regime.

This document is not a formal academic paper, nor does it claim to present rigorously validated academic contributions. Rather, it functions as a  personal portfolio piece within a carefully designed sandbox environment.

## Project Highlights

- **Design, Implementation, and Analysis of a Surrogate Model** — the central focus of this work: a feasibility study of whether a learned Transformer can replace a memoized exhaustive search, developed end-to-end (truth generation, tie-aware training, fair-protocol evaluation) at a scale where ground truth is affordable.

- **Abstraction and Implementation of Problem Modeling**

- **Algorithmic Analysis** — including a *rigorous* NP-completeness proof (Karp reduction from Subset Sum, for the exact-score decision variant only) and an *empirical* characterization of the search cost as exponential in |B|. The rigor is confined to the proof; the cost bound is measured, not closed-form.

- **Proof of NP-Completeness for the Exact-Score Decision Variant, with Discussion of Its Scope** — explicitly scoped: the result applies to the "score = K" variant only; the complexity class of the optimization problem and its "score ≥ K" decision version is stated as an open question, not silently inherited.

- **Comprehensive AI Model Evaluation Framework** — fair protocol, tie-aware score equality (not label matching), permutation-invariance table, bias analysis, and failure-mode decomposition (order vs position errors).

- **End-to-End System Design and Implementation** — Python/Flask model server, Unity client integration (HTTP protocol fully specified), live gameplay demonstration, with batched Transformer inference as one supporting component.

- **Custom Development and Extension of a Relatively Complex Game Framework** (Unity)

- **An Appendix on a Combinatorial Tree Structure** — a tangent on a tree that generates combinations and yields the hockey-stick identity; noted as distinct from the main insertion-scoring problem and not used by the surrogate method.

>  Note: The specific implementation of the code is available in the [source code of this project](https://github.com/tcita/card-game-ai.git). The dataset itself is not uploaded, but the code used to generate the dataset is included.  

## Document Structure

This document is divided into four main sections:

### 1. Game Rules and Algorithmic Analysis  
This section describes the game rules, their programmatic implementation, and the complexity analysis of the resulting problem, including:  
- **Game Rules and Gameplay Example**  
- **Exhaustive Recursive Algorithm Analysis**  
- **Match Dynamics: Negative Feedback**  
- **Search Cost: Exponential in |B|**  
- **Research on a Specific Instance of the Original Problem** — containing the **NP-Completeness Proof for the Exact-Score Decision Variant** and the **Discussion on Algorithm Optimization / Proposal of an AI Surrogate Model**

### 2. AI Technical Details  
This section covers the surrogate model’s design, training, and evaluation:  
- **Software and Hardware Specifications**  
- **Model Selection**  
- **Training Data Acquisition and Preprocessing**  
- **Implementation of the Transformer Model Algorithm** (incl. feature engineering, canonicalization, and training)  
- **Evaluation Process Introduction**  
- **Dataset Preprocessing** (evaluation-side padding/deduplication)  
- **Evaluation Results**  
- **Overall Conclusion**

### 3. Server Development and Game Architecture  
This section presents the AI model server, the Unity client architecture, and a live gameplay demonstration:  
- **Running the Server**  
- **Unity Frontend Architecture** (incl. C4 model diagrams and design patterns)  
- **Game Demo Demonstration**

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

The total state count is the product of these two factors, both exponential in $|B|$, so the whole is exponential. The measurement below characterizes the empirical magnitude of that product. The per-card multiplier is not a fixed base: with $K=13$ the value alphabet is small, so as $|B|$ grows a larger share of B cards collide with existing values (B-internal repeats or hits on A₀) rather than introducing fresh values, which slows the growth of $|V|$ and lets the per-card ratio fall off toward larger $|B|$. The exact base depends on this value-overlap and on match density, and is not worth fitting to a closed form.

Empirical measurement (`measure_dp_states.py`, |A|=6 fixed, |B| varied, 20 fresh random hands each, memoized `recursive_StrategyAndScore`, cache size = distinct states visited). **The game rules fix |B|=3; the |B|>3 rows are a controlled extrapolation** — same matching rules, same K=13, same A-distinct invariant, but hypothetically dealing more B cards. They quantify *why* a surrogate is worth studying (the cost grows off-scale), not anything the game itself encounters:

| `|B|` | `n = |A|+|B|` | avg states | avg time | ratio to prev |
|:---:|:---:|---:|---:|:---:|
| 1 | 7 | 7 | 0.01 ms | — |
| 2 | 8 | 42 | 0.12 ms | 6.0× |
| 3 | 9 | 249 | 1.04 ms | 5.9× |
| 4 | 10 | 1,759 | 10.8 ms | 7.1× |
| 5 | 11 | 12,600 | 93 ms | 7.2× |
| 6 | 12 | 46,646 | 524 ms | 3.7× |

The state count grows **exponentially in |B|** — each extra card multiplies the cost several-fold across this range. The per-card ratio is not constant: it varies hand-to-hand (the distribution is heavy-tailed, and 20 samples underrepresent the mean) and falls off toward larger $|B|$, partly because the $K=13$ alphabet saturates (above) and partly from that sample variance. At $|B|=3$ this is still small (~250 states, ~1 ms) only because the base has not yet compounded; by $|B|=6$ it is ~47k states and ~0.5 s.

### Decomposing the state count: B-axis vs A-axis

The two factors above can be separated empirically. The decomposer (`measure_dp_states.py --decompose`, which records `(len(A), |B_remaining|)` for every cached state) splits the total state count into the B-axis contribution (analytic, sub-multisets) and the A-axis contribution (empirical, reachable A-lists). Same controlled-extrapolation scope as above (|B|=3 is the game's scale; larger |B| quantifies the off-scale trend):

| `|B|` | total states | B-axis (∏(c_i+1), analytic) | A-axis (reachable lists, empirical) | A/B ratio |
|:---:|---:|---:|---:|---:|
| 2 | 41 | 3.85 | 10.7 | 2.8 |
| 3 | 251 | 7.76 | 32.3 | 4.2 |
| 4 | 1,412 | 14.5 | 97.4 | 6.7 |
| 5 | 11,867 | 28.2 | 420.8 | 14.9 |

The B-axis (sub-multiset count) grows mildly — roughly $2^{|B|}$, as the closed form predicts. The A-axis (reachable A-lists per sub-multiset) grows far faster than the B-axis — several-fold per extra B card — and the A/B ratio climbs steadily. **Content diversity, not the B-multiset count, is the dominant exponential driver** — which is exactly what the mean-field length-only argument missed: it bounded the B-axis and the single-step branching, but the reachable-A-lists factor is the one that explodes.

At |B|=3 (the game's fixed scale), the ~250 states break down by how many B cards remain:

| `|B_rem|` | layer share | dominant A lengths |
|:---:|---|---|
| 3 (root) | 0.4% | len 6 (the initial A) |
| 2 | 7% | len 7 (one unmatched insertion) + scattered matched lengths |
| 1 | 36% | len 8 (two unmatched) + matched lengths 0–6 |
| 0 (leaves) | 57% | lengths 0–7 spread broadly |

The leaf layer (B empty) holds the majority of states — every reachable terminal A is a distinct cache entry. This is the on-scale view; the multi-|B| table above is what shows the exponential trend.

So: **exact search is cheap at the chosen scale because |B| is small, not because the complexity is favorable.** The cost is exponential in |B|, dominated by A's reachable-content diversity, and that is the real motivation for a surrogate — the crossover to painful is reached within a few extra cards.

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



### Instance Space vs Search Cost

The game admits $\binom{9}{3} \cdot P(13,6) \cdot 13^3 \approx 2.3 \times 10^{11}$ possible hands (ignoring matching, this is the count of distinct final static arrangements). This is the size of the *instance space* — how many hands can be dealt — and says nothing about how hard a single hand is to solve. The per-hand difficulty is the search cost analyzed in §Search Cost.

### Memoization

The exhaustive recursive search (`Recursive_StrategyAndScore`) memoizes on the key `(tuple(A), tuple(sorted(B_remaining)))`, collapsing many insertion orders that converge to the same state into a single computation. Memoization is the top-down implementation of dynamic programming — it caches each computed state on demand and reuses it on the next encounter. Experimental validation (10⁴ random instances) shows the score distribution and returned optimal strategies are **identical** to the non-memoized version, while the visited-state count drops to ~250 per hand at (6,3). The gain grows with |B| — but, as measured in §Search Cost, the *state count itself* grows exponentially, so memoization delays the combinatorial explosion, it does not defeat it.

**Why not bottom-up (tabulation).** The state is a concrete list `A` with B's remaining cards; its space is huge and lacks a natural enumeration order, so a full bottom-up pass would fill an astronomically large table — most of it corresponding to states no real input reaches. The recursive search adopts the top-down direction instead, exploring only reachable states and paying nothing for the unreachable ones.

**Pruning.** Hand-crafted heuristics could in principle prune recursive branches, but they risk encoding biases that conflict with learning a general surrogate; this line was not pursued. The memoized exhaustive search is sufficient at the tractable scale and serves as the ground-truth generator for the surrogate model.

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
The combinatorial explosion of the decision space leads to an extremely large search space: a hand's decision tree branches on both *which B card to play* and *where to insert it*, and each match rewrites A, so the number of distinct decision paths (before memoization) is large. However, this does **not** imply that caching is ineffective: the number of decision paths and the number of distinct search states are two different quantities. The recursive search is therefore memoized on the key `(tuple(A), tuple(sorted(B_remaining)))`, which collapses many insertion orders that converge to the same state. Memoization is the top-down implementation of dynamic programming—it caches each computed state on demand and reuses it the next time the same state is reached. Experimental validation (10⁴ random instances) shows the score distribution and the returned optimal strategies are **identical** to the non-memoized version, while the visited-state count drops to ~250 per hand at (6,3). The gain grows with |B| — but, as measured in §Search Cost, the *state count itself* grows exponentially, so memoization delays but does not defeat the combinatorial explosion.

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

I used a recursive exhaustive search algorithm to generate a training dataset, which was then used to train the Transformer model. The trained Transformer serves as the surrogate model.

## Training Data Acquisition and Preprocessing

I experimented with datasets of various sizes during development. The final model is trained on **2 million samples** — a scale chosen to give the model broad coverage of the hand distribution, within practical training-time and hardware limits. This work does not make a claim about how accuracy scales with dataset size beyond this point; that would require a controlled scaling sweep, which was not pursued.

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

## Implementation of the Transformer Model Algorithm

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

Training is driven by `train_model` in [`AI_algorithm/Trans.py`](https://github.com/tcita/card-game-ai/blob/master/AI_algorithm/Trans.py): AdamW + linear warmup + cosine annealing, gradient clipping, early stopping on a patience window, and graceful Ctrl+C shutdown that checkpoints state. The total loss is the order cross-entropy plus the position loss (MSE or, with `pos_cls`, soft-target cross-entropy over the tied position set). Under canonicalization the loss has a higher unavoidable floor (~the log of the average tied-set size), so total loss is not the success metric - tie-aware score evaluation (§Evaluation Results) is.

Current configuration: 2M samples, batch 2048, lr_max 3e-4, warmup 5, patience 12, d_model 512 / 6 layers / ff 2048, 6-dim features, canonicalize + pos_cls. Early stopping typically triggers around epoch 20.

## Evaluation Process Introduction

The model is evaluated against exhaustive ground truth under a **fair protocol**, implemented in [`compare_en_metrics.py`](https://github.com/tcita/card-game-ai/blob/master/AI_algorithm/tool/compare_en_metrics.py). The protocol is designed so that the evaluation distribution matches the real game rules and the success criterion reflects true optimality, not label-matching.

### Fair protocol

- **Test hands**: generated fresh each round by `deal_cards_tool()` (fully uniform dealing, no constraint forcing B into A). Hands with `max_score == 0` (A∩B = ∅ and B has no duplicates) are filtered out, consistent with training — they have no optimal strategy and would inject label noise.
- **Ground truth**: for each hand, `recursive_StrategyAndScore()` computes the true `max_score` by exhaustive recursive search. This is recomputed at evaluation time, **not** read from training labels — so the evaluation is not biased by the generator's tie-breaking.
- **Model output → score**: the model returns only a strategy (`move`), never a score. The achieved score is computed by actually simulating the moves via `strategy_TrueScore(A, B, move)`. Since a simulation can only score ≤ the optimal, the bias (truth − achieved) is always ≥ 0.
- **Tie-aware accuracy**: a hand is counted as correct when the achieved score **equals** `max_score`, not when the predicted move matches the training label. Most hands admit several tied-optimal strategies (§Training Data); an exact-match criterion would wrongly penalize equally-optimal alternatives.

### Metrics

Descriptive statistics (mean/median/std/min/max), MSE vs `max_score`, and bias analysis are computed over the achieved-score vs true-score lists — Tables 1–2 in §Evaluation Results. Crucially, these single-shot metrics **cannot detect order sensitivity**: a model can score well on average yet give different predictions for permutations of the same hand. A third table (Table 3) exhausts all value-distinct permutations of B per hand and measures whether each reaches `max_score` — this is the metric that distinguishes a model that learned the strategy from one that memorized the generator's distribution (single-shot tables can score a memorized-distribution model as optimal, since the test hands are drawn from the same distribution it memorized).

Evaluation reports only statistics that directly answer how close the model is to optimal: tie-aware accuracy, median bias, normalized score, permutation invariance, and the failure-mode decomposition. No significance test is run against the theoretical upper bound — since bias is always ≥ 0 and ~15% of hands fall short of `max_score`, the mean bias is necessarily positive, so such a test would only restate a known fact and add no information.

## Dataset Preprocessing

We pad `best_moves` shorter than 3 to length 3 (see the decision in §Training Data): the missing move indices are filled with placeholder `[i, 0]` entries. The generator ([`Get_trainingset.py`](https://github.com/tcita/card-game-ai/blob/master/AI_algorithm/Get_trainingset.py)) does fully uniform dealing, computes the recursive `max_score`, filters out `max_score == 0` hands, and streams the padded samples to JSONL.

Since the (A, B) space is large relative to the sample count, duplicate instances across random samples are rare (sub-percent); the dataset is deduplicated via Python's `set` ([`dedpu.py`](https://github.com/tcita/card-game-ai/blob/master/AI_algorithm/json/dedpu.py)) before training. Note that this instance-level duplication rate — the same `(A, B)` occurring across independent random samples — is a different quantity from the memoization hit rate *within* a single recursive search; the two should not be conflated.

## Evaluation Results

**Test Configuration:** under the fair protocol (uniform dealing via `deal_cards_tool` + recursive ground-truth `max_score`), tie-aware score equality (achieved score == `max_score`).
**Comparison Objects:** Transformer vs Ground Truth

The score distributions of the two sides make the headline numbers concrete: the Transformer's violin sits almost flush against the ground-truth violin, with its median marker aligned, and a longer lower tail where the model picks a legal-but-suboptimal position.

![Score distribution: Ground Truth vs Transformer](score_violin.svg)

### Table 1: Performance Metrics

| Metric                  | Transformer | Ground Truth |
|--------------------------|-------------|--------------|
| **Average Score**       | 56.45       | 59.36        |
| **Median Score**        | 57          | 59           |
| **Score Std Dev**       | 12.33       | 10.68        |
| **Minimum Score**       | 4           | 24           |
| **Maximum Score**       | 93          | 96           |
| **Runtime (seconds, n=2000)** | 4.61  | -            |
| **MSE**                 | 72.59       | -            |

### Table 2: Bias Analysis (Ground Truth − Predicted)

| Metric                     | Transformer |
|---------------------------|-------------|
| **Mean Bias**              | 2.91        |
| **Median Bias**            | 0           |
| **Std Dev Bias**           | 8.01        |
| **Minimum Bias**           | 0           |
| **Maximum Bias**           | 50          |

*Bias = ground truth − achieved score. Since a simulated strategy can only score ≤ the optimal, bias is always ≥ 0; a model that always reaches `max_score` would have mean bias 0. The median bias of 0 means the model is exactly optimal on the typical hand; the mean is pulled up by a tail of harder hands.*

### Table 3: Permutation Invariance

A single-shot score (Tables 1–2) cannot detect order sensitivity — a model can score well on average yet still give different predictions for permutations of the same hand. This table exhausts all value-distinct permutations of **B** per hand and measures whether each reaches the optimal `max_score` (generated by `compare_en_metrics.py`).

| Metric | Transformer | Ground Truth |
|------------------------|-------------|--------------|
| **All-permutations optimal (ratio)** | 0.823 | 1.000 |
| **Optimal permutations (ratio)** | 0.826 | 1.000 |

Under canonicalization the model produces a single permutation-equivalent strategy for a hand regardless of how **B** is ordered (see **Canonicalization** under Feature Engineering). So for any given hand, either every **B**-permutation's predicted strategy reaches `max_score` or none does — the "all-permutations optimal" ratio therefore tracks the tie-aware accuracy (~0.85), not 1.0. The residual to 1.0 is a strategy-quality (position) gap, not an order-sensitivity bug: on the ~16% of hands where the predicted position is suboptimal, no permutation reaches `max_score`, because the order was never the problem. Ground truth is 1.000 by definition (`max_score` is permutation-invariant).

### Analysis

Reading the tables and the violin together: the **Transformer** reaches the ground-truth `max_score` on **~85%** of hands (tie-aware accuracy), its median bias is 0 (exactly optimal on the typical hand), and its normalized score is 0.953 — even on the ~15% it misses, it still captures ~95% of the available score. The score distributions (violin) sit almost flush, medians aligned, the model's only visible defect being a longer lower tail on the harder hands.

**Order vs position errors.** Decomposing the ~15% of hands the model gets wrong (failure-mode analysis, `two_model_comparing.py`, 400 decomposed hands):

- **Order error**: 0.0% — the model always picks a play order that *can* reach `max_score`. Canonicalization eliminates the order ambiguity entirely (see Canonicalization); this is the component the architecture change solved completely.
- **Position error**: ~15% (mean deviation ~20 positions) — the sole remaining weakness. The position head (a 9-way classifier) is right on ~85% of elements; the residual is on hands where many positions are tied-optimal and the model picks a legal-but-suboptimal one. This position gap is exactly what caps tie-aware accuracy at ~0.85 and what the permutation table (0.823) reflects — not an order bug.

**Computational efficiency.** Inference is batched (`Transformer_predict_batch`, batch_size=2048): hands stack into a `(B, 9, 6)` tensor for a single forward pass, parallelizing across the batch and amortizing per-call overhead. Measured on GPU: **~0.9 ms/hand** batched vs **~2.6 ms/hand** serial — the batched speedup comes mostly from amortizing overhead, not raw parallelism (a single hand is small). The production server (Part III) deploys CPU-only and serves one hand per request serially at ~2.8 ms — well within real-time. Note that at the chosen scale the memoized exhaustive search is itself ~1 ms, so the surrogate is **not** faster than the search at |B|=3 (batched it is comparable, serial it is slower); the point of the surrogate is not to win a latency race at a scale where truth is cheap, but to probe whether a learned model can replace the search in the regime where it would become expensive (larger |B|, §Search Cost).

Note that the single-shot conclusions above (Tables 1–2) cannot detect order sensitivity on their own and must be read together with Table 3 — average score alone would rate a model that merely memorized the generator's distribution as optimal. The Table 3 permutation ratio tracks tie-aware accuracy by construction (above), and its residual to 1.0 comes from the ~16% of hands with a suboptimal position, not from order sensitivity.

---

## Overall Conclusion

The Transformer is a sound surrogate for the exhaustive search at this scale: tie-aware ~0.85, order-perfect, permutation-invariant by construction, and latency-comparable to the ~1 ms search (batched) — though, honestly, at |B|=3 the search is cheap enough that the surrogate is not needed for speed. The work demonstrates the surrogate-modeling workflow end-to-end — cheap exact truth generation, tie-aware training, fair-protocol evaluation — on a scale where ground truth is affordable, as a step toward scales where it is not.

**Remaining weakness:** position prediction (~15% error) is the ceiling on tie-aware accuracy. Breaking past ~0.85 would require a better position head, not simply more data — the position-classification approach (see Implementation) was the lever that moved accuracy, and the residual is where tied-optimal positions are many and the model picks a legal-but-suboptimal one.

---

# Part III: Server Development and Game Architecture

In the game's PVE scenario, the strategy is real-time, and even with a lower-performance serial CPU implementation, the AI's computation time per request is short enough (~2.8 ms per hand). Therefore, we use the Transformer model directly, as it is suitable for building our game's local server.

The server will exchange data with the Unity game (client). The client sends A and B, the server makes predictions based on the received A and B, returns the strategy (best_move), and then returns the prediction results to the client for automated computer player operations.

The web framework used here is Flask.

Code implementation can be found at: [source code](https://github.com/tcita/card-game-ai/blob/master/AI_algorithm/server.py)



## Running the Server

The server is a Flask app served by Waitress on port 5000. It loads the trained Transformer once at startup and answers move-prediction requests over HTTP. To run it (CPU-only PyTorch, a virtual environment is sufficient — no containerization needed):

```bash
pip install -r requirements.txt   # once, in a venv
python -m AI_algorithm.server     # listens on http://0.0.0.0:5000
```

The Unity client connects to `http://localhost:5000/predict` and sends the current hand (A, B); the server returns the predicted move.

## Unity Frontend Architecture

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

#### Context Diagram

<img src="SystemContext.svg" alt="Context Diagram">

#### Container Diagram

<img src="Containers.svg" alt="Container Diagram">

#### Component Diagram

<img src="ComponentDiagram.svg" alt="Component Diagram">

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

## Game Demo Demonstration

Start the server (`.venv/Scripts/python.exe -m AI_algorithm.server`), then run the Unity client.

Starting the game in Unity, the cards in the middle of the screen are the cards on the field, a total of 6 cards (A in the card game optimal strategy problem). The 3 cards below are the player's hand cards (B in the card game optimal strategy problem).

![Game Demo: opening hand and field](demo_opening.png)

First is the player's turn. The player plays 3 cards. Note that the first two cards did not cause a match, but the last card's value matches a card on the field, so it matches the span and scores. The player's score is updated to the sum of the matched card values.
> The values of J, Q, K are treated as 11, 12, 13.

The player ends their turn, entering the computer's turn. The computer's hand is initialized (e.g. `[J, 8, 3]`, i.e. `[11, 8, 3]`), the field is initialized (e.g. `[2, 7, 8, 9, 1, Q]`, i.e. `[2, 7, 8, 9, 1, 12]`).

The computer sends its hand to the server, which returns the predicted move `[[0, 4], [2, 6], [1, 8]]`. The computer executes the move: inserting a card that matches and scores. The final score is shown below.

![Game Demo: AI final score](demo_ai_score.png)

The server log confirms the request and the predicted strategy are consistent with the move played on screen.

![Game Demo: AI score alongside server log](demo_ai_score_terminal.png)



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

**A:** At this scale, memoized exhaustive search is in fact cheap — the recursive search visits ~249 states per hand, runs in ~1 ms. But it is cheap only because |B| is small: the state count is **exponential in |B|** (see §Search Cost). So this is not a performance optimization: at (|A|=6, |B|=3) you simply do not need the AI. The work is a **feasibility study of surrogate modeling** — taking a small special case where ground truth is cheap and exact, and asking whether a learned model can replace the search. It does not claim to have produced something broadly useful; it is a small, self-contained test of one workflow.

**Q: Why is the scale of the special case so small?**

**A:** Precisely so that exhaustive search can generate accurate ground truth and verify the surrogate against it. The scale is large enough to expose the real difficulties of the task (permutation invariance, tie-aware labels, position legality), yet small enough that the truth is cheap. The workflow — truth generation, tie-aware training, fair-protocol evaluation — is the transferable part; the specific conclusions are tied to this scale.

**Q: What directions are there for further research?**

**A:** This is a small first step and the ceiling is unknown. Everything here is supervised, bounded by training sets from exhaustive search and by hand-defined features. The surrogate reaches ~0.85 tie-aware accuracy at |B|=3, where exact truth is cheap (~1 ms); the hard regime is where truth stops being cheap (the state count grows exponentially, §Search Cost). Scaling into that regime would likely need reinforcement learning (self-play / planning without an exact teacher) rather than more of the same supervised recipe, which is bounded by what the exact search can label.

The Unity client is a demo frontend only; the full project is not redistributed because it depends on third-party asset packs whose licenses forbid it, and a clone without those assets would be unrunnable. The client-side integration scripts (`Server_Manager.cs` for the HTTP protocol, `AI_turn.cs` for mapping the predicted move onto cards) are provided under `unity_client/` in this repo. The communication protocol is fully specified — `POST /predict` with `{A, B}` → `{success, predicted_move}` (see `unity_client/README.md`) — so any HTTP client can drive the server; Unity is not required.



