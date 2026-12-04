# Member C paper sections (draft)

Owner: Sanjay Varghese Stephen. Source numbers: `docs/MEMBER_C_RESULTS.md` and the artifacts it names. Target length: about 5 pages for sections 3 to 5 (XI search 1.5, Simplex and MIP 1, MDP and bandits 1.5, limits within the shared "limits" section). Convert to APA 7 (Word) for submission.

**Open before submission**

- **Split decision.** Search and the squad MIP use the validation shortlist (2023), as the plan's Week 4 row specifies; the bid policy trains on validation and is evaluated on test. The test split was opened once, in the final run. The test-season results are the confirmation check. Confirm with the team at sign-off. Section 2.3 below states the choice.
- **References.** The citations below are the standard sources for each method. Check every entry against the library before submission, and add the list to `docs/references.md` (`python -m src.agent.literature` writes the human-verified list; it has not been run for these sections yet).

---

## 3. XI search (about 1.5 pages)

### 3.1 Problem

A scout must fill eleven legal slots from a shortlist. We model the task as state-space search. A state is the set of slots filled so far together with the unused shortlist. An action assigns a remaining player to the next vacant slot. The path cost is the complement of quality, and quality is the sum of predicted next-season value (`pred_value`, the R1 gradient-boosting output) over assigned players (Russell & Norvig, 2021).

We compare two searches under the same node budget. Breadth-first search (BFS) is uninformed. A* uses a heuristic: for each vacant slot, the highest remaining `pred_value` that could still fill it without reusing a player. Both searches stop at 5,000 expansions.

### 3.2 Result

| Search | Slots filled | Quality (€M) | Nodes | Hit cap |
|---|---|---|---|---|
| BFS | 8 of 11 | 366.2 | 5,000 | yes |
| A* | 11 of 11 | 636.6 | 5,000 | yes |

Across caps from 500 to 10,000 expansions, A* reaches €636.6M at every cap. BFS rises from €215.0M to €437.7M, filling 6 of 11 slots at 500 and 9 of 11 at 10,000, and never completes an XI (Figure 3.1). Neither search converged within the budget, so the gap is measured at the cap rather than at the optimum. The heuristic steers expansions toward complete, high-value XIs; BFS spends the same budget on shallow partial assignments.

### 3.3 Robustness to the split

The conclusion holds on the test shortlist (2024 season) as well as the validation shortlist. On test, BFS fills 8 of 11 at €288.4M and A* fills 11 of 11 at €566.2M. Only the euro levels move, because the players differ. We report validation as the primary result because the plan specifies the search comparison there and the test split is reserved for the one final run (Section 2.3 below states the decision).

---

## 4. Simplex and mixed-integer programming (about 1 page)

### 4.1 Teaching Simplex

We hand-write the simplex method with Bland's anti-cycling rule (Bland, 1977) on a small budget split: maximise 3·forwards + 2·defenders (€M) subject to total spend at most €4M, forwards at most €2M, and defenders at most €3M (Dantzig, 1963). The optimum is two forwards and two defenders, with value 10, reached in two pivots. The problem is small enough to follow by hand, so it serves as a teaching demonstration rather than the squad optimiser.

### 4.2 Squad integer program

The squad is a binary integer program with one variable per shortlisted player. It maximises the sum of `pred_value` subject to exactly eleven starters, total cost at most the budget *B*, and position minima (one goalkeeper, four defenders, three midfielders, three forwards). We solve it with PuLP (Mitchell et al., 2011) using the CBC branch-and-cut solver (Forrest & Lougee-Heimer, 2005). Cost is the last valuation on or before the season cutoff, used as an ask proxy rather than a transfer fee.

The budget is €326.0M, the cheapest budget on this shortlist that admits a legal XI. The forecast-to-budget mapping is flagged as unstable, so the budget is set from the shortlist rather than from the forecast.

| Method | Players | Quality (€M) | Spend (€M) |
|---|---|---|---|
| MIP | 11 of 11 (optimal) | 499.6 | 326.0 |
| Greedy by `pred_value` | 4 of 11 (partial) | 366.1 | 325.0 |

Greedy spends on the highest-valued players first and runs out of budget after four. The quality figures are not comparable as a like-for-like gap, because one is a full XI and the other is partial. We quote the players-bought counts beside the quality figures.

### 4.3 Budget sweep

Between €200M and €400M in steps of €25M, the MIP is infeasible below €326M (6 of 9 budgets), the cheapest legal XI on this shortlist. At €350M the MIP reaches €537.1M, at €375M €594.1M, and at €400M €624.1M (Figure 4.1). Greedy never fills an XI across the sweep (2 to 5 players of 11).

---

## 5. Markov decision process, bandits and Q-learning (about 1.5 pages)

### 5.1 Setting

A transfer window offers shortlisted players one at a time for one of four holes: goalkeeper, defender, midfielder, forward. At each offer the agent bids or passes. A bid spends the player's ask cost from the remaining budget. The reward is the bargain residual, `pred_value` minus the realised next-season value: positive when a player is bought below what the stats justify (Bellman, 1957; Sutton & Barto, 2018).

### 5.2 Label and state

The score behind each offer is `p_undervalued` from the C1 classifier. Its label is one when the realised value times 1.2 is at most the R1 prediction, meaning the player is priced at least about 17% below the stats-justified value. The classifier measures price against stats, not forecasting skill.

The state is (hole, budget bin, archetype mix, score bin). Budget is binned in €5M steps. The score bin is the offered player's `p_undervalued` split into terciles, with the cut points fitted per hole on the validation shortlist and stored with the Q-table. Without the score bin the learners cannot tell a bargain from an overpriced player.

### 5.3 Methods

We compare four policies. ε-greedy acts on a frozen trained table with ε = 0.1. UCB (Auer et al., 2002) chooses by mean return plus an exploration bonus. Online Q-learning (Watkins & Dayan, 1992) uses α = 0.1 and γ = 0.9. A greedy baseline sees the whole shortlist ordered by `p_undervalued`. The learners train on the validation shortlist for 200 episodes per hole and are evaluated on the test shortlist for 200 episodes.

### 5.4 Result

Mean return per window in €M (Figure 5.1):

| Hole | Greedy | Q-learning | UCB | ε-greedy |
|---|---|---|---|---|
| Goalkeeper | -27.7 | -1.8 | -0.1 | -18.0 |
| Defender | 20.7 | 11.2 | 9.9 | 0.1 |
| Midfielder | 34.9 | 23.8 | 0.1 | 20.9 |
| Forward | 70.7 | 56.2 | 63.5 | 16.1 |

Greedy wins defender, midfielder and forward. In the goalkeeper hole greedy loses €27.7M per window, while Q-learning and UCB lose almost nothing. Part of the advantage for greedy is by construction: it sees the whole ordered list, while the learners see a shuffled stream. We report the negative results as they are.

---

## 2.3 Which split the shortlists come from

The XI search and the squad MIP use the validation shortlist (2023 season). The plan's Week 4 row asks for the search comparison on validation, and the test split is opened once, in the final run. Choosing the search and squad on test would spend that single look on a design decision. The two pools pick different players (4 of 30 XI players and 7 of 33 squad players overlap), so the choice matters. The search and MIP fit nothing and use no realised outcomes, so the validation choice is about protocol, not leakage. The bid policy is unchanged: it trains on the validation shortlist and is evaluated on the test shortlist. The test-season search and squad are reported as the confirmation check (section 3.3). (Confirm with the team at sign-off; see the open items at the top.)

---

## 6. Limits (Member C contribution to the shared section)

- XI search is compared at the expansion cap, not at convergence.
- The search and squad are built from the 2023 validation pool, so the squad is a validation-season illustration, not a 2024/25 recommendation.
- Policy evaluation uses test shortlists, which are small (3 goalkeepers, 10 for each other hole). Policy variance reflects arrival order as much as the players, and the score cut points rest on about 10 values per hole.
- Training starts at €80M and each episode reaches only a few budget bins, so the Q-table covers 166 states. Unvisited states fall back to a tie-break that `decide_bid` reports in its rationale.
- Costs are last valuations, not transfer fees. Valuations are bursty, and the 2025/26 season is incomplete.
- The greedy squad baseline is weak by design: the specification sorts by `pred_value`.
- The forecast-to-budget mapping is illustrative, so the budget is derived from the shortlist.

---

## Appendix: Contribution (Member C)

Sanjay Varghese Stephen designed and implemented the shared scored-player loader; the XI state graph with BFS and A* and the node-cap sweep; the hand Simplex and its teaching export; the squad MIP with PuLP and CBC, the greedy baseline and the budget sweep; the bid MDP with score-binned state, ε-greedy, UCB, Q-learning, the greedy baseline and `decide_bid`; the routes `POST /v1/search/xi`, `POST /v1/squad/allocate`, `POST /v1/policy/bid`, `GET /v1/simplex` and `GET /v1/sensitivity`; the Search Lab, Squad Builder, Bid Policy, Simplex Lab and Sensitivity pages in both interfaces; and the review of Member B's C1 classifier that aligned the bid-policy label direction and reward sign. The README integration and the slide master are his as well.

---

## References (to verify)

Bellman, R. (1957). *Dynamic programming*. Princeton University Press.

Bland, R. G. (1977). New finite pivoting rules for the simplex method. *Mathematics of Operations Research, 2*(2), 103–107.

Dantzig, G. B. (1963). *Linear programming and extensions*. Princeton University Press.

Auer, P., Cesa-Bianchi, N., & Fischer, P. (2002). Finite-time analysis of the multiarmed bandit problem. *Machine Learning, 47*(2–3), 235–256.

Forrest, J., & Lougee-Heimer, R. (2005). CBC user guide. In *INFORMS tutorials in operations research* (pp. 257–277). INFORMS.

Mitchell, S., O'Sullivan, M., & Dunning, I. (2011). *PuLP: A linear programming toolkit for Python* [Technical report]. University of Auckland.

Russell, S., & Norvig, P. (2021). *Artificial intelligence: A modern approach* (4th ed.). Pearson.

Sutton, R. S., & Barto, A. G. (2018). *Reinforcement learning: An introduction* (2nd ed.). MIT Press.

Watkins, C. J. C. H., & Dayan, P. (1992). Q-learning. *Machine Learning, 8*(3–4), 279–292.
