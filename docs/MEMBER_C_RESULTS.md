# Member C: results, limits and contributions

Inputs for the paper sections and talk blocks owned by Sanjay Varghese Stephen (XI search, Simplex + MIP, MDP / bandits / Q). Every number comes from the artifacts named below and can be regenerated with the pipeline command beside it. Euro figures are sums of predicted market values, not prices.

## 1. XI search (paper ~1.5 pages)

- **Problem.** Fill 11 legal slots from a 30-player shortlist (top players per slot by `pred_value`, validation split, 2023 season). State = slots filled so far plus the unused shortlist; action = assign a remaining player to the next vacant slot. Path-cost complement and quality = sum of `pred_value` of assigned players.
- **Uninformed.** BFS. **Informed.** A* with heuristic `h(n)` = sum of the highest remaining `pred_value` that could still fill each vacant slot without reusing a player (`_remaining_heuristic` in `src/search/xi.py`).
- **Cap.** Both searches stop at 5,000 expansions (`XI_EXPANSION_CAP`).
- **Result** (`python -m src.pipeline search-xi`, `outputs/search/best_xi.json`):

| Search | Slots filled | Quality | Nodes | Hit cap |
|---|---|---|---|---|
| BFS | 8 / 11 | €366.2M | 5,000 | yes |
| A* | 11 / 11 | €636.6M | 5,000 | yes |

- **Cap sweep** (`outputs/sensitivity/xi_cap_sensitivity.csv`): A* reaches €636.6M at every cap from 500 to 10,000. BFS climbs from €215.0M (cap 500, 6 of 11 slots) to €437.7M (cap 10,000, 9 of 11 slots) and never completes an XI at the caps tested.
- **How to read it.** Same node budget, very different outcome: the heuristic steers expansions toward complete, high-value XIs, while BFS spends them on shallow partial assignments. Neither search converged, so the gap is measured at the cap, not at the optimum.
- **Figures.** `outputs/figures/search_nodes_vs_quality.png`, `outputs/figures/xi_cap_sensitivity.png`.

## 2. Simplex and MIP (paper ~1 page)

- **Simplex demo** (`python -m src.pipeline simplex-demo`, `outputs/optimize/simplex_demo.json`). Maximise 3·forwards + 2·defenders (€M) subject to total ≤ 4, forwards ≤ 2, defenders ≤ 3. Hand-written tableau with Bland's rule. Optimum forwards = 2, defenders = 2, value 10, reached in 2 pivots (3 tableaux). It is a teaching problem sized to follow by hand; it is not the squad optimiser.
- **Squad MIP** (`python -m src.pipeline allocate`, `outputs/optimize/`). Binary variable per shortlisted player, maximise sum of `pred_value`, subject to exactly 11 starters, total cost ≤ B, and position minima (GK 1, DEF 4, MID 3, FWD 3). Solved with PuLP and CBC. Cost = `prev_value_eur`, the last valuation on or before the cutoff, as an ask proxy (not a real bid).
- **Budget.** B = €326.0M. The forecast `budget.json` is flagged unstable and its €82M is an illustrative anchor, so the spec rule falls back to the cheapest legal XI on the shortlist. That cheapest XI costs €326.0M on the validation shortlist (€356.0M on the test shortlist).
- **Result at B = €326.0M** (33-player shortlist):

| Method | Players | Quality | Spend |
|---|---|---|---|
| MIP | 11 / 11 (optimal) | €499.6M | €326.0M |
| Greedy by `pred_value` | 4 / 11 (partial) | €366.1M | €325.0M |

- **Budget sweep** (`outputs/sensitivity/budget_sensitivity.csv`, €200M to €400M in €25M steps). MIP is infeasible from €200M to €325M (6 of 9 budgets) and reaches €537.1M at €350M, €594.1M at €375M and €624.1M at €400M. Greedy never fills an XI (2 to 5 players of 11) because it spends on the highest-valued players first. The CSV has `greedy_n_players` and `comparable`; the gaps (for example +€106.9M at €350M) compare a full XI with a partial squad, so quote the players-bought counts beside them.
- **Figures.** `outputs/figures/mip_vs_greedy.png`, `outputs/figures/budget_sensitivity.png`.

## 3. MDP, bandits and Q-learning (paper ~1.5 pages)

- **Setting.** A transfer window offers shortlisted players one at a time for a hole (GK, DEF, MID, FWD). At each offer the agent bids or passes. A bid spends the player's ask cost from the remaining budget; the reward is the bargain residual `pred_value - next_value_eur` (positive = bought below what the stats justify, using the realised next value).
- **Label.** The scores behind the policy come from the C1 undervalued classifier: label 1 means `actual × 1.2 ≤ R1 prediction` (priced at least about 17% below stats-justified value). `p_undervalued` is mostly a price-versus-stats gap, not forecasting skill.
- **State.** `(hole, budget_bin, archetype_mix, score_bin)`: budget in €5M bins, and a low / mid / high tercile of the offered player's `p_undervalued` (cut points fitted per hole on the val shortlist and stored in `q_table.json`). Without the score bin, the learners could not tell a bargain from an overpriced player.
- **Methods.** ε-greedy acting on the frozen trained table (ε = 0.1); UCB; online Q-learning (α = 0.1, γ = 0.9); and a greedy baseline that sees the full list ordered by `p_undervalued`. Trained on the val shortlist for 200 episodes per hole, evaluated on the test shortlist for 200 episodes (`python -m src.pipeline policy`).
- **Result** (mean return per window, €M; `outputs/policy/policy_comparison.csv`):

| Hole | Greedy | Q-learning | UCB | ε-greedy |
|---|---|---|---|---|
| GK | -27.7 | -1.8 | -0.1 | -18.0 |
| DEF | 20.7 | 11.2 | 9.9 | 0.1 |
| MID | 34.9 | 23.8 | 0.1 | 20.9 |
| FWD | 70.7 | 56.2 | 63.5 | 16.1 |

- **How to read it.** Greedy wins DEF, MID and FWD. With the score bin the learners get much closer, and in GK greedy loses €27.7M per window while Q and UCB lose almost nothing. This is partly by construction: greedy sees the whole ordered list, the learners see a shuffled stream.
- **Figure.** `outputs/figures/policy_regret.png`.

## 3b. Which split the shortlists come from

- **Decision.** The XI search and the squad MIP use the **validation** shortlist (the 2023 season), as the plan's Week 4 row specifies ("search comparison on val shortlist"). The test split was opened once, in the final run, so it is no longer used to choose the search or squad. The test shortlist (2024) is reported as a confirmation check. The bid policy is unchanged: it trains on the val shortlist and is evaluated on the test shortlist.
- **Why.** The protocol reserves test for one final look. Choosing the Member C shortlists on test would spend that look on a design decision, and the paper's headline numbers would then depend on the held-out data. The two pools also pick different players (4 of 30 XI players and 7 of 33 squad players overlap), so the choice matters and should be made on validation.
- **Robustness** (`python -m src.pipeline sensitivity`, `outputs/sensitivity/split_check.csv`). Same code, shortlist from each split:

| Split | BFS filled / quality | A* filled / quality | Budget | MIP players / quality | Greedy players / quality |
|---|---|---|---|---|---|
| val (2023), primary | 8 / €366.2M | 11 / €636.6M | €326.0M | 11 / €499.6M | 4 / €366.1M |
| test (2024), confirmation | 8 / €288.4M | 11 / €566.2M | €356.0M | 11 / €550.2M | 4 / €394.3M |

- **How to read it.** The conclusions hold on both splits: A* completes the XI where BFS stalls at 8, and the MIP fills a legal XI where greedy buys 4. Only the euro levels and the budget move, because different players are on each shortlist. Say "holds on both splits", not that the levels are comparable across splits.

## 4. Limits to state in the paper

- XI search was compared at the expansion cap, not at convergence.
- The search and squad are built from the 2023 validation pool, so the squad is a validation-season illustration, not a 2024/25 recommendation.
- Policy evaluation uses the test shortlists, which are tiny (3 GK, 10 for each other hole), so policy variance reflects arrival order more than players. Score cut points rest on about 10 values per hole.
- Training starts at €80M and each episode reaches only a few budget bins, so the Q-table covers 166 states. Other states fall back to a tie-break that `decide_bid` flags in its rationale.
- Costs are the last valuation, not transfer fees. Valuations are bursty, and the 2025/26 season is incomplete.
- The squad greedy baseline is weak by design (spec: sort by `pred_value`).
- The forecast-to-budget mapping is illustrative, so B is derived from the shortlist.

## 5. Contribution appendix (Member C)

Sanjay Varghese Stephen owned and implemented:

- Shared loader joining scores with position, cutoff-dated previous value and realised next value (`src/common/scored_players.py`).
- XI state graph, BFS and A* with the remaining-value heuristic, node-cap sweep (`src/search/xi.py`).
- Hand Simplex and the teaching LP export (`src/optimize/simplex.py`).
- Squad MIP with PuLP/CBC, greedy baseline, budget sweep (`src/optimize/squad.py`, `src/sensitivity.py`).
- Bid MDP with score-binned state, ε-greedy, UCB, Q-learning, greedy baseline, `decide_bid` (`src/policy/bid.py`).
- HTTP routes `POST /v1/search/xi`, `POST /v1/squad/allocate`, `POST /v1/policy/bid`, `GET /v1/simplex`, `GET /v1/sensitivity`, and the Search Lab, Squad Builder, Bid Policy, Simplex Lab and Sensitivity pages in both Streamlit and the FastAPI web lab.
- Reviewed Member B's C1 undervalued-classifier PR and aligned the bid-policy label direction and reward sign with it.
- README glue. Slide master and recording logistics are still to do (per the plan).

Teammates add their own sections here: Member A (Arunava Banerjee) and Member B (Binish Hamdani).
