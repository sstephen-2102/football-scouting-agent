::: {custom-style="Title Page"}
**A Football Scouting Agent: Archetypes, Value Models, and Budget-Constrained Decisions on Transfermarkt Data**

Arunava Banerjee, Binish Hamdani, and Sanjay Varghese Stephen

University of San Diego

AAI-501: Introduction to Artificial Intelligence

Haisav Choksi

December 2026

Code: https://github.com/sstephen-2102/football-scouting-agent

Recording: [recording URL]
:::

```{=openxml}
<w:p><w:r><w:br w:type="page"/></w:r></w:p>
```

::: {custom-style="Abstract Heading"}
Abstract
:::

We built a football scouting agent on the Transfermarkt Football Data snapshot frozen on 6 July 2026. The agent describes players, estimates what their statistics justify, and then acts under a budget: it searches for a starting eleven, allocates money with integer programming, and learns when to bid. Hyperparameters and shortlists were chosen on the 2023/24 validation season. The value models opened the 2024/25 test season once for their final report; search and the squad program use the validation shortlist, with the test shortlist as a confirmation check; the bid policy trains on validation and is evaluated on test. Nine k-means archetypes were weakly separated (silhouette 0.158) but differed in median later value from €2.0M to €15.0M. Holt-Winters forecast weekly Big-5 goals with a test MAE of 34.3 goals per week, against 55.9 for non-seasonal ARIMA. Gradient boosting on season statistics reached a Spearman correlation of .699 with next value, but carrying the last valuation forward reached .975. An LSTM over the last ten appearances added nothing: a tabular control with the same head beat it (.700 versus .673). A\* completed an eleven where breadth-first search (BFS) stalled at eight slots, the integer program filled a legal squad where a greedy purchase bought four players, and a greedy undervaluation rule beat learned bid policies in three of four positions. The strongest finding is negative: Transfermarkt values are sticky, so match statistics add little beyond the last valuation.

*Keywords:* intelligent agents, clustering, time series, gradient boosting, LSTM, A\* search, integer programming, reinforcement learning

```{=openxml}
<w:p><w:r><w:br w:type="page"/></w:r></w:p>
```

::: {custom-style="Title Heading"}
A Football Scouting Agent: Archetypes, Value Models, and Budget-Constrained Decisions on Transfermarkt Data
:::

# Purpose and Agent Design

A sporting director faces a chain of connected questions. What kinds of players exist? What is a player worth given what he does on the pitch? Which eleven should we field, and how should a limited budget be split across positions and bids? We built one software agent that answers each question with a method from AAI-501 and passes its output to the next stage. We treat the scouting task as an intelligent agent problem, defined by a performance measure, environment, actuators, and sensors (PEAS; Table 1).

**Table 1**

*PEAS description of the scouting agent*

| Component | This project |
|---|---|
| Performance | Test-set Spearman correlation of predicted and actual next value; PR AUC for the "undervalued" label; value captured under budget *B* |
| Environment | Transfermarkt snapshot to 6 July 2026; Big-5 league player-seasons; rival clubs and true bids unobserved |
| Actuators | Assign an archetype, emit a value score, propose an eleven, allocate budget, bid or pass |
| Sensors | Appearances, games, valuations, and player and club attributes dated on or before the cutoff |

The environment is partially observable (wages, injuries, and bids are hidden), stochastic, sequential, and dynamic in real football, although we simulate a frozen snapshot. It mixes discrete slots with continuous euro values, and it is a finite transfer window under a budget. The rules for search and optimisation are known, but the process that generates valuations is not.

The report follows the agent's pipeline. Arunava Banerjee built the data freeze, the archetype clustering, and the weekly goals forecast. Binish Hamdani built the value models and the undervalued classifier. Sanjay Varghese Stephen built the sequence network, the XI search, the Simplex and integer programs, and the bid policy, and he integrated the services. Each of the seven course modules appears in one stage: agents, heuristic search, linear and integer programming, supervised and unsupervised learning, time series, deep learning for sequences, and reinforcement learning.

Valuation studies guided the design. Müller et al. (2017) showed that data-driven estimates can move beyond crowd judgments. Transfermarkt values are crowd-informed estimates, not clearing prices, so we report research scores, not transfer advice.

# Data, Freeze, and Leakage

We used the public Football Data from Transfermarkt set (2026; CC0 licence), frozen on 6 July 2026. The modelling universe is the Big-5 domestic leagues (Premier League, LaLiga, Serie A, Bundesliga, Ligue 1), seasons 2018/19 to 2025/26. The grain is the player-season: a player enters a season if he made at least 10 Big-5 appearances. The table has 15,661 player-seasons from 5,022 players. Each row carries minutes, goals, assists, and cards per 90 minutes, age, height, and position. The target is the first valuation dated after the season's cutoff (30 June), on a log scale.

Leakage control shaped the design. We never read the snapshot value column of the players table, because it holds the current value. We split by season, never by random rows, and a test asserts that train, validation, and test seasons are disjoint and ordered (Table 2). The 2025/26 season is incomplete, so we use it only for description. Seeds are fixed at 42.

**Table 2**

*Time split of player-seasons*

| Split | Seasons | Player-seasons | Use |
|---|---|---|---|
| Train | 2018 to 2022 | 9,858 | Fit models |
| Validation | 2023 | 1,806 | Choose k, hyperparameters, shortlists |
| Test | 2024 | 1,943 | Value models: opened once. Search/squad: confirmation. Policy: evaluation |
| Descriptive | 2025 (incomplete) | 2,054 | Description only |

*Note.* A season *Y* means *Y*/(*Y* + 1).

# Player Archetypes

We clustered players to ask whether styles of play differ in value. The seven features were minutes, goals, assists, yellow cards, and red cards per 90, age, and height. We fitted a median imputer and a standard scaler on training rows only and reused them unchanged on validation and test. No value column entered the fit.

We compared k-means with k-means++ seeding (Arthur & Vassilvitskii, 2007), a Gaussian mixture, and Ward agglomerative clustering on a 2,000-row subsample. We chose k from 4 to 12 by mean silhouette (Rousseeuw, 1987), with Davies-Bouldin (Davies & Bouldin, 1979) as the tie-breaker. Silhouette was computed on a seeded sample of 2,000 rows. The maximum fell at k = 9 (silhouette 0.158, Davies-Bouldin 1.43). The Gaussian mixture scored 0.022 and agglomerative clustering 0.134 at the same k, so k-means supplied the labels. Held-out players receive the label of the nearest training centroid.

Silhouette near 0.16 means the groups overlap heavily. The archetypes are a useful vocabulary, not natural species. The Bayesian information criterion (BIC) was almost flat from k = 9 to 10 (−4,832 versus −4,834), so it gave no separate vote.

Archetypes still differ in value (Table 3, Figure 1). Median later value runs from €2.0M for veteran defenders (archetype 1) to €15.0M for high-scoring forwards (archetype 0). Later value is descriptive only. The labels in Table 3 are our reading of the profiles.

**Table 3**

*Archetype profiles (all splits)*

| Archetype | Reading | *n* | Goals/90 | Assists/90 | Minutes | Age | Median later value (€M) |
|---|---|---|---|---|---|---|---|
| 0 | High-scoring forwards | 1,415 | 0.54 | 0.16 | 1,726 | 26.8 | 15.0 |
| 4 | Creative attackers | 1,153 | 0.20 | 0.38 | 1,232 | 25.5 | 10.5 |
| 7 | Regular midfielders | 2,445 | 0.13 | 0.14 | 2,248 | 25.7 | 11.0 |
| 8 | High-minute defenders | 2,882 | 0.05 | 0.04 | 2,627 | 27.4 | 10.0 |
| 5 | Defenders with red cards | 716 | 0.09 | 0.08 | 1,850 | 26.9 | 6.0 |
| 3 | Young rotation defenders | 2,925 | 0.08 | 0.06 | 1,090 | 23.3 | 5.3 |
| 2 | Card-heavy midfielders | 1,605 | 0.08 | 0.06 | 1,035 | 25.7 | 4.0 |
| 6 | Low-minute red-card group | 140 | 0.15 | 0.11 | 728 | 26.3 | 2.8 |
| 1 | Veteran defenders | 2,380 | 0.07 | 0.06 | 1,459 | 31.7 | 2.0 |

**Figure 1**

*Archetype profiles and later value*

![](outputs/figures/archetype_profiles.png){width=6.2in}

# Forecasting League Scoring

The forecast turns a time series into a planning input. We summed Big-5 goals by week (weeks ending Sunday, July 2018 to June 2026, 419 weeks including summer weeks with zero goals) and decomposed the series with seasonal-trend decomposition by loess, with a 52-week period (Cleveland et al., 1990), using statsmodels (Seabold & Perktold, 2010). We fitted additive Holt-Winters smoothing (Holt, 2004; Winters, 1960) and ARIMA(1,1,1) on weeks through June 2023, chose the model on the 2023/24 validation weeks, and then confirmed it on 2024/25.

The headline error is mean absolute error (MAE) and root mean squared error (RMSE) in goals per week. A mean absolute percentage error (MAPE) over all weeks is meaningless here: summer weeks have zero goals, which makes the all-week test MAPE about 1,050%. We therefore report MAPE only for weeks with at least one fixture, as a secondary figure.

**Table 4**

*Forecast errors in goals per week*

| Model | Val. MAE | Val. RMSE | Test MAE | Test RMSE | Test MAPE, fixture weeks |
|---|---|---|---|---|---|
| Holt-Winters | 36.6 | 50.7 | 34.3 | 49.9 | 24.4% |
| ARIMA(1,1,1) | 53.9 | 61.1 | 55.9 | 63.6 | 29.8% |

*Note.* The test window mean is 92.4 goals per week (*SD* = 64.2).

Holt-Winters won on validation and kept its lead on test. The non-seasonal ARIMA collapses to a flat line near the series mean (Figure 2), so it cannot represent the season. Even Holt-Winters has an MAE of about 37% of the mean weekly level, so it captures the calendar shape but not individual weeks.

We also mapped the forecast to an illustrative €80M-anchored budget (€82.2M), but we flag the mapping as unstable by policy. The squad program takes a budget from the user, or from the shortlist's cheapest legal squad. The forecast is reported in its own right and does not drive the optimiser.

**Figure 2**

*Weekly Big-5 goals with held-out and future forecasts*

![](outputs/figures/forecast_comparison.png){width=6.2in}

# Value Models

The value models answer what a player's statistics justify. All use season aggregates and one-hot position, plus the last valuation where stated. We tuned only on validation and opened the test split once.

We compared five setups. Persistence carries the last valuation forward as the prediction and sets the bar. R0 is ridge regression (Hoerl & Kennard, 1970) on log value, and R1 is gradient boosting (Friedman, 2001) with depth, learning rate, and iterations chosen on validation (depth 3, learning rate 0.1, 200 iterations). R1 plus last value adds the last valuation as a feature. We report MAE, RMSE, and Spearman correlation, not accuracy, and we do not report R² alone.

**Table 5**

*Next-value models (MAE and RMSE in €M)*

| Model | Val. MAE | Val. RMSE | Val. ρ | Test MAE | Test RMSE | Test ρ |
|---|---|---|---|---|---|---|
| Persistence | 2.11 | 3.82 | .978 | 2.25 | 4.05 | .975 |
| R0 ridge | 8.90 | 16.10 | .641 | 8.65 | 16.33 | .683 |
| R1 boosting | 8.61 | 15.51 | .665 | 8.36 | 15.85 | .699 |
| R1 + last value | 2.09 | 4.62 | .981 | 2.20 | 4.98 | .980 |
| R1 scorecard (8 fields) | 8.90 | 16.14 | .642 | 8.67 | 16.40 | .684 |

*Note.* ρ is the Spearman rank correlation. Test *n* = 1,943; validation *n* = 1,806.

Boosting beats ridge on both splits, but the gain is small (.699 versus .683 on test). The decisive result is how well persistence does: its Spearman is .975, and adding the last value to R1 raises it only to .980, with an MAE of €2.20M against €2.25M. Transfermarkt valuations move slowly, so a model from statistics alone is a "what the numbers justify" estimator, not a forecaster of next price.

Permutation importance on validation ranks age (mean RMSE increase 0.350) and minutes (0.318) well above goals per 90 (0.121) and assists per 90 (0.059); the rest are below 0.015 (Breiman, 2001). A ridge model on the top eight fields (age, minutes, goals and assists per 90, appearances, height, an attacker flag, and yellow cards per 90) reaches .684, close to full ridge, so a compact scorecard keeps most of the signal (Figure 3).

**Figure 3**

*Error and ranking for persistence, R0, R1, and the scorecard on the test split*

![](outputs/figures/r0_vs_r1.png){width=6in}

# Sequence Model

The deep-learning stage asks whether the order of recent appearances adds signal. For each player-season we took the last 10 appearances on or before the cutoff (minutes, goals, assists, yellow and red cards), padded with zeros when fewer than 10 existed. S1 is a one-layer LSTM (Hochreiter & Schmidhuber, 1997) with 32 hidden units and dropout of 0.2 (Srivastava et al., 2014), trained with Adam (Kingma & Ba, 2015) at a learning rate of 0.001 for 20 epochs in PyTorch (Paszke et al., 2019). We chose 20 epochs on validation, where 10 to 80 epochs were within 0.02 Spearman. A one-dimensional convolution over the same windows is the second variant. The portraits in the data are not used: a model that predicts value from a face would encode appearance, not performance, and we refuse that design.

R1 sees season statistics and the windows do not, so S1 against R1 is not a fair test. We added two controls. S1 plus tabular gives the LSTM the R1 features. The tabular-only control uses the same hidden width, dropout, and head with no windows at all.

**Table 6**

*Sequence models against tabular models (Spearman ρ and MAE in €M)*

| Model | Val. ρ | Val. MAE | Test ρ | Test MAE |
|---|---|---|---|---|
| R1 boosting | .665 | 8.61 | .699 | 8.36 |
| S1 LSTM, windows only | .370 | 10.74 | .386 | 10.73 |
| S1 1D-CNN, windows only | .364 | 10.80 | .385 | 10.77 |
| S1 LSTM + tabular | .628 | 9.20 | .673 | 9.01 |
| Tabular-only control | .664 | 8.82 | .700 | 8.60 |

The windows alone reach about .38, far below R1. With the tabular features added, the LSTM still trails the control without windows (.673 versus .700 on the seed-42 test row; .628 versus .664 on validation), so the windows add nothing here. Over five fixed seeds on validation, the tabular-only control beat the LSTM with tabular features on Spearman in all five runs (control .664 ± .001; LSTM+tabular .627 ± .002; mean gap −.037). The same seeds on test confirm the pattern (control wins 5/5; .702 ± .002 versus .676 ± .004). The tabular-only control also ties R1 on Spearman (.700 versus .699; gaps below 0.001 count as a tie). We report this negative result as is. Appearance windows measure recent minutes and output, which season totals already summarise.

# Undervalued Classifier

The classifier supports the bid policy. A player is labelled undervalued if his realised next value times 1.2 is no more than R1's stats-based prediction, which means the market prices him at least about 17% below what his statistics justify. We froze the multiplier on validation and never changed it on test. We report precision-recall AUC (Saito & Rehmsmeier, 2015), ROC AUC, and the Brier score (Brier, 1950), not accuracy, because about a third of rows are positive.

**Table 7**

*Undervalued classifier (C1)*

| Features | Split | Prevalence | PR AUC | ROC AUC | Brier |
|---|---|---|---|---|---|
| Statistics only | Validation | .374 | .407 | .539 | .238 |
| Statistics only | Test | .362 | .375 | .528 | .238 |
| Statistics + last value | Validation | .374 | .948 | .969 | .071 |
| Statistics + last value | Test | .362 | .935 | .964 | .074 |

With statistics alone the classifier is close to chance (test PR AUC .375 against prevalence .362). With the last value it is strong (.935), but that is partly by construction: the label compares the realised price with a statistics-only prediction, and the last value is a good proxy for the realised price. The score therefore measures a price-versus-statistics gap and is not evidence of forecasting skill. Its output, `p_undervalued`, feeds the policy stage, and that stage inherits this limit.

# Searching for a Starting Eleven

A scout must fill eleven legal slots from a shortlist. We model this as state-space search. A state is the slots filled so far with the unused shortlist, and an action assigns a remaining player to the next vacant slot. Quality is the sum of R1's predicted value (`pred_value`) over assigned players. Position groups decide which player is legal for which slot (a centre-back may fill either centre-back slot, for instance). The shortlist is 30 validation-season players, the top players per slot by predicted value.

We compare BFS, which is uninformed, with A\* (Hart et al., 1968) under the same cap of 5,000 expansions. The A\* heuristic is, for each vacant slot, the highest remaining predicted value that could still fill it without reusing a player. Neither search converges inside the cap, so we compare them at the cap, not at the optimum.

**Table 8**

*XI search at 5,000 expansions*

| Search | Split | Slots filled | Quality (€M) | Hit cap |
|---|---|---|---|---|
| BFS | Validation | 8 of 11 | 366.2 | Yes |
| A\* | Validation | 11 of 11 | 636.6 | Yes |
| BFS | Test | 8 of 11 | 288.4 | Yes |
| A\* | Test | 11 of 11 | 566.2 | Yes |

A\* completes an eleven; BFS spends the same budget on shallow partial assignments. Across caps from 500 to 10,000 expansions, A\* reaches €636.6M at every cap, while BFS rises from €215.0M (6 of 11 slots) to €437.7M (9 of 11) and never completes an eleven (Figure 4). The same conclusion holds on the test shortlist; only the euro levels move, because different players are on each list.

**Figure 4**

*Search quality as the expansion cap grows*

![](outputs/figures/xi_cap_sensitivity.png){width=5.8in}

**Validation-first protocol.** We build the search and the squad on the validation shortlist, as the plan specifies. The test shortlist is a confirmation check only. The value models already opened the test split once for their final report, so search and squad do not choose their shortlist there. The two shortlists pick different players (4 of 30 eleven players and 7 of 33 squad players overlap), so the choice matters.

# Simplex and Integer Programming

We first wrote the simplex method by hand, with Bland's rule against cycling (Bland, 1977; Dantzig, 1963). The teaching problem splits a budget between forwards and defenders: maximise 3 × forwards + 2 × defenders (in €M) subject to total spend at most 4, forwards at most 2, and defenders at most 3. The tableau method reaches two forwards and two defenders, with value 10, in two pivots. It is sized to follow by hand and is not the squad optimiser.

The squad is a binary integer program with one variable per shortlisted player. It maximises the sum of predicted value, subject to exactly eleven starters, spend within the budget *B*, and position minima of 1 goalkeeper, 4 defenders, 3 midfielders, and 3 forwards. We solved it with PuLP (Mitchell & O'Sullivan, n.d.) and the CBC solver (Forrest & Lougee-Heimer, 2005). Cost is the last valuation on or before the cutoff, an ask proxy and not a transfer fee. We set *B* to €326.0M, the cheapest budget that admits a legal squad on the validation shortlist, because the forecast budget is unstable. The comparison is a greedy rule that buys the highest predicted values first.

**Table 9**

*Squad program against greedy purchase at B = €326.0M (validation shortlist)*

| Method | Players | Quality (€M) | Spend (€M) |
|---|---|---|---|
| Integer program | 11 of 11 (optimal) | 499.6 | 326.0 |
| Greedy by predicted value | 4 of 11 (partial) | 366.1 | 325.0 |

Greedy spends on the most valuable players first and runs out of budget after four, so the quality figures compare a full squad with a partial one. The players-bought counts matter more than the euro gap. From €200M to €400M in steps of €25M, the integer program is infeasible below €326M (6 of 9 budgets) and reaches €537.1M at €350M, €594.1M at €375M, and €624.1M at €400M. Greedy never fills an eleven (2 to 5 players of 11) at any budget. On the test shortlist the same pattern appears: the program buys 11 players for €550.2M of quality at a €356.0M budget, and greedy buys 4 for €394.3M.

# Bidding as a Markov Decision Process

A transfer window offers shortlisted players one at a time for one of four holes (goalkeeper, defender, midfielder, forward). At each offer the agent bids or passes (Bellman, 1957/2003; Sutton & Barto, 2018). A bid pays the player's ask from the remaining budget. The reward is the bargain residual, predicted value minus realised next value, which is positive when a player is bought below what the statistics justify. A pass pays nothing. The state is the hole, the budget in €5M bins, the archetype mix, and the offered player's `p_undervalued` in terciles. The tercile cut points are fitted per hole on the validation shortlist and stored with the Q-table. Without that score bin, a learner cannot tell a bargain from an overpriced player.

We compare four policies. The ε-greedy policy (ε = 0.1) acts on a frozen trained table. UCB (Auer et al., 2002) adds an exploration bonus. Online Q-learning (Watkins & Dayan, 1992) uses α = 0.1 and γ = 0.9. A greedy baseline sees the whole shortlist ordered by `p_undervalued`. The learners train on the validation shortlist for 200 episodes per hole and are evaluated on the test shortlist for 200 episodes.

**Table 10**

*Mean return per window on the test shortlist (€M)*

| Hole | Greedy | Q-learning | UCB | ε-greedy |
|---|---|---|---|---|
| Goalkeeper | −27.7 | −1.8 | −0.1 | −18.0 |
| Defender | 20.7 | 11.2 | 9.9 | 0.1 |
| Midfielder | 34.9 | 23.8 | 0.1 | 20.9 |
| Forward | 70.7 | 56.2 | 63.5 | 16.1 |

Greedy wins three holes (Figure 5). In the goalkeeper hole it loses €27.7M per window, while Q-learning and UCB lose almost nothing. Part of greedy's lead is by construction, since it sees the whole ordered list and the learners see a shuffled stream. The evaluation shortlists are tiny (3 goalkeepers and 10 players for each other hole), so returns reflect arrival order as much as player quality, and the score cut points rest on about 10 values per hole. We do not claim that learning beats the simple rule.

**Figure 5**

*Mean return per position hole by policy (test shortlist)*

![](outputs/figures/policy_regret.png){width=5.2in}

# Limits and Next Steps

*Data.* Transfermarkt values are crowd-informed estimates and are bursty in time; costs in our optimiser are last valuations, not fees. The 2025/26 season is incomplete, and we have no wages, injuries, or bids. The persistence result shows how much of next-season value is last-season value.

*Models.* The archetypes overlap (silhouette 0.158), so they describe styles without separating them. The forecast has no seasonal-naive baseline, and ARIMA is non-seasonal. The classifier's good score with the last value is partly an artefact of how the label is defined, as discussed above.

*Decisions.* Search is compared at the expansion cap, not at convergence. The squad is a 2023 validation-season illustration and not a recommendation for 2024/25. Policy evaluation uses small shortlists and a Q-table with 166 visited states, so unvisited states fall back to a tie-break that the service flags. The greedy squad baseline is weak by design.

*Ethics.* The project is a planning exercise on public data. Ranking people by a score can entrench bias, and age is the most important feature in our value model. We therefore withhold the portraits and present the outputs as research scores. A club would need wage, injury, and contract data, and human scouts reviewing every recommendation.

*Next steps.* A rolling-origin evaluation instead of one test season, a seasonal ARIMA and seasonal-naive baseline, last-value-free classifier labels, transfer fees from the transfers table for the squad cost, and larger shortlists for the bid policy are the most valuable extensions.

# References

::: {custom-style="Reference"}
Arthur, D., & Vassilvitskii, S. (2007). k-means++: The advantages of careful seeding. In *Proceedings of the Eighteenth Annual ACM-SIAM Symposium on Discrete Algorithms*. Society for Industrial and Applied Mathematics.

Auer, P., Cesa-Bianchi, N., & Fischer, P. (2002). Finite-time analysis of the multiarmed bandit problem. *Machine Learning, 47*(2–3), 235–256. https://doi.org/10.1023/A:1013689704352

Bellman, R. (2003). *Dynamic programming*. Dover Publications. (Original work published 1957)

Bland, R. G. (1977). New finite pivoting rules for the simplex method. *Mathematics of Operations Research, 2*(2), 103–107. https://doi.org/10.1287/moor.2.2.103

Breiman, L. (2001). Random forests. *Machine Learning, 45*(1), 5–32. https://doi.org/10.1023/A:1010933404324

Brier, G. W. (1950). Verification of forecasts expressed in terms of probability. *Monthly Weather Review, 78*(1), 1–3. https://doi.org/10.1175/1520-0493(1950)078<0001:VOFEIT>2.0.CO;2

Cleveland, R. B., Cleveland, W. S., McRae, J. E., & Terpenning, I. (1990). STL: A seasonal-trend decomposition procedure based on loess. *Journal of Official Statistics, 6*, 3–73.

Dantzig, G. B. (1963). *Linear programming and extensions*. Princeton University Press.

Davies, D. L., & Bouldin, D. W. (1979). A cluster separation measure. *IEEE Transactions on Pattern Analysis and Machine Intelligence, PAMI-1*(2), 224–227. https://doi.org/10.1109/TPAMI.1979.4766909

FastAPI (Version 0.162.0) [Computer software]. (n.d.). https://fastapi.tiangolo.com

*Football data from Transfermarkt* [Data set]. (2026). Kaggle. https://www.kaggle.com/datasets/davidcariboo/player-scores

Forrest, J., & Lougee-Heimer, R. (2005). CBC user guide. In *INFORMS tutorials in operations research* (pp. 257–277). INFORMS. https://doi.org/10.1287/educ.1053.0020

Friedman, J. H. (2001). Greedy function approximation: A gradient boosting machine. *The Annals of Statistics, 29*(5), 1189–1232. https://doi.org/10.1214/aos/1013203451

Hart, P. E., Nilsson, N. J., & Raphael, B. (1968). A formal basis for the heuristic determination of minimum cost paths. *IEEE Transactions on Systems Science and Cybernetics, 4*(2), 100–107. https://doi.org/10.1109/TSSC.1968.300136

Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. *Neural Computation, 9*(8), 1735–1780. https://doi.org/10.1162/neco.1997.9.8.1735

Hoerl, A. E., & Kennard, R. W. (1970). Ridge regression: Biased estimation for nonorthogonal problems. *Technometrics, 12*(1), 55–67. https://doi.org/10.1080/00401706.1970.10488634

Holt, C. C. (2004). Forecasting seasonals and trends by exponentially weighted moving averages. *International Journal of Forecasting, 20*(1), 5–10. https://doi.org/10.1016/j.ijforecast.2003.09.015

Kingma, D. P., & Ba, J. (2015). Adam: A method for stochastic optimization. In *Proceedings of the 3rd International Conference on Learning Representations*.

Mitchell, S., & O'Sullivan, M. (n.d.). *PuLP* (Version 3.3.2) [Computer software]. https://coin-or.github.io/pulp/

Müller, O., Simons, A., & Weinmann, M. (2017). Beyond crowd judgments: Data-driven estimation of market value in association football. *European Journal of Operational Research, 263*(2), 611–624. https://doi.org/10.1016/j.ejor.2017.05.005

Paszke, A., Gross, S., Massa, F., Lerer, A., Bradbury, J., Chanan, G., Killeen, T., Lin, Z., Gimelshein, N., Antiga, L., Desmaison, A., Köpf, A., Yang, E., DeVito, Z., Raison, M., Tejani, A., Chilamkurthy, S., Steiner, B., Fang, L., … Chintala, S. (2019). PyTorch: An imperative style, high-performance deep learning library. In *Advances in Neural Information Processing Systems* (Vol. 32).

Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, É. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825–2830.

Rousseeuw, P. J. (1987). Silhouettes: A graphical aid to the interpretation and validation of cluster analysis. *Journal of Computational and Applied Mathematics, 20*, 53–65. https://doi.org/10.1016/0377-0427(87)90125-7

Saito, T., & Rehmsmeier, M. (2015). The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. *PLOS ONE, 10*(3), Article e0118432. https://doi.org/10.1371/journal.pone.0118432

Seabold, S., & Perktold, J. (2010). Statsmodels: Econometric and statistical modeling with Python. In *Proceedings of the 9th Python in Science Conference* (pp. 92–96).

Srivastava, N., Hinton, G., Krizhevsky, A., Sutskever, I., & Salakhutdinov, R. (2014). Dropout: A simple way to prevent neural networks from overfitting. *Journal of Machine Learning Research, 15*, 1929–1958.

Streamlit (Version 1.66.1) [Computer software]. (n.d.). https://streamlit.io

Sutton, R. S., & Barto, A. G. (2018). *Reinforcement learning: An introduction* (2nd ed.). MIT Press.

Watkins, C. J. C. H., & Dayan, P. (1992). Q-learning. *Machine Learning, 8*(3–4), 279–292. https://doi.org/10.1007/BF00992698

Winters, P. R. (1960). Forecasting sales by exponentially weighted moving averages. *Management Science, 6*(3), 324–342. https://doi.org/10.1287/mnsc.6.3.324
:::

```{=openxml}
<w:p><w:r><w:br w:type="page"/></w:r></w:p>
```

# Appendix A: Contributions

**Arunava Banerjee** defined the agent (PEAS and the ten environment dimensions) and built the data-quality checks, the archetype clustering (k selection, three algorithms, profiles), and the weekly goals forecast (decomposition, Holt-Winters and ARIMA, validation-based model choice, fixture-week MAPE). He also built the archetype and forecast routes and pages.

**Binish Hamdani** built the player-season value models (persistence, R0 ridge, R1 gradient boosting, the last-value ablation, and the scorecard), the metric contract, permutation importance, the undervalued classifier and its frozen threshold, the comparison table and report export, and the test-split protection.

**Sanjay Varghese Stephen** built the sequence network (LSTM, 1D-CNN, and tabular-only control), the five-seed window-check sweep, and the one-time test-split run; the shared scored-player loader; the XI state graph with BFS and A\* and the expansion-cap sweep; the hand Simplex; the squad integer program with the greedy baseline and the budget sweep; and the bid MDP with ε-greedy, UCB, Q-learning, and `decide_bid`. He also built the score route and the Experiment Board, the search, squad, policy, Simplex, and sensitivity routes and pages in both interfaces, reviewed the undervalued classifier to align the label direction with the bid reward, and wrote the README integration.

# Appendix B: Reproducing the Results

The repository is public at https://github.com/sstephen-2102/football-scouting-agent. After `python -m src.data.download`, each stage writes its artefacts under `outputs/`:

```text
python -m src.pipeline build-seasons   # player-season table, split, quality report
python -m src.pipeline cluster         # archetypes
python -m src.pipeline forecast        # weekly goals forecast
python -m src.pipeline score           # validation experiments and scores
python -m src.pipeline score-test      # one-time test-split run
python -m src.pipeline search-xi       # XI search
python -m src.pipeline allocate        # squad program
python -m src.pipeline policy          # bid policy
python -m src.pipeline simplex-demo    # teaching Simplex
python -m src.pipeline sensitivity     # cap and budget sweeps
```

The Streamlit and FastAPI interfaces only read these artefacts; they never train a model. The test suite uses synthetic frames and does not need the Kaggle files. Software: Python, scikit-learn (Pedregosa et al., 2011), statsmodels (Seabold & Perktold, 2010), PyTorch (Paszke et al., 2019), PuLP (Mitchell & O'Sullivan, n.d.), Streamlit and FastAPI (Streamlit, n.d.; FastAPI, n.d.).

# Appendix C: AI Disclosure

The team used Cursor, OpenAI Codex, and Anthropic Claude to assist with writing code, drafting documentation, and editing the report. Every model choice, result, and claim was checked by the authors against the repository and the exported artefacts, and the authors take responsibility for the final work.
