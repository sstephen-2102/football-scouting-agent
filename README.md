# Football Scouting Agent

University of San Diego M.S. Applied AI — **AAI-501** final team project (3 members).

A sporting-director lab: archetypes, market-value scores, starting-XI search, MIP budget allocation, and a bid/pass policy.

**Two UIs, one domain layer.** FastAPI is the product API. Streamlit is the instructor-facing lab (same pages, easy to share). **No notebooks.**

**Data.** [Football Data from Transfermarkt](https://www.kaggle.com/datasets/davidcariboo/player-scores) (CC0), freeze **6 July 2026**. Raw CSVs are git-ignored.

## Architecture

```text
instructor  →  streamlit run streamlit_app.py  ─┐
HTTP clients →  python -m service.main         ─┴→  outputs/
                                                    ↑
                                   python -m src.pipeline …
```

Neither UI fits models. Members write domain code under `src/`, export artifacts, and both UIs read them.

| Layer | Path | Role |
|---|---|---|
| Domain | `src/` | Clustering, forecast, models, search, MIP, policy |
| Batch | `python -m src.pipeline` | Download, train, write `outputs/` |
| Streamlit | `streamlit run streamlit_app.py` | Instructor lab (share this) |
| FastAPI | `python -m service.main` | Product API + lab at `/`, OpenAPI at `/docs` |

## Quick start

```text
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m src.pipeline status
streamlit run streamlit_app.py
```

Share **Streamlit** with the instructor (http://127.0.0.1:8501). Pages: Dashboard, Agent, Data Freeze, Archetype Lab, Forecast Lab, Experiment Board, Player Scores, Search Lab, Squad Builder, Bid Policy, Simplex Lab, Sensitivity. The FastAPI lab at `/` has the same pages. Missing artifacts show the owner and the pipeline command.

Product API (optional):

```text
python -m service.main
```

Then http://127.0.0.1:8000 and http://127.0.0.1:8000/docs.

Download the Kaggle snapshot (once, locally):

```text
python -m src.pipeline download
```

Tests do not need the CSV:

```text
python -m pytest tests/ -q
```

Write the APA starter list:

```text
python -m src.agent.literature
```

## Function contracts

Every planned feature has a typed signature in `src/`. Bodies raise `NotBuiltError` until the owner implements them.

- Signatures: [`docs/contracts.md`](docs/contracts.md)
- **How to implement each function:** [`docs/IMPLEMENTATION_DEFINITIONS.md`](docs/IMPLEMENTATION_DEFINITIONS.md)
- Test registry: `src/common/signatures.py`

Implement the body. Do not rename arguments without a team PR.

```python
from src.cluster import fit_kmeans          # Member A
from src.modeling import fit_ridge_value    # Member B
from src.search import informed_search      # Member C
```

## API (v1)

| Method | Path | Ready when |
|---|---|---|
| GET | `/health` | always |
| GET | `/v1/agent` | always (PEAS) |
| GET | `/v1/meta` | always |
| GET | `/v1/status` | always (artifact flags) |
| GET | `/v1/archetypes` | Member A cluster export |
| GET | `/v1/forecast` | Member A forecast export |
| GET | `/v1/scores/{player_id}` | Member B scores export |
| POST | `/v1/search/xi` | scores + search export |
| POST | `/v1/squad/allocate` | forecast + squad export |
| POST | `/v1/policy/bid` | scores + policy export |

Missing artifacts return **503** with `owner` and the producer command.

## Team

| Role | Name | Owns |
|---|---|---|
| Member A | Arunava Banerjee | PEAS, archetypes, forecast, `GET /v1/archetypes`, `GET /v1/forecast` |
| Member B | Binish Hamdani | Value models, sequence net, `GET /v1/scores/{id}` |
| Member C | Sanjay Varghese Stephen | XI search, MIP, policy, remaining POST routes, service wiring |

## Member B pipeline (value models, experiments)

```text
python -m src.pipeline score          # validation run: outputs/experiments/*_val.*, player_scores.parquet
python -m src.pipeline score-test     # ONE-TIME final run on the test split (team sign-off only)
```

`score` writes the validation experiment report and the scores file. `score-test` writes the canonical test files (`model_comparison.csv`, `best_params.json`, `permutation_importance.csv`, `outputs/figures/r0_vs_r1.png`, `pr_roc.png`). Run it once, after the team agrees. Choices are made on validation; the test split is opened only in that run.

The sequence experiment compares S1 (LSTM with appearance windows) against two controls:

- **S1 + tabular vs R1** (equal-information check): the same LSTM with the R1 features added.
- **S1 + tabular vs tabular-only** (window check): the same network with no appearance windows. If the control matches or beats the LSTM, the windows add nothing on that split. A five-seed sweep (`sequence_seed_sweep*.csv`) reports mean ± std; validation is primary and the same seeds on test are confirmation only.
## Member A pipeline (archetypes, forecast)

```text
python -m src.pipeline cluster        # outputs/clustering/archetype_labels.parquet
python -m src.pipeline forecast       # outputs/forecast/budget.json, model_comparison.csv, series.csv, future_forecast.csv
```

The forecast headline error is MAE and RMSE in goals per week. Model choice uses 2023/24 validation MAE. MAPE is reported on fixture weeks only (weeks with a Big-5 fixture); off-weeks have zero goals and would dominate an all-week MAPE. The budget is always unstable by policy, so Squad Builder uses your own `budget_eur`.

## Member C pipeline (search, squad, policy)

Needs the scores from Member B (`python -m src.pipeline score`). Then:

```text
python -m src.pipeline search-xi      # outputs/search/best_xi.json
python -m src.pipeline allocate       # outputs/optimize/squad.csv, allocation_manifest.json
python -m src.pipeline policy         # outputs/policy/q_table.json, policy_comparison.csv
python -m src.pipeline simplex-demo   # outputs/optimize/simplex_demo.json
python -m src.pipeline sensitivity    # outputs/sensitivity/*.csv (the XI cap sweep takes a couple of minutes)
```

Results, limits and the contribution appendix are in [`docs/MEMBER_C_RESULTS.md`](docs/MEMBER_C_RESULTS.md).

## Documents

- [`docs/MEMBER_C_RESULTS.md`](docs/MEMBER_C_RESULTS.md)
- [`docs/paper/FULL_REPORT.md`](docs/paper/FULL_REPORT.md): the full APA 7 report (all three members). `python docs/paper/build_report.py` builds `FULL_REPORT.docx` (needs pandoc and python-docx)

- [`docs/REQUIREMENTS_AND_IMPLEMENTATION_PLAN.md`](docs/REQUIREMENTS_AND_IMPLEMENTATION_PLAN.md)
- [`docs/IMPLEMENTATION_DEFINITIONS.md`](docs/IMPLEMENTATION_DEFINITIONS.md)
- [`docs/contracts.md`](docs/contracts.md)
- [`docs/DATA.md`](docs/DATA.md)
- [`docs/agent.md`](docs/agent.md)
