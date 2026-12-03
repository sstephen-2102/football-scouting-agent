"""Sensitivity sweeps for Member C (pipeline: sensitivity).

Two questions the single-run exports cannot answer:

1. Budget: how does squad quality under MIP vs greedy change as B moves?
   Below the cheapest legal XI the MIP is infeasible, so that region is shown as a gap.
2. Expansion cap: do BFS and A* converge on the same XI as the node cap grows?
   If both still hit the cap, the comparison is not converged yet.

Outputs go to `outputs/sensitivity/*.csv` and `outputs/figures/*.png`.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from src.common.config import OUTPUTS  # noqa: E402
from src.optimize.squad import (  # noqa: E402
    _min_feasible_xi_budget,
    _with_group_and_cost,
    formulate_squad_mip,
    greedy_spend,
    solve_squad_mip,
    squad_candidates,
)
from src.search.xi import (  # noqa: E402
    XI_CAP_SWEEP,
    XI_EXPANSION_CAP,
    _xi_inputs,
    informed_search,
    initial_xi_state,
    run_cap_sensitivity,
    uninformed_search,
)

BUDGET_SWEEP_EUR = tuple(float(b) for b in range(200_000_000, 400_000_001, 25_000_000))


def run_budget_sensitivity(
    season: int | None = None,
    budgets: tuple[float, ...] = BUDGET_SWEEP_EUR,
) -> pd.DataFrame:
    """MIP and greedy quality and spend at each budget, on the default squad shortlist."""
    candidates = squad_candidates(season)
    min_budget = _min_feasible_xi_budget(_with_group_and_cost(candidates))
    rows = []
    for budget in budgets:
        mip = solve_squad_mip(formulate_squad_mip(candidates, budget))
        greedy = greedy_spend(candidates, budget)
        feasible = mip["status"] == "optimal"
        mip_quality = float(mip["quality"]) if feasible else float("nan")
        greedy_quality = float(greedy["quality"])
        greedy_n = len(greedy["player_ids"])
        rows.append(
            {
                "budget_eur": float(budget),
                "mip_status": mip["status"],
                "mip_n_players": len(mip["player_ids"]),
                "mip_quality": mip_quality,
                "mip_spend": float(mip["spend"]) if feasible else float("nan"),
                "greedy_status": greedy["status"],
                "greedy_n_players": greedy_n,
                "greedy_quality": greedy_quality,
                "greedy_spend": float(greedy["spend"]),
                # The two squads are only like-for-like when greedy also fills all 11 starters.
                "comparable": bool(feasible and greedy_n == 11),
                "quality_gap": mip_quality - greedy_quality if feasible else float("nan"),
                "min_feasible_budget_eur": float(min_budget) if min_budget is not None else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def run_split_check(season: int | None = None, splits: tuple[str, ...] = ("val", "test")) -> pd.DataFrame:
    """Do the XI and squad conclusions depend on which split the shortlist comes from?

    Neither step fits a model or uses realised outcomes, so the choice cannot leak. The
    headline exports use test; this reruns both comparisons on each split. It calls the
    searches and the MIP directly, so it does not overwrite the comparison figures.
    """
    rows = []
    for split in splits:
        ids, _, players, scores = _xi_inputs(season, None, split)
        state = initial_xi_state(ids)
        bfs = uninformed_search(state, players, scores, algorithm="bfs", expansion_cap=XI_EXPANSION_CAP)
        astar = informed_search(state, players, scores, algorithm="astar", expansion_cap=XI_EXPANSION_CAP)

        candidates = squad_candidates(season, split=split)
        budget = _min_feasible_xi_budget(_with_group_and_cost(candidates))
        mip = solve_squad_mip(formulate_squad_mip(candidates, budget))
        greedy = greedy_spend(candidates, budget)
        rows.append(
            {
                "split": split,
                "xi_shortlist_size": len(ids),
                "bfs_filled": len(bfs["xi"]),
                "bfs_quality": float(bfs["quality"]),
                "astar_filled": len(astar["xi"]),
                "astar_quality": float(astar["quality"]),
                "squad_budget_eur": float(budget),
                "mip_n_players": len(mip["player_ids"]),
                "mip_quality": float(mip["quality"]),
                "greedy_n_players": len(greedy["player_ids"]),
                "greedy_quality": float(greedy["quality"]),
            }
        )
    return pd.DataFrame(rows)


def _plot_budget(frame: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    budget = frame["budget_eur"] / 1e6
    ax.plot(budget, frame["mip_quality"], marker="o", label="MIP (full XI)")
    ax.plot(budget, frame["greedy_quality"], marker="s", linestyle="--", label="Greedy (players bought shown)")
    for x, y, n in zip(budget, frame["greedy_quality"], frame["greedy_n_players"], strict=True):
        ax.annotate(f"{int(n)}/11", (x, y), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=7)
    min_budget = frame["min_feasible_budget_eur"].dropna()
    if not min_budget.empty:
        ax.axvline(min_budget.iloc[0] / 1e6, color="grey", linestyle=":", label="min feasible XI")
    ax.set_xlabel("Budget B (€M)")
    ax.set_ylabel("Squad quality (sum pred_value)")
    ax.set_title("Squad quality vs budget (greedy runs out of money before 11)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _plot_caps(frame: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    caps = frame["expansion_cap"]
    axes[0].plot(caps, frame["bfs_quality"], marker="o", label="BFS")
    axes[0].plot(caps, frame["astar_quality"], marker="s", label="A*")
    axes[0].set_xscale("log")
    axes[0].set_xlabel("Expansion cap (log)")
    axes[0].set_ylabel("XI quality (sum pred_value)")
    axes[0].set_title("XI quality vs cap")
    axes[0].legend()
    axes[1].plot(caps, frame["bfs_nodes"], marker="o", label="BFS")
    axes[1].plot(caps, frame["astar_nodes"], marker="s", label="A*")
    axes[1].set_xscale("log")
    axes[1].set_xlabel("Expansion cap (log)")
    axes[1].set_ylabel("Nodes expanded")
    axes[1].set_title("Nodes expanded vs cap")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def export_sensitivity(season: int | None = None) -> Path:
    """Write both sweep CSVs and figures. Returns the sensitivity directory."""
    out_dir = OUTPUTS / "sensitivity"
    figures = OUTPUTS / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)

    budget = run_budget_sensitivity(season)
    budget.to_csv(out_dir / "budget_sensitivity.csv", index=False)
    _plot_budget(budget, figures / "budget_sensitivity.png")

    run_split_check(season).to_csv(out_dir / "split_check.csv", index=False)

    caps = run_cap_sensitivity(season, XI_CAP_SWEEP)
    caps.to_csv(out_dir / "xi_cap_sensitivity.csv", index=False)
    _plot_caps(caps, figures / "xi_cap_sensitivity.png")
    return out_dir
