"""Domain routes. They load pipeline artifacts; they never fit models."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from service.deps import require_artifact
from service.schemas import AllocateRequest, BidRequest, BidResponse, XiSearchRequest
from src.artifacts import artifact_path
from src.common.exceptions import InvalidParameterError
from src.common.experiment_results import figure_path, load_experiment_report
from src.common.score_lookup import lookup_player_scores
from src.optimize.squad import run_squad
from src.policy.bid import decide_bid as policy_decide_bid
from src.search.xi import run_best_xi

router = APIRouter(prefix="/v1")


@router.get("/archetypes")
def archetypes() -> dict:
    require_artifact("archetypes")
    root = artifact_path("archetypes").parent
    try:
        manifest = json.loads(
            (root / "clustering_manifest.json").read_text(encoding="utf-8")
        )
        profiles = pd.read_csv(root / "archetype_profiles.csv")
        labels = pd.read_parquet(artifact_path("archetypes"))
    except (OSError, ValueError) as error:
        raise HTTPException(
            status_code=503,
            detail="Incomplete clustering export; rerun python -m src.pipeline cluster.",
        ) from error
    return {
        "status": "ok",
        "manifest": manifest,
        "profiles": json.loads(profiles.to_json(orient="records")),
        "n_player_seasons": len(labels),
        "preview_limit": 100,
        "players": json.loads(labels.head(100).to_json(orient="records")),
        "figure_url": "/v1/archetypes/figure",
        "comparison_figure_url": "/v1/archetypes/comparison-figure",
    }


@router.get("/forecast")
def forecast() -> dict:
    require_artifact("forecast")
    try:
        budget = json.loads(artifact_path("forecast").read_text(encoding="utf-8"))
        comparison = pd.read_csv(
            artifact_path("forecast").parent / "model_comparison.csv"
        )
    except (OSError, ValueError) as error:
        raise HTTPException(
            status_code=503,
            detail="Incomplete forecast export; rerun python -m src.pipeline forecast.",
        ) from error
    return {
        "status": "ok",
        **budget,
        "comparison": json.loads(comparison.to_json(orient="records")),
        "figure_url": "/v1/forecast/figure",
        "comparison_figure_url": "/v1/forecast/comparison-figure",
    }


@router.get("/scores/{player_id}")
def score_player(player_id: int) -> dict[str, Any]:
    """Saved predicted value and P(undervalued) per season. Read-only; 404 if the player is not scored."""
    require_artifact("scores")
    try:
        rows = lookup_player_scores(player_id)
    except InvalidParameterError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if rows.empty:
        raise HTTPException(status_code=404, detail=f"Player {player_id} is not in the saved scores.")
    return {
        "status": "ok",
        "player_id": int(player_id),
        "seasons": json.loads(rows.to_json(orient="records")),
    }


@router.post("/search/xi")
def search_xi(body: XiSearchRequest) -> dict[str, Any]:
    """Run BFS and A* on the posted shortlist. Does not overwrite the saved artifact."""
    require_artifact("scores")
    try:
        payload = run_best_xi(body.club_id, body.season, body.shortlist_player_ids)
    except InvalidParameterError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"status": "ok", **payload}


@router.post("/squad/allocate")
def allocate_squad(body: AllocateRequest) -> dict[str, Any]:
    """Run MIP and greedy under the posted budget. Does not overwrite the saved artifact."""
    require_artifact("scores")
    try:
        table, manifest = run_squad(body.club_id, body.season, body.budget_eur)
    except InvalidParameterError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {
        "status": "ok",
        "club_id": body.club_id,
        "season": body.season,
        "budget_eur": body.budget_eur,
        "manifest": manifest,
        "squad": table.to_dict(orient="records"),
    }


@router.post("/policy/bid", response_model=BidResponse)
def decide_bid(body: BidRequest) -> BidResponse:
    require_artifact("policy")
    require_artifact("scores")
    try:
        decision = policy_decide_bid(
            player_id=body.player_id,
            remaining_budget_eur=body.remaining_budget_eur,
            position_hole=body.position_hole,
        )
    except InvalidParameterError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return BidResponse(**decision)


@router.get("/archetypes/figure", include_in_schema=False)
def archetype_figure() -> FileResponse:
    return _artifact_figure("archetypes", "archetype_profiles.png")


@router.get("/archetypes/comparison-figure", include_in_schema=False)
def archetype_comparison_figure() -> FileResponse:
    return _artifact_figure("archetypes", "clustering_comparison.png")


@router.get("/forecast/figure", include_in_schema=False)
def forecast_figure() -> FileResponse:
    return _artifact_figure("forecast", "stl_decompose.png")


@router.get("/forecast/comparison-figure", include_in_schema=False)
def forecast_comparison_figure() -> FileResponse:
    return _artifact_figure("forecast", "forecast_comparison.png")


def _artifact_figure(artifact: str, filename: str) -> FileResponse:
    require_artifact(artifact)
    path = artifact_path(artifact).parent.parent / "figures" / filename
    if not path.is_file():
        raise HTTPException(
            status_code=503, detail="The figure has not been exported yet."
        )
    return FileResponse(path, media_type="image/png")


@router.get("/simplex")
def simplex_demo() -> dict[str, Any]:
    """The saved Simplex teaching demo (problem, optimum and tableau history)."""
    require_artifact("simplex")
    try:
        payload = json.loads(artifact_path("simplex").read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise HTTPException(
            status_code=503,
            detail="Unreadable Simplex export; rerun python -m src.pipeline simplex-demo.",
        ) from error
    return {**payload, "status": "ok", "solver_status": payload.get("status")}


@router.get("/sensitivity")
def sensitivity() -> dict[str, Any]:
    """Saved budget and XI node-cap sweeps. The cap sweep is optional until it has been run."""
    require_artifact("sensitivity")
    root = artifact_path("sensitivity").parent
    try:
        budget = pd.read_csv(artifact_path("sensitivity"))
        caps_path = root / "xi_cap_sensitivity.csv"
        caps = pd.read_csv(caps_path) if caps_path.is_file() else None
    except (OSError, ValueError) as error:
        raise HTTPException(
            status_code=503,
            detail="Unreadable sensitivity export; rerun python -m src.pipeline sensitivity.",
        ) from error
    return {
        "status": "ok",
        "budget": json.loads(budget.to_json(orient="records")),
        "caps": json.loads(caps.to_json(orient="records")) if caps is not None else [],
        "budget_figure_url": "/v1/sensitivity/budget-figure",
        "cap_figure_url": "/v1/sensitivity/cap-figure",
    }


@router.get("/sensitivity/budget-figure", include_in_schema=False)
def sensitivity_budget_figure() -> FileResponse:
    return _artifact_figure("sensitivity", "budget_sensitivity.png")


@router.get("/sensitivity/cap-figure", include_in_schema=False)
def sensitivity_cap_figure() -> FileResponse:
    return _artifact_figure("sensitivity", "xi_cap_sensitivity.png")


@router.get("/experiments")
def experiments() -> dict[str, Any]:
    """Member B's experiment report: comparison table, settings and importance. 503 until exported."""
    report = load_experiment_report()
    if report is None:
        raise HTTPException(
            status_code=503,
            detail={
                "status": "not_ready",
                "artifact": "experiments",
                "owner": "member_b",
                "producer": "python -m src.pipeline score",
                "detail": "No experiment report on disk. Run python -m src.pipeline score, then retry.",
            },
        )
    importance = report["importance"]
    return {
        "status": "ok",
        "split": report["split"],
        "comparison": json.loads(report["comparison"].rename_axis("model").reset_index().to_json(orient="records")),
        "params": report["params"],
        "importance": [] if importance is None else json.loads(importance.to_json(orient="records")),
        "figure_urls": {name: f"/v1/experiments/figure/{name}" for name in ("r0_vs_r1", "pr_roc")},
    }


@router.get("/experiments/figure/{name}", include_in_schema=False)
def experiments_figure(name: str) -> FileResponse:
    if name not in ("r0_vs_r1", "pr_roc"):
        raise HTTPException(status_code=404, detail="Unknown figure.")
    path = figure_path(name)
    if path is None:
        raise HTTPException(status_code=503, detail="The figure has not been exported yet.")
    return FileResponse(path, media_type="image/png")
