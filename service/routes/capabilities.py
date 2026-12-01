"""Domain routes. They load pipeline artifacts; they never fit models."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException

from service.deps import require_artifact
from service.schemas import AllocateRequest, BidRequest, BidResponse, XiSearchRequest
from src.common.exceptions import InvalidParameterError
from src.optimize.squad import run_squad
from src.policy.bid import decide_bid as policy_decide_bid
from src.search.xi import run_best_xi

router = APIRouter(prefix="/v1")


@router.get("/archetypes")
def archetypes() -> dict[str, str]:
    require_artifact("archetypes")
    return {"status": "ok", "detail": "Archetype labels are available on disk."}


@router.get("/forecast")
def forecast() -> dict[str, str]:
    require_artifact("forecast")
    return {"status": "ok", "detail": "Forecast budget artifact is available on disk."}


@router.get("/scores/{player_id}")
def score_player(player_id: int) -> dict[str, int | str]:
    require_artifact("scores")
    return {"status": "ok", "player_id": player_id}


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
