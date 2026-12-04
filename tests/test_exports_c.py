"""Member C exports on a synthetic workspace (no Kaggle, no real artifacts)."""

from __future__ import annotations

import json

import pandas as pd
import pytest

import src.artifacts
import src.common.config
import src.optimize.squad
import src.policy.bid
import src.search.xi
from src.common.exceptions import InvalidParameterError
from src.common.scored_players import (
    SHORTLIST_PER_GROUP,
    load_scored_players,
    top_per_group,
    with_ask_cost,
)
from src.policy.bid import _decode_key, _encode_key, _load_q_table, decide_bid

# (sub_position, pred_value) for one scored pool, written once as validation (2023) and once as test (2024); one GK, four DEF, four MID, five FWD.
TEST_PLAYERS = [
    ("Goalkeeper", 9.0),
    ("Right-Back", 6.0),
    ("Centre-Back", 7.0),
    ("Centre-Back", 5.5),
    ("Left-Back", 5.0),
    ("Defensive Midfield", 8.0),
    ("Central Midfield", 7.5),
    ("Attacking Midfield", 6.5),
    ("Central Midfield", 4.0),
    ("Right Winger", 9.5),
    ("Centre-Forward", 10.0),
    ("Left Winger", 8.5),
    ("Centre-Forward", 3.0),
    ("Left Winger", 2.0),
]
SUB_TO_POSITION = {
    "Goalkeeper": "Goalkeeper",
    "Right-Back": "Defender",
    "Left-Back": "Defender",
    "Centre-Back": "Defender",
    "Defensive Midfield": "Midfield",
    "Central Midfield": "Midfield",
    "Attacking Midfield": "Midfield",
    "Right Winger": "Attack",
    "Left Winger": "Attack",
    "Centre-Forward": "Attack",
}
MILLION = 1_000_000


def _write_workspace(root, test_players=TEST_PLAYERS, *, with_val: bool = True) -> None:
    rows, split_rows = [], []
    for index, (sub, pred) in enumerate(test_players):
        pid = 1000 + index
        rows.append({"player_id": pid, "season": 2024, "split": "test", "pred_value": pred * MILLION, "p_undervalued": 0.1 + 0.2 * (index % 5)})
        split_rows.append({"player_id": pid, "season": 2024, "position": SUB_TO_POSITION[sub], "sub_position": sub, "prev_value_eur": pred * 0.9 * MILLION, "next_value_eur": pred * 1.1 * MILLION, "split": "test"})
    if with_val:
        for index, (sub, pred) in enumerate(test_players):
            pid = 2000 + index
            rows.append({"player_id": pid, "season": 2023, "split": "val", "pred_value": pred * MILLION, "p_undervalued": 0.1 + 0.2 * (index % 5)})
            split_rows.append({"player_id": pid, "season": 2023, "position": SUB_TO_POSITION[sub], "sub_position": sub, "prev_value_eur": pred * 0.9 * MILLION, "next_value_eur": (pred * 1.2 + index % 3) * MILLION, "split": "val"})
    (root / "experiments").mkdir(parents=True, exist_ok=True)
    (root / "splits").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(root / "experiments" / "player_scores.parquet", index=False)
    pd.DataFrame(split_rows).to_parquet(root / "splits" / "player_season_split.parquet", index=False)


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    for module in (src.search.xi, src.optimize.squad, src.policy.bid, src.artifacts):
        monkeypatch.setattr(module, "OUTPUTS", tmp_path)
    _write_workspace(tmp_path)
    return tmp_path


def test_loader_joins_position_and_filters_split(workspace) -> None:
    test_rows = load_scored_players("test", root=workspace)
    assert len(test_rows) == len(TEST_PLAYERS)
    assert set(test_rows["split"]) == {"test"}
    assert {"position", "sub_position", "next_value_eur"} <= set(test_rows.columns)


def test_per_group_shortlist_keeps_every_group(workspace) -> None:
    shortlist = top_per_group(load_scored_players("test", root=workspace))
    groups = set(shortlist["sub_position"].map(lambda s: SUB_TO_POSITION[s]))
    assert len(shortlist) == len(TEST_PLAYERS)  # quotas are larger than the pool per group
    assert {"Goalkeeper", "Defender", "Midfield", "Attack"} == groups


def test_per_group_shortlist_caps_each_group(workspace) -> None:
    quotas = {"GK": 1, "DEF": 2, "MID": 2, "FWD": 2}
    shortlist = top_per_group(load_scored_players("test", root=workspace), quotas)
    counts = shortlist["sub_position"].map(lambda s: SUB_TO_POSITION[s]).value_counts().to_dict()
    assert counts == {"Goalkeeper": 1, "Defender": 2, "Midfield": 2, "Attack": 2}
    assert set(SHORTLIST_PER_GROUP) == {"GK", "DEF", "MID", "FWD"}


def test_ask_cost_uses_prev_value_then_falls_back_to_prediction(workspace) -> None:
    frame = load_scored_players("test", root=workspace)
    frame.loc[0, "prev_value_eur"] = None
    costed = with_ask_cost(frame)
    assert costed.loc[0, "cost"] == frame.loc[0, "pred_value"]
    assert costed.loc[1, "cost"] == frame.loc[1, "prev_value_eur"]


def test_loader_rejects_unknown_split(workspace) -> None:
    with pytest.raises(InvalidParameterError):
        load_scored_players("holdout", root=workspace)


def test_loader_names_the_missing_upstream_artifact(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="player_scores"):
        load_scored_players("test", root=tmp_path)


def test_best_xi_fills_eleven_and_reports_both_searches(workspace) -> None:
    path = src.search.xi.export_best_xi(club_id=11, season=2023)
    payload = json.loads(path.read_text())
    assert payload["shortlist_source"].endswith("val_by_pred_value")
    assert len(payload["shortlist_player_ids"]) == len(TEST_PLAYERS)
    assert len(payload["uninformed"]["xi"]) == 11
    assert len(payload["informed"]["xi"]) == 11
    assert payload["informed"]["quality"] >= payload["uninformed"]["quality"] - 1e-9
    assert payload["comparison"]["uninformed_algorithm"] == "bfs"
    assert payload["comparison"]["nodes_ratio"] is not None


def test_shortlists_default_to_validation_not_test(workspace) -> None:
    from src.common.config import SHORTLIST_SPLIT

    assert SHORTLIST_SPLIT == "val"
    default = src.optimize.squad.squad_candidates(root=workspace)
    assert set(default["player_id"]) == {2000 + i for i in range(len(TEST_PLAYERS))}
    explicit = src.optimize.squad.squad_candidates(root=workspace, split="test")
    assert set(explicit["player_id"]) == {1000 + i for i in range(len(TEST_PLAYERS))}


def test_best_xi_rejects_ids_without_scores(workspace) -> None:
    ids = [1000 + i for i in range(10)] + [999_999]
    with pytest.raises(InvalidParameterError, match="999999"):
        src.search.xi.export_best_xi(shortlist_player_ids=ids)


def test_squad_mip_meets_position_minima_under_a_large_budget(workspace) -> None:
    csv = src.optimize.squad.export_squad(budget_eur=1_000 * MILLION)
    table = pd.read_csv(csv)
    manifest = json.loads((csv.parent / "allocation_manifest.json").read_text())
    assert manifest["budget_source"] == "argument"
    assert manifest["mip"]["status"] == "optimal"
    mip_rows = table[table["source"] == "mip"]
    assert len(mip_rows) == 11
    counts = mip_rows["slot_or_group"].value_counts().to_dict()
    for group, minimum in src.common.config.POSITION_MINIMA.items():
        assert counts.get(group, 0) >= minimum


def test_squad_is_infeasible_without_a_goalkeeper(tmp_path, monkeypatch) -> None:
    for module in (src.search.xi, src.optimize.squad, src.policy.bid, src.artifacts):
        monkeypatch.setattr(module, "OUTPUTS", tmp_path)
    _write_workspace(tmp_path, test_players=[p for p in TEST_PLAYERS if p[0] != "Goalkeeper"])
    csv = src.optimize.squad.export_squad(budget_eur=1_000 * MILLION)
    manifest = json.loads((csv.parent / "allocation_manifest.json").read_text())
    assert manifest["mip"]["status"] == "infeasible"
    table = pd.read_csv(csv)
    assert set(table["source"]) <= {"greedy"}


def test_squad_uses_min_feasible_xi_budget_when_no_forecast(workspace) -> None:
    csv = src.optimize.squad.export_squad()
    manifest = json.loads((csv.parent / "allocation_manifest.json").read_text())
    assert manifest["budget_source"].startswith("min_feasible_xi")
    assert manifest["mip"]["status"] == "optimal"
    assert len(manifest["mip"]["player_ids"]) == 11
    assert manifest["mip"]["spend"] <= manifest["budget_eur"] + 1e-6


def test_budget_comes_from_forecast_only_when_stable(workspace) -> None:
    forecast = workspace / "forecast"
    forecast.mkdir()
    (forecast / "budget.json").write_text(json.dumps({"budget_eur": 55 * MILLION, "unstable": False}))
    assert src.optimize.squad._budget_from_forecast(workspace)[0] == 55 * MILLION
    (forecast / "budget.json").write_text(json.dumps({"budget_eur": 55 * MILLION, "unstable": True}))
    assert src.optimize.squad._budget_from_forecast(workspace)[0] == src.optimize.squad.DEFAULT_BUDGET_EUR


def test_policy_export_round_trips_into_decide_bid(workspace) -> None:
    path = src.policy.bid.export_policy()
    assert path.is_file()
    comparison = pd.read_csv(path.parent / "policy_comparison.csv")
    assert set(comparison["method"]) == set(src.policy.bid.POLICY_METHODS)

    table = _load_q_table()
    assert table, "trained Q-table should load back from the artifact"
    assert all(isinstance(key, tuple) and len(key) == 2 for key in table)
    assert all(len(state) == 4 for state, _ in table), "state = hole, budget bin, mix, score bin"
    decision = decide_bid(1000, 50 * MILLION, "FWD")
    assert decision["action"] in {"bid", "pass"}


def test_epsilon_greedy_requires_a_trained_table(workspace) -> None:
    shortlist = with_ask_cost(top_per_group(load_scored_players("val", root=workspace)))
    with pytest.raises(InvalidParameterError, match="trained q_table"):
        src.policy.bid.simulate_transfer_window(shortlist, 80 * MILLION, "epsilon_greedy", n_episodes=5)


def test_epsilon_greedy_does_not_update_the_table(workspace) -> None:
    shortlist = with_ask_cost(top_per_group(load_scored_players("val", root=workspace)))
    table = src.policy.bid.train_q_table(shortlist, 80 * MILLION, n_episodes=20)
    before = dict(table)
    src.policy.bid.simulate_transfer_window(shortlist, 80 * MILLION, "epsilon_greedy", n_episodes=20, q_table=table)
    assert table == before


def test_q_key_encoding_round_trips() -> None:
    state = ("FWD", 7, (2, 0, 1), 2)
    assert _decode_key(_encode_key(state, "bid")) == (state, "bid")
    empty = ("FWD", 0, (), -1)
    assert _decode_key(_encode_key(empty, "pass")) == (empty, "pass")


# --- API inputs are honoured and artifacts are not overwritten -------------------

from fastapi.testclient import TestClient  # noqa: E402

from service.main import app  # noqa: E402

client = TestClient(app)


def test_search_route_uses_posted_shortlist_and_leaves_artifact_alone(workspace) -> None:
    ids = [1000 + i for i in range(len(TEST_PLAYERS))]
    response = client.post(
        "/v1/search/xi",
        json={"club_id": 7, "season": 2024, "shortlist_player_ids": ids[:11]},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["club_id"] == 7
    assert body["shortlist_source"] == "explicit_ids"
    assert body["shortlist_player_ids"] == ids[:11]
    assert not (workspace / "search" / "best_xi.json").exists()


def test_search_route_rejects_unknown_player_ids(workspace) -> None:
    ids = [1000 + i for i in range(10)] + [999_999]
    response = client.post(
        "/v1/search/xi",
        json={"club_id": 7, "season": 2024, "shortlist_player_ids": ids},
    )
    assert response.status_code == 422
    assert "999999" in response.json()["detail"]


def test_squad_route_uses_posted_budget_and_leaves_artifact_alone(workspace) -> None:
    response = client.post(
        "/v1/squad/allocate",
        json={"club_id": 7, "season": 2023, "budget_eur": 1_000 * MILLION},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["manifest"]["budget_eur"] == 1_000 * MILLION
    assert body["manifest"]["budget_source"] == "argument"
    assert body["manifest"]["mip"]["status"] == "optimal"
    assert len(body["squad"]) >= 11
    assert not (workspace / "optimize" / "squad.csv").exists()


# --- policy holes ----------------------------------------------------------------

def test_export_policy_trains_every_hole(workspace) -> None:
    path = src.policy.bid.export_policy()
    comparison = pd.read_csv(path.parent / "policy_comparison.csv")
    assert set(comparison["hole"]) == set(src.policy.bid.POLICY_HOLES)
    payload = json.loads(path.read_text())
    assert set(payload["holes"]) == set(src.policy.bid.POLICY_HOLES)
    trained = {key.split("|")[0] for key in payload["entries"]}
    assert trained == set(src.policy.bid.POLICY_HOLES)
    assert (workspace / "figures" / "policy_regret.png").is_file()
    assert payload["format"] == "q_table_v2"
    assert payload["score_bin_source"] == "p_undervalued"
    assert set(payload["score_edges"]) == set(src.policy.bid.POLICY_HOLES)
    assert payload["greedy_ranked_by"] == dict.fromkeys(src.policy.bid.POLICY_HOLES, "p_undervalued")


def test_decide_bid_rejects_an_untrained_hole() -> None:
    table = {(("FWD", 3, (), -1), "bid"): 2.0}
    with pytest.raises(InvalidParameterError, match="No trained policy for hole 'ST'"):
        decide_bid(1, 25 * MILLION, "ST", q_table=table)
    decision = decide_bid(1, 25 * MILLION, "FWD", q_table=table)
    assert decision["action"] in {"bid", "pass"}


def test_policy_route_returns_422_for_untrained_hole(workspace) -> None:
    src.policy.bid.export_policy()
    ok = client.post("/v1/policy/bid", json={"player_id": 1001, "remaining_budget_eur": 25 * MILLION, "position_hole": "DEF"})
    assert ok.status_code == 200
    assert "score_bin=" in ok.json()["rationale"]
    bad = client.post("/v1/policy/bid", json={"player_id": 1001, "remaining_budget_eur": 25 * MILLION, "position_hole": "ST"})
    assert bad.status_code == 422


def test_policy_route_returns_422_for_an_unscored_player(workspace) -> None:
    src.policy.bid.export_policy()
    response = client.post("/v1/policy/bid", json={"player_id": 999_999, "remaining_budget_eur": 25 * MILLION, "position_hole": "FWD"})
    assert response.status_code == 422
    assert "999999" in response.json()["detail"]


def test_decide_bid_uses_the_players_score_bin(workspace) -> None:
    src.policy.bid.export_policy()
    decision = decide_bid(1001, 50 * MILLION, "DEF")  # 1001 has p_undervalued 0.3
    assert "score_bin=" in decision["rationale"]
    assert "score_bin=unknown" not in decision["rationale"]


def test_old_policy_artifact_format_is_rejected(workspace) -> None:
    path = workspace / "policy" / "q_table.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"format": "q_table_v1", "entries": {}}), encoding="utf-8")
    with pytest.raises(InvalidParameterError, match="rerun"):
        _load_q_table()


# --- sensitivity sweeps ------------------------------------------------------------

def test_budget_sweep_reports_players_bought_and_comparability(workspace) -> None:
    from src.sensitivity import run_budget_sensitivity

    frame = run_budget_sensitivity(budgets=(1 * MILLION, 1_000 * MILLION))
    poor, rich = frame.iloc[0], frame.iloc[1]
    assert poor["mip_status"] == "infeasible"
    assert pd.isna(poor["mip_quality"]) and pd.isna(poor["quality_gap"])
    assert not poor["comparable"]
    assert poor["greedy_n_players"] < 11  # kept, not blanked: it shows how far greedy got
    assert rich["mip_status"] == "optimal" and rich["greedy_n_players"] == 11
    assert rich["comparable"]
    assert rich["quality_gap"] >= -1e-6
    assert rich["min_feasible_budget_eur"] > 0


def test_cap_sweep_reports_both_searches_at_each_cap(workspace) -> None:
    frame = src.search.xi.run_cap_sensitivity(caps=(50, 500))
    assert list(frame["expansion_cap"]) == [50, 500]
    assert {"bfs_quality", "astar_quality", "bfs_hit_cap", "astar_hit_cap"} <= set(frame.columns)
    assert (frame["astar_nodes"] <= frame["expansion_cap"]).all()


def test_simplex_demo_counts_pivots_not_tableaux(tmp_path, monkeypatch) -> None:
    import json

    import importlib

    simplex_module = importlib.import_module("src.optimize.simplex")

    monkeypatch.setattr(simplex_module, "OUTPUTS", tmp_path)
    payload = json.loads(simplex_module.export_simplex_demo().read_text(encoding="utf-8"))
    assert payload["status"] == "optimal"
    assert payload["x"] == [2.0, 2.0] and payload["objective_value"] == 10.0
    assert len(payload["tableau_history"]) == payload["pivots"] + 1
    assert payload["pivots"] == 2


def test_repo_relative_keeps_artifacts_machine_independent(tmp_path) -> None:
    from src.common.config import OUTPUTS, repo_relative

    assert repo_relative(OUTPUTS / "figures" / "a.png") == "outputs/figures/a.png"
    assert repo_relative(tmp_path / "a.png") == str(tmp_path / "a.png")


def test_split_check_compares_val_and_test_without_touching_figures(workspace) -> None:
    from src.sensitivity import run_split_check

    frame = run_split_check()
    assert list(frame["split"]) == ["val", "test"]
    assert (frame["astar_filled"] == 11).all()
    assert (frame["astar_quality"] >= frame["bfs_quality"]).all()
    assert (frame["mip_quality"] >= frame["greedy_quality"] - 1e-6).all()
    assert not (workspace / "figures").exists()  # the check must not overwrite comparison figures


def test_wrong_season_for_the_shortlist_split_is_a_clear_error(workspace) -> None:
    # The default shortlist is validation (2023), so a test season has no rows to draw from.
    with pytest.raises(InvalidParameterError, match="validation|val split|covers season"):
        src.optimize.squad.run_squad(season=2024, budget_eur=1_000 * MILLION)
    with pytest.raises(InvalidParameterError, match="covers season"):
        src.search.xi.export_best_xi(season=2024)
    response = client.post(
        "/v1/squad/allocate",
        json={"club_id": 7, "season": 2024, "budget_eur": 1_000 * MILLION},
    )
    assert response.status_code == 422
    assert "2023" in response.json()["detail"]


def test_lab_form_defaults_match_the_validation_season() -> None:
    import re

    from src.common.config import VAL_SEASONS

    page = client.get("/").text
    for form in ("search-form", "squad-form"):
        block = page.split(f'id="{form}"', 1)[1].split("</form>", 1)[0]
        season = re.search(r'name="season"[^>]*value="(\d+)"', block)
        assert season and int(season.group(1)) == VAL_SEASONS[0], form
    shortlist = re.search(r'<textarea name="shortlist"[^>]*>([^<]*)</textarea>', page)
    ids = [int(item) for item in shortlist.group(1).split(",")]
    assert 11 <= len(ids) <= 40 and len(set(ids)) == len(ids)


def test_search_form_default_ids_exist_for_the_default_season() -> None:
    import re

    from src.artifacts import artifact_path
    from src.common.config import OUTPUTS, VAL_SEASONS
    from src.common.scored_players import load_scored_players

    if not (artifact_path("scores").is_file() and (OUTPUTS / "splits/player_season_split.parquet").is_file()):
        pytest.skip("scores export not present")
    shortlist = re.search(r'<textarea name="shortlist"[^>]*>([^<]*)</textarea>', client.get("/").text)
    ids = {int(item) for item in shortlist.group(1).split(",")}
    pool = load_scored_players(None, VAL_SEASONS[0], root=OUTPUTS)
    assert ids <= set(pool["player_id"].astype(int)), sorted(ids - set(pool["player_id"].astype(int)))
