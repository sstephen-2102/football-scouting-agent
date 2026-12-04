"""HTTP service contract tests (no Transfermarkt download)."""

from fastapi.testclient import TestClient

from service.main import app

client = TestClient(app)


def test_health() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_meta_and_agent() -> None:
    meta = client.get("/v1/meta").json()
    assert meta["dataset"] == "davidcariboo/player-scores"
    assert meta["big5"] == ["GB1", "ES1", "IT1", "L1", "FR1"]
    assert meta["team"]["member_c"] == "Sanjay Varghese Stephen"
    assert meta["team"]["member_a"] == "Arunava Banerjee"
    assert meta["team"]["member_b"] == "Binish Hamdani"
    agent = client.get("/v1/agent").json()
    assert "performance" in agent["peas"]
    assert "not transfer advice" in agent["disclaimer"]
    assert len(agent["dimensions"]) == 10


def test_status_lists_all_artifacts() -> None:
    payload = client.get("/v1/status").json()
    assert set(payload["artifacts"]) >= {
        "split",
        "archetypes",
        "forecast",
        "scores",
        "search",
        "squad",
        "policy",
    }


def test_scores_are_unavailable_until_pipeline_runs(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr("service.deps.artifact_path", lambda name: tmp_path / "missing.file")
    response = client.get("/v1/scores/418560")
    assert response.status_code == 503
    detail = response.json()["detail"]
    assert detail["owner"] == "member_b"
    assert detail["artifact"] == "scores"


def test_index_page_is_served() -> None:
    response = client.get("/")
    assert response.status_code == 200
    assert b"Football Scouting Agent" in response.content
    for label in (
        b"Executive Dashboard",
        b"Archetype Lab",
        b"Experiment Board",
        b"Search Lab",
        b"Squad Builder",
        b"Bid Policy",
        b"Simplex Lab",
        b"Sensitivity",
    ):
        assert label in response.content


def test_lab_assets_are_served() -> None:
    css = client.get("/static/app.css")
    script = client.get("/static/app.js")
    assert css.status_code == 200
    assert "sidebar" in css.text
    assert script.status_code == 200
    assert "ARTIFACT_FOR_PAGE" in script.text


def test_lab_pages_render_artifacts_not_placeholders() -> None:
    page = client.get("/").text
    script = client.get("/static/app.js").text
    for name in ("archetypes", "forecast"):
        assert f'id="{name}-body"' in page
        assert f"render{name.capitalize()}" in script
    assert "this page will show" not in page


def test_policy_route_serves_the_saved_q_table(monkeypatch, tmp_path) -> None:
    # Search and squad routes recompute from scores and are covered in test_exports_c.py.
    import json

    scores_file = tmp_path / "player_scores.parquet"
    scores_file.write_bytes(b"placeholder")
    policy_file = tmp_path / "q_table.json"
    policy_file.write_text(
        json.dumps(
            {
                "format": "q_table_v2",
                "budget_eur": 80_000_000.0,
                "budget_bin_eur": 5_000_000,
                "actions": ["bid", "pass"],
                "holes": ["FWD"],
                "score_bins": 3,
                "score_edges": {},
                "entries": {"FWD|5||-1|bid": 12.0, "FWD|5||-1|pass": 1.0},
            }
        ),
        encoding="utf-8",
    )
    mapping = {"scores": scores_file, "policy": policy_file}
    monkeypatch.setattr("service.deps.artifact_path", lambda name: mapping[name])
    monkeypatch.setattr("src.policy.bid.artifact_path", lambda name: mapping[name])
    monkeypatch.setattr("src.policy.bid._lookup_p_undervalued", lambda player_id: None)

    bid_resp = client.post(
        "/v1/policy/bid",
        json={"player_id": 418560, "remaining_budget_eur": 25_000_000.0, "position_hole": "FWD"},
    )
    assert bid_resp.status_code == 200
    assert bid_resp.json()["action"] == "bid"


def test_bid_form_offers_only_trained_holes() -> None:
    page = client.get("/").text
    form = page[page.index('id="policy-form"'): page.index('id="policy-result"')]
    for hole in ("FWD", "MID", "DEF", "GK"):
        assert f"<option>{hole}</option>" in form
    for stale in ("ST", "CM", "CB", "RW", "LW"):
        assert f"<option>{stale}</option>" not in form


def _point_artifacts_at(monkeypatch, mapping) -> None:
    lookup = lambda name: mapping[name]  # noqa: E731
    monkeypatch.setattr("service.deps.artifact_path", lookup)
    monkeypatch.setattr("service.routes.capabilities.artifact_path", lookup)


def test_simplex_and_sensitivity_routes_are_503_until_exported(monkeypatch, tmp_path) -> None:
    _point_artifacts_at(
        monkeypatch,
        {"simplex": tmp_path / "optimize" / "none.json", "sensitivity": tmp_path / "sensitivity" / "none.csv"},
    )
    for path, artifact in (("/v1/simplex", "simplex"), ("/v1/sensitivity", "sensitivity")):
        response = client.get(path)
        assert response.status_code == 503
        assert response.json()["detail"]["artifact"] == artifact
        assert response.json()["detail"]["owner"] == "member_c"


def test_simplex_route_returns_the_saved_demo(monkeypatch, tmp_path) -> None:
    import json

    demo = {"status": "optimal", "x": [2.0, 2.0], "objective_value": 10.0, "pivots": 2, "tableau_history": [[[1.0]]]}
    path = tmp_path / "optimize" / "simplex_demo.json"
    path.parent.mkdir()
    path.write_text(json.dumps(demo), encoding="utf-8")
    _point_artifacts_at(monkeypatch, {"simplex": path})
    body = client.get("/v1/simplex").json()
    assert body["status"] == "ok" and body["solver_status"] == "optimal"
    assert body["pivots"] == 2 and body["x"] == [2.0, 2.0]


def test_sensitivity_route_returns_both_sweeps_with_nulls_for_gaps(monkeypatch, tmp_path) -> None:
    import pandas as pd

    root = tmp_path / "sensitivity"
    root.mkdir()
    budget = pd.DataFrame(
        {
            "budget_eur": [200e6, 400e6],
            "mip_status": ["infeasible", "optimal"],
            "mip_n_players": [0, 11],
            "mip_quality": [float("nan"), 587e6],
            "greedy_n_players": [3, 5],
            "greedy_quality": [237e6, 452e6],
            "comparable": [False, False],
            "quality_gap": [float("nan"), 135e6],
            "min_feasible_budget_eur": [356e6, 356e6],
        }
    )
    budget.to_csv(root / "budget_sensitivity.csv", index=False)
    (tmp_path / "figures").mkdir()
    (tmp_path / "figures" / "budget_sensitivity.png").write_bytes(b"\x89PNG")
    _point_artifacts_at(monkeypatch, {"sensitivity": root / "budget_sensitivity.csv"})

    body = client.get("/v1/sensitivity").json()
    assert body["budget"][0]["mip_quality"] is None and body["budget"][1]["quality_gap"] == 135e6
    assert body["caps"] == []  # the cap sweep is optional until it has been run
    assert client.get("/v1/sensitivity/budget-figure").status_code == 200
    assert client.get("/v1/sensitivity/cap-figure").status_code == 503


def test_score_route_returns_saved_seasons(monkeypatch, tmp_path) -> None:
    import pandas as pd

    path = tmp_path / "player_scores.parquet"
    pd.DataFrame(
        {
            "player_id": [7, 7, 8],
            "season": [2024, 2023, 2023],
            "split": ["test", "val", "val"],
            "pred_value": [3.0e7, 2.0e7, 1.0e7],
            "p_undervalued": [0.4, float("nan"), 0.1],
        }
    ).to_parquet(path, index=False)
    _point_artifacts_at(monkeypatch, {"scores": path})
    monkeypatch.setattr("src.common.score_lookup.artifact_path", lambda name: path)

    body = client.get("/v1/scores/7").json()
    assert body["player_id"] == 7
    assert [row["season"] for row in body["seasons"]] == [2023, 2024]  # oldest first
    assert client.get("/v1/scores/99").status_code == 404
    assert client.get("/v1/scores/0").status_code == 422
