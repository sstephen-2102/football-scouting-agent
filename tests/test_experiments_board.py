"""Experiment Board: report loader and /v1/experiments routes (reads exported files only)."""

import importlib
import json

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from service.main import app

client = TestClient(app)
loader = importlib.import_module("src.common.experiment_results")


@pytest.fixture
def report_dirs(tmp_path, monkeypatch):
    experiments = tmp_path / "experiments"
    figures = tmp_path / "figures"
    experiments.mkdir()
    figures.mkdir()
    monkeypatch.setattr(loader, "EXPERIMENTS_DIR", experiments)
    monkeypatch.setattr(loader, "FIGURES_DIR", figures)
    return experiments, figures


def _write_val_report(experiments, figures):
    table = pd.DataFrame(
        {"mae_eur": [9e6, 8.6e6], "rmse_eur": [12e6, 11e6], "spearman": [0.5, 0.665], "n": [100, 100]},
        index=pd.Index(["R0", "R1"], name="model"),
    )
    table.to_csv(experiments / "model_comparison_val.csv")
    (experiments / "best_params_val.json").write_text(json.dumps({"S1_vs_R1": "R1"}))
    pd.DataFrame({"feature": ["prev_value_eur"], "importance_mean": [0.12]}).to_csv(
        experiments / "permutation_importance_val.csv", index=False
    )
    (figures / "r0_vs_r1_val.png").write_bytes(b"\x89PNG\r\n\x1a\n")


def test_loader_returns_none_without_report(report_dirs) -> None:
    assert loader.load_experiment_report() is None
    assert loader.figure_path("pr_roc") is None


def test_loader_reads_validation_report(report_dirs) -> None:
    experiments, figures = report_dirs
    _write_val_report(experiments, figures)
    report = loader.load_experiment_report()
    assert report["split"] == "val"
    assert list(report["comparison"].index) == ["R0", "R1"]
    assert report["params"]["S1_vs_R1"] == "R1"
    assert report["importance"]["feature"].tolist() == ["prev_value_eur"]
    assert loader.figure_path("r0_vs_r1").name == "r0_vs_r1_val.png"
    assert loader.figure_path("pr_roc") is None


def test_loader_prefers_canonical_test_files(report_dirs) -> None:
    experiments, figures = report_dirs
    _write_val_report(experiments, figures)
    (experiments / "model_comparison.csv").write_text("model,mae_eur\nR1,1\n")
    (experiments / "best_params.json").write_text("{}")
    report = loader.load_experiment_report()
    assert report["split"] == "test"
    assert loader.figure_path("r0_vs_r1") is None  # no canonical figure yet


def test_loader_rejects_unknown_figure(report_dirs) -> None:
    with pytest.raises(KeyError):
        loader.figure_path("secret")


def test_route_503_until_exported(report_dirs) -> None:
    response = client.get("/v1/experiments")
    assert response.status_code == 503
    assert response.json()["detail"]["producer"] == "python -m src.pipeline score"


def test_route_returns_report(report_dirs) -> None:
    experiments, figures = report_dirs
    _write_val_report(experiments, figures)
    body = client.get("/v1/experiments").json()
    assert body["status"] == "ok"
    assert body["split"] == "val"
    assert [row["model"] for row in body["comparison"]] == ["R0", "R1"]
    assert body["params"]["S1_vs_R1"] == "R1"
    assert body["importance"][0]["feature"] == "prev_value_eur"
    assert body["figure_urls"]["r0_vs_r1"] == "/v1/experiments/figure/r0_vs_r1"


def test_figure_route(report_dirs) -> None:
    experiments, figures = report_dirs
    _write_val_report(experiments, figures)
    ok = client.get("/v1/experiments/figure/r0_vs_r1")
    assert ok.status_code == 200
    assert ok.headers["content-type"] == "image/png"
    assert client.get("/v1/experiments/figure/pr_roc").status_code == 503
    assert client.get("/v1/experiments/figure/other").status_code == 404
