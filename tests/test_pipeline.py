"""Pipeline CLI status does not require the Kaggle download."""

import sys

from src.artifacts import artifact_status
from src.pipeline import EXPORTS, main


def test_artifact_owners_and_member_stubs_missing(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr("src.artifacts.OUTPUTS", tmp_path)
    status = artifact_status()
    assert status["split"]["owner"] == "shared"
    assert status["archetypes"]["owner"] == "member_a"
    assert status["scores"]["owner"] == "member_b"
    assert status["policy"]["owner"] == "member_c"
    # Nothing is exported under the empty tmp outputs directory, so the artifact is not ready.
    assert status["archetypes"]["ready"] is False


def test_export_commands_are_wired() -> None:
    assert set(EXPORTS) == {
        "build-seasons",
        "cluster",
        "forecast",
        "score",
        "score-test",
        "search-xi",
        "allocate",
        "policy",
        "simplex-demo",
        "sensitivity",
    }


def test_cluster_command_calls_its_export(monkeypatch, tmp_path, capsys) -> None:
    destination = tmp_path / "archetypes.parquet"
    monkeypatch.setitem(EXPORTS, "cluster", lambda: destination)
    monkeypatch.setattr(sys, "argv", ["pipeline", "cluster"])
    main()
    assert str(destination) in capsys.readouterr().out
