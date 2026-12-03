"""Member B — S1 LSTM or 1D-CNN on last-k appearances. Not a portrait CNN.

Input windows are the last `k` appearances of a player before the season cutoff, with
five channels: minutes_played, goals, assists, yellow_cards, red_cards. The model
predicts the log of next season's value, the same target as R1.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn

from src.common.config import RANDOM_STATE, SEQUENCE_WINDOW
from src.common.exceptions import InvalidParameterError, LeakageError
from src.data.seasons import season_end_date

CHANNELS = ("minutes_played", "goals", "assists", "yellow_cards", "red_cards")
HIDDEN_UNITS = 32
EPOCHS = 20  # chosen on validation: 10-80 epochs are within 0.02 Spearman; 20 is best for the LSTM
BATCH_SIZE = 64
LEARNING_RATE = 1e-3


def last_k_appearance_windows(
    appearances: pd.DataFrame,
    player_seasons: pd.DataFrame,
    k: int = SEQUENCE_WINDOW,
) -> tuple[np.ndarray, pd.Series]:
    """Return (X, y) with X shaped (n, k, 5) and y = `log_next_value`, aligned to X.

    Each window holds the last `k` appearances dated on or before the season cutoff
    (`season_end_date(season)`), oldest first, left-padded with zeros. Rows without a
    next-season target are dropped; `y.index` says which player-seasons remain.
    """
    if k < 1:
        raise InvalidParameterError("k must be at least 1.")
    required = {"player_id", "season", "log_next_value"}
    if not required <= set(player_seasons.columns):
        raise InvalidParameterError(f"player_seasons needs columns {sorted(required)}.")
    missing = [column for column in ("date", "player_id", *CHANNELS) if column not in appearances.columns]
    if missing:
        raise InvalidParameterError(f"appearances is missing columns {missing}.")

    targets = player_seasons.dropna(subset=["log_next_value"])
    history = _appearance_history(appearances)

    windows = np.zeros((len(targets), k, len(CHANNELS)), dtype=np.float32)
    for row, (index, season, player_id) in enumerate(
        zip(targets.index, targets["season"], targets["player_id"], strict=True)
    ):
        cutoff = np.datetime64(season_end_date(int(season)))
        dates, values = history.get(int(player_id), (np.empty(0, dtype="datetime64[D]"), None))
        end = int(np.searchsorted(dates, cutoff, side="right"))
        if end and dates[end - 1] > cutoff:  # guard: a window may never reach past the cutoff
            raise LeakageError(f"Window for player {player_id} runs past the {season} cutoff.")
        start = max(0, end - k)
        taken = values[start:end] if values is not None else np.zeros((0, len(CHANNELS)))
        if len(taken):
            windows[row, k - len(taken) :] = taken

    return windows, targets["log_next_value"].astype(float).rename("log_next_value")


def _appearance_history(appearances: pd.DataFrame) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Per player: dates (sorted, day precision) and the channel matrix in the same order."""
    frame = appearances[["player_id", "date", *CHANNELS]].copy()
    frame["date"] = pd.to_datetime(frame["date"]).dt.floor("D")
    frame = frame.sort_values(["player_id", "date"], kind="stable")
    history: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for player_id, group in frame.groupby("player_id", sort=False):
        dates = group["date"].to_numpy(dtype="datetime64[D]")
        values = group[list(CHANNELS)].to_numpy(dtype=np.float64)
        history[int(player_id)] = (dates, values)
    return history


class SequenceValueModel:
    """A fitted LSTM or 1D-CNN. `predict(X)` takes windows and returns log values."""

    def __init__(
        self,
        network: nn.Module,
        kind: str,
        channel_mean: np.ndarray,
        channel_std: np.ndarray,
        target_mean: float,
        target_std: float,
        train_losses: list[float],
    ) -> None:
        self.network = network
        self.kind = kind
        self.channel_mean = channel_mean
        self.channel_std = channel_std
        self.target_mean = target_mean
        self.target_std = target_std
        self.train_losses = train_losses

    def predict(self, X: Any) -> np.ndarray:
        windows = _as_windows(X)
        scaled = _scale(windows, self.channel_mean, self.channel_std)
        self.network.eval()
        with torch.no_grad():
            output = self.network(torch.from_numpy(scaled)).squeeze(-1).numpy()
        return output * self.target_std + self.target_mean


class _LSTMNet(nn.Module):
    def __init__(self, channels: int, dropout: float) -> None:
        super().__init__()
        self.lstm = nn.LSTM(channels, HIDDEN_UNITS, num_layers=1, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(HIDDEN_UNITS, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, (hidden, _) = self.lstm(x)
        return self.head(self.dropout(hidden[-1]))


class _Conv1dNet(nn.Module):
    def __init__(self, channels: int, dropout: float) -> None:
        super().__init__()
        self.conv = nn.Conv1d(channels, HIDDEN_UNITS, kernel_size=3, padding=1)
        self.activation = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Linear(HIDDEN_UNITS, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Input is (batch, time, channels); convolve over time.
        features = self.activation(self.conv(x.transpose(1, 2)))
        pooled = self.pool(self.dropout(features)).squeeze(-1)
        return self.head(pooled)


def _as_windows(X: Any) -> np.ndarray:
    windows = np.asarray(X, dtype=np.float32)
    if windows.ndim != 3 or windows.shape[2] != len(CHANNELS):
        raise InvalidParameterError(f"X must be shaped (n, k, {len(CHANNELS)}).")
    return windows


def _scale(windows: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    # Counts are log1p-compressed, then standardised with training statistics only.
    return ((np.log1p(windows) - mean) / std).astype(np.float32)


def _fit_sequence_model(
    kind: str,
    x_train: Any,
    y_train: Any,
    dropout: float,
    random_state: int,
) -> SequenceValueModel:
    if not 0.0 <= float(dropout) < 1.0:
        raise InvalidParameterError("dropout must be in [0, 1).")
    windows = _as_windows(x_train)
    target = np.asarray(y_train, dtype=np.float32)
    if len(target) != len(windows):
        raise InvalidParameterError("x_train and y_train must have the same length.")
    if len(windows) == 0:
        raise InvalidParameterError("Training needs at least one window.")

    torch.manual_seed(random_state)
    rng = np.random.default_rng(random_state)

    logged = np.log1p(windows)
    channel_mean = logged.mean(axis=(0, 1)).astype(np.float32)
    channel_std = (logged.std(axis=(0, 1)) + 1e-6).astype(np.float32)
    scaled = _scale(windows, channel_mean, channel_std)

    target_mean = float(target.mean())
    target_std = float(target.std() + 1e-6)
    standardised = (target - target_mean) / target_std

    network: nn.Module = (
        _LSTMNet(len(CHANNELS), dropout) if kind == "lstm" else _Conv1dNet(len(CHANNELS), dropout)
    )
    optimiser = torch.optim.Adam(network.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.MSELoss()
    inputs = torch.from_numpy(scaled)
    labels = torch.from_numpy(standardised).unsqueeze(-1)

    losses: list[float] = []
    for _ in range(EPOCHS):
        network.train()
        order = rng.permutation(len(inputs))
        epoch_loss = 0.0
        for start in range(0, len(order), BATCH_SIZE):
            batch = order[start : start + BATCH_SIZE]
            optimiser.zero_grad()
            loss = loss_fn(network(inputs[batch]), labels[batch])
            loss.backward()
            optimiser.step()
            epoch_loss += float(loss.item()) * len(batch)
        losses.append(epoch_loss / len(order))

    return SequenceValueModel(
        network, kind, channel_mean, channel_std, target_mean, target_std, losses
    )


def fit_lstm_value(
    x_train: Any,
    y_train: Any,
    dropout: float = 0.2,
    random_state: int = RANDOM_STATE,
) -> Any:
    """LSTM on appearance windows. Dropout required. Batch norm optional."""
    return _fit_sequence_model("lstm", x_train, y_train, dropout, random_state)


def fit_conv1d_value(
    x_train: Any,
    y_train: Any,
    dropout: float = 0.2,
    random_state: int = RANDOM_STATE,
) -> Any:
    """1D-CNN on appearance windows (tabular sequences, not images)."""
    return _fit_sequence_model("conv1d", x_train, y_train, dropout, random_state)


def compare_sequence_to_tabular(
    sequence_metrics: dict,
    tabular_metrics: dict,
) -> dict:
    """S1 vs R1 on the same test players. Negative results stay in scope."""
    if sequence_metrics.get("n") != tabular_metrics.get("n"):
        raise InvalidParameterError("S1 and R1 must be scored on the same test players.")
    if "spearman" not in sequence_metrics or "spearman" not in tabular_metrics:
        raise InvalidParameterError("Both metric blocks need a `spearman` value.")
    s1 = float(sequence_metrics["spearman"])
    r1 = float(tabular_metrics["spearman"])
    winner = "S1" if s1 > r1 else "R1" if r1 > s1 else "tie"
    return {
        "S1": sequence_metrics,
        "R1": tabular_metrics,
        "winner": winner,
        "spearman_gap": s1 - r1,
    }
