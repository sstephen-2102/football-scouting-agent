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
        static_mean: np.ndarray | None = None,
        static_std: np.ndarray | None = None,
    ) -> None:
        self.network = network
        self.kind = kind
        self.channel_mean = channel_mean
        self.channel_std = channel_std
        self.target_mean = target_mean
        self.target_std = target_std
        self.train_losses = train_losses
        self.static_mean = static_mean
        self.static_std = static_std

    def predict(self, X: Any, static: Any = None) -> np.ndarray:
        """Log values for windows `X`. `static` is required if the model was fitted with it."""
        windows = _as_windows(X)
        scaled = _scale(windows, self.channel_mean, self.channel_std)
        static_scaled = self._scale_static(static, len(windows))
        self.network.eval()
        with torch.no_grad():
            inputs = torch.from_numpy(scaled)
            output = (
                self.network(inputs, torch.from_numpy(static_scaled))
                if static_scaled is not None
                else self.network(inputs)
            ).squeeze(-1).numpy()
        return output * self.target_std + self.target_mean

    def _scale_static(self, static: Any, n: int) -> np.ndarray | None:
        if self.static_mean is None:
            if static is not None:
                raise InvalidParameterError("This model was fitted without tabular features.")
            return None
        if static is None:
            raise InvalidParameterError("This model needs the tabular features passed as `static`.")
        values = np.asarray(static, dtype=np.float32)
        if values.shape != (n, len(self.static_mean)):
            raise InvalidParameterError(f"static must be shaped ({n}, {len(self.static_mean)}).")
        return _scale_static(values, self.static_mean, self.static_std)


class _LSTMNet(nn.Module):
    """LSTM over the windows; optional tabular features are appended to the last hidden state."""

    def __init__(self, channels: int, dropout: float, static_dim: int = 0) -> None:
        super().__init__()
        self.static_dim = static_dim
        self.lstm = nn.LSTM(channels, HIDDEN_UNITS, num_layers=1, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(HIDDEN_UNITS + static_dim, 1)

    def forward(self, x: torch.Tensor, static: torch.Tensor | None = None) -> torch.Tensor:
        _, (hidden, _) = self.lstm(x)
        features = hidden[-1]
        if self.static_dim:
            features = torch.cat([features, static], dim=1)
        return self.head(self.dropout(features))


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


def _scale_static(values: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    # Missing tabular values become the training mean (zero after standardising).
    return np.nan_to_num((values - mean) / std, nan=0.0).astype(np.float32)


def _fit_sequence_model(
    kind: str,
    x_train: Any,
    y_train: Any,
    dropout: float,
    random_state: int,
    static_train: Any = None,
) -> SequenceValueModel:
    if not 0.0 <= float(dropout) < 1.0:
        raise InvalidParameterError("dropout must be in [0, 1).")
    windows = _as_windows(x_train)
    target = np.asarray(y_train, dtype=np.float32)
    if len(target) != len(windows):
        raise InvalidParameterError("x_train and y_train must have the same length.")
    if len(windows) == 0:
        raise InvalidParameterError("Training needs at least one window.")
    if static_train is not None and kind != "lstm":
        raise InvalidParameterError("Tabular features are only supported by the LSTM.")
    static_mean = static_std = statics = None
    if static_train is not None:
        values = np.asarray(static_train, dtype=np.float32)
        if values.shape[0] != len(windows) or values.ndim != 2:
            raise InvalidParameterError("static_train must be shaped (n, features) with n windows.")
        static_mean = np.nanmean(values, axis=0).astype(np.float32)
        static_std = (np.nanstd(values, axis=0) + 1e-6).astype(np.float32)
        statics = torch.from_numpy(_scale_static(values, static_mean, static_std))

    torch.manual_seed(random_state)
    rng = np.random.default_rng(random_state)

    logged = np.log1p(windows)
    channel_mean = logged.mean(axis=(0, 1)).astype(np.float32)
    channel_std = (logged.std(axis=(0, 1)) + 1e-6).astype(np.float32)
    scaled = _scale(windows, channel_mean, channel_std)

    target_mean = float(target.mean())
    target_std = float(target.std() + 1e-6)
    standardised = (target - target_mean) / target_std

    static_dim = 0 if statics is None else statics.shape[1]
    network: nn.Module = (
        _LSTMNet(len(CHANNELS), dropout, static_dim)
        if kind == "lstm"
        else _Conv1dNet(len(CHANNELS), dropout)
    )
    inputs = (torch.from_numpy(scaled),) if statics is None else (torch.from_numpy(scaled), statics)
    labels = torch.from_numpy(standardised).unsqueeze(-1)
    losses = _train(network, inputs, labels, rng)

    return SequenceValueModel(
        network,
        kind,
        channel_mean,
        channel_std,
        target_mean,
        target_std,
        losses,
        static_mean=static_mean,
        static_std=static_std,
    )


def _train(
    network: nn.Module,
    inputs: tuple[torch.Tensor, ...],
    labels: torch.Tensor,
    rng: np.random.Generator,
) -> list[float]:
    """Adam on MSE for EPOCHS epochs. `inputs` are passed to the network in order, one batch at a time."""
    optimiser = torch.optim.Adam(network.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.MSELoss()
    losses: list[float] = []
    for _ in range(EPOCHS):
        network.train()
        order = rng.permutation(len(labels))
        epoch_loss = 0.0
        for start in range(0, len(order), BATCH_SIZE):
            batch = order[start : start + BATCH_SIZE]
            optimiser.zero_grad()
            output = network(*(tensor[batch] for tensor in inputs))
            loss = loss_fn(output, labels[batch])
            loss.backward()
            optimiser.step()
            epoch_loss += float(loss.item()) * len(batch)
        losses.append(epoch_loss / len(order))
    return losses


class _TabularNet(nn.Module):
    """Control for S1: the same hidden width, dropout and head as the LSTM, fed the tabular features only."""

    def __init__(self, features: int, dropout: float) -> None:
        super().__init__()
        self.hidden = nn.Linear(features, HIDDEN_UNITS)
        self.activation = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(HIDDEN_UNITS, 1)

    def forward(self, static: torch.Tensor) -> torch.Tensor:
        return self.head(self.dropout(self.activation(self.hidden(static))))


class TabularValueModel:
    """The tabular-only control. `predict(static)` takes the (n, features) matrix and returns log values."""

    def __init__(
        self,
        network: nn.Module,
        static_mean: np.ndarray,
        static_std: np.ndarray,
        target_mean: float,
        target_std: float,
        train_losses: list[float],
    ) -> None:
        self.network = network
        self.static_mean = static_mean
        self.static_std = static_std
        self.target_mean = target_mean
        self.target_std = target_std
        self.train_losses = train_losses

    def predict(self, static: Any) -> np.ndarray:
        values = np.asarray(static, dtype=np.float32)
        if values.ndim != 2 or values.shape[1] != len(self.static_mean):
            raise InvalidParameterError(f"static must be shaped (n, {len(self.static_mean)}).")
        scaled = _scale_static(values, self.static_mean, self.static_std)
        self.network.eval()
        with torch.no_grad():
            output = self.network(torch.from_numpy(scaled)).squeeze(-1).numpy()
        return output * self.target_std + self.target_mean


def fit_tabular_value(
    static_train: Any,
    y_train: Any,
    dropout: float = 0.2,
    random_state: int = RANDOM_STATE,
) -> TabularValueModel:
    """Tabular-only control for S1: same features, schedule and head as the LSTM, but no appearance windows."""
    if not 0.0 <= float(dropout) < 1.0:
        raise InvalidParameterError("dropout must be in [0, 1).")
    values = np.asarray(static_train, dtype=np.float32)
    target = np.asarray(y_train, dtype=np.float32)
    if values.ndim != 2 or len(values) != len(target):
        raise InvalidParameterError("static_train must be (n, features) with one target per row.")
    if len(values) == 0:
        raise InvalidParameterError("Training needs at least one row.")

    torch.manual_seed(random_state)
    rng = np.random.default_rng(random_state)
    static_mean = np.nanmean(values, axis=0).astype(np.float32)
    static_std = (np.nanstd(values, axis=0) + 1e-6).astype(np.float32)
    inputs = torch.from_numpy(_scale_static(values, static_mean, static_std))
    target_mean = float(target.mean())
    target_std = float(target.std() + 1e-6)
    labels = torch.from_numpy(((target - target_mean) / target_std).astype(np.float32)).unsqueeze(-1)

    network = _TabularNet(values.shape[1], dropout)
    losses = _train(network, (inputs,), labels, rng)
    return TabularValueModel(network, static_mean, static_std, target_mean, target_std, losses)


def fit_lstm_value(
    x_train: Any,
    y_train: Any,
    dropout: float = 0.2,
    random_state: int = RANDOM_STATE,
    static_train: Any = None,
) -> Any:
    """LSTM on appearance windows. Pass `static_train` (n, features) to add tabular features (S1 + tabular ablation)."""
    return _fit_sequence_model("lstm", x_train, y_train, dropout, random_state, static_train)


def fit_conv1d_value(
    x_train: Any,
    y_train: Any,
    dropout: float = 0.2,
    random_state: int = RANDOM_STATE,
    static_train: Any = None,
) -> Any:
    """1D-CNN on appearance windows (tabular sequences, not images). Tabular features are LSTM-only."""
    return _fit_sequence_model("conv1d", x_train, y_train, dropout, random_state, static_train)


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
    # Gaps below 0.001 round to the same three-decimal Spearman the board and paper report.
    gap = s1 - r1
    if abs(gap) < 0.001:
        winner = "tie"
    elif gap > 0:
        winner = "S1"
    else:
        winner = "R1"
    return {
        "S1": sequence_metrics,
        "R1": tabular_metrics,
        "winner": winner,
        "spearman_gap": gap,
    }
