"""Small LSTM on standardised daily log returns (PyTorch)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from stocklstm.forecasting.models.base import ReturnForecaster
from stocklstm.forecasting.windowing import StandardScaler1D, make_windows


@dataclass(frozen=True)
class LstmConfig:
    lookback: int = 30
    hidden_size: int = 32
    num_layers: int = 1
    dropout: float = 0.0
    epochs: int = 40
    batch_size: int = 64
    learning_rate: float = 1e-3
    validation_fraction: float = 0.1
    patience: int = 6
    seed: int = 42
    device: str = "cpu"


class _LstmRegressor(nn.Module):
    def __init__(self, cfg: LstmConfig) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=1,
            hidden_size=cfg.hidden_size,
            num_layers=cfg.num_layers,
            dropout=cfg.dropout if cfg.num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.head = nn.Linear(cfg.hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x.unsqueeze(-1))
        return self.head(out[:, -1]).squeeze(-1)


class LstmForecaster(ReturnForecaster):
    """Next-day log-return regressor fed with a sliding window of past returns.

    The scaler is fitted on training returns only, mini-batches are drawn in
    chronological order (no shuffling) and early stopping uses the last
    ``validation_fraction`` of the training block, never the test block.
    """

    name = "lstm"

    def __init__(self, config: LstmConfig | None = None) -> None:
        self.config = config or LstmConfig()
        self.scaler = StandardScaler1D()
        self.history: list[tuple[float, float]] = []
        self._model: _LstmRegressor | None = None

    def _device(self) -> torch.device:
        wanted = self.config.device
        if wanted == "auto":
            wanted = "cuda" if torch.cuda.is_available() else "cpu"
        return torch.device(wanted)

    def _fit_returns(self, train_returns: np.ndarray) -> None:
        cfg = self.config
        torch.manual_seed(cfg.seed)
        scaled = self.scaler.fit(train_returns).transform(train_returns)
        x, y = make_windows(scaled, cfg.lookback)
        n_val = max(1, int(len(x) * cfg.validation_fraction))
        if len(x) - n_val < cfg.batch_size:
            raise ValueError("not enough training windows for the configured batch size")
        device = self._device()
        x_t = torch.tensor(x, dtype=torch.float32, device=device)
        y_t = torch.tensor(y, dtype=torch.float32, device=device)
        x_tr, y_tr, x_val, y_val = x_t[:-n_val], y_t[:-n_val], x_t[-n_val:], y_t[-n_val:]

        model = _LstmRegressor(cfg).to(device)
        optimiser = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)
        loss_fn = nn.MSELoss()
        best_loss, best_state, stale = float("inf"), None, 0
        self.history = []
        for _ in range(cfg.epochs):
            model.train()
            train_loss = 0.0
            for i in range(0, len(x_tr), cfg.batch_size):  # chronological, never shuffled
                xb, yb = x_tr[i : i + cfg.batch_size], y_tr[i : i + cfg.batch_size]
                optimiser.zero_grad()
                loss = loss_fn(model(xb), yb)
                loss.backward()
                optimiser.step()
                train_loss += loss.item() * len(xb)
            model.eval()
            with torch.no_grad():
                val_loss = loss_fn(model(x_val), y_val).item()
            self.history.append((train_loss / len(x_tr), val_loss))
            if val_loss < best_loss - 1e-6:
                best_loss, stale = val_loss, 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                stale += 1
                if stale >= cfg.patience:
                    break
        self._model = model.cpu().eval()  # inference runs on CPU, which frees the GPU
        if best_state is not None:
            self._model.load_state_dict(best_state)
        del x_t, y_t, x_tr, y_tr, x_val, y_val
        if device.type == "cuda":
            torch.cuda.empty_cache()

    def _predict_returns(self, returns: np.ndarray, start: int) -> np.ndarray:
        if self._model is None:
            raise RuntimeError("model is not fitted")
        lookback = self.config.lookback
        if start < lookback:
            raise ValueError("training block shorter than the lookback window")
        x, _ = make_windows(self.scaler.transform(returns), lookback)
        x = x[start - lookback :]  # window k predicts return index k + lookback
        with torch.no_grad():
            scaled = self._model(torch.tensor(x, dtype=torch.float32)).numpy()
        return self.scaler.inverse_transform(scaled)
