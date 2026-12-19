"""Past-Only Forecasting and Final Score (Section 4.5).

The trend forecaster consumes only the h most recent PAST valid states
(t_1 < ... < t_h < t), per-step gap features, and the current known gap.
The centered Mahalanobis residual uses a benign residual-reference partition
disjoint from trend fitting.

The current state is appended to history ONLY AFTER the final score for the
window has been produced (enforced by the online loop in run.py). The
``Current-State Forecast`` leakage control is implemented by explicitly
appending the current state to the forecaster input (run.py does this only
for that diagnostic variant).

Controlled variants live here as well:
  - MovingAverage: unparameterized mean of the h most recent past states;
  - LSTM: an LSTM forecaster with the same inputs as the proposed trend GRU;
  - EuclideanResidual / UncenteredMahalanobis: alternative residual scorers
    with identical benign reference statistics.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

from .state import NodeState


class TrendForecaster(nn.Module):
    def __init__(self, state_dim: int, hidden: int):
        super().__init__()
        self.gru = nn.GRU(state_dim + 1, hidden, batch_first=True)
        self.W_f = nn.Linear(hidden + 1, state_dim)                 # +cur gap
        self.state_dim = state_dim

    def forward(self, hist_vecs: torch.Tensor, gaps: torch.Tensor,
                cur_gap: torch.Tensor) -> torch.Tensor:
        """hist_vecs [B,h,2J], gaps [B,h,1], cur_gap [B,1] -> pred [B,2J]."""
        x = torch.cat([hist_vecs, gaps], dim=-1)
        out, _ = self.gru(x)
        g_last = out[:, -1, :]
        return self.W_f(torch.cat([g_last, cur_gap], dim=-1))


class MovingAverageForecaster(nn.Module):
    """Unparameterized moving-average forecaster (Table 4 row).

    Forecasts the next state as the mean of the h most recent past states.
    Gap features are accepted for interface compatibility but not used.
    Training is a no-op (no parameters), matching the paper's control
    definition: identical behavioral states and history information.
    """

    def __init__(self, state_dim: int, hidden: int = 0):
        super().__init__()
        self.state_dim = state_dim

    def forward(self, hist_vecs: torch.Tensor, gaps: torch.Tensor,
                cur_gap: torch.Tensor) -> torch.Tensor:
        """hist_vecs [B,h,J], gaps [B,h,1], cur_gap [B,1] -> pred [B,J]."""
        return hist_vecs.mean(dim=1, keepdim=False)


class LSTMForecaster(nn.Module):
    """LSTM trend forecaster (Table 4 row), same interface as TrendForecaster."""

    def __init__(self, state_dim: int, hidden: int):
        super().__init__()
        self.lstm = nn.LSTM(state_dim + 1, hidden, batch_first=True)
        self.W_f = nn.Linear(hidden + 1, state_dim)
        self.state_dim = state_dim

    def forward(self, hist_vecs: torch.Tensor, gaps: torch.Tensor,
                cur_gap: torch.Tensor) -> torch.Tensor:
        """hist_vecs [B,h,J], gaps [B,h,1], cur_gap [B,1] -> pred [B,J]."""
        x = torch.cat([hist_vecs, gaps], dim=-1)
        out, _ = self.lstm(x)
        g_last = out[:, -1, :]
        return self.W_f(torch.cat([g_last, cur_gap], dim=-1))


FORECASTERS = {
    "trend_gru": TrendForecaster,
    "moving_average": MovingAverageForecaster,
    "lstm": LSTMForecaster,
}


def build_history_tensor(history: list[NodeState], t_cur: float, H: int):
    """Return (hist_vecs, gaps, cur_gap) for the h most recent PAST states.

    ``current_state`` may be supplied to implement the Current-State Forecast
    leakage control: the target state is appended to the input sequence and
    the current known gap is set to 0 (the last input step already encodes
    the current time).
    """
    past = history[-H:]
    h = len(past)
    vecs = np.stack([s.vec for s in past], axis=0)          # [h,2J]
    gaps = np.zeros((h, 1), dtype=np.float64)
    for k in range(1, h):
        gaps[k, 0] = math.log1p(past[k].t_end - past[k - 1].t_end)
    cur_gap = np.array([[math.log1p(t_cur - past[-1].t_end)]], dtype=np.float64)
    return vecs, gaps, cur_gap


def build_history_tensor_with_current(
    history: list[NodeState],
    current: NodeState,
    H: int,
):
    """Append the current (target) state to the forecaster input.

    Used ONLY by the Current-State Forecast leakage diagnostic. The returned
    ``cur_gap`` is 0 because the appended step already encodes the current
    window time; the forecast target is still ``current.vec``.
    """
    past = history[-H:]
    if not past:
        raise ValueError("Current-state forecast requires >= 1 past state.")
    vecs = np.stack(
        [s.vec for s in past] + [current.vec], axis=0
    )                                             # [h+1, J]
    gaps = np.zeros((len(past) + 1, 1), dtype=np.float64)
    for k in range(1, len(past)):
        gaps[k, 0] = math.log1p(past[k].t_end - past[k - 1].t_end)
    gaps[len(past), 0] = math.log1p(current.t_end - past[-1].t_end)
    cur_gap = np.array([[0.0]], dtype=np.float64)
    return vecs, gaps, cur_gap


@dataclass
class ResidualScorer:
    """Residual scorer with benign reference stats.

    Variants (Table 4):
      - mahalanobis:        (r - mu)^T Sigma^-1 (r - mu)
      - euclidean:          ||r - mu||_2   (unregularized residual norm)
      - uncentered_mahalanobis: r^T Sigma^-1 r  (no mean subtraction)
    """
    mu: np.ndarray
    cov_inv: np.ndarray
    variant: str = "mahalanobis"

    @classmethod
    def fit(cls, residuals: np.ndarray, epsilon_R: float,
            variant: str = "mahalanobis") -> "ResidualScorer":
        residuals = np.asarray(residuals, dtype=np.float64)
        mu = residuals.mean(axis=0)
        if residuals.shape[0] < 2:
            d = residuals.shape[1]
            cov = np.zeros((d, d), dtype=np.float64)
        else:
            cov = np.cov(residuals, rowvar=False)
        cov = np.atleast_2d(cov)
        d = cov.shape[0]
        cov_inv = np.linalg.inv(cov + epsilon_R * np.eye(d))
        return cls(mu=mu, cov_inv=cov_inv, variant=variant)

    def score(self, r: np.ndarray) -> float:
        if self.variant == "euclidean":
            return float(np.linalg.norm(r - self.mu))
        if self.variant == "uncentered_mahalanobis":
            return float(r @ self.cov_inv @ r)
        d = r - self.mu
        return float(d @ self.cov_inv @ d)


def final_score(base: float, residual_cal: float | None, alpha: float,
                eligible: bool, impute_neutral: bool = False) -> float:
    """A^final = alpha*base + (1-alpha)*R~ when the residual is available.

    ``impute_neutral`` makes an unavailable residual contribute the benign
    median (0.5 in calibrated units) instead of being dropped from the
    mixture. That is the convention the rest of the state already uses for
    missing components (`z = 0.5`, `b = 0`); without it the score scale jumps
    at the eligibility boundary (`len(hist) >= H_min`), which is itself a
    strong predictor of the positive class.
    """
    if eligible and residual_cal is not None:
        return alpha * base + (1.0 - alpha) * residual_cal
    if impute_neutral:
        return alpha * base + (1.0 - alpha) * 0.5
    return base
