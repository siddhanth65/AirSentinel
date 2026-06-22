"""Spatiotemporal GNN forecaster (CLAUDE.md Section 4, Layer 1 / Week 2).

STGCN-style: graph convolution (spatial) + temporal conv/GRU (time). Built in PyTorch
Geometric. Graph WaveNet is an acceptable alternative if STGCN is awkward on irregular
station spacing.

DO NOT START THIS until run_baselines.py prints a locked baseline scoreboard
(CLAUDE.md Hard Constraint #2). This class exposes the SAME Forecaster interface as the
baselines so it drops straight into eval.harness.evaluate_forecaster.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


class STGNNForecaster:
    name = "stgnn"

    def __init__(self, graph: dict, cfg: dict | None = None):
        self.graph = graph
        self.cfg = cfg or {}
        self._model = None  # torch.nn.Module, built in fit()

    def fit(self, train_df: pd.DataFrame) -> "STGNNForecaster":
        """Build windows, construct the ST-GNN, train to beat both baselines (Week 2).

        TODO(Week2):
          1. Reshape long train_df into [time, num_nodes, num_features] windows.
          2. Build STGCN (PyG): spatial graph conv over edge_index/edge_weight from
             self.graph, temporal conv/GRU over input_window_h lookback.
          3. Train multi-horizon (24/48/72h) to minimize MSE on a temporal validation tail.
          4. Optionally append satellite features if cfg['use_satellite_features'].
        """
        raise NotImplementedError(
            "Implement ST-GNN training (Week 2). Baselines must be locked first."
        )

    def predict(
        self, train_df: pd.DataFrame, test_df: pd.DataFrame, horizons_h: list[int]
    ) -> dict[int, np.ndarray]:
        """Return {horizon: predictions aligned to test_df index} for the harness."""
        raise NotImplementedError("Implement ST-GNN inference (Week 2).")
