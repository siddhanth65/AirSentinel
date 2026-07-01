"""Spatiotemporal GNN forecaster (CLAUDE.md Section 4, Layer 1 / Week 2).

Architecture: Feature projection -> 2-layer GRU (temporal) -> GCNConv (spatial) ->
3 linear output heads (one per horizon: 24h/48h/72h).

Same Forecaster interface as baselines so it slots directly into eval.harness.
"""
from __future__ import annotations

import warnings
warnings.filterwarnings("ignore", category=FutureWarning, module="statsmodels")

import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch_geometric.nn import GCNConv


POLLUTANT_FEATURES = ["pm25", "pm10", "no2", "so2", "co", "o3"]
# ERA5 exogenous meteo (Open-Meteo). wdir encoded sin/cos. See data/meteo.py.
METEO_FEATURES = ["temp", "rhum", "wspd", "pres", "prcp", "blh", "wdir_sin", "wdir_cos"]
# Satellite exogenous: regional VIIRS active-fire (biomass-burning signal). See data/satellite.py.
SATELLITE_FEATURES = ["fire"]
# z-scored continuous group, pulled from the df in _to_wide; pm25 stays index 0.
# Each group is used only if its columns are present in the df, so synthetic / station-only /
# no-satellite data still works (the checkpoint records which features were active at train).
FEATURES = POLLUTANT_FEATURES + METEO_FEATURES + SATELLITE_FEATURES
# time encodings added in _add_time_features: hour_sin, hour_cos, doy_sin, doy_cos
TIME_FEATURES = ["hour_sin", "hour_cos", "doy_sin", "doy_cos"]
ALL_FEATURES = FEATURES + TIME_FEATURES   # pm25 is index 0


class _STGCN(nn.Module):
    """Core torch module: GRU (temporal) + GCNConv (spatial) + per-horizon heads."""

    def __init__(
        self,
        in_channels: int,
        hidden_dim: int,
        n_horizons: int,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.input_proj = nn.Linear(in_channels, hidden_dim)
        self.gru = nn.GRU(
            hidden_dim, hidden_dim, num_layers=2, batch_first=True, dropout=dropout
        )
        self.spatial = GCNConv(hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.heads = nn.ModuleList([nn.Linear(hidden_dim, 1) for _ in range(n_horizons)])
        # zero-init heads so the correction starts at 0 -> model begins as exact persistence
        for head in self.heads:
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
        # LEARNABLE PER-HORIZON PERSISTENCE GATE. out = gate_h * last_pm25 + correction.
        # Init 1.0 -> model starts as exact persistence; training is free to SHRINK the
        # gate at long horizons (where the stale last value is a weak prior) while keeping
        # it ~1.0 at 24h. Fixes the 72h regression from a hard residual anchor.
        self.persistence_gate = nn.Parameter(torch.ones(n_horizons))

    def forward(
        self,
        x: torch.Tensor,           # [B, T_in, N, F]
        edge_index: torch.Tensor,  # [2, E]
        edge_weight: torch.Tensor, # [E]
    ) -> torch.Tensor:             # [B, n_horizons, N]
        B, T, N, F = x.shape
        H = self.hidden_dim

        # RESIDUAL BASELINE: the last observed (normalized) pm25 per node.
        # The model predicts a CORRECTION on top of this persistence value, so at
        # initialization (heads ~0) the network *is* persistence and can only learn
        # to improve on it. This is the inductive bias that lets us beat persistence
        # at short horizons where the last value dominates.
        last_pm25 = x[:, -1, :, 0]                       # [B, N]

        # Feature projection
        x = self.input_proj(x)                          # [B, T, N, H]

        # Temporal GRU: process each node independently
        x = x.permute(0, 2, 1, 3).reshape(B * N, T, H) # [B*N, T, H]
        _, h_n = self.gru(x)                            # h_n: [num_layers, B*N, H]
        h = h_n[-1]                                     # [B*N, H]

        # Tile edge_index for batch of B graphs
        n_edges = edge_index.shape[1]
        offsets = torch.arange(B, device=h.device).view(B, 1) * N  # [B, 1]
        ei = edge_index.unsqueeze(0).expand(B, 2, n_edges)          # [B, 2, E]
        ei = (ei + offsets.unsqueeze(1)).reshape(2, B * n_edges)    # [2, B*E]
        ew = edge_weight.unsqueeze(0).expand(B, n_edges).reshape(B * n_edges)

        # Spatial GCN
        h = self.spatial(h, ei, ew)      # [B*N, H]
        h = self.norm(torch.relu(h))
        h = h.view(B, N, H)              # [B, N, H]

        # Per-horizon heads predict a CORRECTION; add the GATED persistence baseline.
        corrections = torch.stack(
            [head(h).squeeze(-1) for head in self.heads], dim=1
        )  # [B, n_horizons, N]
        gate = self.persistence_gate.view(1, -1, 1)       # [1, n_horizons, 1]
        out = gate * last_pm25.unsqueeze(1) + corrections # [B,n_h,N]
        return out


class _WindowDataset(Dataset):
    """Sliding-window dataset over a [T, N, F] numpy array."""

    def __init__(
        self,
        wide: np.ndarray,  # [T, N, F] normalized, NaN->0 already done
        T_in: int,
        horizons: list[int],
    ):
        self.data = torch.tensor(wide, dtype=torch.float32)
        self.T_in = T_in
        self.horizons = horizons
        self.max_h = max(horizons)
        # valid start indices: need window of T_in steps + max_h steps after
        self.n = max(0, len(wide) - T_in - self.max_h)

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.data[idx : idx + self.T_in]          # [T_in, N, F]
        # target: pm25 (feature 0) at each horizon step after window end
        # window ends at idx + T_in - 1; h=24 -> idx + T_in - 1 + 24 = idx + T_in + 23
        y = torch.stack(
            [self.data[idx + self.T_in - 1 + h, :, 0] for h in self.horizons], dim=0
        )  # [n_horizons, N]
        return x, y


def _add_time_features(wide: np.ndarray, t_index: pd.DatetimeIndex) -> np.ndarray:
    """Append hour and day-of-year sin/cos encodings as extra feature channels."""
    T, N, F = wide.shape
    h = t_index.hour.to_numpy(dtype=np.float32)
    d = t_index.dayofyear.to_numpy(dtype=np.float32)
    hour_sin = np.sin(2 * np.pi * h / 24.0)[:, None]   # [T, 1]
    hour_cos = np.cos(2 * np.pi * h / 24.0)[:, None]
    doy_sin  = np.sin(2 * np.pi * d / 365.0)[:, None]
    doy_cos  = np.cos(2 * np.pi * d / 365.0)[:, None]
    # broadcast to [T, N, 4] and concatenate
    time_block = np.stack(
        [
            np.broadcast_to(hour_sin, (T, N)),
            np.broadcast_to(hour_cos, (T, N)),
            np.broadcast_to(doy_sin,  (T, N)),
            np.broadcast_to(doy_cos,  (T, N)),
        ],
        axis=-1,
    )  # [T, N, 4]
    return np.concatenate([wide, time_block], axis=-1)  # [T, N, F+4]


class STGNNForecaster:
    name = "stgnn"

    def __init__(self, graph: dict, cfg: dict | None = None):
        self.graph = graph                            # from build_station_graph
        self.cfg   = cfg or {}
        self._model: _STGCN | None = None
        self.horizons_h: list[int] = [24, 48, 72]   # overwritten in fit

        hidden   = int(self.cfg.get("hidden_dim", 64))
        self.hidden_dim = hidden
        self.T_in       = int(self.cfg.get("input_window_h", 72))
        self.epochs     = int(self.cfg.get("epochs", 100))
        self.lr         = float(self.cfg.get("lr", 1e-3))
        self.batch_size = int(self.cfg.get("batch_size", 32))
        self.early_stop_patience = int(self.cfg.get("early_stop_patience", 12))
        # Tail-weighted loss: upweight high-pollution targets so the model stops smoothing the
        # severe-hour peaks (the enforcement-relevant >250 band). 0 = plain MSE. See MODEL_ROADMAP.
        self.tail_loss_beta = float(self.cfg.get("tail_loss_beta", 0.0))

        device_cfg = self.cfg.get("device", "auto")
        if device_cfg == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device_cfg)

        # filled in fit():
        self._station_ids: list[str] = []
        self._feat_names: list[str] = []      # continuous feature order (set in _to_wide)
        self._mean: np.ndarray | None = None  # [1, N, n_pollutant_features]
        self._std:  np.ndarray | None = None
        self._edge_index: torch.Tensor | None = None
        self._edge_weight: torch.Tensor | None = None

    @classmethod
    def load_checkpoint(cls, path, device: str = "cpu") -> "STGNNForecaster":
        """Rebuild a ready-to-predict forecaster from a saved training checkpoint.

        Defaults to CPU: inference over 38 stations is trivial, never contends with a
        training run for the 4GB GPU, and lets a judge reproduce forecasts without any
        GPU. Used by diagnose.py, build_layer2.py and the dashboard.
        """
        ck = torch.load(path, weights_only=False)
        m = cls(graph=ck["graph"], cfg=ck["cfg"])
        m.device = torch.device(device)
        m._station_ids = ck["station_ids"]
        m._feat_names = ck.get("feature_names", [])  # back-compat: empty for pre-attribution ckpts
        m._mean = ck["mean"]
        m._std = ck["std"]
        m.horizons_h = ck["horizons_h"]
        m._build_edge_tensors(m._station_ids)
        # in_channels = continuous features stored in mean + time encodings (robust to
        # whether meteo features were present at train time).
        in_channels = m._mean.shape[-1] + len(TIME_FEATURES)
        m._model = _STGCN(
            in_channels=in_channels,
            hidden_dim=m.hidden_dim,
            n_horizons=len(m.horizons_h),
        ).to(m.device)
        m._model.load_state_dict(ck["model_state"])
        m._model.eval()
        return m

    def _weighted_mse(self, pred: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """MSE, optionally upweighting high-pollution targets (tail-weighted loss).

        Targets are z-scored pm25, so a high positive value == a high-pollution hour. With
        beta>0 the per-element weight is 1 + beta*relu(y): plain MSE on calm hours, up to
        ~(1+beta*z) on severe peaks -> the model is penalised more for under-predicting
        spikes, directly targeting the episode-RMSE gap. beta=0 recovers plain MSE.
        """
        se = (pred - y) ** 2
        if self.tail_loss_beta > 0:
            w = 1.0 + self.tail_loss_beta * torch.relu(y)
            return torch.mean(w * se)
        return torch.mean(se)

    # ------------------------------------------------------------------ #
    # Internal helpers                                                     #
    # ------------------------------------------------------------------ #

    def _to_wide(
        self, df: pd.DataFrame
    ) -> tuple[np.ndarray, list[str], pd.DatetimeIndex]:
        """Long-format df -> [T, N, F_pollutant] array + station list + time index.

        Uses only pollutant features here; time features added separately via
        _add_time_features so mean/std normalization applies only to pollutants.
        """
        feats = [f for f in FEATURES if f in df.columns]
        self._feat_names = feats              # remember active continuous features (for attribution)
        sids  = sorted(df["station_id"].unique())
        N     = len(sids)
        F     = len(feats)

        t_start = df["datetime"].min()
        t_end   = df["datetime"].max()
        t_index = pd.date_range(t_start, t_end, freq="h")
        T = len(t_index)

        arr     = np.full((T, N, F), np.nan, dtype=np.float32)
        sid_map = {s: i for i, s in enumerate(sids)}

        for f_idx, feat in enumerate(feats):
            wide = df.pivot_table(
                index="datetime", columns="station_id", values=feat, aggfunc="mean"
            )
            wide = wide.reindex(t_index)
            for sid in sids:
                if sid in wide.columns:
                    arr[:, sid_map[sid], f_idx] = wide[sid].to_numpy(dtype=np.float32)

        return arr, sids, t_index

    def _normalize(
        self, arr: np.ndarray, fit: bool = False
    ) -> np.ndarray:
        """Z-score normalize per-station per-feature (pollutants only). NaN preserved."""
        if fit:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                self._mean = np.nanmean(arr, axis=0, keepdims=True)  # [1, N, F_poll]
                self._std  = np.nanstd(arr,  axis=0, keepdims=True).clip(min=1e-6)
            self._mean = np.nan_to_num(self._mean, nan=0.0)
            self._std  = np.nan_to_num(self._std,  nan=1.0).clip(min=1e-6)
        return (arr - self._mean) / self._std

    def _build_edge_tensors(self, station_ids: list[str]) -> None:
        """Select graph edges for the model's station subset and push to device."""
        node_ids = self.graph["node_ids"]
        graph_sid_to_idx = {s: i for i, s in enumerate(node_ids)}
        old_to_new = {
            graph_sid_to_idx[sid]: new_i
            for new_i, sid in enumerate(station_ids)
            if sid in graph_sid_to_idx
        }

        ei = self.graph["edge_index"]   # [2, E]
        ew = self.graph["edge_weight"]  # [E]
        keep = [
            i for i in range(ei.shape[1])
            if ei[0, i] in old_to_new and ei[1, i] in old_to_new
        ]
        if not keep:
            # fallback: self-loops (model degrades to pure GRU — documented)
            N = len(station_ids)
            ei_new = np.array([list(range(N)), list(range(N))], dtype=np.int64)
            ew_new = np.ones(N, dtype=np.float32)
        else:
            src = np.array([old_to_new[ei[0, i]] for i in keep], dtype=np.int64)
            dst = np.array([old_to_new[ei[1, i]] for i in keep], dtype=np.int64)
            ei_new = np.stack([src, dst])
            ew_new = ew[np.array(keep)]

        self._edge_index  = torch.tensor(ei_new, dtype=torch.long,  device=self.device)
        self._edge_weight = torch.tensor(ew_new, dtype=torch.float32, device=self.device)

    # ------------------------------------------------------------------ #
    # Public interface                                                     #
    # ------------------------------------------------------------------ #

    def fit(
        self,
        train_df: pd.DataFrame,
        horizons_h: list[int] | None = None,
        val_fraction: float = 0.15,
        early_stop_patience: int | None = None,
    ) -> "STGNNForecaster":
        if horizons_h is None:
            horizons_h = [24, 48, 72]
        if early_stop_patience is None:
            early_stop_patience = self.early_stop_patience
        self.horizons_h = horizons_h

        print(f"[stgnn] fit on {len(train_df):,} rows | device={self.device} | "
              f"T_in={self.T_in}h | epochs={self.epochs}")

        # 1. Build wide array (pollutants only) + time features
        arr, self._station_ids, t_index = self._to_wide(train_df)
        arr_norm = self._normalize(arr, fit=True)     # [T, N, F_poll]
        arr_norm_time = _add_time_features(arr_norm, t_index)  # [T, N, F_poll+4]
        arr_norm_time = np.nan_to_num(arr_norm_time, nan=0.0)

        # 2. Temporal val split within training data
        split_idx = int(len(arr_norm_time) * (1 - val_fraction))
        train_arr = arr_norm_time[:split_idx]
        val_arr   = arr_norm_time[split_idx:]

        # 3. Build edge tensors for this station set
        self._build_edge_tensors(self._station_ids)

        # 4. Build datasets / loaders
        F_all = arr_norm_time.shape[-1]
        N     = len(self._station_ids)
        ds_train = _WindowDataset(train_arr, self.T_in, horizons_h)
        ds_val   = _WindowDataset(val_arr,   self.T_in, horizons_h)
        print(f"[stgnn] N={N} stations | F={F_all} features | "
              f"train windows={len(ds_train):,} | val windows={len(ds_val):,}")

        loader_train = DataLoader(
            ds_train, batch_size=self.batch_size, shuffle=True,
            num_workers=0, pin_memory=(self.device.type == "cuda"),
        )
        has_val = len(ds_val) > 0
        loader_val = DataLoader(
            ds_val, batch_size=self.batch_size * 4, shuffle=False, num_workers=0
        ) if has_val else None

        # 5. Build model + AMP scaler
        if self.device.type == "cuda":
            torch.backends.cudnn.benchmark = True
            torch.cuda.empty_cache()
            print(f"[stgnn] VRAM free before train: "
                  f"{(torch.cuda.get_device_properties(0).total_memory - torch.cuda.memory_reserved()) / 1e9:.2f} GB")

        self._model = _STGCN(
            in_channels=F_all,
            hidden_dim=self.hidden_dim,
            n_horizons=len(horizons_h),
        ).to(self.device)

        use_amp = self.device.type == "cuda"
        scaler  = torch.amp.GradScaler("cuda") if use_amp else None

        opt   = torch.optim.Adam(self._model.parameters(), lr=self.lr)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=5, factor=0.5)

        # 6. Training loop with early stopping + timing
        best_val_loss    = float("inf")
        best_state       = None
        patience_counter = 0
        epoch_times: list[float] = []

        for epoch in range(1, self.epochs + 1):
            t0 = time.perf_counter()
            self._model.train()
            train_losses = []
            for x_b, y_b in loader_train:
                x_b = x_b.to(self.device, non_blocking=True)
                y_b = y_b.to(self.device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    pred = self._model(x_b, self._edge_index, self._edge_weight)
                    loss = self._weighted_mse(pred, y_b)
                if use_amp:
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(self._model.parameters(), 1.0)
                    scaler.step(opt)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self._model.parameters(), 1.0)
                    opt.step()
                train_losses.append(loss.item())

            train_loss = float(np.mean(train_losses))

            # Validation
            if has_val:
                self._model.eval()
                val_losses = []
                with torch.no_grad(), torch.amp.autocast("cuda", enabled=use_amp):
                    for x_b, y_b in loader_val:
                        x_b = x_b.to(self.device, non_blocking=True)
                        y_b = y_b.to(self.device, non_blocking=True)
                        pred = self._model(x_b, self._edge_index, self._edge_weight)
                        val_losses.append(self._weighted_mse(pred, y_b).item())
                val_loss = float(np.mean(val_losses))
                sched.step(val_loss)
            else:
                val_loss = train_loss

            epoch_sec = time.perf_counter() - t0
            epoch_times.append(epoch_sec)
            avg_sec   = float(np.mean(epoch_times[-10:]))  # rolling 10-epoch average
            remaining = avg_sec * (self.epochs - epoch)

            if epoch % 10 == 0 or epoch <= 3:
                eta_str = f"{remaining/60:.1f}min" if remaining > 60 else f"{remaining:.0f}s"
                print(f"  epoch {epoch:3d}/{self.epochs} | "
                      f"train={train_loss:.4f} | val={val_loss:.4f} | "
                      f"{epoch_sec:.1f}s/ep | ETA~{eta_str}")

            if val_loss < best_val_loss:
                best_val_loss    = val_loss
                best_state       = {k: v.clone() for k, v in self._model.state_dict().items()}
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= early_stop_patience:
                    eta_str = ""
                    print(f"  [stgnn] early stop epoch {epoch} "
                          f"(patience={early_stop_patience}, best_val={best_val_loss:.4f})")
                    break

        if best_state is not None:
            self._model.load_state_dict(best_state)
        total_min = sum(epoch_times) / 60
        print(f"[stgnn] done | best_val={best_val_loss:.4f} | "
              f"total={total_min:.1f}min | {len(epoch_times)} epochs")
        return self

    def predict(
        self,
        train_df: pd.DataFrame,
        test_df:  pd.DataFrame,
        horizons_h: list[int],
    ) -> dict[int, np.ndarray]:
        if self._model is None:
            raise RuntimeError("Call fit() before predict().")

        # Subset combined data to the model's station set (N must match model input)
        combined = pd.concat([train_df, test_df], ignore_index=True)
        combined_model = combined[combined["station_id"].isin(set(self._station_ids))]

        # Build wide array — _to_wide sorts sids; result matches self._station_ids order
        arr_full, inf_sids, t_full = self._to_wide(combined_model)
        # sids from _to_wide are sorted; self._station_ids are also sorted from fit()
        # -> they match element-wise (both are sorted unique station_ids from same station set)
        arr_norm = (arr_full - self._mean) / self._std    # [T, N, F_poll]
        arr_norm_time = _add_time_features(arr_norm, t_full)
        arr_norm_time = np.nan_to_num(arr_norm_time, nan=0.0)

        # Datetime -> integer position in the hourly grid
        t_map   = {t: i for i, t in enumerate(t_full)}
        sid_map = {s: i for i, s in enumerate(inf_sids)}  # sid -> column in arr

        mean_pm25 = self._mean[0, :, 0]  # [N_model]
        std_pm25  = self._std[0,  :, 0]

        self._model.eval()
        out: dict[int, np.ndarray] = {h: np.full(len(test_df), np.nan) for h in horizons_h}
        test_sids = test_df["station_id"].to_numpy()
        test_dts  = pd.to_datetime(test_df["datetime"])

        for h in horizons_h:
            h_idx = self.horizons_h.index(h)

            # For each unique test datetime dt, the window ends at dt - h
            unique_targets: dict[int, pd.Timestamp] = {}
            for dt in pd.DatetimeIndex(test_dts).unique():
                window_end_dt = dt - pd.Timedelta(hours=h)
                pos = t_map.get(window_end_dt, -1)
                if pos < self.T_in:
                    continue
                unique_targets[pos] = dt

            if not unique_targets:
                continue

            # Batched forward pass (window_end_pos -> predicted [N,] normalized)
            positions = sorted(unique_targets.keys())
            # Keep wide array on CPU for indexing; move slices to GPU per batch
            wide_cpu = arr_norm_time  # [T, N, F]
            CHUNK = 32  # smaller predict batch -> lower peak memory (avoids bad_alloc on the 4GB/throttled box)
            all_preds: list[np.ndarray] = []
            for start in range(0, len(positions), CHUNK):
                batch_pos = positions[start : start + CHUNK]
                x_batch = np.stack(
                    [wide_cpu[p - self.T_in + 1 : p + 1] for p in batch_pos]
                )  # [B, T_in, N, F]
                x_t = torch.from_numpy(x_batch).float().to(self.device)
                with torch.no_grad():
                    pred = self._model(x_t, self._edge_index, self._edge_weight)
                all_preds.append(pred[:, h_idx].cpu().numpy())  # [B, N]

            batch_preds = np.concatenate(all_preds, axis=0)  # [n_unique, N]
            preds_by_dt: dict[pd.Timestamp, np.ndarray] = {
                unique_targets[pos]: batch_preds[i] for i, pos in enumerate(positions)
            }

            # Scatter denormalized predictions back to test_df row order
            for row_i, (sid, dt) in enumerate(zip(test_sids, test_dts)):
                dt_key = pd.Timestamp(dt)
                node_i = sid_map.get(sid)
                if dt_key not in preds_by_dt or node_i is None:
                    continue
                pred_norm = preds_by_dt[dt_key][node_i]
                out[h][row_i] = pred_norm * std_pm25[node_i] + mean_pm25[node_i]

        return out

    def feature_attribution(
        self,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        issue_datetime,
        horizons_h: list[int],
        mc_dropout: bool = False,
    ) -> dict[str, dict[int, dict[str, float]]]:
        """Per-station, per-horizon feature attribution at one issue time.

        With `mc_dropout=True` the GRU dropout stays active, so repeated calls draw different
        masks -> sampling the same window K times yields a distribution over the attribution,
        whose spread is an uncertainty/confidence estimate (see build_layer2.py).

        The issue time is the input-window END (the replay 'now'); the h-horizon prediction
        is for issue_time + h. For each station node we backprop that prediction w.r.t. the
        input window and aggregate |grad * input| over the lookback for each continuous
        feature channel. Returns {station_id: {h: {feature_name: importance}}}, which
        attribution.shap_attrib.attribute_cell folds into the meteorology/biomass/traffic
        buckets.

        Method: gradient x input local attribution (saliency), not exact Shapley values --
        chosen for robustness on the GRU+GCNConv stack. Honest to label 'gradient-based'.
        """
        if self._model is None:
            raise RuntimeError("Call fit()/load_checkpoint() before feature_attribution().")
        issue_ts = pd.Timestamp(issue_datetime)

        combined = pd.concat([train_df, test_df], ignore_index=True)
        combined_model = combined[combined["station_id"].isin(set(self._station_ids))]
        arr_full, inf_sids, t_full = self._to_wide(combined_model)  # also sets self._feat_names
        arr_norm = (arr_full - self._mean) / self._std
        arr_nt = np.nan_to_num(_add_time_features(arr_norm, t_full), nan=0.0)
        t_map = {t: i for i, t in enumerate(t_full)}

        pos = t_map.get(issue_ts)
        if pos is None or pos < self.T_in - 1:
            raise ValueError(f"issue time {issue_ts} absent / insufficient lookback ({self.T_in}h)")

        feat_names = list(self._feat_names) + TIME_FEATURES
        n_cont = len(self._feat_names)

        x_np = arr_nt[pos - self.T_in + 1 : pos + 1]            # [T_in, N, F]
        x = torch.tensor(x_np, dtype=torch.float32, device=self.device).unsqueeze(0)
        x.requires_grad_(True)

        # eval() = deterministic; train() keeps GRU dropout on for MC-dropout sampling
        self._model.train() if mc_dropout else self._model.eval()
        out = self._model(x, self._edge_index, self._edge_weight)  # [1, n_h, N]

        result: dict[str, dict[int, dict[str, float]]] = {}
        for h in horizons_h:
            h_idx = self.horizons_h.index(h)
            for j, sid in enumerate(inf_sids):
                if x.grad is not None:
                    x.grad = None
                out[0, h_idx, j].backward(retain_graph=True)
                with torch.no_grad():
                    g = x.grad[0, :, j, :n_cont]                # [T_in, n_cont]
                    xi = x[0, :, j, :n_cont]
                    imp = (g.abs() * xi.abs()).sum(dim=0)       # [n_cont]
                result.setdefault(sid, {})[h] = {
                    feat_names[k]: float(imp[k]) for k in range(n_cont)
                }
        return result
