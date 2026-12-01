<<<<<<< HEAD
from __future__ import annotations
=======
>>>>>>> c0a1cd8469ec55253118c2ed17d3901bcbef0cc0
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F


class CompactGraphSyncNet(nn.Module):
    """
    Lightweight PyTorch neural module inspired by MADGA (IEEE ICDM 2024):
    - Projects each sensor's temporal window [B, N, L] into sensor embeddings [B, N, D].
    - Builds a dynamic N x N sensor graph adjacency matrix A_t per window.
    - Applies a lightweight graph message-passing step + residual connection and
      reconstructs the window [B, L, N].
    """

    def __init__(self, num_sensors: int, window_size: int, hidden_dim: int = 24):
        super().__init__()
        self.num_sensors = int(num_sensors)
        self.window_size = int(window_size)
        self.hidden_dim = int(hidden_dim)

        self.conv_block = nn.Sequential(
            nn.Conv1d(
                in_channels=self.num_sensors,
                out_channels=self.num_sensors * 2,
                kernel_size=2,
                padding=1,
            ),
            nn.GELU(),
        )
        conv_flat_dim = (self.num_sensors * 2) * (self.window_size + 1)
        self.embed_proj = nn.Linear(conv_flat_dim, self.num_sensors * self.hidden_dim)

        self.edge_scale = nn.Parameter(torch.tensor(3.0))
        self.msg_linear = nn.Linear(self.hidden_dim, self.hidden_dim)

        self.decoder = nn.Sequential(
            nn.Linear(self.hidden_dim, max(24, self.hidden_dim * 2)),
            nn.GELU(),
            nn.Linear(max(24, self.hidden_dim * 2), self.window_size),
        )

    def forward(self, x_win: torch.Tensor):
        # x_win shape: [B, L, N]
        bsz, _, n_sens = x_win.shape
        x_ch_time = x_win.permute(0, 2, 1)  # [B, N, L]

        feat = self.conv_block(x_ch_time).reshape(bsz, -1)
        h = self.embed_proj(feat).view(bsz, n_sens, self.hidden_dim)
        h_norm = F.normalize(h, p=2, dim=-1)

        # Dynamic N x N sensor relationship matrix per window: [B, N, N]
        sim = torch.bmm(h_norm, h_norm.transpose(1, 2))
        adj = torch.sigmoid(self.edge_scale * sim)

        # Graph message passing + residual
        agg = torch.bmm(adj, h)
        h_graph = h + F.gelu(self.msg_linear(agg))

        # Reconstruct [B, N, L] -> [B, L, N]
        recon = self.decoder(h_graph).permute(0, 2, 1)
        return recon, adj, h_graph


def _minmax_norm(arr: np.ndarray) -> np.ndarray:
    if arr.size == 0:
        return arr.astype(np.float32)
    mn = float(np.min(arr))
    mx = float(np.max(arr))
    span = mx - mn
    if span < 1e-8:
        return np.zeros_like(arr, dtype=np.float32)
    return ((arr - mn) / span).astype(np.float32)


def _compute_auc_roc(scores: np.ndarray, labels: np.ndarray) -> float | None:
    uniq = np.unique(labels)
    if len(uniq) < 2:
        return None
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return None
    wins = 0.0
    for p in pos:
        wins += float(np.sum(p > neg)) + 0.5 * float(np.sum(p == neg))
    return round(float((wins / (len(pos) * len(neg))) * 100.0), 2)


def train_and_score_pytorch(
    df: pd.DataFrame,
<<<<<<< HEAD
    window_size: int = 6,
    stride: int = 1,
=======
    window_size: int = 8,
    stride: int = 2,
>>>>>>> c0a1cd8469ec55253118c2ed17d3901bcbef0cc0
    healthy_frac: float = 0.55,
    alpha_structure: float = 0.75,
    epochs: int = 18,
    lr: float = 1e-2,
    seed: int = 42,
) -> dict:
    start_time = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)

    if df is None or df.empty or len(df) < 2:
        raise ValueError("CSV must contain at least 2 rows of time-series data.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    label_col = None
    for col in df.columns:
        if str(col).strip().lower() == "label":
            label_col = col
            break

    has_label = label_col is not None
    if has_label:
        raw_lbl = pd.to_numeric(df[label_col], errors="coerce").fillna(0).to_numpy()
        labels_row = (raw_lbl > 0).astype(int)
        feature_df = df.drop(columns=[label_col])
    else:
        labels_row = np.zeros(len(df), dtype=int)
        feature_df = df

    numeric_df = feature_df.select_dtypes(include=[np.number]).copy()
    if numeric_df.empty:
        raise ValueError("CSV must contain at least one numeric sensor column.")

    numeric_df = numeric_df.ffill().bfill().fillna(0.0)
    sensor_names = [str(c) for c in numeric_df.columns]
    x = np.nan_to_num(numeric_df.to_numpy(dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)

    n_rows, n_sensors = x.shape
    healthy_frac = float(np.clip(healthy_frac, 0.2, 0.9))
    alpha_structure = float(np.clip(alpha_structure, 0.0, 1.0))
    window_size = max(3, min(int(window_size), n_rows))
    stride = max(1, min(int(stride), max(1, n_rows)))
    epochs = max(3, min(int(epochs), 100))

    fit_end = max(window_size, min(n_rows, int(n_rows * healthy_frac)))
    mean = x[:fit_end].mean(axis=0)
    std = np.where(x[:fit_end].std(axis=0) < 1e-6, 1.0, x[:fit_end].std(axis=0))
    x_norm = ((x - mean) / std).astype(np.float32)

    starts = list(range(0, n_rows - window_size + 1, stride)) or [0]
    wins_list, win_labels, win_end_idx = [], [], []
    for s in starts:
        e = s + window_size
        wins_list.append(x_norm[s:e])
        win_end_idx.append(int(e - 1))
        win_labels.append(int(np.max(labels_row[s:e]) > 0) if has_label else 0)

    x_tensor = torch.tensor(np.stack(wins_list, axis=0), dtype=torch.float32, device=device)
    n_win = int(x_tensor.shape[0])
    base_count = 1 if n_win == 1 else max(1, min(n_win - 1, int(round(n_win * healthy_frac))))

    model = CompactGraphSyncNet(
        num_sensors=n_sensors,
        window_size=window_size,
        hidden_dim=24,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=1e-4)
    train_x = x_tensor[:base_count]
    loss_history = []

    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        recon, adj_train, _ = model(train_x)
        rec_loss = F.mse_loss(recon, train_x)
        ref_adj = adj_train.mean(dim=0, keepdim=True).expand_as(adj_train)
        graph_reg = F.mse_loss(adj_train, ref_adj)
        loss = rec_loss + 0.35 * graph_reg
        loss.backward()
        optimizer.step()
        loss_history.append(round(float(loss.item()), 5))

    model.eval()
    with torch.no_grad():
        recon_all, adj_all, _ = model(x_tensor)
        val_err = torch.sqrt(torch.mean((recon_all - x_tensor) ** 2, dim=(1, 2))).cpu().numpy()
        adj_np = adj_all.cpu().numpy()

        base_adj = adj_np[:base_count].mean(axis=0)
        off_diag = ~np.eye(n_sensors, dtype=bool)

        grp_err, shift_mats = [], []
        for idx in range(n_win):
            diff = np.abs(adj_np[idx] - base_adj)
            shift_mats.append(diff)
            if np.any(off_diag):
                grp_err.append(float(np.sqrt(np.mean(diff[off_diag] ** 2))))
            else:
                grp_err.append(0.0)
        grp_err_np = np.array(grp_err, dtype=np.float32)

    scores_arr = ((1.0 - alpha_structure) * _minmax_norm(val_err) + alpha_structure * _minmax_norm(grp_err_np)).astype(float)

    q1, q3 = np.percentile(scores_arr, [25, 75])
    iqr = float(q3 - q1)
    threshold = float(q3 + 1.5 * iqr) if iqr > 1e-8 else float(np.mean(scores_arr) + 2.0 * np.std(scores_arr))

    preds = (scores_arr >= threshold).astype(int)
    detected_count = int(np.sum(preds))
    auc_roc = _compute_auc_roc(scores_arr, np.array(win_labels, dtype=int)) if has_label else None

    window_records = [
        {
            "index": int(idx),
            "end_step": int(win_end_idx[idx]),
            "score": round(float(scores_arr[idx]), 4),
            "value_shift": round(float(val_err[idx]), 4),
            "graph_shift": round(float(grp_err_np[idx]), 4),
            "is_anomaly": bool(preds[idx]),
            "label": int(win_labels[idx]),
            "adj": np.round(adj_np[idx], 4).tolist(),
            "shift_matrix": np.round(shift_mats[idx], 4).tolist(),
        }
        for idx in range(n_win)
    ]

    elapsed_ms = int(round((time.perf_counter() - start_time) * 1000.0))

    return {
        "backend": "pytorch_neural",
        "device": str(device),
        "elapsed_ms": elapsed_ms,
        "epochs_trained": int(epochs),
        "loss_history": loss_history,
        "sensor_names": sensor_names,
        "total_rows": int(n_rows),
        "total_windows": int(n_win),
        "baseline_windows": int(base_count),
        "window_size": int(window_size),
        "stride": int(stride),
        "alpha_structure": round(alpha_structure, 2),
        "iqr_threshold": round(float(threshold), 4),
        "detected_anomalies": detected_count,
        "has_ground_truth": bool(has_label),
        "auc_roc": auc_roc,
        "base_adj": np.round(base_adj, 4).tolist(),
        "windows": window_records,
    }