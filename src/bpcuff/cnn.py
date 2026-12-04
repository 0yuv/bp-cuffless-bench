"""Small 1D-CNN on the raw PPG segment, plus segment->subject aggregation.

The CNN is deliberately small (few thousand parameters) so it trains on CPU in
seconds and cannot brute-force the 657 segments. Input: the raw 1000-sample
segment, mean-centred and unit-scaled per record.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from bpcuff import data as D

N_SAMPLES = 2100


def load_signals() -> tuple[np.ndarray, dict[str, np.ndarray], np.ndarray]:
    segs = D.load_segments()
    subjects = D.load_subjects()
    X, sbp, dbp, gid = [], [], [], []
    for sid, seg, sig in segs:
        if sid not in subjects:
            continue
        x = np.asarray(sig, dtype=np.float32)
        if len(x) != N_SAMPLES:
            x = np.interp(np.linspace(0, 1, N_SAMPLES),
                          np.linspace(0, 1, len(x)), x)
        x = (x - x.mean()) / (x.std() + 1e-8)
        X.append(x)
        sbp.append(subjects[sid].sbp)
        dbp.append(subjects[sid].dbp)
        gid.append(sid)
    X = np.stack(X)[:, None, :]  # (N, 1, T)
    y = {"sbp": np.array(sbp, dtype=float), "dbp": np.array(dbp, dtype=float)}
    return X, y, np.array(gid)


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, 8, 15, stride=2, padding=7), nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(8, 16, 9, stride=2, padding=4), nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(16, 16, 5, stride=2, padding=2), nn.ReLU(),
            nn.AdaptiveAvgPool1d(8),
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(16 * 8, 32),
                                  nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x):
        return self.head(self.net(x)).squeeze(-1)


def train_predict(Xtr, ytr, Xte, seed=0, epochs=60):
    torch.manual_seed(seed)
    m = CNN()
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    Xtr_t = torch.tensor(Xtr, dtype=torch.float32)
    ytr_t = torch.tensor(ytr, dtype=torch.float32)
    for _ in range(epochs):
        perm = torch.randperm(len(Xtr))
        for s in range(0, len(Xtr), 32):
            idx = perm[s:s + 32]
            opt.zero_grad()
            loss = nn.functional.mse_loss(m(Xtr_t[idx]), ytr_t[idx])
            loss.backward()
            opt.step()
    m.eval()
    with torch.no_grad():
        return m(torch.tensor(Xte, dtype=torch.float32)).numpy()


def subject_aggregate(preds, truth, groups):
    """Average segment predictions per subject (what a real device reports)."""
    p_agg, t_agg = [], []
    for g in np.unique(groups):
        m = groups == g
        p_agg.append(preds[m].mean())
        t_agg.append(truth[m][0])  # one BP per subject
    return np.array(p_agg), np.array(t_agg)
