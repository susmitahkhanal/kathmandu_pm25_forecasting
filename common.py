# Code used by more than one notebook (index, gnn_lstm, results_summary)
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import mean_absolute_error, mean_squared_error

OUT_DIR = Path("processed")  # relative to the project folder

STATIONS = ["Bhaktapur", "Khumaltar", "Ratnapark", "Shankhapark"]
FORECAST_HORIZONS = [24, 48, 72]
CLASSES = [1, 2, 3, 4]  # merged EPA health-risk classes
SEEDS = [42, 43, 44]


def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)


def read_json(path):
    with open(path) as f:
        return json.load(f)


def write_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def load_sequences(station, out_dir=OUT_DIR):
    # saved in index.ipynb §48
    return np.load(Path(out_dir) / f"sequences_{station}.npz", allow_pickle=True)


def split_tensors(X, y, split_arr, y_dtype):
    def pick(sp):
        mask = split_arr == sp
        return torch.tensor(X[mask], dtype=torch.float32), torch.tensor(y[mask], dtype=y_dtype)
    return pick("train"), pick("val"), pick("test")


def load_station_tensors(station, target="y_pm25", out_dir=OUT_DIR):
    # class labels 1-4 become 0-3 for the loss
    d = load_sequences(station, out_dir)
    if target == "y_class":
        y, dtype = d["y_class"] - 1, torch.long
    else:
        y, dtype = d["y_pm25"], torch.float32
    return (*split_tensors(d["X"], y, d["split"], dtype), d["X"].shape[2])


class ClfHead(nn.Module):
    # LSTM, then one output layer per horizon

    def __init__(self, n_feat, hidden, n_horizons, n_classes):
        super().__init__()
        self.lstm = nn.LSTM(input_size=n_feat, hidden_size=hidden, num_layers=1, batch_first=True)
        self.heads = nn.ModuleList([nn.Linear(hidden, n_classes) for _ in range(n_horizons)])

    def forward(self, x):
        _, (h_n, _) = self.lstm(x)
        h = h_n[-1]
        return [head(h) for head in self.heads]


class RegHead(nn.Module):
    # dropout=0 for the baseline model, Optuna value for the tuned one

    def __init__(self, n_feat, hidden, n_horizons, dropout=0.0):
        super().__init__()
        self.lstm = nn.LSTM(input_size=n_feat, hidden_size=hidden, num_layers=1, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.heads = nn.ModuleList([nn.Linear(hidden, 1) for _ in range(n_horizons)])

    def forward(self, x):
        _, (h_n, _) = self.lstm(x)
        h = self.drop(h_n[-1])
        return [head(h).squeeze(-1) for head in self.heads]


def val_mae(model, X_v, y_v):
    # mean MAE over the 3 horizons
    model.eval()
    with torch.no_grad():
        preds = model(X_v)
        maes = [mean_absolute_error(y_v[:, h].numpy(), preds[h].numpy()) for h in range(len(preds))]
    model.train()
    return float(np.mean(maes))


def fit(model, criteria, train, val, score_fn, maximize, lr, batch_size, max_epochs,
        floor_epochs, patience, trial=None, verbose=True):
    # Adam + early stopping on the val score, keeps the best epoch.
    # loss = sum over horizons. trial is only used during Optuna tuning.
    import optuna

    (X_tr, y_tr), (X_va, y_va) = train, val
    sign = 1 if maximize else -1
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    n = len(X_tr)
    best, best_state, stale = -float("inf"), None, 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(n)
        total_loss = 0.0
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            out = model(X_tr[idx])
            loss = sum(crit(out[h], y_tr[idx][:, h]) for h, crit in enumerate(criteria))
            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += loss.item() * len(idx)

        score = score_fn(model, X_va, y_va)
        if verbose:
            print(f"epoch {epoch:2d}  train_loss {total_loss / n:.4f}  {score_fn.__name__} {score:.4f}")

        if sign * score > best + 1e-4:
            best, stale = sign * score, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            stale += 1

        if trial is not None:
            trial.report(score, epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()

        if epoch >= floor_epochs and stale >= patience:
            if verbose:
                print(f"early stop at epoch {epoch}")
            break

    model.load_state_dict(best_state)
    return sign * best, epoch


def eval_regression(model, X_te, y_te):
    # test MAE and RMSE per horizon
    model.eval()
    results = {}
    with torch.no_grad():
        preds = model(X_te)
    for h, horizon in enumerate(FORECAST_HORIZONS):
        p, t = preds[h].numpy(), y_te[:, h].numpy()
        results[str(horizon)] = {"mae": float(mean_absolute_error(t, p)),
                                 "rmse": float(np.sqrt(mean_squared_error(t, p))),
                                 "support": int(len(t))}
    return results
