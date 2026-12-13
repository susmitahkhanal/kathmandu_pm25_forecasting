# Re-runs the seed-42 tuned per-station LSTM regression with a 40-epoch cap (index.ipynb, reg_{s}_tuned.pt)
# and a 300-epoch cap (gnn_lstm.ipynb lstm300(), reg_{s}_tuned300_eval.json), using the same code path
# (load_station_tensors -> set_seed(42) -> RegHead -> common.fit). Records the stopping epoch, the best
# epoch and the validation MAE of every epoch, then compares test predictions and metrics between the two
# runs, against the saved weights and against the saved result files. Writes only new files:
#   processed/seed42_epoch_check.json, processed/seed42_epoch_check_metrics.csv
# Usage: python seed42_epoch_check.py
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from common import (OUT_DIR, STATIONS, FORECAST_HORIZONS, set_seed, read_json, write_json,
                    load_station_tensors, RegHead, fit, val_mae, eval_regression)

FLOOR, PATIENCE = 5, 5
CAPS = {"cap40": 40, "cap300": 300}
params = read_json(OUT_DIR / "optuna_reg_best_params.json")


def predict(model, X):
    model.eval()
    with torch.no_grad():
        return torch.stack(model(X), dim=1).numpy()


def metrics(pred, y):
    out = {}
    for h, hz in enumerate(FORECAST_HORIZONS):
        p, t = pred[:, h].astype(np.float64), y[:, h].astype(np.float64)
        mse = ((t - p) ** 2).mean()
        out[str(hz)] = {"mae": float(np.abs(t - p).mean()), "rmse": float(np.sqrt(mse)),
                        "r2": float(1 - mse / t.var())}
    return out


record = {"torch": torch.__version__, "threads": torch.get_num_threads(), "floor_epochs": FLOOR,
          "patience": PATIENCE, "params": params, "runs": {}, "comparison": {}}
rows = []
for s in STATIONS:
    (X_tr, y_tr), (X_va, y_va), (X_te, y_te), n_feat = load_station_tensors(s)
    p = params[s]
    preds, states = {}, {}
    for name, cap in CAPS.items():
        history = []

        def logged_val_mae(model, X, y):
            v = val_mae(model, X, y)
            history.append(v)
            return v

        set_seed(42)
        model = RegHead(n_feat, p["hidden"], len(FORECAST_HORIZONS), dropout=p["dropout"])
        t0 = time.time()
        best, stop_epoch = fit(model, [nn.MSELoss() for _ in FORECAST_HORIZONS], (X_tr, y_tr), (X_va, y_va),
                               logged_val_mae, maximize=False, lr=p["lr"], batch_size=p["batch_size"],
                               max_epochs=cap, floor_epochs=FLOOR, patience=PATIENCE, verbose=False)
        secs = time.time() - t0
        # best epoch as fit() picks it: first epoch that improved by more than 1e-4 and was never beaten
        b, best_epoch = float("inf"), None
        for e, v in enumerate(history, 1):
            if v < b - 1e-4:
                b, best_epoch = v, e
        preds[name] = predict(model, X_te)
        states[name] = {k: v.clone() for k, v in model.state_dict().items()}
        m = metrics(preds[name], y_te.numpy())
        rec = {"max_epochs": cap, "stopped_epoch": stop_epoch, "best_epoch": best_epoch,
               "hit_cap": stop_epoch == cap, "best_val_mae": best, "val_mae_per_epoch": history,
               "seconds": round(secs, 1), "test": m}
        record["runs"].setdefault(s, {})[name] = rec
        for hz, v in m.items():
            rows.append({"station": s, "run": name, "horizon": hz, "stopped_epoch": stop_epoch,
                         "best_epoch": best_epoch, **v})
        print(f"{s} {name}: stopped {stop_epoch}, best {best_epoch}, val {best:.4f}, {secs:.0f}s, "
              f"MAE {[round(v['mae'], 3) for v in m.values()]}", flush=True)

    # saved artefacts
    saved_model = RegHead(n_feat, p["hidden"], len(FORECAST_HORIZONS), dropout=p["dropout"])
    saved_model.load_state_dict(torch.load(OUT_DIR / f"reg_{s}_tuned.pt"))
    saved_pred = predict(saved_model, X_te)
    saved40 = read_json(OUT_DIR / f"reg_{s}_tuned_eval.json")
    saved300 = read_json(OUT_DIR / f"reg_{s}_tuned300_eval.json")
    same_weights = all(torch.equal(states["cap40"][k], states["cap300"][k]) for k in states["cap40"])
    same_as_saved_pt = all(torch.equal(states["cap40"][k], saved_model.state_dict()[k]) for k in states["cap40"])
    record["comparison"][s] = {
        "weights_cap40_equal_cap300": same_weights,
        "max_abs_pred_diff_cap40_vs_cap300": float(np.abs(preds["cap40"] - preds["cap300"]).max()),
        "weights_cap40_equal_saved_tuned_pt": same_as_saved_pt,
        "max_abs_pred_diff_cap40_vs_saved_pt": float(np.abs(preds["cap40"] - saved_pred).max()),
        "max_abs_mae_diff_cap40_vs_saved_tuned_eval": max(
            abs(record["runs"][s]["cap40"]["test"][h]["mae"] - saved40[h]["mae"]) for h in saved40),
        "max_abs_mae_diff_cap300_vs_saved_tuned300_eval": max(
            abs(record["runs"][s]["cap300"]["test"][h]["mae"] - saved300[h]["mae"]) for h in saved300),
        "max_abs_rmse_diff_cap300_vs_saved_tuned300_eval": max(
            abs(record["runs"][s]["cap300"]["test"][h]["rmse"] - saved300[h]["rmse"]) for h in saved300),
    }
    print(s, record["comparison"][s], flush=True)

write_json(record, OUT_DIR / "seed42_epoch_check.json")
pd.DataFrame(rows).round(4).to_csv(OUT_DIR / "seed42_epoch_check_metrics.csv", index=False)
print("saved processed/seed42_epoch_check.json and processed/seed42_epoch_check_metrics.csv")
