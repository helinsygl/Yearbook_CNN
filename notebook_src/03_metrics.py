# Shared evaluation metrics for every model.

import numpy as np
import pandas as pd

ERA_ORDER = ["<1930", "1930-1960", "1960-1990", "1990+"]

def era_name(year):
    # Left-closed, right-open, so a boundary year is counted once.
    # 1930 goes to 1930-1960, 1960 goes to 1960-1990, 1990 goes to 1990+.
    year = float(year)
    if year < 1930:
        return "<1930"
    if year < 1960:
        return "1930-1960"
    if year < 1990:
        return "1960-1990"
    return "1990+"

def _block(y_true, y_pred):
    err = y_pred - y_true
    abs_err = np.abs(err)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    # R² uses the mean of THESE rows. It is negative when the model loses to that mean.
    # The baseline predicts the train mean, so its test R² is near 0, not exactly 0.
    r2 = float("nan") if ss_tot == 0 else float(1.0 - np.sum(err ** 2) / ss_tot)
    return {
        "n": int(len(y_true)),
        "MAE": float(abs_err.mean()),
        "RMSE": float(np.sqrt(np.mean(err ** 2))),
        "R2": r2,
        "MedianAE": float(np.median(abs_err)),
        "bias": float(err.mean()),
    }

def evaluate_all(y_true, y_pred, gender, title, verbose=True):
    """MAE, RMSE, R², median AE, plus MAE and bias by gender and by era.
    y_* are calendar years. gender is an array of 'F'/'M' aligned with them.
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    gender = np.asarray(gender)
    overall = _block(y_true, y_pred)
    rows = []
    for g in ("F", "M"):
        m = gender == g
        if m.any():
            rows.append({"group": "gender:" + g, **_block(y_true[m], y_pred[m])})
    eras = np.array([era_name(y) for y in y_true])
    for name in ERA_ORDER:
        m = eras == name
        if m.any():
            rows.append({"group": "era:" + name, **_block(y_true[m], y_pred[m])})
    table = pd.DataFrame(rows)
    print("\n== %s ==" % title)
    print("MAE %.3f  RMSE %.3f  R2 %.3f  median AE %.3f  (n=%d)" % (
        overall["MAE"], overall["RMSE"], overall["R2"], overall["MedianAE"], overall["n"]))
    print("MAE by gender:", {r["group"]: round(r["MAE"], 3) for r in rows if r["group"].startswith("gender")})
    print("MAE by era:", {r["group"]: round(r["MAE"], 3) for r in rows if r["group"].startswith("era")})
    # Full bias table on final evaluations; epoch logs stay concise.
    if verbose:
        print(table.round(3).to_string(index=False))
    overall["MAE_gender"] = {r["group"].split(":")[1]: r["MAE"] for r in rows if r["group"].startswith("gender")}
    overall["MAE_era"] = {r["group"].split(":")[1]: r["MAE"] for r in rows if r["group"].startswith("era")}
    return overall, table
