# Training-mean baseline.
# The "training" cost is computing one mean. It is still tracked.

import os
import json
import numpy as np
import pandas as pd

SPLIT_CSV = os.path.join(CACHE_DIR, "split.csv")

def _baseline():
    meta = pd.read_csv(SPLIT_CSV)
    # Mean of the TRAIN years only. Val/test years must not move this number.
    mu = float(meta.loc[meta.split == "train", "year"].mean())
    test = meta[meta.split == "test"]
    y_true = test.year.to_numpy(dtype=np.float64)
    y_pred = np.full(len(test), mu, dtype=np.float64)
    report, _ = evaluate_all(y_true, y_pred, test.gender.to_numpy(), "Mean baseline (train mean = %.2f)" % mu)
    report["train_mean_year"] = mu
    report["split_md5"] = split_fingerprint()
    return report

report_path = os.path.join(REPORT_DIR, "baseline_eval.json")
saved = None
if USE_EXISTING_CKPT and os.path.isfile(report_path):
    saved = json.load(open(report_path))
if saved and saved.get("split_md5") == split_fingerprint():
    # Already evaluated for this split. A second pass would spend energy and peek at the test set again.
    print("reusing stored baseline report; test set not read again")
    print({k: saved[k] for k in ("MAE", "RMSE", "R2", "MedianAE")})
else:
    info = run_tracked("baseline_eval", _baseline)
    json.dump(_jsonable(info), open(report_path, "w"), indent=2)
    backup_file(report_path)
