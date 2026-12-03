import os
_THREAD_LIMIT = os.environ.get("YEARBOOK_THREADS", "2")
os.environ["OMP_NUM_THREADS"] = _THREAD_LIMIT
os.environ["MKL_NUM_THREADS"] = _THREAD_LIMIT

import hashlib
import json
import random

import numpy as np
import torch
from codecarbon import EmissionsTracker, OfflineEmissionsTracker

# ---- paths -----------------------------------------------------------------
# Gender is the parent folder (F or M). Year is the first filename field.
_CANDIDATES = [
    os.environ.get("DATA_DIR", ""),
    os.path.join(PROJECT_DIR, "faces_aligned_small_mirrored_co_aligned_cropped_cleaned"),
]

def _has_faces(path):
    return bool(path) and os.path.isdir(os.path.join(path, "F")) and os.path.isdir(os.path.join(path, "M"))

DATA_DIR = next((p for p in _CANDIDATES if _has_faces(p)), None)
if DATA_DIR is None:
    raise FileNotFoundError("Point DATA_DIR at the folder that contains F/ and M/.")

WORK_DIR = os.environ.get("YEARBOOK_WORK_DIR", os.path.join(PROJECT_DIR, "yearbook_work"))
CACHE_DIR = os.path.join(WORK_DIR, "cache")
LOG_DIR = os.path.join(WORK_DIR, "logs")          # emissions.csv lives here
CKPT_DIR = os.path.join(WORK_DIR, "checkpoints")
REPORT_DIR = os.path.join(WORK_DIR, "reports")
for _d in (CACHE_DIR, LOG_DIR, CKPT_DIR, REPORT_DIR):
    os.makedirs(_d, exist_ok=True)

def backup_file(path):
    # Kept for the existing save hooks; local runs do not copy files externally.
    return None

# ---- experiment constants (the only place these live) ----------------------
SEED = 42
YEAR_MIN, YEAR_MAX = 1905, 2013
YEAR_SPAN = YEAR_MAX - YEAR_MIN          # 108. One year is 1/108 on the network's target scale.
SUBSET_TARGET = 9000                     # inside the 8k–10k band
IMG_SIZE = 64                            # primary resolution, declared before seeing test metrics
ABLATION_IMG_SIZE = 96                   # the single ablation change
BATCH = 32
OWN_EPOCHS = 6
STD_EPOCHS = 2
OWN_LR = 1e-3                            # from-scratch net; needs a real step size
STD_LR = 1e-4                            # pretrained net; a large step would erase ImageNet filters
WEIGHT_DECAY = 1e-4
OWN_PATIENCE = 2                         # early stop on validation MAE (years), never on test
STD_PATIENCE = 1
HUBER_DELTA_YEARS = 5.0                  # see the loss comment in the training cell
N_THREADS = int(os.environ.get("YEARBOOK_THREADS", "2"))
FORCE_REBUILD_CACHE = False
# After a disconnect, existing checkpoints are reused instead of spending the carbon again.
# Delete checkpoints/ and reports/ (or set this False) after you change a hyperparameter.
USE_EXISTING_CKPT = True

# If one training cell exceeds ~15 min, lower these in order: STD_EPOCHS 2→1,
# OWN_EPOCHS 6→4, SUBSET_TARGET 9000→6000. Keep IMG_SIZE at 64. Do not touch the test split.

def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    # CPU conv is deterministic given the seed. We do not enable torch deterministic
    # algorithms: they are slower and would raise the carbon cost for no accuracy gain here.

set_seed(SEED)
torch.set_num_threads(N_THREADS)

def year_to_unit(year):
    # Fixed endpoints of the label definition, not statistics of a split.
    # Using the train mean/std would be valid only if fit on train; constants cannot leak.
    return (np.asarray(year, dtype=np.float32) - YEAR_MIN) / YEAR_SPAN

def unit_to_year(z):
    return np.asarray(z, dtype=np.float64) * YEAR_SPAN + YEAR_MIN

def split_fingerprint():
    path = os.path.join(CACHE_DIR, "split.csv")
    return hashlib.md5(open(path, "rb").read()).hexdigest()

def _jsonable(obj):
    # json.dumps cannot handle numpy scalars that leak out of a metric dict.
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    return obj

def run_tracked(name, fn):
    """Run fn() inside CodeCarbon. stop() is in finally so a crash still logs the run.
    Every training, eval, complexity, and failed attempt goes through here.
    On CPU, CodeCarbon may estimate power from configured TDP rather than a direct
    hardware energy counter. Treat kWh as an estimate, not a watt-meter reading.
    """
    country_iso_code = os.environ.get("YEARBOOK_COUNTRY_ISO_CODE")
    tracker_type = OfflineEmissionsTracker if country_iso_code else EmissionsTracker
    tracker_options = {
        "project_name": name,
        "output_dir": LOG_DIR,
        "output_file": "emissions.csv",
        "measure_power_secs": 15,
        "log_level": "error",
        "save_to_file": True,
    }
    if country_iso_code:
        tracker_options["country_iso_code"] = country_iso_code
    tracker = tracker_type(**tracker_options)
    tracker.start()
    try:
        info = fn()
    except BaseException as error:
        tracker.stop()
        backup_file(os.path.join(LOG_DIR, "emissions.csv"))
        failed_info = {
            "project_name": name,
            "status": "failed",
            "error_type": type(error).__name__,
            "error": str(error),
        }
        log_path = os.path.join(LOG_DIR, "runs.jsonl")
        with open(log_path, "a") as f:
            f.write(json.dumps(_jsonable(failed_info)) + "\n")
        backup_file(log_path)
        raise
    else:
        tracker.stop()
        backup_file(os.path.join(LOG_DIR, "emissions.csv"))
    if info is None:
        info = {}
    info["project_name"] = name
    log_path = os.path.join(LOG_DIR, "runs.jsonl")
    with open(log_path, "a") as f:
        f.write(json.dumps(_jsonable(info)) + "\n")
    backup_file(log_path)
    return info

print("DATA_DIR:", DATA_DIR)
print("WORK_DIR:", WORK_DIR)
print("threads:", torch.get_num_threads(), "seed:", SEED)
print("Primary model: OwnCNN %dpx Huber. Ablation: %dpx, same loss, same epochs." % (IMG_SIZE, ABLATION_IMG_SIZE))
