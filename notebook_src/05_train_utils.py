# Dataset, augmentation, and training utilities.
# Test batches are created only by eval_test_once, one model at a time.

import os
import json
import hashlib
import inspect
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

SPLIT_CSV = os.path.join(CACHE_DIR, "split.csv")
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

def load_meta_and_images(img_size):
    meta = pd.read_csv(SPLIT_CSV)
    # mmap: the process does not have to copy both resolutions into RAM at once.
    images = np.load(os.path.join(CACHE_DIR, "x%d.npy" % img_size), mmap_mode="r")
    if len(images) != len(meta):
        raise RuntimeError("cache and split.csv disagree; rebuild the cache")
    return meta, images

class YearbookDS(Dataset):
    def __init__(self, images, years, genders, train, kind):
        self.images = images
        self.years = np.asarray(years)
        # Integers, not strings: DataLoader's default collate cannot batch Python strings.
        self.genders = np.asarray([0 if g == "F" else 1 for g in genders], dtype=np.int64)
        self.train = train
        self.kind = kind  # "own" (1 channel, scaled to [-1, 1]) or "imagenet" (3 channels)

    def __len__(self):
        return len(self.years)

    def _augment(self, img):
        # img is float H×W in [0, 1]. Applied only on the training split.
        # Horizontal flip: the year does not depend on which way the face points.
        # This is online augmentation, not the duplicate-file removal in the data cell.
        if torch.rand(1).item() < 0.5:
            img = torch.flip(img, dims=[1])
        # Shift by at most 2 px. The face stays in frame; we do not rotate (that would undo the alignment).
        if torch.rand(1).item() < 0.5:
            pad = 2
            img = torch.nn.functional.pad(img[None], (pad, pad, pad, pad), mode="replicate")[0]
            top = int(torch.randint(0, 2 * pad + 1, (1,)).item())
            left = int(torch.randint(0, 2 * pad + 1, (1,)).item())
            h, w = self.images.shape[1], self.images.shape[2]
            img = img[top:top + h, left:left + w]
        # Mild brightness/contrast: scanners differ, and that difference is not the year label.
        if torch.rand(1).item() < 0.5:
            contrast = 0.9 + 0.2 * torch.rand(1).item()
            brightness = (torch.rand(1).item() - 0.5) * 0.1
            img = (img * contrast + brightness).clamp(0, 1)
        return img

    def __getitem__(self, i):
        img = torch.from_numpy(np.array(self.images[i], dtype=np.float32, copy=True) / 255.0)
        if self.train:
            img = self._augment(img)
        img = img.unsqueeze(0)  # 1×H×W
        if self.kind == "own":
            # Fixed map [0,1] → [-1,1]. Not estimated from pixels, so there is no extra data pass.
            img = (img - 0.5) / 0.5
        elif self.kind == "imagenet":
            # conv1 of a pretrained net expects 3 channels. Copying the gray value adds no new cue.
            img = img.repeat(3, 1, 1)
            img = (img - IMAGENET_MEAN) / IMAGENET_STD
        else:
            raise ValueError(self.kind)
        target = torch.tensor(float(year_to_unit(self.years[i])), dtype=torch.float32)
        return img, target, int(self.genders[i])

def make_loader(meta, images, split, train, kind):
    m = (meta.split == split).to_numpy()
    ds = YearbookDS(images[m], meta.loc[m, "year"], meta.loc[m, "gender"], train=train, kind=kind)
    generator = None
    if train:
        # Fixed generator: batch order follows SEED, so a rerun sees the same batches.
        generator = torch.Generator()
        generator.manual_seed(SEED)
    return DataLoader(
        ds,
        batch_size=BATCH,
        shuffle=train,
        num_workers=0,          # images are already in RAM; worker processes would only re-import libraries
        generator=generator,
        pin_memory=False,       # no GPU, so pinned host memory has nothing to transfer to
    )

def predict_split(model, loader):
    # Labels come back with the images, so this stays correct even if shuffle were on.
    model.eval()
    preds, trues, genders = [], [], []
    with torch.no_grad():
        for xb, yb, gb in loader:
            # view(-1): a Linear head is (N, 1). Huber would broadcast that against (N,) into an N×N loss.
            preds.append(model(xb).view(-1).detach().cpu().numpy())
            trues.append(yb.detach().cpu().numpy())
            genders.append(gb.detach().cpu().numpy())
    gender = np.where(np.concatenate(genders) == 0, "F", "M")
    return unit_to_year(np.concatenate(trues)), unit_to_year(np.concatenate(preds)), gender

def train_one(
    model,
    train_loader,
    val_loader,
    epochs,
    lr,
    patience,
    ckpt_path,
    train_mode=None,
    extra=None,
    lr_groups=None,
):
    """AdamW + OneCycle + Huber. Early stop on validation MAE in years.
    The test set is not an argument of this function, so it cannot be used for tuning.
    """
    # Huber on the unit interval. delta = 5 years: smaller errors stay quadratic (stable gradients),
    # larger errors become linear so one wildly wrong face does not dominate the step.
    # L1 would be the alternative ablation; we do not change the loss and the image size at once.
    criterion = nn.HuberLoss(delta=HUBER_DELTA_YEARS / YEAR_SPAN)
    if lr_groups is None:
        params = [p for p in model.parameters() if p.requires_grad]
        optimizer_groups = params
        max_lrs = lr
    else:
        optimizer_groups = [
            {
                "params": [parameter for parameter in group["params"] if parameter.requires_grad],
                "lr": group["lr"],
            }
            for group in lr_groups
        ]
        optimizer_groups = [
            group for group in optimizer_groups if group["params"]
        ]
        if not optimizer_groups:
            raise ValueError("lr_groups must contain trainable parameters")
        grouped_ids = {
            id(parameter)
            for group in optimizer_groups
            for parameter in group["params"]
        }
        trainable_ids = {
            id(parameter) for parameter in model.parameters() if parameter.requires_grad
        }
        if grouped_ids != trainable_ids:
            raise ValueError("lr_groups must cover each trainable parameter exactly once")
        max_lrs = [group["lr"] for group in optimizer_groups]
    # AdamW: weight decay is applied to the weights themselves, not to Adam's moment buffers.
    # It is the regularizer that keeps a small net from memorising ~6k training faces.
    opt = torch.optim.AdamW(optimizer_groups, lr=lr, weight_decay=WEIGHT_DECAY)
    # OneCycle warms up, then anneals, inside a short epoch budget. A fixed lr would need a search
    # (more runs, more carbon). Cosine has no warmup, which is a rough first step for a new head.
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=max_lrs, epochs=epochs, steps_per_epoch=len(train_loader), pct_start=0.3,
    )
    set_seed(SEED)  # augmentation stream, not the weights (those already exist)
    best = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    bad = 0
    ran = 0
    for epoch in range(epochs):
        if train_mode is None:
            model.train()
        else:
            # Pretrained nets: frozen stages stay in eval so their BatchNorm keeps ImageNet
            # running stats. model.train() on the whole net would re-estimate those from our batches.
            train_mode()
        total = 0.0
        n = 0
        for xb, yb, _ in train_loader:
            opt.zero_grad(set_to_none=True)  # set_to_none avoids writing zeros into unused gradients
            pred = model(xb).view(-1)  # (N, 1) -> (N,). See predict_split for why.
            loss = criterion(pred, yb)
            loss.backward()
            opt.step()
            sched.step()
            total += float(loss.item()) * len(xb)
            n += len(xb)
        ran = epoch + 1
        y_true, y_pred, gender = predict_split(model, val_loader)
        val_mae = evaluate_all(y_true, y_pred, gender, "val epoch %d" % ran, verbose=False)[0]["MAE"]
        print("epoch %d  train Huber %.4f  val MAE %.3f years" % (ran, total / max(n, 1), val_mae))
        if val_mae < best - 1e-3:
            best = val_mae
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                # Stop when validation MAE stalls. The decision does not look at the test set.
                print("early stop at epoch %d (best val MAE %.3f)" % (ran, best))
                break
    model.load_state_dict(best_state)  # the best validation epoch, not the last epoch
    blob = {"state_dict": best_state, "best_val_mae": best, "epochs_ran": ran}
    if extra:
        blob.update(extra)
    torch.save(blob, ckpt_path)
    backup_file(ckpt_path)
    return {"best_val_mae": best, "epochs_ran": ran, "ckpt": ckpt_path}

def load_ckpt(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")

def checkpoint_protocol_hash(
    model, img_size, kind, epochs, lr, patience, train_mode=None, lr_group_rates=None
):
    sources = [train_one, YearbookDS.__getitem__, YearbookDS._augment, model.__class__]
    if train_mode is not None:
        sources.append(train_mode)
    digest = hashlib.sha256()
    for source in sources:
        digest.update(inspect.getsource(source).encode("utf-8"))
    settings = {
        "seed": SEED,
        "img_size": img_size,
        "kind": kind,
        "epochs": epochs,
        "lr": lr,
        "patience": patience,
        "batch_size": BATCH,
        "weight_decay": WEIGHT_DECAY,
        "huber_delta_years": HUBER_DELTA_YEARS,
        "year_min": YEAR_MIN,
        "year_span": YEAR_SPAN,
        "split_md5": split_fingerprint(),
        "lr_group_rates": lr_group_rates,
    }
    digest.update(json.dumps(settings, sort_keys=True).encode("utf-8"))
    return digest.hexdigest()

def measure_inference_energy(
    model_name, model, loader, predictions=20000, repeats=3, min_seconds=20
):
    if predictions < 1 or repeats < 1 or min_seconds <= 0:
        raise ValueError("predictions, repeats, and min_seconds must be positive")
    model.eval()
    energy_per_1k = []
    repeat_measurements = []
    for repeat in range(1, repeats + 1):
        run_name = "%s_inference_energy_rep%d" % (model_name, repeat)

        def _measure():
            count = 0
            started = time.monotonic()
            batches = iter(loader)
            with torch.inference_mode():
                while count < predictions or time.monotonic() - started < min_seconds:
                    try:
                        batch = next(batches)
                    except StopIteration:
                        batches = iter(loader)
                        try:
                            batch = next(batches)
                        except StopIteration as error:
                            raise ValueError("Inference energy loader is empty") from error
                    inputs = batch[0]
                    take = min(len(inputs), predictions - count)
                    if take > 0:
                        model(inputs[:take])
                        count += take
                    else:
                        model(inputs)
                        count += len(inputs)
            return {
                "predictions": count,
                "duration_seconds": time.monotonic() - started,
                "repeat": repeat,
            }

        measurement = run_tracked(run_name, _measure)
        ledger_path = os.path.join(LOG_DIR, "emissions.csv")
        if not os.path.isfile(ledger_path):
            raise FileNotFoundError("CodeCarbon did not create " + ledger_path)
        ledger = pd.read_csv(ledger_path)
        energy_column = (
            "energy_consumed"
            if "energy_consumed" in ledger
            else "energy_consumed_kwh"
        )
        matching = ledger.loc[ledger.project_name == run_name, energy_column]
        if matching.empty:
            raise RuntimeError("No CodeCarbon energy row found for " + run_name)
        energy_kwh = float(matching.iloc[-1])
        repeat_measurements.append(
            {
                "kwh": energy_kwh,
                "predictions": measurement["predictions"],
                "duration_seconds": measurement["duration_seconds"],
            }
        )
        energy_per_1k.append(
            energy_kwh * 1000.0 / measurement["predictions"]
        )
    return {
        "minimum_predictions_per_repeat": predictions,
        "minimum_duration_seconds": min_seconds,
        "repeats": repeats,
        "repeat_measurements": repeat_measurements,
        "median_kwh_per_1k": float(np.median(energy_per_1k)),
        "measurement_input": "cycled, unaugmented test images; batch inference",
    }

def fit_or_load(model, run_stem, img_size, kind, epochs, lr, patience, train_mode=None):
    """Train unless a checkpoint for this split and these hyperparameters already exists.
    The test loader is built only after training, and eval_test_once will not re-read the test set
    if a report for this split is already on disk.
    """
    meta, images = load_meta_and_images(img_size)
    ckpt_path = os.path.join(CKPT_DIR, run_stem + ".pt")
    fp = split_fingerprint()
    protocol_hash = checkpoint_protocol_hash(
        model, img_size, kind, epochs, lr, patience, train_mode
    )
    loaded = False
    if USE_EXISTING_CKPT and os.path.isfile(ckpt_path):
        blob = load_ckpt(ckpt_path)
        same = (
            blob.get("img_size") == img_size
            and blob.get("seed") == SEED
            and blob.get("epochs") == epochs
            and blob.get("lr") == lr
            and blob.get("patience") == patience
            and blob.get("kind") == kind
            and blob.get("split_md5") == fp
            and blob.get("protocol_sha256") == protocol_hash
        )
        if same:
            model.load_state_dict(blob["state_dict"])
            loaded = True
            print("loaded", ckpt_path, "best val MAE %.3f (not retraining)" % blob["best_val_mae"])
        else:
            print("checkpoint settings differ from the current config; training again")
    if not loaded:
        train_loader = make_loader(meta, images, "train", True, kind)
        val_loader = make_loader(meta, images, "val", False, kind)
        extra = {
            "img_size": img_size, "seed": SEED, "epochs": epochs, "lr": lr,
            "patience": patience, "kind": kind, "split_md5": fp,
            "protocol_sha256": protocol_hash, "run_stem": run_stem,
        }
        def _train():
            return train_one(
                model, train_loader, val_loader, epochs, lr, patience, ckpt_path,
                train_mode=train_mode, extra=extra,
            )
        run_tracked(run_stem + "_train", _train)
        model.load_state_dict(load_ckpt(ckpt_path)["state_dict"])
    checkpoint_hash = hashlib.sha256(open(ckpt_path, "rb").read()).hexdigest()
    test_loader = make_loader(meta, images, "test", False, kind)
    return eval_test_once(run_stem + "_test", model, test_loader, checkpoint_hash)

def eval_test_once(run_name, model, loader, checkpoint_hash):
    """One test evaluation per saved model. A repeat with the same split reloads the stored report."""
    report_path = os.path.join(REPORT_DIR, run_name + ".json")
    fp = split_fingerprint()
    if USE_EXISTING_CKPT and os.path.isfile(report_path):
        old = json.load(open(report_path))
        if old.get("split_md5") == fp and old.get("checkpoint_sha256") == checkpoint_hash:
            print(run_name, "already evaluated on this split; test set not read again")
            print({k: old[k] for k in ("MAE", "RMSE", "R2", "MedianAE")})
            return old
        print(run_name, "saved report does not match the current checkpoint; reevaluating.")

    def _run():
        y_true, y_pred, gender = predict_split(model, loader)
        report, _ = evaluate_all(y_true, y_pred, gender, run_name)
        report["split_md5"] = fp
        report["checkpoint_sha256"] = checkpoint_hash
        return report

    info = run_tracked(run_name, _run)
    json.dump(_jsonable(info), open(report_path, "w"), indent=2)
    backup_file(report_path)
    return info
