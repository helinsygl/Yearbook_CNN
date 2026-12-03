# Parameters, FLOPs, latency, and energy per 1,000 predictions.
# Rebuilds each net with weights=None and loads our checkpoint, so ImageNet is not downloaded again.

import os
import time
import copy
import json
import hashlib
import torch
import torch.nn as nn
from thop import profile
from torchvision.models import resnet18, mobilenet_v3_small

def _first_test_batch(img_size, kind):
    meta, images = load_meta_and_images(img_size)
    loader = make_loader(meta, images, "test", train=False, kind=kind)
    xb, _, _ = next(iter(loader))
    return xb[:1].contiguous()

def _test_loader(img_size, kind):
    meta, images = load_meta_and_images(img_size)
    return make_loader(meta, images, "test", train=False, kind=kind)

def _thop(model, sample):
    # Deepcopy so thop's hooks are not left on the model we time next.
    probe = copy.deepcopy(model).eval()
    macs, params = profile(probe, inputs=(sample,), verbose=False)
    del probe
    return int(macs), int(params)

def _latency_ms(model, sample, repeats=30):
    model.eval()
    with torch.no_grad():
        for _ in range(10):  # warmup, not part of the timed loop
            model(sample)
        t0 = time.perf_counter()
        for _ in range(repeats):
            model(sample)
        return (time.perf_counter() - t0) / repeats * 1000.0

def profile_one(name, model, sample, ckpt_path, energy_loader):
    def _complexity():
        macs, params = _thop(model, sample)
        numel = sum(p.numel() for p in model.parameters())
        if params != numel:
            raise RuntimeError("%s thop params %d != numel %d" % (name, params, numel))
        # 1 MAC = 1 multiply + 1 add. thop returns MACs; the table column is MFLOPs.
        return {
            "params": numel,
            "macs": macs,
            "mflops": 2.0 * macs / 1e6,
            "file_mb": os.path.getsize(ckpt_path) / 1e6,
        }
    stats = run_tracked(name + "_complexity", _complexity)

    def _lat():
        return {"ms_per_image": _latency_ms(model, sample)}
    lat = run_tracked(name + "_latency", _lat)

    prediction_count = int(os.environ.get("YEARBOOK_PROFILE_PREDICTIONS", "20000"))
    repeat_count = int(os.environ.get("YEARBOOK_PROFILE_REPEATS", "3"))
    energy = measure_inference_energy(
        name, model, energy_loader, prediction_count, repeat_count
    )
    with open(ckpt_path, "rb") as checkpoint:
        checkpoint_hash = hashlib.sha256(checkpoint.read()).hexdigest()
    profile_report = {
        **stats,
        **lat,
        "checkpoint_sha256": checkpoint_hash,
        "profile_input": "cycled, unaugmented test images; batch inference",
        "inference_energy": energy,
    }
    report_path = os.path.join(REPORT_DIR, name + "_profile_v1.json")
    with open(report_path, "w", encoding="utf-8") as destination:
        json.dump(profile_report, destination, indent=2)
    print("%s  params=%d  MFLOPs=%.2f  %.2f ms/img  %.2f MB" % (
        name, stats["params"], stats["mflops"], lat["ms_per_image"], stats["file_mb"]))
    print(
        "%s median energy %.8f kWh / 1k predictions (%d repeats of %d test images)"
        % (name, energy["median_kwh_per_1k"], repeat_count, prediction_count)
    )
    print("Saved profile:", report_path)

_needed = ["own_cnn_v2_64.pt", "own_cnn_v2_96.pt", "resnet18.pt", "mobilenet_v3_small.pt"]
_missing = [n for n in _needed if not os.path.isfile(os.path.join(CKPT_DIR, n))]
if _missing:
    raise FileNotFoundError("Train these before profiling: " + ", ".join(_missing))

# Own nets from scratch. Standard nets: random init is overwritten by the checkpoint.
specs = []
m64 = YearbookCNN()
m64.load_state_dict(load_ckpt(os.path.join(CKPT_DIR, "own_cnn_v2_64.pt"))["state_dict"])
specs.append(("own_cnn_v2_64", m64, _first_test_batch(IMG_SIZE, "own"), os.path.join(CKPT_DIR, "own_cnn_v2_64.pt"), _test_loader(IMG_SIZE, "own")))

m96 = YearbookCNN()
m96.load_state_dict(load_ckpt(os.path.join(CKPT_DIR, "own_cnn_v2_96.pt"))["state_dict"])
specs.append(("own_cnn_v2_96", m96, _first_test_batch(ABLATION_IMG_SIZE, "own"), os.path.join(CKPT_DIR, "own_cnn_v2_96.pt"), _test_loader(ABLATION_IMG_SIZE, "own")))

try:
    res = resnet18(weights=None)
except TypeError:
    res = resnet18(pretrained=False)
res.fc = nn.Linear(res.fc.in_features, 1)
res.load_state_dict(load_ckpt(os.path.join(CKPT_DIR, "resnet18.pt"))["state_dict"])
specs.append(("resnet18", res, _first_test_batch(IMG_SIZE, "imagenet"), os.path.join(CKPT_DIR, "resnet18.pt"), _test_loader(IMG_SIZE, "imagenet")))

try:
    mob = mobilenet_v3_small(weights=None)
except TypeError:
    mob = mobilenet_v3_small(pretrained=False)
mob.classifier[-1] = nn.Linear(mob.classifier[-1].in_features, 1)
mob.load_state_dict(load_ckpt(os.path.join(CKPT_DIR, "mobilenet_v3_small.pt"))["state_dict"])
specs.append(("mobilenet_v3_small", mob, _first_test_batch(IMG_SIZE, "imagenet"), os.path.join(CKPT_DIR, "mobilenet_v3_small.pt"), _test_loader(IMG_SIZE, "imagenet")))

def profile_baseline():
    # The baseline is a constant, so params and FLOPs are 0. We still time it and track it.
    meta, _ = load_meta_and_images(IMG_SIZE)
    mu = float(meta.loc[meta.split == "train", "year"].mean())

    def _complexity():
        return {"params": 0, "macs": 0, "mflops": 0.0, "file_mb": 0.0}

    def _lat():
        t0 = time.perf_counter()
        sink = 0.0
        for _ in range(1000):
            sink += mu
        n_pred = 1000
        elapsed = time.perf_counter() - t0
        # milliseconds per prediction: seconds × 1000 / count.
        return {"ms_per_image": elapsed * 1000.0 / n_pred, "sink": sink}

    run_tracked("baseline_complexity", _complexity)
    run_tracked("baseline_latency", _lat)

profile_baseline()
for name, model, sample, ckpt, energy_loader in specs:
    profile_one(name, model, sample, ckpt, energy_loader)

print("On CPU, CodeCarbon may estimate power from CPU TDP when hardware energy counters are missing.")
