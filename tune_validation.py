import argparse
import copy
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from PIL import Image
from torchvision.models import mobilenet_v3_small, resnet18
from tqdm import tqdm


PROJECT_DIR = Path(__file__).resolve().parent
SOURCE_DIR = PROJECT_DIR / "notebook_src"
for source_name in (
    "01_config.py",
    "02_data.py",
    "03_metrics.py",
    "05_train_utils.py",
    "06_model.py",
):
    source_path = SOURCE_DIR / source_name
    exec(
        compile(source_path.read_text(encoding="utf-8"), str(source_path), "exec"),
        globals(),
    )


FRESH_TEST_NAME = "fresh_yearbook_test_v1"
FRESH_TEST_CSV = os.path.join(CACHE_DIR, FRESH_TEST_NAME + ".csv")
FRESH_TEST_IMAGES = os.path.join(CACHE_DIR, FRESH_TEST_NAME + "_x64.npy")
TUNING_REPORT = os.path.join(REPORT_DIR, "validation_tuning_v1.json")
FINAL_RESULTS = os.path.join(WORK_DIR, "results_fresh_test_v1.csv")
FINAL_PLOT = os.path.join(WORK_DIR, "mae_vs_co2_fresh_test_v1.png")
LOCKED_TEST_RESULTS = os.path.join(WORK_DIR, "results_project_v1.csv")
LOCKED_TEST_PLOT = os.path.join(WORK_DIR, "mae_vs_co2_project_v1.png")
LOCKED_TEST_ACCEPTANCE = os.path.join(REPORT_DIR, "acceptance_project_v1.json")
DEFAULT_TUNING_TRIALS = (
    {"name": "lr7e-4_e10", "epochs": 10, "lr": 7e-4, "patience": 3},
    {"name": "lr5e-4_e10", "epochs": 10, "lr": 5e-4, "patience": 3},
)


def _checkpoint_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _project_relative(path):
    return Path(path).resolve().relative_to(PROJECT_DIR).as_posix()


def _emissions_ledger():
    raw_path = Path(LOG_DIR) / "emissions.csv"
    country_code = os.environ.get("YEARBOOK_COUNTRY_ISO_CODE")
    if country_code:
        from normalize_emissions import normalize_emissions

        normalized_path, ledger, _, _ = normalize_emissions(country_code)
        return Path(normalized_path), ledger
    normalized_path = Path(LOG_DIR) / "emissions_normalized_TUR.csv"
    if normalized_path.is_file():
        return normalized_path, pd.read_csv(normalized_path)
    if not raw_path.is_file():
        raise FileNotFoundError("No CodeCarbon ledger found under " + str(LOG_DIR))
    return raw_path, pd.read_csv(raw_path)


def build_fresh_test():
    if os.path.isfile(FRESH_TEST_CSV) and os.path.isfile(FRESH_TEST_IMAGES):
        test_meta = pd.read_csv(FRESH_TEST_CSV)
        if test_meta.split.eq("test").all():
            return test_meta, np.load(FRESH_TEST_IMAGES, mmap_mode="r")

    def prepare():
        old_meta, _ = load_meta_and_images(IMG_SIZE)
        previously_used_yearbooks = set(old_meta.yearbook)
        all_meta = parse_all_paths(DATA_DIR)
        fresh = all_meta[~all_meta.yearbook.isin(previously_used_yearbooks)].copy()
        fresh, _, _ = drop_mirror_duplicates(fresh)
        if len(fresh) < 200:
            raise RuntimeError(
                "Only %d unseen portraits remain outside all previously used yearbooks; "
                "cannot create a useful independent test set." % len(fresh)
            )
        fresh["bin"] = (fresh.year - YEAR_MIN) // 5
        fresh["split"] = "test"
        fresh = fresh.reset_index(drop=True)
        images = np.empty((len(fresh), IMG_SIZE, IMG_SIZE), dtype=np.uint8)
        for i, path in enumerate(fresh.path):
            with Image.open(path) as image:
                gray = image.convert("L")
                images[i] = np.asarray(
                    gray.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR),
                    dtype=np.uint8,
                )
            if (i + 1) % 100 == 0 or i + 1 == len(fresh):
                print("Fresh holdout images cached: %d / %d" % (i + 1, len(fresh)))
        fresh.to_csv(FRESH_TEST_CSV, index=False)
        np.save(FRESH_TEST_IMAGES, images)
        old_groups = set(old_meta.yearbook)
        if old_groups.intersection(fresh.yearbook):
            raise RuntimeError("fresh final test overlaps a previously used yearbook")
        return {
            "n": int(len(fresh)),
            "yearbooks": int(fresh.yearbook.nunique()),
            "year_range": [int(fresh.year.min()), int(fresh.year.max())],
            "split_sha256": hashlib.sha256(
                Path(FRESH_TEST_CSV).read_bytes()
            ).hexdigest(),
            "test_csv": FRESH_TEST_CSV,
        }

    info = run_tracked("fresh_holdout_prepare_v1", prepare)
    if isinstance(info, dict) and "n" not in info:
        raise RuntimeError("fresh holdout preparation did not return metadata")
    test_meta = pd.read_csv(FRESH_TEST_CSV)
    return test_meta, np.load(FRESH_TEST_IMAGES, mmap_mode="r")


def evaluate_validation(model, loader, name):
    def evaluate():
        y_true, y_pred, gender = predict_split(model, loader)
        metrics, _ = evaluate_all(y_true, y_pred, gender, name, verbose=False)
        return {
            key: metrics[key]
            for key in ("n", "MAE", "RMSE", "R2", "bias", "MAE_gender", "MAE_era")
        }

    return run_tracked(name, evaluate)


def evaluate_fresh_once(model_name, model, loader, test_fingerprint, checkpoint_hash):
    report_path = os.path.join(REPORT_DIR, FRESH_TEST_NAME + "_" + model_name + ".json")
    if os.path.isfile(report_path):
        old = json.loads(Path(report_path).read_text(encoding="utf-8"))
        if (
            old.get("test_fingerprint") == test_fingerprint
            and old.get("checkpoint_sha256") == checkpoint_hash
        ):
            print("Reusing final holdout report; test data will not be evaluated again:", model_name)
            return old
        if old.get("test_fingerprint") != test_fingerprint:
            raise RuntimeError("A final report exists but its fresh-test fingerprint differs.")
        print("Fresh-test report checkpoint hash changed; reevaluating:", model_name)

    def evaluate():
        y_true, y_pred, gender = predict_split(model, loader)
        metrics, _ = evaluate_all(y_true, y_pred, gender, model_name, verbose=True)
        metrics["test_fingerprint"] = test_fingerprint
        metrics["checkpoint_sha256"] = checkpoint_hash
        return metrics

    report = run_tracked(FRESH_TEST_NAME + "_" + model_name, evaluate)
    Path(report_path).write_text(json.dumps(_jsonable(report), indent=2), encoding="utf-8")
    return report


def evaluate_fresh_baseline_once(fresh_meta, train_mean, test_fingerprint):
    report_path = os.path.join(REPORT_DIR, FRESH_TEST_NAME + "_mean_baseline.json")
    if os.path.isfile(report_path):
        old = json.loads(Path(report_path).read_text(encoding="utf-8"))
        if old.get("test_fingerprint") == test_fingerprint:
            print("Reusing final holdout report; test data will not be evaluated again: MeanBaseline")
            return old
        raise RuntimeError("The baseline report exists for a different fresh-test split.")

    def evaluate():
        y_true = fresh_meta.year.to_numpy(dtype=np.float64)
        y_pred = np.full(len(y_true), train_mean, dtype=np.float64)
        metrics, _ = evaluate_all(
            y_true,
            y_pred,
            fresh_meta.gender.to_numpy(),
            "MeanBaseline",
            verbose=True,
        )
        metrics["test_fingerprint"] = test_fingerprint
        return metrics

    report = run_tracked(FRESH_TEST_NAME + "_mean_baseline", evaluate)
    Path(report_path).write_text(json.dumps(_jsonable(report), indent=2), encoding="utf-8")
    return report


def evaluate_selected_on_locked_test(meta, images):
    tuning = json.loads(Path(TUNING_REPORT).read_text(encoding="utf-8"))
    selected_name = tuning.get("selected")
    valid_names = {trial["name"] for trial in tuning.get("trials", [])}
    if selected_name not in valid_names:
        raise ValueError("Selected model is not listed among the validation trials.")

    selected_trial = next(
        trial for trial in tuning["trials"] if trial["name"] == selected_name
    )
    checkpoint_path = Path(selected_trial["checkpoint"])
    if not checkpoint_path.is_absolute():
        checkpoint_path = PROJECT_DIR / checkpoint_path
    checkpoint_path = str(checkpoint_path)
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError("Selected validation checkpoint is missing: " + checkpoint_path)
    checkpoint_hash = _checkpoint_sha256(checkpoint_path)
    report_path = os.path.join(REPORT_DIR, selected_name + "_locked_test_v1.json")
    split_hash = split_fingerprint()
    if os.path.isfile(report_path):
        old = json.loads(Path(report_path).read_text(encoding="utf-8"))
        if old.get("split_md5") == split_hash and old.get("checkpoint_sha256") == checkpoint_hash:
            print("Reusing locked-test report; test data will not be evaluated again.")
            print("MAE %.3f RMSE %.3f R2 %.3f" % (old["MAE"], old["RMSE"], old["R2"]))
            old.setdefault(
                "training_run",
                load_ckpt(checkpoint_path).get("run_stem", selected_name),
            )
            return old
        raise RuntimeError("Locked-test report exists for a different split or checkpoint.")

    model = YearbookCNN()
    model.load_state_dict(load_ckpt(checkpoint_path)["state_dict"])
    model.eval()
    test_loader = make_loader(meta, images, "test", False, "own")

    def evaluate():
        y_true, y_pred, gender = predict_split(model, test_loader)
        metrics, _ = evaluate_all(
            y_true, y_pred, gender, selected_name + "_locked_test_v1", verbose=True
        )
        metrics["split_md5"] = split_hash
        metrics["checkpoint_sha256"] = checkpoint_hash
        metrics["checkpoint"] = _project_relative(checkpoint_path)
        metrics["training_run"] = load_ckpt(checkpoint_path).get("run_stem", selected_name)
        metrics["selection_metric"] = "validation MAE"
        metrics["selected_by_validation"] = selected_name
        return metrics

    report = run_tracked(selected_name + "_locked_test_v1", evaluate)
    Path(report_path).write_text(json.dumps(_jsonable(report), indent=2), encoding="utf-8")
    return report


def profile_selected_checkpoint(model, meta, images, checkpoint_path):
    checkpoint_name = Path(checkpoint_path).stem
    profile_path = Path(REPORT_DIR) / (checkpoint_name + "_profile_v1.json")
    checkpoint_hash = _checkpoint_sha256(checkpoint_path)
    saved = None
    expected_predictions = int(
        os.environ.get("YEARBOOK_PROFILE_PREDICTIONS", "20000")
    )
    expected_repeats = int(os.environ.get("YEARBOOK_PROFILE_REPEATS", "3"))
    if profile_path.is_file():
        existing = json.loads(profile_path.read_text(encoding="utf-8"))
        if existing.get("checkpoint_sha256") != checkpoint_hash:
            raise RuntimeError("Saved profile belongs to a different checkpoint.")
        existing_energy = existing.get("inference_energy", {})
        if (
            existing_energy.get("minimum_predictions_per_repeat")
            == expected_predictions
            and existing_energy.get("repeats") == expected_repeats
            and existing_energy.get("minimum_duration_seconds") == 20
        ):
            return existing
        saved = existing

    loader = make_loader(meta, images, "test", False, "own")
    sample = next(iter(loader))[0][:1].contiguous()

    if saved is None:
        def complexity():
            macs, params = profile(copy.deepcopy(model).eval(), inputs=(sample,), verbose=False)
            expected_params = sum(parameter.numel() for parameter in model.parameters())
            if int(params) != expected_params:
                raise RuntimeError("Profiler parameter count disagrees with model.")
            return {
                "params": expected_params,
                "macs": int(macs),
                "mflops": 2.0 * float(macs) / 1e6,
                "file_mb": os.path.getsize(checkpoint_path) / 1e6,
            }

        complexity_info = run_tracked(
            checkpoint_name + "_locked_test_v1_complexity", complexity
        )

        def latency():
            model.eval()
            with torch.inference_mode():
                for _ in range(10):
                    model(sample)
                started = time.perf_counter()
                for _ in range(30):
                    model(sample)
            return {"ms_per_image": (time.perf_counter() - started) / 30 * 1000}

        latency_info = run_tracked(
            checkpoint_name + "_locked_test_v1_latency", latency
        )
        saved = {
            **complexity_info,
            **latency_info,
            "checkpoint_sha256": checkpoint_hash,
            "profile_input": "one 64x64 grayscale image",
        }

    inference_energy = measure_inference_energy(
        checkpoint_name + "_locked_test_v1",
        model,
        loader,
        expected_predictions,
        expected_repeats,
    )
    saved["inference_energy"] = inference_energy
    saved["profile_input"] = "cycled, unaugmented test images; batch inference"
    profile_path.write_text(json.dumps(_jsonable(saved), indent=2), encoding="utf-8")
    return saved


def write_locked_test_comparison(test_report, profile_report):
    source_results = pd.read_csv(os.path.join(WORK_DIR, "results.csv"))
    tuning = json.loads(Path(TUNING_REPORT).read_text(encoding="utf-8"))
    emissions_path, emissions = _emissions_ledger()
    energy_column = "energy_consumed" if "energy_consumed" in emissions else "energy_consumed_kwh"
    total_project_kg = float(emissions["emissions"].sum())
    source_results["Project kgCO2eq"] = total_project_kg
    source_results.to_csv(os.path.join(WORK_DIR, "results.csv"), index=False)

    def run_energy(project_name, column):
        matching = emissions.loc[emissions.project_name == project_name, column]
        return float(matching.iloc[-1]) if not matching.empty else float("nan")

    tuned_row = {
        "Model": "OwnCNN-tuned-64",
        "Params": profile_report["params"],
        "MFLOPs/img": profile_report["mflops"],
        "Test MAE": test_report["MAE"],
        "RMSE": test_report["RMSE"],
        "R2": test_report["R2"],
        "Train kWh": run_energy(test_report["training_run"] + "_train", energy_column),
        "Train kgCO2eq": run_energy(test_report["training_run"] + "_train", "emissions"),
        "Project kgCO2eq": float(emissions["emissions"].sum()),
        "ms/img": profile_report["ms_per_image"],
        "kWh_per_1k": profile_report["inference_energy"]["median_kwh_per_1k"],
        "File_MB": profile_report["file_mb"],
    }
    results = pd.concat([source_results, pd.DataFrame([tuned_row])], ignore_index=True)
    results["Project kgCO2eq"] = total_project_kg
    trial_train_names = {
        Path(trial["checkpoint"]).stem + "_train"
        for trial in tuning.get("trials", [])
        if trial.get(
            "tuning_trial", trial["name"].startswith("own_cnn_tune_")
        )
    }
    search_energy_kwh = float(
        emissions.loc[emissions.project_name.isin(trial_train_names), energy_column].sum()
    )
    search_co2_kg = float(emissions.loc[emissions.project_name.isin(trial_train_names), "emissions"].sum())
    results["Tuning search kWh (project-level)"] = search_energy_kwh
    results["Tuning search kgCO2eq (project-level)"] = search_co2_kg
    results.to_csv(LOCKED_TEST_RESULTS, index=False)

    own_mae = float(test_report["MAE"])
    baseline_mae = float(
        results.loc[results.Model == "MeanBaseline", "Test MAE"].iloc[0]
    )
    standard_mae = float(
        results.loc[
            results.Model.isin(["ResNet-18", "MobileNetV3-Small"]), "Test MAE"
        ].min()
    )
    standard_comparison_informative = standard_mae < baseline_mae
    acceptance = {
        "split": "original fixed yearbook-group test split",
        "test_fingerprint": test_report["split_md5"],
        "selected_checkpoint": test_report["checkpoint"],
        "checkpoint_sha256": test_report["checkpoint_sha256"],
        "selection_metric": "validation MAE",
        "own_MAE": own_mae,
        "mean_baseline_MAE": baseline_mae,
        "baseline_limit": 0.6 * baseline_mae,
        "baseline_rule_pass": own_mae <= 0.6 * baseline_mae,
        "best_standard_MAE": standard_mae,
        "standard_limit": 1.15 * standard_mae,
        "standard_comparison_informative": standard_comparison_informative,
        "standard_rule_pass": own_mae <= 1.15 * standard_mae,
        "overall_pass": own_mae <= 0.6 * baseline_mae
        and own_mae <= 1.15 * standard_mae
        and standard_comparison_informative,
    }
    Path(LOCKED_TEST_ACCEPTANCE).write_text(
        json.dumps(acceptance, indent=2), encoding="utf-8"
    )

    mae = results["Test MAE"].to_numpy(dtype=float)
    kg = results["Train kgCO2eq"].to_numpy(dtype=float)
    pareto = np.zeros(len(results), dtype=bool)
    for i in range(len(results)):
        if np.isnan(mae[i]) or np.isnan(kg[i]):
            continue
        dominated = any(
            j != i
            and not np.isnan(mae[j])
            and not np.isnan(kg[j])
            and mae[j] <= mae[i]
            and kg[j] <= kg[i]
            and (mae[j] < mae[i] or kg[j] < kg[i])
            for j in range(len(results))
        )
        pareto[i] = not dominated

    fig, axis = plt.subplots(figsize=(8, 5))
    x = np.maximum(kg, 1e-12)
    axis.scatter(x[~pareto], mae[~pareto], color="0.6", label="Dominated")
    axis.scatter(x[pareto], mae[pareto], label="Pareto front")
    labels = {
        "MeanBaseline": ("Mean", (4, 4)),
        "OwnCNN-v2-64-Huber": ("Own CNN 64px", (-75, 12)),
        "OwnCNN-v2-96-Huber": ("Own CNN 96px", (-75, -13)),
        "ResNet-18": ("ResNet-18", (4, 4)),
        "MobileNetV3-Small": ("MobileNetV3-Small", (4, 4)),
        "OwnCNN-tuned-64": ("Tuned CNN 64px", (4, -12)),
    }
    for _, row in results.iterrows():
        name = row["Model"]
        label, offset = labels.get(name, (name, (4, 4)))
        axis.annotate(
            label,
            (max(float(row["Train kgCO2eq"]), 1e-12), float(row["Test MAE"])),
            fontsize=7,
            xytext=offset,
            textcoords="offset points",
        )
    axis.set_xscale("log")
    axis.set_xlabel("Per-model training kg CO2eq (CodeCarbon; log scale)")
    axis.set_ylabel("Test MAE (years)")
    axis.set_title("Fixed test split: error vs training emissions")
    axis.legend()
    fig.tight_layout()
    fig.savefig(LOCKED_TEST_PLOT, dpi=140)
    plt.close(fig)
    print(results.to_string(index=False))
    print("Final comparison:", LOCKED_TEST_RESULTS)
    print("Pareto plot:", LOCKED_TEST_PLOT)
    print("Acceptance checks:", acceptance)
    if "carbon_intensity_g_per_kwh" in emissions:
        print(
            "Project-to-date CodeCarbon energy: %.6f kWh; normalized CO2 estimate: "
            "%.6f kg (%s grid factor)."
            % (
                float(emissions[energy_column].sum()),
                total_project_kg,
                str(emissions["country_iso_code"].iloc[0]),
            )
        )
    else:
        print("Warning: project CO2 total uses raw CodeCarbon geolocation values.")
        print("Project-to-date raw CodeCarbon: %.6f kWh, %.6f kg CO2eq" % (
            float(emissions[energy_column].sum()), total_project_kg
        ))
    print(
        "Validation-search training cost: %.6f kWh, %.6f kg CO2eq (included in project total)"
        % (search_energy_kwh, search_co2_kg)
    )


def load_standard_models():
    resnet = resnet18(weights=None)
    resnet.fc = nn.Linear(resnet.fc.in_features, 1)
    resnet.load_state_dict(
        load_ckpt(os.path.join(CKPT_DIR, "resnet18.pt"))["state_dict"]
    )
    mobile = mobilenet_v3_small(weights=None)
    mobile.classifier[-1] = nn.Linear(mobile.classifier[-1].in_features, 1)
    mobile.load_state_dict(
        load_ckpt(os.path.join(CKPT_DIR, "mobilenet_v3_small.pt"))["state_dict"]
    )
    return resnet.eval(), mobile.eval()


def main():
    parser = argparse.ArgumentParser(
        description="Tune own-CNN settings on validation, then evaluate on unseen yearbooks."
    )
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Create and inspect the fresh holdout split, but do not train or evaluate models.",
    )
    parser.add_argument(
        "--evaluate-locked-test",
        action="store_true",
        help="Evaluate only the validation-selected checkpoint on the original test split once.",
    )
    args = parser.parse_args()
    if args.prepare_only and args.evaluate_locked_test:
        parser.error("--prepare-only and --evaluate-locked-test cannot be used together")

    started = time.monotonic()
    old_meta, old_images = load_meta_and_images(IMG_SIZE)
    if args.evaluate_locked_test:
        report = evaluate_selected_on_locked_test(old_meta, old_images)
        checkpoint_path = Path(report["checkpoint"])
        if not checkpoint_path.is_absolute():
            checkpoint_path = PROJECT_DIR / checkpoint_path
        model = YearbookCNN()
        model.load_state_dict(load_ckpt(checkpoint_path)["state_dict"])
        profile_report = profile_selected_checkpoint(
            model, old_meta, old_images, checkpoint_path
        )
        write_locked_test_comparison(report, profile_report)
        return
    fresh_meta, fresh_images = build_fresh_test()
    old_groups = set(old_meta.yearbook)
    if old_groups.intersection(fresh_meta.yearbook):
        raise RuntimeError("fresh test contains a yearbook from the previous experiment")
    print(
        "Locked fresh holdout: %d images, %d unseen yearbooks, years %d-%d"
        % (
            len(fresh_meta),
            fresh_meta.yearbook.nunique(),
            fresh_meta.year.min(),
            fresh_meta.year.max(),
        )
    )
    if args.prepare_only:
        print("Holdout saved; no training or metric evaluation was performed.")
        return

    train_loader = make_loader(old_meta, old_images, "train", True, "own")
    val_loader = make_loader(old_meta, old_images, "val", False, "own")

    model_candidates = []
    current_path = os.path.join(CKPT_DIR, "own_cnn_v2_64.pt")
    current = YearbookCNN()
    current.load_state_dict(load_ckpt(current_path)["state_dict"])
    current.eval()
    baseline_val = evaluate_validation(current, val_loader, "tuning_v1_current_v2_val")
    model_candidates.append(
        {
            "name": "current_v2_64",
            "model": current,
            "checkpoint": current_path,
            "tuning_trial": False,
            "epochs": 6,
            "lr": 0.001,
            "val": baseline_val,
        }
    )

    trials = DEFAULT_TUNING_TRIALS
    with tqdm(trials, desc="Validation-only trials", unit="trial", dynamic_ncols=True) as progress:
        for trial in progress:
            trial_name = "own_cnn_tune_" + trial["name"]
            checkpoint = os.path.join(CKPT_DIR, trial_name + ".pt")
            set_seed(SEED)
            model = YearbookCNN()
            run_stem = trial_name
            extra = {
                "img_size": IMG_SIZE,
                "seed": SEED,
                "epochs": trial["epochs"],
                "lr": trial["lr"],
                "patience": trial["patience"],
                "kind": "own",
                "split_md5": split_fingerprint(),
                "run_stem": run_stem,
                "tuning_only": True,
            }
            protocol_hash = checkpoint_protocol_hash(
                model,
                IMG_SIZE,
                "own",
                trial["epochs"],
                trial["lr"],
                trial["patience"],
            )
            extra["protocol_sha256"] = protocol_hash

            def train_trial():
                return train_one(
                    model,
                    train_loader,
                    val_loader,
                    trial["epochs"],
                    trial["lr"],
                    trial["patience"],
                    checkpoint,
                    extra=extra,
                )

            checkpoint_matches = False
            if os.path.isfile(checkpoint):
                saved = load_ckpt(checkpoint)
                checkpoint_matches = (
                    saved.get("img_size") == IMG_SIZE
                    and saved.get("seed") == SEED
                    and saved.get("epochs") == trial["epochs"]
                    and saved.get("lr") == trial["lr"]
                    and saved.get("patience") == trial["patience"]
                    and saved.get("kind") == "own"
                    and saved.get("split_md5") == split_fingerprint()
                    and saved.get("protocol_sha256") == protocol_hash
                )
                if checkpoint_matches:
                    model.load_state_dict(saved["state_dict"])
                    print("Reusing compatible validation checkpoint:", checkpoint)
            if not checkpoint_matches:
                run_tracked(trial_name + "_train", train_trial)
                model.load_state_dict(load_ckpt(checkpoint)["state_dict"])
            model.eval()
            val_report = evaluate_validation(
                model, val_loader, trial_name + "_val"
            )
            model_candidates.append(
                {
                    "name": trial_name,
                    "model": model,
                    "checkpoint": checkpoint,
                    "tuning_trial": True,
                    "epochs": trial["epochs"],
                    "lr": trial["lr"],
                    "val": val_report,
                }
            )

    best = min(model_candidates, key=lambda candidate: candidate["val"]["MAE"])
    summary = [
        {
            "name": item["name"],
            "epochs": item["epochs"],
            "lr": item["lr"],
            "val_MAE": item["val"]["MAE"],
            "val_RMSE": item["val"]["RMSE"],
            "checkpoint": _project_relative(item["checkpoint"]),
            "tuning_trial": item["tuning_trial"],
        }
        for item in model_candidates
    ]
    Path(TUNING_REPORT).write_text(
        json.dumps(
            {"selection_metric": "validation MAE", "trials": summary, "selected": best["name"]},
            indent=2,
        ),
        encoding="utf-8",
    )
    print("Selected by validation MAE only:", best["name"], best["val"]["MAE"])

    test_fingerprint = hashlib.sha256(Path(FRESH_TEST_CSV).read_bytes()).hexdigest()
    fresh_loader_own = make_loader(
        fresh_meta, fresh_images, "test", False, "own"
    )
    best_checkpoint_hash = _checkpoint_sha256(best["checkpoint"])
    best_report = evaluate_fresh_once(
        best["name"], best["model"], fresh_loader_own, test_fingerprint,
        best_checkpoint_hash,
    )

    resnet, mobile = load_standard_models()
    fresh_loader_imagenet = make_loader(
        fresh_meta, fresh_images, "test", False, "imagenet"
    )
    baseline_mean = float(old_meta.loc[old_meta.split == "train", "year"].mean())
    final_reports = {
        "MeanBaseline": evaluate_fresh_baseline_once(
            fresh_meta, baseline_mean, test_fingerprint
        ),
        best["name"]: best_report,
        "ResNet-18": evaluate_fresh_once(
            "resnet18", resnet, fresh_loader_imagenet, test_fingerprint,
            _checkpoint_sha256(os.path.join(CKPT_DIR, "resnet18.pt")),
        ),
        "MobileNetV3-Small": evaluate_fresh_once(
            "mobilenet_v3_small", mobile, fresh_loader_imagenet, test_fingerprint,
            _checkpoint_sha256(os.path.join(CKPT_DIR, "mobilenet_v3_small.pt")),
        ),
    }

    rows = []
    for name, report in final_reports.items():
        rows.append(
            {
                "Model": name,
                "N": report["n"],
                "Test MAE": report["MAE"],
                "RMSE": report["RMSE"],
                "R2": report["R2"],
                "Fresh test fingerprint": test_fingerprint,
            }
        )
    results = pd.DataFrame(rows)
    results.to_csv(FINAL_RESULTS, index=False)
    print(results.to_string(index=False))

    best_standard_mae = min(
        final_reports["ResNet-18"]["MAE"],
        final_reports["MobileNetV3-Small"]["MAE"],
    )
    baseline_mae = final_reports["MeanBaseline"]["MAE"]
    print(
        "Fresh-test acceptance: own MAE %.3f <= 1.15 x best standard %.3f: %s"
        % (
            best_report["MAE"],
            best_standard_mae,
            "PASS" if best_report["MAE"] <= 1.15 * best_standard_mae else "FAIL",
        )
    )
    print(
        "Fresh-test acceptance: own MAE %.3f <= 0.6 x baseline %.3f: %s"
        % (
            best_report["MAE"],
            baseline_mae,
            "PASS" if best_report["MAE"] <= 0.6 * baseline_mae else "FAIL",
        )
    )

    emissions_path, emissions = _emissions_ledger()
    energy_col = "energy_consumed" if "energy_consumed" in emissions else "energy_consumed_kwh"
    project_kwh = float(emissions[energy_col].sum())
    project_kg = float(emissions["emissions"].sum())
    print(
        "Tracked project-to-date footprint: %.6f kWh, %.6f kg CO2eq (%d runs, ledger: %s)"
        % (project_kwh, project_kg, len(emissions), emissions_path.name)
    )

    train_co2 = []
    model_names = []
    for label, run_name in (
        ("MeanBaseline", FRESH_TEST_NAME + "_mean_baseline"),
        (best["name"], best["name"] + "_train"),
        ("ResNet-18", "resnet18_train"),
        ("MobileNetV3-Small", "mobilenet_v3_small_train"),
    ):
        measured = emissions.loc[emissions.project_name == run_name, "emissions"]
        model_names.append(label)
        train_co2.append(float(measured.iloc[-1]) if not measured.empty else np.nan)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    x = np.maximum(np.asarray(train_co2, dtype=float), 1e-12)
    y = np.asarray([final_reports[name]["MAE"] for name in model_names], dtype=float)
    ax.scatter(x, y)
    for name, x_value, y_value in zip(model_names, x, y):
        ax.annotate(name, (x_value, y_value), fontsize=8, xytext=(4, 4), textcoords="offset points")
    ax.set_xscale("log")
    ax.set_xlabel("Per-model training kg CO2eq (CodeCarbon estimate; log scale)")
    ax.set_ylabel("Fresh-test MAE (years)")
    ax.set_title("Fresh yearbook holdout: error vs per-model training emissions")
    fig.tight_layout()
    fig.savefig(FINAL_PLOT, dpi=120)
    plt.close(fig)
    print("Fresh test:", len(fresh_meta), "images,", fresh_meta.yearbook.nunique(), "yearbooks")
    print("Fresh test years:", int(fresh_meta.year.min()), "to", int(fresh_meta.year.max()))
    print("Results saved:", FINAL_RESULTS)
    print("Plot saved:", FINAL_PLOT)
    print("Validation tuning log:", TUNING_REPORT)
    print("Total elapsed: %dm %ds" % (int((time.monotonic() - started) // 60), int((time.monotonic() - started) % 60)))


if __name__ == "__main__":
    main()
