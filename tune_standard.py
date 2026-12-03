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
import matplotlib.pyplot as plt
from thop import profile
from torchvision.models import mobilenet_v3_small, resnet18


PROJECT_DIR = Path(__file__).resolve().parent
SOURCE_DIR = PROJECT_DIR / "notebook_src"
namespace = {
    "__name__": "__main__",
    "__file__": str(Path(__file__).resolve()),
    "PROJECT_DIR": str(PROJECT_DIR),
    "__builtins__": __builtins__,
}
for source_name in (
    "01_config.py",
    "02_data.py",
    "03_metrics.py",
    "05_train_utils.py",
):
    source_path = SOURCE_DIR / source_name
    exec(
        compile(source_path.read_text(encoding="utf-8"), str(source_path), "exec"),
        namespace,
    )
namespace["__name__"] = "standard_builders"
standard_source = SOURCE_DIR / "08_standard.py"
exec(
    compile(standard_source.read_text(encoding="utf-8"), str(standard_source), "exec"),
    namespace,
)
namespace["__name__"] = "__main__"

build_resnet = namespace["build_resnet"]
build_mobilenet = namespace["build_mobilenet"]
load_meta_and_images = namespace["load_meta_and_images"]
make_loader = namespace["make_loader"]
train_one = namespace["train_one"]
run_tracked = namespace["run_tracked"]
set_seed = namespace["set_seed"]
year_to_unit = namespace["year_to_unit"]
predict_split = namespace["predict_split"]
evaluate_all = namespace["evaluate_all"]
checkpoint_protocol_hash = namespace["checkpoint_protocol_hash"]
split_fingerprint = namespace["split_fingerprint"]
load_ckpt = namespace["load_ckpt"]
_jsonable = namespace["_jsonable"]
measure_inference_energy = namespace["measure_inference_energy"]
IMG_SIZE = namespace["IMG_SIZE"]
SEED = namespace["SEED"]
STD_PATIENCE = 3
EPOCHS = 8
TRIALS = (
    {"backbone_lr": 1e-5, "head_lr": 5e-4},
    {"backbone_lr": 3e-5, "head_lr": 1e-3},
)
REPORT_PATH = Path(namespace["REPORT_DIR"]) / "standard_fullft_validation_v1.json"
META, IMAGES = load_meta_and_images(IMG_SIZE)
TRAIN_MEAN = float(META.loc[META.split == "train", "year"].mean())
TRAIN_LOADER = make_loader(META, IMAGES, "train", True, "imagenet")
VAL_LOADER = make_loader(META, IMAGES, "val", False, "imagenet")
TEST_LOADER = make_loader(META, IMAGES, "test", False, "imagenet")


def build_groups(model, backbone_lr, head_lr, architecture):
    if architecture == "resnet18":
        head = model.fc
    else:
        head = model.classifier[-1]
    head_ids = {id(parameter) for parameter in head.parameters()}
    backbone_parameters = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad and id(parameter) not in head_ids
    ]
    head_parameters = [
        parameter for parameter in head.parameters() if parameter.requires_grad
    ]
    return [
        {"params": backbone_parameters, "lr": backbone_lr},
        {"params": head_parameters, "lr": head_lr},
    ]


def group_rates(groups):
    return [float(group["lr"]) for group in groups]


def trial_name(architecture, backbone_lr, head_lr):
    return "%s_fullft_bb%s_head%s_e%d" % (
        architecture,
        ("%g" % backbone_lr).replace(".", "p"),
        ("%g" % head_lr).replace(".", "p"),
        EPOCHS,
    )


def run_validation_trials():
    selected = {}
    summary = {}
    split_hash = split_fingerprint()
    for architecture, builder in (
        ("resnet18", build_resnet),
        ("mobilenet_v3_small", build_mobilenet),
    ):
        trials = []
        for trial in TRIALS:
            set_seed(SEED)
            model, train_mode = builder(pretrained=True, train_mean=TRAIN_MEAN)
            groups = build_groups(
                model, trial["backbone_lr"], trial["head_lr"], architecture
            )
            rates = group_rates(groups)
            name = trial_name(architecture, *rates)
            checkpoint = Path(namespace["CKPT_DIR"]) / (name + ".pt")
            protocol_hash = checkpoint_protocol_hash(
                model,
                IMG_SIZE,
                "imagenet",
                EPOCHS,
                trial["head_lr"],
                STD_PATIENCE,
                train_mode=train_mode,
                lr_group_rates=rates,
            )
            checkpoint_matches = False
            if checkpoint.is_file():
                saved = load_ckpt(checkpoint)
                checkpoint_matches = (
                    saved.get("split_md5") == split_hash
                    and saved.get("protocol_sha256") == protocol_hash
                    and saved.get("lr_group_rates") == rates
                )
                if checkpoint_matches:
                    model.load_state_dict(saved["state_dict"])
                    print("Reusing validation checkpoint:", checkpoint.name)

            if not checkpoint_matches:
                extra = {
                    "img_size": IMG_SIZE,
                    "seed": SEED,
                    "epochs": EPOCHS,
                    "lr": trial["head_lr"],
                    "patience": STD_PATIENCE,
                    "kind": "imagenet",
                    "split_md5": split_hash,
                    "protocol_sha256": protocol_hash,
                    "lr_group_rates": rates,
                    "run_stem": name,
                    "architecture": architecture,
                    "fine_tuning": "all layers trainable; pretrained BatchNorm running stats fixed",
                    "head_bias_initialization": "mean year of training split",
                }

                def train():
                    return train_one(
                        model,
                        TRAIN_LOADER,
                        VAL_LOADER,
                        EPOCHS,
                        trial["head_lr"],
                        STD_PATIENCE,
                        str(checkpoint),
                        train_mode=train_mode,
                        extra=extra,
                        lr_groups=groups,
                    )

                run_tracked(name + "_train", train)
                model.load_state_dict(load_ckpt(checkpoint)["state_dict"])

            model.eval()

            def validate():
                y_true, y_pred, gender = predict_split(model, VAL_LOADER)
                metrics, _ = evaluate_all(
                    y_true, y_pred, gender, name + "_val", verbose=True
                )
                return {
                    "n": metrics["n"],
                    "MAE": metrics["MAE"],
                    "RMSE": metrics["RMSE"],
                    "R2": metrics["R2"],
                    "checkpoint_sha256": hashlib.sha256(
                        checkpoint.read_bytes()
                    ).hexdigest(),
                }

            metrics = run_tracked(name + "_val", validate)
            trial_record = {
                "name": name,
                "architecture": architecture,
                "backbone_lr": trial["backbone_lr"],
                "head_lr": trial["head_lr"],
                "epochs": EPOCHS,
                "patience": STD_PATIENCE,
                "validation": metrics,
                "checkpoint": checkpoint.relative_to(PROJECT_DIR).as_posix(),
                "checkpoint_sha256": metrics["checkpoint_sha256"],
                "protocol_sha256": protocol_hash,
            }
            trials.append(trial_record)
        selected[architecture] = min(
            trials, key=lambda record: record["validation"]["MAE"]
        )
        summary[architecture] = trials
        print(
            "Selected by validation MAE only:",
            architecture,
            selected[architecture]["name"],
            selected[architecture]["validation"]["MAE"],
        )
    report = {
        "selection_metric": "validation MAE",
        "test_evaluated": False,
        "training_split_fingerprint": split_hash,
        "train_mean_year": TRAIN_MEAN,
        "protocol": {
            "pretrained": "ImageNet1K_V1",
            "fine_tuning": "all layers trainable; BatchNorm running statistics fixed",
            "regression_head_bias": "training-label mean in normalized target space",
            "input_size": [IMG_SIZE, IMG_SIZE],
            "epochs_max": EPOCHS,
            "early_stopping_patience": STD_PATIENCE,
            "trials_per_architecture": [
                {"backbone_lr": trial["backbone_lr"], "head_lr": trial["head_lr"]}
                for trial in TRIALS
            ],
            "selection_note": (
                "The original test split was not used for hyperparameter selection, "
                "but its metrics have been inspected earlier in project development."
            ),
        },
        "trials": summary,
        "selected": selected,
    }
    REPORT_PATH.write_text(json.dumps(_jsonable(report), indent=2), encoding="utf-8")
    print("Validation selection report:", REPORT_PATH)
    return report


def profile_model(name, model, checkpoint):
    sample = next(iter(TEST_LOADER))[0][:1].contiguous()

    def complexity():
        probe = copy.deepcopy(model).eval()
        macs, params = profile(probe, inputs=(sample,), verbose=False)
        return {"params": int(params), "macs": int(macs)}

    complexity_info = run_tracked(name + "_complexity", complexity)

    def latency():
        model.eval()
        with torch.inference_mode():
            for _ in range(10):
                model(sample)
            started = time.perf_counter()
            for _ in range(30):
                model(sample)
        return {"ms_per_image": (time.perf_counter() - started) / 30 * 1000}

    latency_info = run_tracked(name + "_latency", latency)
    energy = measure_inference_energy(name, model, TEST_LOADER, 20000, 3)
    return {
        **complexity_info,
        **latency_info,
        "mflops": 2.0 * float(complexity_info["macs"]) / 1e6,
        "file_mb": checkpoint.stat().st_size / 1e6,
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "inference_energy": energy,
        "profile_input": "cycled, unaugmented test images; batch inference",
    }


def evaluate_selected_on_locked_test(report):
    results_path = Path(namespace["WORK_DIR"]) / "results_project_v1.csv"
    results = pd.read_csv(results_path)
    own_mae = float(
        results.loc[results.Model == "OwnCNN-tuned-64", "Test MAE"].iloc[0]
    )
    baseline_mae = float(
        results.loc[results.Model == "MeanBaseline", "Test MAE"].iloc[0]
    )
    test_fingerprint = split_hash = split_fingerprint()
    final_reports = {}
    for architecture, selected in report["selected"].items():
        checkpoint = PROJECT_DIR / selected["checkpoint"]
        digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        model, _ = (
            build_resnet(pretrained=False, train_mean=TRAIN_MEAN)
            if architecture == "resnet18"
            else build_mobilenet(pretrained=False, train_mean=TRAIN_MEAN)
        )
        model.load_state_dict(load_ckpt(checkpoint)["state_dict"])
        model.eval()
        canonical_report = (
            "resnet18_test.json"
            if architecture == "resnet18"
            else "mobilenet_v3_small_test.json"
        )
        test_report_path = Path(namespace["REPORT_DIR"]) / canonical_report
        metrics = None
        if test_report_path.is_file():
            saved = json.loads(test_report_path.read_text(encoding="utf-8"))
            if (
                saved.get("split_md5") != split_hash
                or saved.get("checkpoint_sha256") != digest
            ):
                print(
                    "Evaluating validation-selected checkpoint on the original test; "
                    "the existing report belongs to another checkpoint."
                )
            else:
                metrics = saved
                print("Reusing locked-test report:", test_report_path.name)
        if metrics is None:
            def evaluate():
                y_true, y_pred, gender = predict_split(model, TEST_LOADER)
                metrics, _ = evaluate_all(
                    y_true, y_pred, gender, selected["name"] + "_locked_test_v1",
                    verbose=True,
                )
                metrics["split_md5"] = split_hash
                metrics["checkpoint_sha256"] = digest
                metrics["checkpoint"] = selected["checkpoint"]
                metrics["selection_metric"] = "validation MAE"
                return metrics

            metrics = run_tracked(
                selected["name"] + "_locked_test_v1", evaluate
            )
            test_report_path.write_text(
                json.dumps(_jsonable(metrics), indent=2), encoding="utf-8"
            )

        profile_report_path = Path(namespace["REPORT_DIR"]) / (
            selected["name"] + "_profile_v1.json"
        )
        profile_report = None
        if profile_report_path.is_file():
            saved_profile = json.loads(
                profile_report_path.read_text(encoding="utf-8")
            )
            if saved_profile.get("checkpoint_sha256") == digest and saved_profile.get(
                "inference_energy", {}
            ).get("repeats") == 3:
                profile_report = saved_profile
        if profile_report is None:
            profile_report = profile_model(selected["name"], model, checkpoint)
        profile_path = Path(namespace["REPORT_DIR"]) / (
            selected["name"] + "_profile_v1.json"
        )
        profile_path.write_text(
            json.dumps(_jsonable(profile_report), indent=2), encoding="utf-8"
        )
        row_mask = results.Model == (
            "ResNet-18" if architecture == "resnet18" else "MobileNetV3-Small"
        )
        results.loc[row_mask, "Params"] = profile_report["params"]
        results.loc[row_mask, "MFLOPs/img"] = profile_report["mflops"]
        results.loc[row_mask, "Test MAE"] = metrics["MAE"]
        results.loc[row_mask, "RMSE"] = metrics["RMSE"]
        results.loc[row_mask, "R2"] = metrics["R2"]
        results.loc[row_mask, "ms/img"] = profile_report["ms_per_image"]
        results.loc[row_mask, "kWh_per_1k"] = profile_report[
            "inference_energy"
        ]["median_kwh_per_1k"]
        results.loc[row_mask, "File_MB"] = profile_report["file_mb"]
        training_run = selected["name"] + "_train"
        emissions_path = Path(namespace["LOG_DIR"]) / "emissions.csv"
        ledger = pd.read_csv(emissions_path)
        energy_column = (
            "energy_consumed" if "energy_consumed" in ledger else "energy_consumed_kwh"
        )
        training_emission = ledger.loc[
            ledger.project_name == training_run
        ].tail(1)
        if training_emission.empty:
            raise RuntimeError("Training energy record missing for " + training_run)
        results.loc[row_mask, "Train kWh"] = float(
            training_emission[energy_column].iloc[0]
        )
        normalized_path = Path(namespace["LOG_DIR"]) / "emissions_normalized_TUR.csv"
        if normalized_path.is_file():
            normalized = pd.read_csv(normalized_path)
            match = normalized.loc[normalized.project_name == training_run].tail(1)
            if not match.empty:
                results.loc[row_mask, "Train kgCO2eq"] = float(
                    match["emissions"].iloc[0]
                )
        final_reports[architecture] = {
            "validation": selected["validation"],
            "locked_test": metrics,
            "profile": profile_report,
            "checkpoint": selected["checkpoint"],
        }

    if os.environ.get("YEARBOOK_COUNTRY_ISO_CODE"):
        from normalize_emissions import normalize_emissions

        _, normalized_ledger, _, _ = normalize_emissions(
            os.environ["YEARBOOK_COUNTRY_ISO_CODE"]
        )
        project_emissions = float(normalized_ledger["emissions"].sum())
        results["Project kgCO2eq"] = project_emissions
        accounting_ledger = normalized_ledger
        emissions_column = "energy_consumed"
    else:
        emissions_path = Path(namespace["LOG_DIR"]) / "emissions.csv"
        accounting_ledger = pd.read_csv(emissions_path)
        emissions_column = (
            "energy_consumed"
            if "energy_consumed" in accounting_ledger
            else "energy_consumed_kwh"
        )
    run_names = accounting_ledger["project_name"].astype(str)
    tuning_training = (
        run_names.str.startswith("own_cnn_tune_")
        | run_names.str.startswith("standard_fullft_")
    ) & run_names.str.endswith("_train")
    results["Tuning search kWh (project-level)"] = float(
        accounting_ledger.loc[tuning_training, emissions_column].sum()
    )
    results["Tuning search kgCO2eq (project-level)"] = float(
        accounting_ledger.loc[tuning_training, "emissions"].sum()
    )
    results.to_csv(results_path, index=False)
    original_results_path = Path(namespace["WORK_DIR"]) / "results.csv"
    original_results = pd.read_csv(original_results_path)
    for model_name in ("ResNet-18", "MobileNetV3-Small"):
        columns_to_update = [
            "Params",
            "MFLOPs/img",
            "Test MAE",
            "RMSE",
            "R2",
            "Train kWh",
            "Train kgCO2eq",
            "ms/img",
            "kWh_per_1k",
            "File_MB",
            "Project kgCO2eq",
        ]
        values = results.loc[results.Model == model_name, columns_to_update].iloc[0]
        mask = original_results.Model == model_name
        for column in columns_to_update:
            original_results.loc[mask, column] = values[column]
    original_results.to_csv(original_results_path, index=False)
    plot_path = Path(namespace["WORK_DIR"]) / "mae_vs_co2_project_v1.png"
    fig, axis = plt.subplots(figsize=(7, 4.5))
    emissions = results["Train kgCO2eq"].to_numpy(dtype=float)
    errors = results["Test MAE"].to_numpy(dtype=float)
    valid = np.isfinite(emissions) & np.isfinite(errors)
    dominated = np.zeros(len(results), dtype=bool)
    for i in range(len(results)):
        if not valid[i]:
            continue
        dominated[i] = any(
            j != i
            and valid[j]
            and errors[j] <= errors[i]
            and emissions[j] <= emissions[i]
            and (errors[j] < errors[i] or emissions[j] < emissions[i])
            for j in range(len(results))
        )
    axis.scatter(
        np.clip(emissions[valid & dominated], 1e-12, None),
        errors[valid & dominated],
        c="0.6",
        label="dominated",
    )
    axis.scatter(
        np.clip(emissions[valid & ~dominated], 1e-12, None),
        errors[valid & ~dominated],
        label="Pareto front",
    )
    for _, row in results.loc[valid].iterrows():
        axis.annotate(
            row["Model"],
            (max(float(row["Train kgCO2eq"]), 1e-12), float(row["Test MAE"])),
            fontsize=7,
            xytext=(4, 4),
            textcoords="offset points",
        )
    axis.set_xscale("log")
    axis.set_xlabel("Per-model training kg CO2eq (log scale)")
    axis.set_ylabel("Test MAE (years)")
    axis.set_title("Fixed test: error vs training emissions")
    axis.legend()
    fig.tight_layout()
    fig.savefig(plot_path, dpi=140)
    plt.close(fig)
    best_standard_mae = float(
        results.loc[
            results.Model.isin(["ResNet-18", "MobileNetV3-Small"]), "Test MAE"
        ].min()
    )
    standard_informative = best_standard_mae < baseline_mae
    acceptance = {
        "split": "original fixed yearbook-group test split (previously inspected during development)",
        "test_fingerprint": test_fingerprint,
        "selected_checkpoint": "yearbook_work/checkpoints/own_cnn_tune_lr7e-4_e10.pt",
        "selection_metric": "validation MAE",
        "own_MAE": own_mae,
        "mean_baseline_MAE": baseline_mae,
        "baseline_limit": 0.6 * baseline_mae,
        "baseline_rule_pass": own_mae <= 0.6 * baseline_mae,
        "best_standard_MAE": best_standard_mae,
        "standard_limit": 1.15 * best_standard_mae,
        "standard_comparison_informative": standard_informative,
        "standard_rule_pass": own_mae <= 1.15 * best_standard_mae,
        "overall_pass": (
            own_mae <= 0.6 * baseline_mae
            and own_mae <= 1.15 * best_standard_mae
            and standard_informative
        ),
        "standard_model_reports": final_reports,
    }
    Path(namespace["REPORT_DIR"], "acceptance_project_v1.json").write_text(
        json.dumps(_jsonable(acceptance), indent=2), encoding="utf-8"
    )
    print("Updated fixed-test comparison:", results_path)
    print("Updated base comparison:", original_results_path)
    print("Updated plot:", plot_path)
    print("Updated acceptance:", acceptance)
    print(
        "WARNING: fixed test was used in earlier development; results are not "
        "an untouched-test estimate."
    )


def main():
    parser = argparse.ArgumentParser(
        description="Validation-select full-finetuning protocols for pretrained standards."
    )
    parser.add_argument(
        "--evaluate-locked-test",
        action="store_true",
        help="After validation selection, profile and evaluate selected checkpoints on the original test.",
    )
    args = parser.parse_args()
    report = run_validation_trials()
    if args.evaluate_locked_test:
        evaluate_selected_on_locked_test(report)


if __name__ == "__main__":
    main()
