import argparse
import hashlib
import json
import math
from pathlib import Path
from zipfile import ZipFile

import pandas as pd


ROOT = Path(__file__).resolve().parent
WORK = ROOT / "yearbook_work"
REPORTS = WORK / "reports"
LOCKED_REPORT = REPORTS / "own_cnn_tune_lr7e-4_e10_locked_test_v1.json"
ACCEPTANCE = REPORTS / "acceptance_project_v1.json"
PROFILE = REPORTS / "own_cnn_tune_lr7e-4_e10_profile_v1.json"
CHECKPOINT = WORK / "checkpoints" / "own_cnn_tune_lr7e-4_e10.pt"
GROUP_METRICS = WORK / "group_metrics_project_v1.csv"
MODEL_REPORTS = {
    "MeanBaseline": "baseline_eval.json",
    "OwnCNN-v2-64-Huber": "own_cnn_v2_64_test.json",
    "OwnCNN-v2-96-Huber": "own_cnn_v2_96_test.json",
    "ResNet-18": "resnet18_test.json",
    "MobileNetV3-Small": "mobilenet_v3_small_test.json",
    "OwnCNN-tuned-64": "own_cnn_tune_lr7e-4_e10_locked_test_v1.json",
}


def _read_json(path):
    with path.open(encoding="utf-8") as source:
        return json.load(source)


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_group_metrics():
    rows = []
    for model, report_name in MODEL_REPORTS.items():
        report_path = REPORTS / report_name
        report = _read_json(report_path)
        if model != "OwnCNN-tuned-64":
            report["split_md5"] = report.get("split_md5", "")

        for category, values in (
            ("gender", report.get("MAE_gender", {})),
            ("era", report.get("MAE_era", {})),
        ):
            for group, mae in values.items():
                rows.append(
                    {
                        "Model": model,
                        "Split fingerprint": report.get("split_md5", ""),
                        "Group type": category,
                        "Group": group,
                        "Group MAE (years)": float(mae),
                        "Overall MAE (years)": float(report["MAE"]),
                        "Difference from overall (years)": float(mae) - float(report["MAE"]),
                    }
                )
    result = pd.DataFrame(rows)
    result.to_csv(GROUP_METRICS, index=False)
    return result


def validate(review_zip=None):
    required = [
        ROOT / "README.md",
        ROOT / "requirements.txt",
        ROOT / "train.py",
        ROOT / "tune_validation.py",
        ROOT / "normalize_emissions.py",
        LOCKED_REPORT,
        ACCEPTANCE,
        PROFILE,
        CHECKPOINT,
        WORK / "results_project_v1.csv",
        WORK / "reports" / "own_cnn_v2_64_layer_table.csv",
        WORK / "reports" / "own_cnn_v2_96_layer_table.csv",
        WORK / "logs" / "runs.jsonl",
    ]
    missing = [str(path.relative_to(ROOT)) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("Required project artifacts are missing: " + ", ".join(missing))

    locked = _read_json(LOCKED_REPORT)
    acceptance = _read_json(ACCEPTANCE)
    profile = _read_json(PROFILE)
    checkpoint_hash = _sha256(CHECKPOINT)
    if checkpoint_hash != locked["checkpoint_sha256"] or checkpoint_hash != profile["checkpoint_sha256"]:
        raise ValueError("Selected checkpoint SHA-256 does not match the saved test/profile reports")
    if locked["split_md5"] != acceptance["test_fingerprint"]:
        raise ValueError("Acceptance report and selected-model report use different test splits")

    if not acceptance["baseline_rule_pass"]:
        raise ValueError("The fixed-test baseline threshold is not marked as passed")
    expected_standard_validity = (
        acceptance["best_standard_MAE"] < acceptance["mean_baseline_MAE"]
    )
    if acceptance.get("standard_comparison_informative") != expected_standard_validity:
        raise ValueError("Standard-model comparison validity flag is inconsistent with baseline")
    expected_overall = (
        acceptance["baseline_rule_pass"]
        and acceptance["standard_rule_pass"]
        and expected_standard_validity
    )
    if acceptance["overall_pass"] != expected_overall:
        raise ValueError("Overall acceptance verdict does not reflect comparison validity")
    if not math.isclose(locked["MAE"], acceptance["own_MAE"], rel_tol=0, abs_tol=1e-10):
        raise ValueError("Selected model MAE differs between the test and acceptance reports")

    results = pd.read_csv(WORK / "results_project_v1.csv")
    expected_models = set(MODEL_REPORTS)
    if set(results["Model"]) != expected_models:
        raise ValueError("Fixed-test result table does not contain exactly the expected model rows")
    tuned_mae = float(results.loc[results["Model"] == "OwnCNN-tuned-64", "Test MAE"].iloc[0])
    if not math.isclose(tuned_mae, locked["MAE"], rel_tol=0, abs_tol=1e-10):
        raise ValueError("Selected model MAE differs between the comparison table and test report")
    standard_mae = float(
        results.loc[
            results["Model"].isin(["ResNet-18", "MobileNetV3-Small"]), "Test MAE"
        ].min()
    )
    if not math.isclose(
        standard_mae,
        acceptance["best_standard_MAE"],
        rel_tol=0,
        abs_tol=1e-10,
    ):
        raise ValueError(
            "Best standard-model MAE differs between result table and acceptance report"
        )

    raw_path = WORK / "logs" / "emissions.csv"
    normalized_path = WORK / "logs" / "emissions_normalized_TUR.csv"
    emissions_ledgers_present = raw_path.is_file() and normalized_path.is_file()
    if emissions_ledgers_present:
        raw = pd.read_csv(raw_path)
        normalized = pd.read_csv(normalized_path)
        if len(raw) != len(normalized):
            raise ValueError("Raw and normalized emissions ledgers have different row counts")
        if raw["run_id"].tolist() != normalized["run_id"].tolist():
            raise ValueError("Raw and normalized emissions ledgers have different run ordering")
        if not normalized["country_iso_code"].eq("TUR").all():
            raise ValueError("Normalized emissions ledger contains a country other than TUR")
        if not normalized["energy_consumed"].equals(raw["energy_consumed"]):
            raise ValueError("Normalization changed energy values")
        expected_emissions = (
            normalized["energy_consumed"]
            * normalized["carbon_intensity_g_per_kwh"]
            / 1000
        )
        if not (normalized["emissions"] - expected_emissions).abs().lt(1e-12).all():
            raise ValueError("Normalized emissions do not match energy times grid intensity")

    group_metrics = build_group_metrics()
    if group_metrics.empty:
        raise ValueError("No gender/era group metrics were generated")
    fingerprints = set(group_metrics["Split fingerprint"]) - {""}
    if fingerprints != {acceptance["test_fingerprint"]}:
        raise ValueError("Group metrics include reports from a different split")

    if review_zip:
        archive_path = Path(review_zip).expanduser().resolve()
        with ZipFile(archive_path) as archive:
            bad_member = archive.testzip()
            if bad_member:
                raise ValueError("Review ZIP contains a corrupt member: " + bad_member)
            names = archive.namelist()
            expected_members = [
                "YearBook/validate_project.py",
                "YearBook/yearbook_work/group_metrics_project_v1.csv",
                "YearBook/yearbook_work/checkpoints/own_cnn_tune_lr7e-4_e10.pt",
            ]
            absent = [name for name in expected_members if name not in names]
            if absent:
                raise ValueError("Review ZIP is missing required members: " + ", ".join(absent))
            if any(".venv/" in name or "/cache/" in name or "faces_aligned_small_mirrored" in name for name in names):
                raise ValueError("Review ZIP unexpectedly includes environment, cache, or dataset files")

    print("PASS: required source, result, checkpoint, and log artifacts are present")
    print("PASS: selected checkpoint hash and fixed-test fingerprint are consistent")
    print("PASS: selected CNN meets the fixed-test mean-baseline threshold")
    if acceptance["standard_comparison_informative"]:
        print("PASS: standard-model threshold is informative and met")
    else:
        print(
            "WARN: standard models do not beat the mean baseline; their comparison "
            "threshold is not valid evidence of a fair standard-model win."
        )
    if emissions_ledgers_present:
        print("PASS: raw and TUR-normalized carbon ledgers are aligned and formula-consistent")
    else:
        print(
            "WARN: CodeCarbon CSV ledgers are absent; ledger consistency was skipped "
            "(these files are excluded from Git because they may contain host geolocation)."
        )
    print("PASS: gender/era metrics generated for %d models (%d rows)" % (
        len(MODEL_REPORTS), len(group_metrics)
    ))
    if review_zip:
        print("PASS: review ZIP integrity, required members, and exclusions")
    print("Group metrics:", GROUP_METRICS)
    if emissions_ledgers_present:
        print(
            "Project emissions: %.6f kWh, %.6f kg CO2e over %d runs (TUR-normalized)"
            % (
                normalized["energy_consumed"].sum(),
                normalized["emissions"].sum(),
                len(normalized),
            )
        )


def main():
    parser = argparse.ArgumentParser(
        description="Validate project artifacts, locked-test evidence, and emissions ledgers."
    )
    parser.add_argument(
        "--review-zip",
        help="Also validate the review ZIP's integrity, contents, and exclusions",
    )
    args = parser.parse_args()
    validate(args.review_zip)


if __name__ == "__main__":
    main()
