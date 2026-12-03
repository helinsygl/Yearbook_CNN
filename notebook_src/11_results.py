# Save the comparison table, acceptance check, and Pareto plot.

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

RAW_EMISSIONS = os.path.join(LOG_DIR, "emissions.csv")
NORMALIZED_EMISSIONS = os.path.join(LOG_DIR, "emissions_normalized_TUR.csv")
_carbon_country = os.environ.get("YEARBOOK_COUNTRY_ISO_CODE")
if _carbon_country:
    from normalize_emissions import normalize_emissions

    NORMALIZED_EMISSIONS, _, _, _ = normalize_emissions(_carbon_country)
EMISSIONS = (
    NORMALIZED_EMISSIONS
    if os.path.isfile(NORMALIZED_EMISSIONS)
    else RAW_EMISSIONS
)
RUNS = os.path.join(LOG_DIR, "runs.jsonl")

# name, train-run id, complexity-run id, latency-run id, profile report, test report file
MODELS = [
    ("MeanBaseline", "baseline_eval", "baseline_complexity", "baseline_latency", None, "baseline_eval.json"),
    ("OwnCNN-v2-64-Huber", "own_cnn_v2_64_train", "own_cnn_v2_64_complexity", "own_cnn_v2_64_latency", "own_cnn_v2_64_profile_v1.json", "own_cnn_v2_64_test.json"),
    ("OwnCNN-v2-96-Huber", "own_cnn_v2_96_train", "own_cnn_v2_96_complexity", "own_cnn_v2_96_latency", "own_cnn_v2_96_profile_v1.json", "own_cnn_v2_96_test.json"),
    ("ResNet-18", "resnet18_train", "resnet18_complexity", "resnet18_latency", "resnet18_profile_v1.json", "resnet18_test.json"),
    ("MobileNetV3-Small", "mobilenet_v3_small_train", "mobilenet_v3_small_complexity", "mobilenet_v3_small_latency", "mobilenet_v3_small_profile_v1.json", "mobilenet_v3_small_test.json"),
]

emis = pd.read_csv(EMISSIONS)
energy_col = "energy_consumed" if "energy_consumed" in emis.columns else "energy_consumed_kwh"
co2_col = "emissions"
project_kwh = float(emis[energy_col].sum())
project_kg = float(emis[co2_col].sum())
print("project total: %.6f kWh, %.6f kg CO2eq over %d tracked runs" % (project_kwh, project_kg, len(emis)))
if EMISSIONS == NORMALIZED_EMISSIONS:
    print("CO2 values use the explicitly requested TUR grid factor; raw CodeCarbon emissions.csv is unchanged.")
print("CodeCarbon on CPU may estimate power from TDP when hardware energy counters are absent.")

last_run = {}
if os.path.isfile(RUNS):
    with open(RUNS) as f:
        for line in f:
            rec = json.loads(line)
            last_run[rec["project_name"]] = rec

def last_emission(project_name):
    sub = emis[emis["project_name"] == project_name]
    if sub.empty:
        return float("nan"), float("nan")
    row = sub.iloc[-1]
    return float(row[energy_col]), float(row[co2_col])

rows = []
for label, train_name, comp_name, lat_name, profile_name, report_name in MODELS:
    report_path = os.path.join(REPORT_DIR, report_name)
    report = json.load(open(report_path)) if os.path.isfile(report_path) else {}
    comp = last_run.get(comp_name, {})
    lat = last_run.get(lat_name, {})
    profile = {}
    if profile_name:
        profile_path = os.path.join(REPORT_DIR, profile_name)
        if os.path.isfile(profile_path):
            with open(profile_path, encoding="utf-8") as source:
                profile = json.load(source)
    train_kwh, train_kg = last_emission(train_name)
    if profile_name and not profile.get("inference_energy"):
        raise FileNotFoundError(
            "Run profile stage before building results; missing inference energy in "
            + os.path.join(REPORT_DIR, profile_name)
        )
    rows.append({
        "Model": label,
        "Params": profile.get("params", comp.get("params", np.nan)),
        "MFLOPs/img": profile.get("mflops", comp.get("mflops", np.nan)),
        "Test MAE": report.get("MAE", np.nan),
        "RMSE": report.get("RMSE", np.nan),
        "R2": report.get("R2", np.nan),
        "Train kWh": train_kwh,
        "Train kgCO2eq": train_kg,
        "Project kgCO2eq": project_kg,
        "ms/img": profile.get("ms_per_image", lat.get("ms_per_image", np.nan)),
        "kWh_per_1k": (
            profile["inference_energy"]["median_kwh_per_1k"]
            if profile_name
            else 0.0
        ),
        "File_MB": profile.get("file_mb", comp.get("file_mb", np.nan)),
    })

results = pd.DataFrame(rows)
results_path = os.path.join(WORK_DIR, "results.csv")
results.to_csv(results_path, index=False)
backup_file(results_path)
print(results.to_string(index=False))

acceptance_path = os.path.join(REPORT_DIR, "acceptance_project_v1.json")
if os.path.isfile(acceptance_path):
    with open(acceptance_path, encoding="utf-8") as source:
        acceptance = json.load(source)
    if not acceptance.get("standard_comparison_informative", True):
        print(
            "The standard-model check is not informative: neither standard model "
            "beats the training-mean baseline."
        )
    print(
        "Validation-selected final CNN acceptance (separate locked-test report):",
        "MET" if acceptance.get("overall_pass") else "NOT FULLY MET",
        "MAE %.3f; baseline rule %s; numerical standard threshold %s"
        % (
            acceptance["own_MAE"],
            "PASS" if acceptance["baseline_rule_pass"] else "FAIL",
            "PASS" if acceptance["standard_rule_pass"] else "FAIL",
        ),
    )
else:
    print(
        "The v2 64px row is a baseline/ablation experiment, not the selected tuned model. "
        "Run tune_validation.py --evaluate-locked-test for the final acceptance check."
    )

# Pareto: a point is on the front when no other point is both at least as accurate and at least as cheap,
# and strictly better on one of the two. We minimize test MAE and training kg CO2.
mae = results["Test MAE"].to_numpy(dtype=float)
kg = results["Train kgCO2eq"].to_numpy(dtype=float)
on_front = []
for i in range(len(results)):
    dominated = False
    for j in range(len(results)):
        if i == j or np.isnan(mae[i]) or np.isnan(mae[j]) or np.isnan(kg[i]) or np.isnan(kg[j]):
            continue
        if mae[j] <= mae[i] and kg[j] <= kg[i] and (mae[j] < mae[i] or kg[j] < kg[i]):
            dominated = True
            break
    on_front.append(not dominated and not np.isnan(mae[i]) and not np.isnan(kg[i]))

fig, ax = plt.subplots(figsize=(7, 4.5))
kg_plot = np.clip(kg, 1e-9, None)  # log axis cannot show a literal zero
ax.scatter(kg_plot[~np.array(on_front)], mae[~np.array(on_front)], c="0.6", label="dominated", zorder=2)
ax.scatter(kg_plot[np.array(on_front)], mae[np.array(on_front)], c="C0", label="Pareto front", zorder=3)
for _, r in results.iterrows():
    ax.annotate(r["Model"], (max(r["Train kgCO2eq"], 1e-9), r["Test MAE"]), fontsize=8, xytext=(4, 4),
                textcoords="offset points")
ax.set_xscale("log")
ax.set_xlabel("per-model training kg CO2eq (log; search cost reported separately)")
ax.set_ylabel("test MAE (years)")
ax.set_title("Test MAE vs training CO2")
ax.legend()
fig.tight_layout()
plot_path = os.path.join(WORK_DIR, "mae_vs_co2_base_pipeline_legacy.png")
fig.savefig(plot_path, dpi=120)
backup_file(plot_path)
print("saved", plot_path)

req_path = os.path.join(WORK_DIR, "requirements.txt")
with open(os.path.join(PROJECT_DIR, "requirements.txt"), encoding="utf-8") as source:
    req = source.read()
with open(req_path, "w", encoding="utf-8") as destination:
    destination.write(req)
backup_file(req_path)
print("saved", req_path)
print("For a shorter experiment, lower STD_EPOCHS, OWN_EPOCHS, or SUBSET_TARGET in 01_config.py.")
print("Keep IMG_SIZE at 64 for the primary model. Matching checkpoints are reused when available.")
