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

# name, train-run id, complexity-run id, latency-run id, pred1000-run id, test report file
MODELS = [
    ("MeanBaseline", "baseline_eval", "baseline_complexity", "baseline_latency", "baseline_pred1000", "baseline_eval.json"),
    ("OwnCNN-v2-64-Huber", "own_cnn_v2_64_train", "own_cnn_v2_64_complexity", "own_cnn_v2_64_latency", "own_cnn_v2_64_pred1000", "own_cnn_v2_64_test.json"),
    ("OwnCNN-v2-96-Huber", "own_cnn_v2_96_train", "own_cnn_v2_96_complexity", "own_cnn_v2_96_latency", "own_cnn_v2_96_pred1000", "own_cnn_v2_96_test.json"),
    ("ResNet-18", "resnet18_train", "resnet18_complexity", "resnet18_latency", "resnet18_pred1000", "resnet18_test.json"),
    ("MobileNetV3-Small", "mobilenet_v3_small_train", "mobilenet_v3_small_complexity", "mobilenet_v3_small_latency", "mobilenet_v3_small_pred1000", "mobilenet_v3_small_test.json"),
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
for label, train_name, comp_name, lat_name, pred_name, report_name in MODELS:
    report_path = os.path.join(REPORT_DIR, report_name)
    report = json.load(open(report_path)) if os.path.isfile(report_path) else {}
    comp = last_run.get(comp_name, {})
    lat = last_run.get(lat_name, {})
    train_kwh, train_kg = last_emission(train_name)
    pred_kwh, _ = last_emission(pred_name)
    rows.append({
        "Model": label,
        "Params": comp.get("params", np.nan),
        "MFLOPs/img": comp.get("mflops", np.nan),
        "Test MAE": report.get("MAE", np.nan),
        "RMSE": report.get("RMSE", np.nan),
        "R2": report.get("R2", np.nan),
        "Train kWh": train_kwh,
        "Train kgCO2eq": train_kg,
        "Project kgCO2eq": project_kg,
        "ms/img": lat.get("ms_per_image", np.nan),
        "kWh_per_1k": pred_kwh,   # energy of the tracked 1,000-prediction run; extra column
        "File_MB": comp.get("file_mb", np.nan),
    })

results = pd.DataFrame(rows)
results_path = os.path.join(WORK_DIR, "results.csv")
results.to_csv(results_path, index=False)
backup_file(results_path)
print(results.to_string(index=False))

own = results.loc[results.Model == "OwnCNN-v2-64-Huber"].iloc[0]
std = results[results.Model.isin(["ResNet-18", "MobileNetV3-Small"])]
base = results.loc[results.Model == "MeanBaseline"].iloc[0]
mae_own = float(own["Test MAE"])
mae_std = float(std["Test MAE"].min())
mae_base = float(base["Test MAE"])
rule_std = mae_own <= 1.15 * mae_std
rule_base = mae_own <= 0.6 * mae_base
print("best standard MAE %.3f  (1.15× = %.3f)  own 64 MAE %.3f  ->  %s" % (
    mae_std, 1.15 * mae_std, mae_own, "PASS" if rule_std else "FAIL"))
print("0.6 × baseline MAE %.3f  own 64 MAE %.3f  ->  %s" % (
    0.6 * mae_base, mae_own, "PASS" if rule_base else "FAIL"))
print("ACCEPTANCE RULE:", "MET" if (rule_std and rule_base) else "NOT MET")
print("The 96px row is the ablation. It is not allowed to replace OwnCNN-64 after seeing these numbers.")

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
ax.set_xlabel("training kg CO2eq (log)")
ax.set_ylabel("test MAE (years)")
ax.set_title("Test MAE vs training CO2")
ax.legend()
fig.tight_layout()
plot_path = os.path.join(WORK_DIR, "mae_vs_co2.png")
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
