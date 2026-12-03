# Yearbook Year Regression

CPU-first image regression project for predicting the year of a yearbook portrait.
The project trains a small residual CNN from scratch, compares it with pretrained
ResNet-18 and MobileNetV3-Small, measures energy with CodeCarbon, and creates a
resolution ablation and result table.

## Dataset

The included dataset is `faces_aligned_small_mirrored_co_aligned_cropped_cleaned/`.
It must contain `F/` and `M/` folders. The year is read from the first filename
field. The Wild-Time-Data project lists its Yearbook dataset as MIT licensed;
cite that dataset-level licence source and retain its notice/attribution.

### Provenance and licence status

The local folder name and layout match the portrait archive linked by the
`p-lambda/gradual_domain_adaptation` project:

- Project README and download reference:
  <https://github.com/p-lambda/gradual_domain_adaptation>
- Linked archive:
  <https://www.dropbox.com/s/ubjjoo0b2wz4vgz/faces_aligned_small_mirrored_co_aligned_cropped_cleaned.tar.gz?dl=0>
- Dataset licence listing (Wild-Time-Data README, "Licenses" section):
  <https://github.com/wistuba/Wild-Time-Data#licenses>

The code repository and the image dataset have separate licensing. The
`p-lambda/gradual_domain_adaptation` repository itself does not declare a
licence, but the Wild-Time-Data README explicitly lists **Yearbook: MIT
License**. Its loader documentation describes Yearbook as the same 32x32
portrait-year dataset. The local archive name and download URL match the
dataset reference in the p-lambda README. Cite both provenance and this
dataset-level MIT listing. The MIT grant allows use subject to retaining the
copyright and licence notice; do not assume that it removes attribution duties
or privacy considerations for face images. The project keeps the image archive
out of review/submission ZIPs.

For the submission, cite the Yearbook dataset authors, source project, archive,
and the Wild-Time-Data dataset licence listing; record when and where the copy
was obtained.

## Run on this computer

From the project directory:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python train.py --carbon-country TUR
```

The run uses the CPU and the bundled dataset by default. To point at a different
copy of the dataset:

```bash
python train.py --data-dir /path/to/faces_aligned_small_mirrored_co_aligned_cropped_cleaned
```

To change the CPU thread limit:

```bash
python train.py --threads 4
```

Check that the saved results, selected checkpoint, test fingerprint, carbon
ledger, subgroup metrics, and review ZIP agree:

```bash
python validate_project.py --review-zip YearBook_AI_Review.zip
```

The validator does not train models or re-evaluate either test set. It checks
the saved evidence and regenerates `yearbook_work/group_metrics_project_v1.csv`
from the existing fixed-test metric reports.

`--carbon-country TUR` uses CodeCarbon's offline Turkey grid factor so runs
do not depend on geolocation lookup. Replace `TUR` with the three-letter ISO
country code of the machine's actual physical location. Existing automatic
CodeCarbon records are preserved unchanged; use `normalize_emissions.py` to
create a separate, consistently normalized ledger.

The progress bar shows the pipeline stage, elapsed time, and an estimated
remaining time. It advances between stages; a long training stage may take
several minutes without an intermediate stage update.

## Validation tuning with an independent test set

The original experiment's test scores have already been inspected. Do not use
that test split for additional model selection. To compare a small number of
training settings on validation and evaluate the selected model on yearbooks
that were not part of the original split:

```bash
YEARBOOK_COUNTRY_ISO_CODE=TUR python tune_validation.py
```

This reserves all yearbook groups from the original split, selects the
remaining groups as a new final holdout, chooses the own-CNN settings by
validation MAE only, and evaluates each final model on the new holdout once.
The available independent holdout is smaller and covers fewer years than the
original split; the script reports its size and year range. It must not be
presented as directly interchangeable with the original 1,341-image test.

To create and inspect the new holdout without training or calculating metrics:

```bash
YEARBOOK_COUNTRY_ISO_CODE=TUR python tune_validation.py --prepare-only
```

After validation selection, evaluate the selected checkpoint once on the
original fixed test split and regenerate its full result table and Pareto plot:

```bash
YEARBOOK_COUNTRY_ISO_CODE=TUR python tune_validation.py --evaluate-locked-test
```

Create a separate normalized emissions ledger from all logged kWh (the raw
CodeCarbon `emissions.csv` is left untouched):

```bash
python normalize_emissions.py --country-code TUR
```

The completed validation-only comparison selected `lr=0.0007` for 10 epochs
(validation MAE 12.69 years; the other new trial reached 13.02 years). On the
independent 276-image holdout, the selected CNN reached MAE 9.55 years, RMSE
12.05 years, and R2 0.528. That extra, smaller robustness check did not meet
the baseline ratio, so its failure is reported rather than tuned away.

The selected checkpoint was also evaluated once on the project's fixed
1,341-image test split, after model selection was complete using validation
only. It reached MAE **12.78 years**, RMSE **16.99**, R2 **0.609**. The baseline
was 23.31 years, giving a required limit of 13.99 years; the selected CNN meets
that condition. It also meets the standard-model comparison threshold
(12.78 <= 1.15 x 24.61). The original split is the primary PDF comparison
because it is shared by the baseline and both standard architectures. Earlier
final model configurations were evaluated on this split as required; their
metrics were not used to select the tuned checkpoint.

Treat this as a limited check, not a definitive estimate: the fresh holdout has
only 60 yearbook groups, spans 1930-2009, and is much smaller than the original
test split. Since its metrics have now been inspected, do not use this holdout
for more model selection; a further final claim requires another untouched
test set.

## Experiment setup

- Seed: `42`
- Dataset subset: up to 9,000 portraits, sampled across 5-year bins
- Split: 70/15/15 by yearbook group, with no yearbook shared across splits
- Main and standard-model input size: 64 x 64
- Ablation: own CNN at 96 x 96
- Own CNN: Huber loss, AdamW, OneCycle learning-rate schedule, validation-based early stopping
- Test split: used for final evaluation and cached reports prevent repeated evaluation

The project has been validated with Python 3.14.3 on macOS ARM64. Direct
dependency versions are pinned in `requirements.txt` to make the experiment
environment reproducible.

The own CNN uses a 24-channel stem, three residual stages (24, 48, 64 channels),
a depthwise-separable residual block, global average pooling, dropout, and a
single-value regression head. The downsampling stages reduce compute while
residual connections preserve a trainable path through the network.

## Instructor requirement checks

This checklist is mapped to the CSE 655 term-project instructions (Green CNNs
for Image Regression). Reports are intentionally excluded from the current
code/results readiness decision and are listed separately. `PASS` means the
code or artifact meets the check, `FAIL` means it is missing or does not meet a
mandatory condition, `PARTIAL` means some evidence exists but a material part is
unfinished, and `NOT RUN` means it has not been verified.

| Test | PDF requirement / test | Evidence in the project now | Status |
|---|---|---|---|
| D01 | Public image dataset, academic-use licence, and source citation | Wild-Time-Data's dataset-specific Licenses section explicitly lists "Yearbook: MIT License"; the archive name/download URL matches the Yearbook archive linked by the source project | **PASS — cite the dataset-level source** |
| D02 | Continuous/ordinal image target; at least about 2,000 images | Portrait-year regression; 9,000-image working subset from the supplied archive | **PASS** |
| D03 | Explain subset selection to save energy | Stratified sampling across 5-year bins is implemented; its rationale/analysis needs to be stated in the technical report | **PARTIAL — code exists, report explanation later** |
| D04 | Fixed seeded train/validation/test split, reused across models | Seed 42; 6,310/1,349/1,341 original split; all original models use that split | **PASS** |
| D05 | No yearbook-group leakage between splits | 754 groups in original split; measured intersections are zero. Fresh test adds 60 unseen groups, also with zero overlap | **PASS** |
| D06 | Test set used only once per final model, never for tuning | Selected checkpoint is chosen by validation MAE and evaluated once on the shared original test; a supplementary independent holdout was also evaluated once | **PASS — neither test was used for tuning** |
| D07 | Mean/median baseline calculated only from training labels | Mean baseline is calculated from train years only and evaluated on both test sets | **PASS** |
| D08 | Report error by sensitive group and discuss observed bias | Gender/era MAE for all six fixed-test model configurations is consolidated in `yearbook_work/group_metrics_project_v1.csv`; written interpretation is for the technical report | **PARTIAL — subgroup evidence is complete, discussion later** |
| C01 | Build own CNN from scratch and replace classifier with regression output | Custom `YearbookCNN`, trained from scratch; one-value regression head; 116,233 parameters | **PASS** |
| C02 | Per-layer output shape, parameters, receptive field; total parameters and MACs/FLOPs | `layer_table` calculates these for 64px and 96px; total is 116,233 params and 193.99 MFLOPs by THOP for 64px; CSV layer tables are saved in reports | **PASS** |
| C03 | Justify depth/width, kernels, resolution, loss, optimizer/schedule, augmentation, regularization, stopping | Settings and architecture are in code/README; complete evidence-based justification belongs in the technical report | **PARTIAL — report explanation later** |
| C04 | At least one ablation; show effect on both error and energy | 64px vs 96px CNN: MAE 13.84 vs 13.92 years; compute 193.99 vs 436.47 MFLOPs; tracked training energy 0.00132 vs 0.00250 kWh | **PASS — report interpretation later** |
| S01 | At least two standard architectures: one large and one efficient | ResNet-18 and MobileNetV3-Small evaluated | **PASS** |
| S02 | At least one standard model fine-tuned from ImageNet weights | Both standard architectures use ImageNet-pretrained weights and fine-tune their last stage/head | **PASS** |
| S03 | Same split, image-size policy, and evaluation code for fair comparison | Standard models use the original fixed split, 64px inputs, and shared metrics; fresh final comparison uses the same fresh holdout | **PASS** |
| S04 | Discuss historical footprint of ImageNet pretraining | The code notes pretraining is not included in measured fine-tuning runs; its historical footprint is not quantified | **PARTIAL — disclose limitation in report** |
| F01 | Track every training/evaluation run, search, and failed run | CodeCarbon wrappers log runs; current raw log has 120 records. New runs can use explicit offline tracking; completeness of older failed attempts is not provable | **PARTIAL — instrumentation exists, historical completeness unverified** |
| F02 | Report final-run and whole-project kWh and kg CO2eq | Normalized ledger covers 120 records: 0.011975 kWh and 0.005685 kg CO2eq using CodeCarbon's 2025 Turkey factor (474.74 g/kWh); raw log retains 3 Canada geolocation records | **PARTIAL — explicit, reproducible estimate; CPU energy remains estimated** |
| F03 | Report training time, hardware, runtime location | CodeCarbon records duration and Apple M2 CPU; recent runs use explicit offline TUR. Three old automatic records were mislocated to Canada and are normalized only in the derived ledger | **PASS — location assumption is explicit; explain historical correction** |
| F04 | Report params, MACs/FLOPs, checkpoint size, latency, energy per 1,000 predictions | Original `results.csv` has these fields for baseline and four models | **PASS** |
| F05 | Show accuracy vs kg CO2eq on log axis, one point per model/configuration, with Pareto front | `results_project_v1.csv` and `mae_vs_co2_project_v1.png` include the selected tuned CNN and original model configurations on the fixed test split | **PASS** |
| F06 | Describe footprint-reduction methods tried and savings | Compact CNN, 64px input, caching, early stopping and small validation-only search are implemented; saved footprint trade-offs can be tabulated from logs | **PARTIAL — evidence exists, discussion later** |
| A01 | AI Usage Report: tools/versions, interaction log, >=3 AI errors, verification, reflection, chat appendix | This is a separate report deliverable and is intentionally being written later | **OUT OF SCOPE NOW** |
| R01 | README exact reproduction steps, requirements, fixed seeds, every reported number reproducible | CPU commands, pinned direct dependency versions, fixed seed, cached result fingerprints, and `validate_project.py` evidence checks are documented; a clean machine install was not tested | **PARTIAL — saved-artifact validation is runnable; clean environment check pending** |
| R02 | Include CodeCarbon logs and results table | `yearbook_work/logs/emissions.csv`, `runs.jsonl`, and CSV result tables exist | **PASS** |
| R03 | Include weights of own final model or download link | Validation-selected final CNN checkpoint is available at `yearbook_work/checkpoints/own_cnn_tune_lr7e-4_e10.pt` (0.49 MB) and is included in the updated review ZIP | **PASS** |
| R04 | Submit one ZIP with required student-number/surname naming | Current `YearBook_AI_Review.zip` is a review bundle, not the final submission archive/name | **NOT READY — create final submission ZIP later** |
| R05 | Technical report (<=10 pages plus appendix) | Intentionally postponed | **OUT OF SCOPE NOW** |
| R06 | Sit-in exam: explain code, design, calculations and AI use | Cannot be verified by a file/code test; student preparation required | **NOT TESTABLE HERE** |

**Code/results verdict excluding the two reports:** the tuned final model meets
both PDF score thresholds on the fixed shared test split. The Yearbook MIT
dataset-level licence listing is now cited. The supplementary holdout is small
(276 portraits, 60 groups, 1930–2009) and misses the stricter baseline ratio;
this is disclosed and was not used for model selection. A separate normalized
carbon ledger now uses one explicit country factor while preserving raw
CodeCarbon output; CPU energy remains estimated and should be qualified in the
report. The two reports are intentionally postponed. The final student-named
submission ZIP must include the selected final checkpoint and logs.

## Outputs

Generated files are stored in `yearbook_work/`:

- `checkpoints/`: trained model weights
- `cache/`: fixed split and resized image arrays
- `logs/emissions.csv`, `logs/runs.jsonl`: raw CodeCarbon and run records
- `logs/emissions_normalized_TUR.csv`: separate ledger using the explicit TUR grid factor; raw log is preserved
- `reports/`: metric JSON files and 64/96px per-layer CSVs
- `group_metrics_project_v1.csv`: fixed-test gender/era MAE by model, generated from saved metric reports
- `validate_project.py`: consistency checks for acceptance results, checkpoint fingerprints, emissions ledgers, and review ZIP
- `results.csv`: comparison table
- `mae_vs_co2.png`: error-carbon plot
- `results_project_v1.csv`: fixed-test comparison including the validation-selected CNN
- `mae_vs_co2_project_v1.png`: fixed-test error-carbon plot with Pareto front
- `reports/acceptance_project_v1.json`: machine-readable PDF acceptance checks
- `reports/own_cnn_tune_lr7e-4_e10_locked_test_v1.json`: selected-checkpoint test metrics and fingerprint
- `reports/own_cnn_tune_lr7e-4_e10_profile_v1.json`: selected-checkpoint profile
- `results_fresh_test_v1.csv`: optional comparison on the independent holdout
- `mae_vs_co2_fresh_test_v1.png`: error vs training-emissions plot for that holdout

Existing matching checkpoints and test reports are reused. The new architecture
uses `own_cnn_v2_*` checkpoint names, so previous model weights are preserved
and will not be mistaken for weights from this architecture.

## Notes

The first run downloads ImageNet weights for the standard models and may take
longer. CPU CodeCarbon energy readings may be estimates rather than direct
hardware energy measurements. No notebook or notebook service is required.
