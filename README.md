# Yearbook Year Regression

CPU-first image regression project for predicting the year of a yearbook portrait.
The project trains a small residual CNN from scratch, compares it with pretrained
ResNet-18 and MobileNetV3-Small, measures energy with CodeCarbon, and creates a
resolution ablation and result table.

## Project repository

Source code and version history:
<https://github.com/helinsygl/Yearbook_CNN>

The GitHub repository is an additional reference for the source code, not a
replacement for the course submission archive.

## Dataset

The local dataset folder is `faces_aligned_small_mirrored_co_aligned_cropped_cleaned/`.
It must contain `F/` and `M/` folders. The year is read from the first filename
field. The image archive is **not included in this Git repository**; obtain it
separately from the source listed below. The Wild-Time-Data project lists its
Yearbook dataset as MIT licensed; cite that dataset-level licence source and
retain its notice/attribution.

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
or privacy considerations for face images. The dataset archive is kept out of
Git and the submission ZIP because it is large and contains face images. The
recipient must obtain it separately and place the extracted folder beside
`train.py` (or provide its path with `--data-dir`).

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

The run uses the CPU and expects the separately obtained dataset in the
project-local folder by default. To point at a different copy of the dataset:

```bash
python train.py --data-dir /path/to/faces_aligned_small_mirrored_co_aligned_cropped_cleaned
```

To change the CPU thread limit:

```bash
python train.py --threads 4
```

To estimate the year for one portrait with the validation-selected CNN:

```bash
python predict_image.py /path/to/portrait.jpg
```

The command defaults to `yearbook_work/checkpoints/own_cnn_tune_lr7e-4_e10.pt`.
It converts the image to 64x64 grayscale, applies the model's training
normalization, and prints a year estimate (not a confidence score). An
alternative compatible checkpoint can be supplied with `--checkpoint`.

Check that the saved results, selected checkpoint, test fingerprint, and
subgroup metrics agree:

```bash
python validate_project.py
```

The validator does not train models or re-evaluate either test set. It checks
the saved evidence and regenerates `yearbook_work/group_metrics_project_v1.csv`
from the existing fixed-test metric reports. CodeCarbon CSV ledgers are
intentionally excluded from Git because they can contain host location data;
the validator checks them when both raw and normalized ledgers are present and
reports a warning when they are absent. To validate a locally available review
ZIP as an additional check, pass `--review-zip /path/to/YearBook_AI_Review.zip`.

`--carbon-country TUR` uses CodeCarbon's offline Turkey grid factor so runs
do not depend on geolocation lookup. Replace `TUR` with the three-letter ISO
country code of the machine's actual physical location. Existing automatic
CodeCarbon records are preserved unchanged; use `normalize_emissions.py` to
create a separate, consistently normalized ledger.

`python train.py` runs the reproducible base pipeline (including its configured
six-epoch own-CNN run); it does not recreate the validation-selected
10-epoch checkpoint. To reproduce that selection, use the validation-only
workflow below. Compatible checkpoints are reused only when their training
protocol fingerprint matches the current code, settings, and split.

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

For the pretrained standard-model comparison, run full fine-tuning trials
selected only by validation MAE, then evaluate the selected ResNet-18 and
MobileNetV3-Small checkpoints on the original test split and refresh the
comparison/profile outputs:

```bash
YEARBOOK_COUNTRY_ISO_CODE=TUR python tune_standard.py --evaluate-locked-test
```

This trains every backbone layer with separate backbone/head learning rates,
initializes each regression head from the training-label mean, and keeps
pretrained BatchNorm running statistics fixed. The original fixed test has
already been inspected during earlier development; report that history and
do not use its new scores to choose another setting.
The completed validation search selected backbone LR `3e-5` and head LR
`1e-3` for both architectures, with eight epochs. ResNet-18 validation MAE was
10.8066 years and MobileNetV3-Small validation MAE was 13.4454 years.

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
The ResNet-18 and MobileNetV3-Small results saved for this supplementary
holdout belong to the earlier standard-model checkpoints, not the current
validation-selected full-fine-tuning checkpoints; do not present them as
holdout results for the current standard models.

The selected own CNN and selected standard-model checkpoints were chosen using
validation MAE, not by comparing locked-test scores. Their results on the
shared, 1,341-image fixed test split are:

| Model | Validation MAE (years) | Test MAE (years) | Test RMSE | Test R2 |
|---|---:|---:|---:|---:|
| Own CNN, tuned, 64 px | 12.69 | 12.78 | 16.99 | 0.609 |
| ResNet-18, full fine-tuning | 10.81 | 11.39 | 15.28 | 0.684 |
| MobileNetV3-Small, full fine-tuning | 13.45 | 12.76 | 16.88 | 0.614 |
| Mean baseline | — | 23.31 | 27.17 | -0.000 |

The baseline acceptance limit is `0.6 x 23.3124 = 13.9874` years. The
standard-model limit is `1.15 x 11.3877 = 13.0959` years. The selected own CNN
(MAE 12.7807) meets both rules; the best standard model is ResNet-18. The
original split is shared by all models, but earlier model configurations were
also evaluated on it during project development. Do not describe it as a test
set that was never inspected.

The final own CNN has 116,233 parameters, 193.99 MFLOPs, a 0.491 MB checkpoint,
and 1.418 ms/image CPU latency. ResNet-18 has 11,177,025 parameters,
297.72 MFLOPs, a 44.788 MB checkpoint, and 4.118 ms/image; MobileNetV3-Small
has 1,518,881 parameters, 11.97 MFLOPs, a 6.211 MB checkpoint, and
22.648 ms/image. Measured inference energy per 1,000 predictions is
9.1485e-6 kWh, 2.5835e-5 kWh, and 3.2017e-5 kWh, respectively. Energy uses
three repeats of 20,000 cycled, unaugmented test images per model. The total
project footprint is estimated at 0.034498 kWh and 0.016377 kg CO2e over 157
recorded runs, using CodeCarbon's 2025 TUR factor of 474.74 g CO2e/kWh.

The earlier project total of 0.011975 kWh (0.005685 kg CO2e over 120 runs)
covered fewer experiments and was measured before the full-fine-tuning trials
and longer inference profiles. It is not a lower-energy measurement of the
same complete project. The updated ledger has 37 additional recorded runs;
the cumulative difference is 0.022523 kWh and 0.010692 kg CO2e (about 10.69 g),
mainly from the new full-fine-tuning experiments and longer inference profiles.
This is the extra energy across the project, not extra energy used by the own
CNN alone. The selected own CNN's final training run itself used 0.002587 kWh
(about 1.23 g CO2e); its inference estimate is about 4.34 mg CO2e per 1,000
predictions. These CodeCarbon CPU figures are estimates, not direct
power-meter readings.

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

The selected experiment used **9,000 images in total**, split into **6,310
training**, **1,349 validation**, and **1,341 fixed-test** images. Each model
was fitted using the same 6,310 training images; validation images were used
for checkpoint/hyperparameter selection, and the fixed-test images for
evaluation. The selected checkpoints were chosen by validation MAE, although
earlier configurations had already been evaluated on the fixed test during
development. Thus, “9,000 images used in the project” does not mean 9,000
training examples.

The project has been validated with Python 3.14.3 on macOS ARM64. Direct
dependency versions are pinned in `requirements.txt` to make the experiment
environment reproducible.

The own CNN uses a 24-channel stem, three residual stages (24, 48, 64 channels),
a depthwise-separable residual block, global average pooling, dropout, and a
single-value regression head. The downsampling stages reduce compute while
residual connections preserve a trainable path through the network.

## Course submission package

The course instructions require **one submission ZIP** with the requested
student-number/surname filename. Put the project source code inside that ZIP;
do not submit code only as a separate attachment. The GitHub link above is an
additional reference and does not replace the required ZIP.

Include the source files, `README.md`, `requirements.txt`, saved reports and
result tables, the selected own-CNN checkpoint, and the required run logs.
Exclude `.venv/`, generated caches, and the dataset archive. The dataset's
download URL and provenance are documented above so the project can be
reproduced after it is obtained separately. CodeCarbon CSV logs can contain
host location data; inspect them and follow the course's privacy guidance
before including them in a publicly shared archive.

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
| D06 | Keep test data out of model selection | The selected checkpoint was chosen by validation MAE. However, earlier model configurations were evaluated on the original test during development; the supplementary holdout was also evaluated once and has not been used for further tuning | **PARTIAL — disclose prior test inspection; no further selection on either test** |
| D07 | Mean/median baseline calculated only from training labels | Mean baseline is calculated from train years only and evaluated on both test sets | **PASS** |
| D08 | Report error by sensitive group and discuss observed bias | Gender/era MAE for all six fixed-test model configurations is consolidated in `yearbook_work/group_metrics_project_v1.csv`; written interpretation is for the technical report | **PARTIAL — subgroup evidence is complete, discussion later** |
| C01 | Build own CNN from scratch and replace classifier with regression output | Custom `YearbookCNN`, trained from scratch; one-value regression head; 116,233 parameters | **PASS** |
| C02 | Per-layer output shape, parameters, receptive field; total parameters and MACs/FLOPs | Layer CSVs sum 94.88 M Conv/Linear MACs; THOP reports 96.99 M MACs / 193.99 MFLOPs at 64px because its supported-op count includes additional operations | **PASS — distinguish the two counting scopes** |
| C03 | Justify depth/width, kernels, resolution, loss, optimizer/schedule, augmentation, regularization, stopping | Settings and architecture are in code/README; complete evidence-based justification belongs in the technical report | **PARTIAL — report explanation later** |
| C04 | At least one ablation; show effect on both error and energy | 64px vs 96px CNN: MAE 13.84 vs 13.92 years; compute 193.99 vs 436.47 MFLOPs; tracked training energy 0.00132 vs 0.00250 kWh | **PASS — report interpretation later** |
| S01 | At least two standard architectures: one large and one efficient | ResNet-18 and MobileNetV3-Small evaluated | **PASS** |
| S02 | At least one standard model fine-tuned from ImageNet weights | The new validation-selected protocol makes all standard-model layers trainable, uses training-mean head initialization and differential backbone/head learning rates; BatchNorm running statistics remain fixed | **PASS — report the selected validation settings and limitations** |
| S03 | Same split, image-size policy, and evaluation code for fair comparison | Own CNN, ResNet-18, and MobileNetV3-Small use the same fixed split, 64px inputs, and shared metrics; each standard architecture had two validation-selected LR trials with an eight-epoch maximum | **PASS — disclose the test-history limitation** |
| S04 | Discuss historical footprint of ImageNet pretraining | The code notes pretraining is not included in measured fine-tuning runs; its historical footprint is not quantified | **PARTIAL — disclose limitation in report** |
| F01 | Track every training/evaluation run, search, and failed run | Current run log contains 157 recorded runs; older interrupted attempts may not all have records | **PARTIAL — instrumentation exists, historical completeness unverified** |
| F02 | Report final-run and whole-project kWh and kg CO2eq | TUR-normalized ledger covers 157 records: 0.034498 kWh and 0.016377 kg CO2eq using CodeCarbon's 2025 Turkey factor (474.74 g/kWh); CPU energy is estimated | **PARTIAL — explicit, reproducible estimate; CPU energy remains estimated** |
| F03 | Report training time, hardware, runtime location | CodeCarbon records duration and Apple M2 CPU; recent runs use explicit offline TUR. Three old automatic records were mislocated to Canada and are normalized only in the derived ledger | **PASS — location assumption is explicit; explain historical correction** |
| F04 | Report params, MACs/FLOPs, checkpoint size, latency, energy per 1,000 predictions | Final own-CNN and standard-model profiles use cycled, unaugmented test images and three 20,000-prediction energy repeats per model | **PASS — CPU energy remains estimated** |
| F05 | Show accuracy vs kg CO2eq on log axis, one point per model/configuration, with Pareto front | `results_project_v1.csv` and `mae_vs_co2_project_v1.png` include the selected tuned CNN and original model configurations on the fixed test split | **PASS** |
| F06 | Describe footprint-reduction methods tried and savings | Compact CNN, 64px input, caching, early stopping and small validation-only search are implemented; saved footprint trade-offs can be tabulated from logs | **PARTIAL — evidence exists, discussion later** |
| A01 | AI Usage Report: tools/versions, interaction log, >=3 AI errors, verification, reflection, chat appendix | This is a separate report deliverable and is intentionally being written later | **OUT OF SCOPE NOW** |
| R01 | README exact reproduction steps, requirements, fixed seeds, every reported number reproducible | CPU commands, pinned direct dependency versions, fixed seed, cached result fingerprints, and `validate_project.py` evidence checks are documented; a clean machine install was not tested | **PARTIAL — saved-artifact validation is runnable; clean environment check pending** |
| R02 | Include CodeCarbon logs and results table | Run metadata and result tables are versioned; location-bearing CodeCarbon CSV ledgers are excluded from Git and must be retained separately for submission | **PARTIAL — include logs in the private submission bundle** |
| R03 | Include weights of own final model or download link | Validation-selected final CNN checkpoint is available at `yearbook_work/checkpoints/own_cnn_tune_lr7e-4_e10.pt` (0.49 MB) and is included in the updated review ZIP | **PASS** |
| R04 | Submit one ZIP with required student-number/surname naming | Current `YearBook_AI_Review.zip` is a review bundle, not the final submission archive/name | **NOT READY — create final submission ZIP later** |
| R05 | Technical report (<=10 pages plus appendix) | Intentionally postponed | **OUT OF SCOPE NOW** |
| R06 | Sit-in exam: explain code, design, calculations and AI use | Cannot be verified by a file/code test; student preparation required | **NOT TESTABLE HERE** |

**Code/results verdict excluding the two reports:** the saved validator passes;
the selected own CNN meets both acceptance thresholds, and both standard
models outperform the mean baseline. The fixed-test exposure history remains
a limitation. The supplementary holdout is small (276 portraits, 60 groups,
1930–2009) and the own CNN misses its stricter baseline ratio; it was not used
for model selection. The normalized carbon ledger uses one explicit Turkey
grid factor; CPU energy remains estimated. The technical report and AI usage
report are separate deliverables, and the final student-named submission ZIP
still needs to be prepared.

## Outputs

Generated files are stored in `yearbook_work/`:

- `checkpoints/`: trained model weights
- `cache/`: fixed split and resized image arrays
- `logs/emissions.csv`, `logs/runs.jsonl`: raw CodeCarbon and run records (CSV ledgers are local-only because they may contain host geolocation)
- `logs/emissions_normalized_TUR.csv`: separate ledger using the explicit TUR grid factor; raw log is preserved
- `reports/`: metric JSON files and 64/96px per-layer CSVs
- `group_metrics_project_v1.csv`: fixed-test gender/era MAE by model, generated from saved metric reports
- `validate_project.py`: consistency checks for acceptance results, checkpoint fingerprints, emissions ledgers, and review ZIP
- `results.csv`: base-pipeline comparison output; it does not include the final
  validation-selected own-CNN and full-fine-tuning standard-model comparison
- `results_project_v1.csv`: **current** fixed-test comparison including all
  validation-selected models
- `mae_vs_co2_project_v1.png`: **current main comparison plot**; use this for
  the final fixed-test comparison
- `mae_vs_co2_base_pipeline_legacy.png`: **LEGACY** base-pipeline plot; it
  predates the validation-selected own CNN and full-fine-tuning standard models
- `reports/acceptance_project_v1.json`: machine-readable PDF acceptance checks
- `reports/own_cnn_tune_lr7e-4_e10_locked_test_v1.json`: selected-checkpoint test metrics and fingerprint
- `reports/own_cnn_tune_lr7e-4_e10_profile_v1.json`: selected-checkpoint profile
- `reports/standard_fullft_validation_v1.json`: validation-only standard-model trial and selection records
- `reports/resnet18_test.json`, `reports/mobilenet_v3_small_test.json`: selected full-fine-tuning standard-model test metrics
- `reports/resnet18_fullft_bb3e-05_head0p001_e8_profile_v1.json`, `reports/mobilenet_v3_small_fullft_bb3e-05_head0p001_e8_profile_v1.json`: selected standard-model profiles
- `results_fresh_test_v1.csv`: optional comparison on the independent holdout
- `mae_vs_co2_fresh_test_v1.png`: supplementary holdout plot, not the main
  comparison; its standard-model results use the earlier checkpoints

Existing matching checkpoints and test reports are reused. The new architecture
uses `own_cnn_v2_*` checkpoint names, so previous model weights are preserved
and will not be mistaken for weights from this architecture.

## Notes

The first run downloads ImageNet weights for the standard models and may take
longer. CPU CodeCarbon energy readings may be estimates rather than direct
hardware energy measurements. No notebook or notebook service is required.
