# Lab 6: Data Drift Monitoring with Evidently

This lab is based on **Data_Labs → Data_Monitoring → Evidently_AI → Lab1**. A model is only as good
as the data it sees in production. If that data starts to look different from the training data
(**data drift**), predictions get worse, often silently, because the true answers arrive much later.
This lab trains a house-price model, then monitors three weeks of "production" data with Evidently,
raises alerts, writes an HTML drift report per batch, and blocks bad batches in GitHub Actions.

## What I changed from the original lab

| Original lab | This version |
|---|---|
| Adult census data, split by education level | **California Housing** dataset (20,640 districts, 8 features, median house value) |
| Data only, no model | A **HistGradientBoosting** model trained on the reference data. Its **predictions are monitored too**: prediction drift warns you before the true prices arrive |
| One reference/current comparison | **Three production batches**, each a different real-world story (see below) |
| Report shown in a notebook, sent to Evidently Cloud with an API token | Script that saves an **HTML report per batch** and a **`summary.json`**, fully local, with no account or token |
| No decision | An **alert rule** and a `--fail-on-drift` exit code, so CI or a scheduler can stop a bad batch |
| Evidently 0.7.0, no tests or CI | Evidently 0.7.23, **8 pytest tests** and a **GitHub Actions workflow** that checks the gate passes the healthy batch, blocks both bad ones, and uploads the reports |

## The three production batches

The reference data (what the model learned from) is 3,000 districts from **Northern California**
(latitude ≥ 36).

| Batch | What happened | What drifted | Model R² | Result |
|---|---|---|---|---|
| `week1_same_region` | New districts from the same region | `AveOccup` only (1 of 9 columns) | 0.857 | ok |
| `week2_new_region` | The company expands to **Southern California** | 6 of 9: location, house age, rooms, population **and predictions** | −0.464 | **ALERT** |
| `week3_income_bug` | An upstream bug multiplies **income by 10** (e.g. a unit change) | `MedInc` **and predictions** (2 of 9) | −1.683 | **ALERT** |

R² was 0.95 on the training data. A negative R² means the model is worse than just predicting the
average price.

**Alert rule:** alert if **at least half the columns drift** (dataset drift) **or the predictions
drift**. Week 3 shows why the second condition matters: only 2 of 9 columns drift, so a
dataset-level rule alone would miss it, but income is the model's most important feature, so the
predictions shift and the alert fires. Week 1 shows the opposite: one noisy column (`AveOccup` has
extreme outliers) drifts slightly, and the rule correctly does **not** raise a false alarm.

Evidently compares each column's distribution in the batch against the reference with the
**Wasserstein distance** (normalised), and flags the column if it's ≥ 0.1.

## Files

- `src/monitor.py`: builds the batches, trains the model, runs Evidently, applies the alert rule,
  writes `reports/<batch>.html` and `reports/summary.json`
- `tests/test_monitor.py`: tests for the batches, the model and every scenario's alert
- `requirements.txt` / `requirements-dev.txt`
- [`.github/workflows/drift_lab6_monitoring.yml`](../../../../.github/workflows/drift_lab6_monitoring.yml): the CI workflow
- `screenshots/`: proof that it runs

## Screenshots

**1. Tests pass**: all 8 `PASSED`

```
tests/test_monitor.py::test_batches_have_expected_size_and_regions PASSED
tests/test_monitor.py::test_batches_never_overlap_the_reference PASSED
tests/test_monitor.py::test_income_bug_only_changes_income PASSED
tests/test_monitor.py::test_model_fits_reference_well PASSED
tests/test_monitor.py::test_same_region_batch_is_healthy PASSED
tests/test_monitor.py::test_new_region_raises_dataset_drift PASSED
tests/test_monitor.py::test_income_bug_is_caught_by_prediction_drift PASSED
tests/test_monitor.py::test_reports_and_summary_are_written PASSED
============================= 8 passed in 16.44s ==============================
```

**2. The monitor**: one healthy week, two alerts

```
batch                 rows  drift share  pred drift      R2    MAE  status
week1_same_region     3000         0.11       False   0.857  0.291  ok
                    drifted: AveOccup
week2_new_region      3000         0.67        True  -0.464  1.071  ALERT
                    drifted: HouseAge, AveRooms, Population, Latitude, Longitude, prediction
week3_income_bug      2826         0.22        True  -1.683  1.791  ALERT
                    drifted: MedInc, prediction
```

**3. Evidently drift report for week 2**: the drifted columns and their distributions compared with
the reference

![Evidently report](screenshots/3_report.png)

**4. GitHub Actions**: tests pass, the gate lets week 1 through and blocks weeks 2 and 3, and the
HTML reports are uploaded as an artifact

![GitHub Actions run](screenshots/4_github_actions.webp)

---

## Steps (PowerShell, from this folder)

```powershell
python -m venv .venv
```

```powershell
Set-ExecutionPolicy -Scope Process Bypass; .venv\Scripts\Activate.ps1
```

```powershell
pip install -r requirements-dev.txt
```

```powershell
pytest -v -W ignore
```

```powershell
python src/monitor.py
```

```powershell
start reports\week2_new_region.html
```

The gate on its own (exit code 0 = pass, 1 = blocked):

```powershell
python src/monitor.py --batch week2_new_region --fail-on-drift; echo $LASTEXITCODE
```

The first run downloads the dataset (about 400 KB) through scikit-learn.

## Notes

- **pandas 2, not 3.** Evidently 0.7.23 imports a pandas internal that pandas 3 removed, so this lab
  pins `pandas==2.3.3`.
- **Drift isn't always bad.** Week 2 is a real change in the world, and the fix is to retrain on
  Southern California data. Week 3 is a broken pipeline, and the fix is upstream. The monitor's job
  is to notice either; deciding which one it is still needs a person.
