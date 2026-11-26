# Lab 4: Experiment Tracking and Model Registry with MLflow

This lab is based on **Experiment_Tracking_Labs → Mlflow_Labs → Lab1** (tracking basics) and
**Lab2** (Model Registry). It runs a model-selection sweep on a new dataset, tracks every run in
MLflow, registers the best model, and loads it back from the registry by name to make predictions.
A GitHub Actions workflow runs the tests on every push.

## What I changed from the original labs

| Original labs | This version |
|---|---|
| Wine-quality data (regression in Lab1, binary in Lab2) | **Breast Cancer Wisconsin** dataset: 569 tumours, 30 features, malignant vs. benign |
| One model per run, trained by hand | A **sweep of 14 runs**: Logistic Regression, Random Forest, SVM and KNN, each with several hyperparameters, as **nested runs** under one parent "sweep" run |
| Best model judged on the test set | Best model chosen by **5-fold cross-validated ROC-AUC** on the training set; the test set is only used to report results |
| Accuracy / AUC only | **Recall and precision for the malignant class** (missing a cancer is the costly mistake), F1, training time |
| No artifacts beyond the model | A **confusion-matrix image**, a **model signature** and an **input example** logged with every run |
| Registry stages (`Staging` / `Production`, now deprecated) | Registry **alias `@champion`**, the current MLflow approach. `predict.py` loads `models:/breast-cancer-classifier@champion`, so promoting a new model needs no code change |
| Notebooks, local file store | Scripts with a **SQLite** tracking store (`mlflow.db`), which the Model Registry needs |
| No tests or CI | **7 pytest tests** (each uses its own temporary MLflow store) and a **GitHub Actions workflow** that runs them plus a quick end-to-end sweep |

## Files

- `src/experiment.py`: runs the sweep, logs everything to MLflow and registers the best model as `@champion`
- `src/predict.py`: loads the champion from the Model Registry and predicts on new samples
- `tests/test_experiment.py`: tests for the sweep, the logged runs and the registry
- `requirements.txt` / `requirements-dev.txt`: runtime and test dependencies
- [`.github/workflows/mlflow_lab4_tests.yml`](../../../../.github/workflows/mlflow_lab4_tests.yml): the CI workflow
- `screenshots/`: proof that it runs

## Results

| Run (top 4 by CV ROC-AUC) | CV ROC-AUC | Test accuracy | Test ROC-AUC | Recall (malignant) | Precision (malignant) |
|---|---|---|---|---|---|
| **svm-C=10.0** (champion) | **0.9945** | 0.9737 | 0.9957 | 0.9762 | 0.9535 |
| svm-C=1.0 | 0.9940 | 0.9825 | 0.9950 | 0.9762 | 0.9762 |
| logistic_regression-C=0.1 | 0.9936 | 0.9737 | 0.9957 | 0.9524 | 0.9756 |
| logistic_regression-C=1.0 | 0.9935 | 0.9825 | 0.9954 | 0.9762 | 0.9762 |

The SVM with `C=10` won on cross-validation, even though `svm-C=1.0` scored slightly higher on the
test set. That's intended: choosing the model by its test score would leak the test set into model
selection and make the reported test score over-optimistic. The top four are all within 0.001 CV
ROC-AUC of each other, so in practice any of them is a reasonable choice.

**1. Tests pass**: all 7 tests `PASSED`

![pytest output](screenshots/1_tests.png)

**2. The sweep**: 14 runs, and the winner registered as version 2 `@champion` (this was the second sweep)

![experiment.py output](screenshots/2_sweep.png)

**3. Runs table in the MLflow UI**: the 14 runs nested under one sweep run. Only `svm-C=10.0` links to
the registered model `breast-cancer-classifier v2`

![MLflow runs table](screenshots/3_runs.webp)

**4. Comparing runs**: every logged metric as a chart across the runs, including `cv_roc_auc_mean`,
`test_recall_malignant` and `train_time_s`

![MLflow chart view](screenshots/4_compare.webp)

**5. The champion run** `svm-C=10.0`: its 8 metrics, 3 parameters, parent sweep run and the git
commit it ran from

![MLflow run detail](screenshots/5_champion_run.webp)

**6. Model Registry**: `breast-cancer-classifier` with the `@champion` alias on version 2

![MLflow Model Registry](screenshots/6_registry.webp)

**7. Predicting with the registered model**

![predict.py output](screenshots/7_predict.png)

**8. GitHub Actions**: the workflow ran automatically on push and passed, uploading the test report

![GitHub Actions run](screenshots/8_github_actions.webp)

---

## Step 1: Set up

From inside this folder (Git Bash):

```bash
python -m venv .venv
```

```bash
.venv/Scripts/pip install -r requirements-dev.txt
```

## Step 2: Run the tests

```bash
.venv/Scripts/pytest -v
```

## Step 3: Run the sweep

```bash
.venv/Scripts/python src/experiment.py
```

This takes about 3 minutes and creates `mlflow.db` (runs, metrics, registry) and `mlruns/` (models
and images) in this folder. Use `--quick` for a 4-run version. Each re-run adds a new sweep and a
new registered model version, and moves `@champion` to the new winner.

## Step 4: Open the MLflow UI

```bash
.venv/Scripts/mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5050
```

Open <http://127.0.0.1:5050>, switch the toggle at the top left to **Model training**, then open
**breast-cancer-model-selection**. Port 5050 is used because something else on this machine already
uses MLflow's default port 5000.

- **Runs:** expand the sweep run (the **+** next to its name) to see the 14 child runs. Use
  **Columns** to show `cv_roc_auc_mean`, `test_accuracy` and `test_recall_malignant`.
- **Chart view** (the chart icon above the table) compares the metrics across runs.
- Click a run to see its parameters, metrics and, under **Artifacts**, `confusion_matrix.png`.
- **Model registry** (left sidebar) shows `breast-cancer-classifier` with the `@champion` alias.

## Step 5: Predict with the registered model

```bash
.venv/Scripts/python src/predict.py
```

Expected output:

```
sample 0: predicted malignant (p_malignant=0.9557), actual malignant
sample 19: predicted benign    (p_malignant=0.0113), actual benign
```

## Continuous integration

The workflow in `.github/workflows/mlflow_lab4_tests.yml` runs on every push to `main` (and on pull
requests) that changes this folder. It installs the dependencies, runs the 7 tests, runs a quick
sweep and a prediction end to end, and uploads the test report. It can also be started manually
from the **Actions** tab (**Run workflow**).

## Notes

- **SVM probabilities.** An SVM doesn't output probabilities on its own, and the usual
  `SVC(probability=True)` is deprecated since scikit-learn 1.9. The SVM is wrapped in
  `CalibratedClassifierCV(SVC(...), ensemble=False)` instead, which is scikit-learn's recommended
  replacement.
- **skops trusted types.** MLflow 3 saves scikit-learn models with skops, which is safer than
  pickle because it refuses to load unknown types. Random-forest models contain
  `sklearn.tree._tree.Tree` and the calibrated SVM contains two `sklearn.calibration` types, so
  `experiment.py` lists exactly those three as trusted. That's safe here because the models are
  trained by this script.
- **Scaling.** Every model is a `StandardScaler` + classifier pipeline. Scaling matters for SVM,
  KNN and Logistic Regression, which compare features by distance or weight; Random Forest doesn't
  need it, but the shared pipeline keeps all four comparable.
