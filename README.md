# SignalWatch

Session risk scoring from device, sensor, and client telemetry.

SignalWatch is a work-in-progress ML engineering project: turn raw session records into features, train a suspicious-session classifier, and replay an unlabelled stream through a resilient scoring pipeline. The focus is deliberate feature engineering, realistic evaluation, and reproducible execution.

**Current status:** initial exploratory data analysis (EDA) and account-disjoint five-fold allocation are implemented. A small splitting function, the saved account-to-fold mapping, and pinned dependencies are included. Preprocessing, model training, streaming inference, the trained artifact, and the Makefile are still to be implemented.

## Problem formulation

The prediction unit is **one session**, not an account or a person. Given the session's available telemetry, the model should produce a risk score for the binary target:

- `1`: confirmed suspicious session.
- `0`: confirmed normal session.

The intended scoring point is when the session record and its summary statistics are available. The presence of fields such as `session_duration_s` does not support claiming that the model can score a session at its start.

`sessions_train.csv` supplies labelled data for development. `stream_sessions.csv` supplies unlabelled sessions from different accounts for replay. Stream labels are not available for model selection or evaluation in this repository.

## Run the initial EDA

The EDA code was checked locally with **Python 3.12.8 and pandas 3.1.2**. A Python notebook frontend and a working Python kernel are prerequisites; the notebook environment itself is not yet packaged as a reproducible application environment. The saved notebook also contains a Colab run using Python 3.12.12.

1. Open this repository in VS Code or Jupyter and select a Python kernel.
2. Install pandas into that kernel's environment if needed:

   ```sh
   python -m pip install pandas==3.1.2
   ```

3. Open [notebooks/01_eda.ipynb](notebooks/01_eda.ipynb), set the kernel's working directory to the project root, and run all cells from top to bottom. The notebook reads `sessions_train.csv` relative to the kernel's working directory. In Colab, upload that CSV to the runtime's working directory first.

Expected output includes schema and missing-value checks, label counts, an `account_summary` table, and inspections of timestamps, sensor payloads, permissions, and client strings. The notebook reads the labelled CSV without modifying it. Saved outputs are also included for inspection.

Full application setup and execution commands will be documented when the training and streaming components exist.

## Findings from the initial EDA

### Dataset structure and quality

- There are **15,368 sessions across 140 accounts**, with **646 suspicious sessions (4.2%)**. Each account has 80–140 sessions.
- All 25 expected columns are present. No duplicate session IDs, duplicate complete rows, missing session/account IDs, or labels outside `{0, 1}` were found.
- No non-numeric values were found in the expected numeric columns under the checks performed.
- **54 accounts contain both labels; 86 contain only normal sessions.** No account contains only suspicious sessions.
- Labels are strongly concentrated: **six accounts contribute 583 of the 646 suspicious sessions (90.2%)**. Their suspicious-session rates range from 86.0% to 91.9%; the other 48 accounts with suspicious sessions have rates of approximately 0.7%–3.8%.

This is an imbalanced classification task. Predicting every session as normal would already give approximately 95.8% accuracy, so accuracy alone will not be an adequate evaluation metric.

### Missing values and sensor availability

- `sensor_consistency` is missing **634 values (4.13%)**.
- `battery_level` is missing **1,005 values (6.54%)**.
- Neither column has been imputed yet.
- All training `sensor_payload` values parse as JSON objects. No invalid sensor statistics were detected under the implemented checks for numeric, finite values, non-negative variance, and valid sample counts. These checks do not establish complete semantic correctness or guarantee valid stream records.
- Each of the eight sensor types is present in approximately **62% of sessions**. A session contains between one and eight sensor types. After extraction, an absent sensor will therefore create missing values in its corresponding feature columns, even though the original JSON field is not missing.

### Timestamps

- All training timestamps parse successfully as UTC timestamps.
- **14,752 of 15,368 rows have an `hour_of_day` value different from the UTC hour extracted from `event_ts`.**
- The offsets are spread across multiple values. A single fixed timezone offset shared by all records cannot explain the discrepancy. The cause remains unknown; neither field has been corrected or discarded on that basis.

### Permissions and client strings

- Ten permission types were observed. No missing permission fields, empty lists, or duplicate permission tokens were found after the notebook's normalization.
- The exploratory UA parser extracts version, OS, and build channel from every training client string, despite formatting differences.
- Parsed OS and channel always match `os_family` and `app_build_channel`. These are redundant sources in the observed training data; app version provides additional information.

These findings describe structure and data quality. They do not yet establish which features predict suspicious sessions.

## Evaluation: stratified group cross-validation

### Why split by account?

The replay stream contains accounts absent from the labelled dataset. Evaluation should therefore ask: **can the model score sessions from accounts it has not seen during training?**

A random row-level split could place sessions from the same account in both training and evaluation sets. Shared account characteristics could make that evaluation more optimistic than the deployment scenario. Instead, all sessions from an account belong to one validation fold. In each evaluation round, that fold is held out and the other four supply training data.

`stream_sessions.csv` remains untouched: it has no labels available to us and is used for pipeline replay. There is no additional fixed local test set; model-development results will come from cross-validation on the labelled CSV.

### Why StratifiedGroupKFold with five folds?

Six accounts hold 90.2% of all positives, so random group allocation could produce substantially different class proportions. We use scikit-learn's [StratifiedGroupKFold](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html) to keep accounts disjoint while attempting to preserve session-level class proportions.

The configuration is `n_splits=5`, `shuffle=True`, `random_state=42`, with `y=label` and `groups=account_id`. Five folds provide an approximately **80% train / 20% validation** split in each round while evaluating different held-out accounts. Exact session proportions and class balance are not guaranteed because accounts must remain intact. With only six accounts contributing most positives, individual validation folds may depend strongly on one account; per-fold results and their variation will be reported.

The splitter uses session labels and account groups directly. There are no hand-written account strata or allocation quotas.

### Reproduce the folds

Prerequisite: **Python 3.12**. From the project root, create a virtual environment:

```sh
python -m venv .venv
```

On Linux/macOS:

```sh
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python scripts/create_folds.py
```

On Windows PowerShell:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/create_folds.py
```

The script reads the labelled CSV, calls `create_folds(sessions, n_splits=5, seed=42)`, and saves [data/splits/account_folds.csv](data/splits/account_folds.csv). The function returns a dictionary mapping each account to its validation fold (0 through 4). It checks that train and validation accounts do not overlap and that every account receives a fold.

For round `k`, join the mapping to sessions by `account_id`: `validation_fold == k` selects validation and `validation_fold != k` selects train. Keep the fold column out of model features. The original CSV is not copied into separate training files.

Reproduction uses the original CSV row order, seed 42, and the pinned versions in [requirements.txt](requirements.txt). The seed was not chosen by comparing model performance. No preprocessing or model fitting occurs in this script.

### Generated fold distribution

Each fold is held out once; its other four folds supply training data. The checked distribution is:

| Validation fold | Train sessions | Validation accounts | Validation sessions | Validation share | Validation suspicious | Suspicious rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 12,369 | 27 | 2,999 | 19.51% | 121 | 4.03% |
| 1 | 12,300 | 28 | 3,068 | 19.96% | 116 | 3.78% |
| 2 | 12,219 | 29 | 3,149 | 20.49% | 173 | 5.49% |
| 3 | 12,304 | 28 | 3,064 | 19.94% | 101 | 3.30% |
| 4 | 12,280 | 28 | 3,088 | 20.09% | 135 | 4.37% |

All 140 accounts and 15,368 sessions are retained. Fold 2 contains two of the six dominant positive accounts; each other fold contains one. Validation suspicious rates range from 3.30% to 5.49%, reflecting the label concentration and indivisible account groups. Detailed diagnostic-report generation is not part of the splitting script.

### Evaluation procedure and limitations

For each round, fit a fresh preprocessing/model pipeline using only its training accounts, then evaluate on its validation accounts. Report per-fold metrics and their variation; do not select the model from the easiest or highest-scoring fold.

After feature and configuration choices are finalized, a fresh pipeline can be fitted on all labelled sessions to create the inference artifact. Its training performance will not be presented as held-out performance. If cross-validation guides those choices, its scores are development estimates, not an independent final test result; external stream labels are held by the evaluators.

The number of accounts contributing most positives remains small. Fold performance may vary with held-out account characteristics, and hundreds of suspicious sessions do not represent hundreds of independent account contexts. Differences in prevalence also matter when interpreting precision and choosing thresholds.

This evaluation targets unseen accounts. It is not a temporal holdout and does not independently establish robustness to future distribution shifts.

## Initial feature and preprocessing decisions

The following choices are planned, not fitted transformations:

| Source | Initial treatment | Reason |
| --- | --- | --- |
| `session_id`, `account_id` | Keep for traceability and grouping; exclude from baseline features | Avoid learning identifiers; evaluation accounts are unseen |
| `sensor_consistency`, `battery_level` | Training-set median plus a missing-value indicator | Keep sessions and distinguish observed from imputed values |
| `sensor_payload` | Per-sensor `mean`, `var`, `n`, presence flag, and sensor-type count | Preserve sensor-specific statistics and absence information |
| Absent sensor statistics | Impute each feature with its training-set median; retain the sensor's presence flag | Missing readings are not measured zeros; imputation does not reconstruct unobserved measurements |
| `event_ts` | Extract UTC hour and weekday; consider cyclic hour encoding | Represent time explicitly without using the raw string or absolute timestamp |
| `hour_of_day` | Retain separately as reported hour | Its relationship to UTC time is unresolved; compare usefulness on validation |
| `granted_permissions` | Normalize tokens; binary permission flags and unique-permission count | Convert list structure into interpretable features |
| `client_ua` | Extract app version; use existing OS/channel columns | Normalize client formatting without duplicating identical OS/channel features |
| Other numeric/categorical columns | Keep as initial candidates; determine scaling/encoding on train | Inspect rather than infer usefulness from column names alone |

During cross-validation, every learned preprocessing parameter must be fitted on that round's train partition and reused unchanged for its validation partition. For the final artifact, preprocessing is refitted together with the model on all labelled development data. A valid payload with an absent sensor must be distinguished from a malformed payload that could not be parsed. Production-facing error handling will be specified when implementing the streaming pipeline.

## Next steps

1. Use the saved fold manifest to build shared feature extraction and training-only preprocessing.
2. Verify preprocessing is fitted independently inside each cross-validation round.
3. Train a simple baseline and evaluate with imbalance-aware metrics and explicit threshold trade-offs.
4. Package the model and preprocessing together, implement resilient stream replay, and document failures and outputs.
5. Add pinned application dependencies, a Makefile, exact execution instructions, and a clean-environment verification.
