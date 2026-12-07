# SignalWatch

Session risk scoring from device, sensor, and client telemetry.

SignalWatch is a work-in-progress ML engineering project: turn raw session records into features, train a suspicious-session classifier, and replay an unlabelled stream through a resilient scoring pipeline. The focus is deliberate feature engineering, realistic evaluation, and reproducible execution.

**Current status:** initial exploratory data analysis (EDA) is complete, and the account-based split described below has been checked in a dry run. Split manifests, preprocessing, model training, streaming inference, the trained artifact, and the Makefile have not been implemented yet. This README will grow with the implementation.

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

## Evaluation split: separate accounts, stratify account groups

### Why split by account?

The replay stream contains accounts that are absent from the labelled dataset. Evaluation should therefore ask: **can the model score sessions from accounts it has not seen during training?**

A random row-level split could place sessions from the same account in both training and evaluation sets. Shared account characteristics could make that evaluation more optimistic than the deployment scenario. Instead, all sessions from an account must belong to exactly one partition.

Account sizes are reasonably close, so targeting 70%/15%/15% of accounts should also yield similar session proportions. Exact session percentages are secondary to keeping accounts disjoint.

### Why stratify accounts?

Randomly splitting accounts without considering labels could allocate most suspicious sessions to a single partition: six accounts hold 90.2% of all positives. Merely balancing accounts with any suspicious session would also be insufficient, because an account with one positive is not equivalent to one with 126 positives.

For splitting only, accounts are grouped by their observed suspicious-session rate:

| Account stratum | Definition | Total accounts | Train | Validation | Test |
| --- | --- | ---: | ---: | ---: | ---: |
| Normal only | Rate = 0 | 86 | 60 | 13 | 13 |
| Low suspicious rate | 0 < rate < 0.5 | 48 | 34 | 7 | 7 |
| High suspicious rate | Rate >= 0.5 | 6 | 4 | 1 | 1 |
| **Total** | | **140** | **98** | **21** | **21** |

The 0.5 boundary lies in the large observed gap between the low-rate and high-rate groups. It is an allocation rule, not a model decision threshold or an account-level prediction target.

### Deterministic allocation procedure

1. Aggregate session count and suspicious-session count per account.
2. Assign each account to one of the three strata above.
3. Create one Python `random.Random(42)` generator. Process strata in this fixed order: high suspicious rate, low suspicious rate, normal only.
4. Within each stratum, sort account IDs lexicographically, then shuffle them with that generator.
5. Assign the first accounts to train, the next to validation, and the remainder to test, using the allocation counts above.
6. Assign every session according to its account's partition.
7. Verify pairwise-disjoint account sets, complete coverage without duplicated assignments, and both labels in each partition.

The seed was fixed before inspecting model performance; it was not selected by comparing model scores. The implementation will persist account-to-partition assignments so later runs reuse the same split.

Using labels to stratify a split is distinct from supplying labels to the model: account suspicious rates and strata are allocation metadata only, and will not become predictive features.

### Checked dry-run distribution

| Partition | Accounts | Sessions | Share of sessions | Normal | Suspicious | Suspicious rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 98 | 10,790 | 70.21% | 10,372 | 418 | 3.87% |
| Validation | 21 | 2,295 | 14.93% | 2,160 | 135 | 5.88% |
| Test | 21 | 2,283 | 14.86% | 2,190 | 93 | 4.07% |

All 140 accounts and 15,368 sessions are retained, with no account overlap. These counts describe the checked allocation; split files have not yet been created.

Validation receives `acct_0003`, which contains 126 suspicious sessions; test receives `acct_0145`, which contains 83. This explains why the positive rates are not identical. Accounts will not be fragmented or sessions discarded to force matching rates. Differences in prevalence must be considered when interpreting precision and selecting a threshold.

### Partition roles and limitations

- **Train:** fit imputers, scalers, encoders, and the classifier.
- **Validation:** compare a small number of feature/preprocessing choices and select an operating threshold if required.
- **Test:** evaluate once choices are finalized; do not use it to tune features, thresholds, or the split.

Each evaluation partition contains only one account from the high-rate stratum. In test, that account contributes **83 of 93 positives**. Performance can therefore depend substantially on the particular held-out account; hundreds of positive sessions should not be interpreted as hundreds of independent account contexts. Group-aware cross-validation on development data could provide an additional stability check if time permits.

This split evaluates generalization to unseen accounts. It is not a temporal holdout and does not independently establish robustness to future distribution shifts.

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

Every learned preprocessing parameter must be fitted on train and reused unchanged for validation, test, and inference. A valid payload with an absent sensor must be distinguished from a malformed payload that could not be parsed. Production-facing error handling will be specified when implementing the streaming pipeline.

## Next steps

1. Implement and persist the checked account split, including its integrity checks and distribution summary.
2. Build shared feature extraction and training-only preprocessing.
3. Train a simple baseline and evaluate with imbalance-aware metrics and explicit threshold trade-offs.
4. Package the model and preprocessing together, implement resilient stream replay, and document failures and outputs.
5. Add pinned application dependencies, a Makefile, exact execution instructions, and a clean-environment verification.
