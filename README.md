# SignalWatch

Session-level risk scoring from device, sensor, and client telemetry.

**Status:** Training, Redis replay, consumer-group scoring, SQLite output, and CSV export are implemented. Packaging the Python services, the Makefile, and clean-checkout verification remain Part 3 work.

## How to run it

Built with **Python 3.12.8 on Windows**. Install Python first; project dependencies and their versions are pinned in [requirements.txt](requirements.txt).

The consumer uses the included model artifact without retraining. Install the pinned dependencies into a Python 3.12 virtual environment first; Docker with Compose is needed for Redis. Python service containers and Makefile commands will follow in Part 3.

### Optional model development

From the repository root, on Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/create_folds.py
.\.venv\Scripts\python.exe -m scripts.train
```

Equivalent commands on Linux/macOS (clean-environment verification is pending):

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python scripts/create_folds.py
.venv/bin/python -m scripts.train
```

The included fold mapping can optionally be regenerated. Training prints five-fold metrics and their mean/sample standard deviation, refits on all labelled sessions, and writes:

- `reports/cv_metrics.csv` and `reports/evaluation.png`: validation results.
- `outputs/cv_predictions.csv`: one held-out risk score per labelled session; ignored by Git.
- `models/model.joblib`: the final fitted pipeline and threshold, included in the repository.

### Run the stream locally

From the project root, start Redis and the consumer in one PowerShell terminal:

```powershell
docker compose up -d redis
.\.venv\Scripts\python.exe -m scripts.consumer
```

In another terminal, replay the CSV:

```powershell
$env:REPLAY_RATE = "100"
.\.venv\Scripts\python.exe -m scripts.producer
```

Use the same `REDIS_STREAM` in both terminals. If the producer has already populated that stream, start the consumer directly. A new group starts at `0`, so existing messages are included. The consumer prints `Ready`, progress, rejections, and an idle summary; it stays running to accept more sessions. Stop it with Ctrl+C.

With the supplied CSV, a fresh stream/group/output database should produce **4,422 scored and 8 rejected sessions**. Export a snapshot from another terminal:

```powershell
.\.venv\Scripts\python.exe -m scripts.export_results
docker compose exec redis redis-cli XPENDING sessions scorers
```

Outputs are `outputs/scored_sessions.sqlite3`, `outputs/scored_sessions.csv`, and `outputs/rejected_sessions.csv`. The scored CSV includes `session_id` and `risk_score`; rejected rows include the reason and raw payload. Pending should reach zero after processing. Configuration comes from shell environment variables in [scripts/config.py](scripts/config.py):

| Variable | Default |
| --- | --- |
| `REDIS_URL` | `redis://localhost:6379/0`; the fallback port follows `REDIS_PORT` when set |
| `REDIS_PORT` | `6379`; also controls the Compose host port |
| `REDIS_STREAM` | `sessions` |
| `STREAM_CSV` | `stream_sessions.csv`; relative paths resolve from the project root |
| `REPLAY_RATE` | `10` rows/second; `0` disables pacing |
| `MODEL_PATH` | `models/model.joblib` |
| `OUTPUT_DB` | `outputs/scored_sessions.sqlite3` |
| `CONSUMER_GROUP` | `scorers` |
| `CONSUMER_NAME` | `worker-1`; use distinct names for concurrent consumers |
| `CLAIM_IDLE_MS` | `60000`; pending messages become eligible for reclaim after this idle time |

Paths resolve from the project root. Each producer run appends messages. Output keeps the first outcome per stream/session; preserve the SQLite database together with Redis progress. To rescore an existing stream with another model, use a new group and output database. Set matching `OUTPUT_DB` values for the consumer and exporter when overriding the default.

Run the focused validation and ACK-ordering checks with `python -m unittest discover -s tests -v`; they do not require Redis.

## The model

### Problem and EDA findings

Predict whether **one session** is suspicious (`label=1`). Its risk score is the estimated probability of label 1; calibration has not been evaluated. Scoring assumes session summaries are available.

[sessions_train.csv](sessions_train.csv) contains **15,368 sessions, 140 accounts, and 646 positives (4.2%)**. Each account has 80–140 sessions; 54 accounts contain both labels and 86 contain only normal sessions. **Six accounts contribute 583 positives (90.2%)**.

Initial EDA found:

- `sensor_consistency` has 634 missing values; `battery_level` has 1,005.
- All training sensor JSON parses successfully and passes the implemented statistic checks. Each sensor appears in roughly 62% of sessions, so absence must be represented explicitly.
- `hour_of_day` differs from the UTC timestamp hour in **14,752 rows**. A common fixed timezone offset does not explain this; the cause is unknown.
- The UA parser handles all observed formats. Parsed OS/channel duplicate existing columns, while version is constant within each account, with different versions across accounts.

The detailed audit is in [01_eda.ipynb](notebooks/01_eda.ipynb).

### Features and preprocessing

The notebook and [features.py](scripts/features.py) share the same sensor, permission, and UA parsers.

| Raw input | Treatment and reason |
| --- | --- |
| Numeric telemetry, including `handshake_ms` | Retain 14 fields; median imputation followed by standardization. |
| `sensor_consistency`, `battery_level` | Also add missing-value flags to preserve whether a value was observed. |
| `sensor_payload` | Eight sensors × (`mean`, `var`, `n`, presence flag), plus sensor count. Absent statistics remain NaN until imputation; absence is not a measured zero. |
| `event_ts` | Parse as UTC; derive hour sine/cosine to preserve midnight continuity, plus categorical weekday. |
| `hour_of_day` | Exclude due to its unexplained disagreement with the timestamp; use `event_ts` as the sole time source. Randomization is unconfirmed. |
| `granted_permissions` | Normalize case/whitespace; create ten permission flags and a distinct-permission count. |
| `client_ua` | Parse in EDA; OS/channel are redundant, and version is excluded after validation. The final extractor does not consume it. |
| `connection_type`, `os_family`, `app_build_channel` | Normalize case/whitespace and one-hot encode, together with weekday. Unseen categories are ignored by the encoder. |
| IDs, label, fold assignment | Exclude from model inputs; `account_id` is used only for splitting and diagnostics. |

The extractor produces **66 features**, expanded to **79 model inputs** here. Imputation, scaling, and encoding are fitted **only on training accounts within each fold**. Sensor flags distinguish imputed from observed values; imputation does not recover missing measurements.

### Model choice and evaluation

Use **Logistic Regression with L2 regularization**, `C=1.0`, LBFGS, and at most 1,000 iterations: a simple baseline with fast inference. Standardization makes regularization less dependent on feature scale.

Use **five-fold StratifiedGroupKFold**, seed 42: approximately 80% training / 20% validation with no shared accounts, matching the unseen-account replay scenario. Stratification attempts label balance; indivisible accounts prevent exact balance. See [account_folds.csv](data/splits/account_folds.csv).

**AP is primary** because it measures positive-class ranking across thresholds in an imbalanced task. Also report trapezoidal **PR-AUC** (a different integration rule) and **precision/recall at 0.5**. Predicting everything normal already gives 95.8% accuracy. The threshold is not business-optimized.

Results from [cv_metrics.csv](reports/cv_metrics.csv), reported as the unweighted mean ± sample standard deviation across five folds:

| Metric | Result |
| --- | ---: |
| Average precision (AP) | 0.9044 ± 0.0370 |
| PR-AUC (trapezoidal) | 0.9042 ± 0.0371 |
| Precision at 0.5 | 0.8849 ± 0.0658 |
| Recall at 0.5 | 0.8028 ± 0.0483 |

![Held-out evaluation](reports/evaluation.png)

Removing version improved mean AP from **0.8136 to 0.9044**. Separate log-transform (0.8066) and L1 (0.7910) experiments did not improve the reference baseline. Details are in [02_model_comparison.ipynb](notebooks/02_model_comparison.ipynb); `train.py` runs only the selected configuration. Sensor-group ablation remains uncompleted, so individual sensor contributions are not established.

### Expected performance and uncertainty

For similarly distributed unseen accounts, CV suggests AP around **0.90**, precision **0.88**, and recall **0.80**. These are development estimates: feature choices used the same validation data, and stream labels are unavailable to us.

**I am least confident about occasional suspicious sessions outside the six dominant accounts:** pooled held-out AP on the other 134 accounts is only **0.1222** (63 positives, seed 42). Five additional split seeds gave overall pooled AP **0.8997 ± 0.0071**, but reuse of the same data does not test future drift. This is not a temporal holdout.

## The pipeline

### Implemented training architecture

```text
sessions_train.csv + account_folds.csv
                 |
       five account-disjoint CV rounds
       fresh pipeline fitted per round:
       shared feature extraction
         -> imputation / scaling / encoding
         -> Logistic Regression
                 |
       held-out metrics and risk scores

all labelled sessions -> fresh pipeline fit -> models/model.joblib
```

One scikit-learn pipeline keeps preprocessing within each training fold and reduces training/inference mismatches. The artifact includes fitted preprocessing, the classifier, and threshold; loading requires `scripts/features.py` and compatible dependencies. This is simple, but couples the artifact to Python and the project code.

### Streaming architecture and failure handling

```text
CSV -> producer -> Redis Stream -> consumer group / Python worker
                                        | load model once at startup
                                        | validate -> predict or reject
                                        v
                                  SQLite commit -> XACK
                                        |
                                  CSV snapshot export
```

Redis Streams decouples replay from inference and tracks pending deliveries. One Python worker reuses the trained pipeline; SQLite provides transactional output without another database service. This keeps deployment small, trading away distributed redundancy and parallel write capacity.

- **Bad record:** validate raw fields before numeric coercion. Invalid timestamps, sensor JSON/statistics, and non-numeric or non-finite telemetry are saved as rejected with no risk score, then ACKed. Expected battery/consistency missingness and absent sensors remain imputable. Validation reuses the EDA sensor checks; unexpected model errors are not treated as bad data.
- **Model cannot load:** fail at startup before receiving messages. No retraining occurs during scoring.
- **Crash after delivery:** `XAUTOCLAIM` scans for abandoned pending messages. New-message reads alone would not recover them.
- **Crash after commit but before ACK:** redelivery is safe for stored output: unique stream/message and stream/session keys prevent duplicate rows. This is at-least-once processing with deduplicated output, not an exactly-once transaction across Redis and SQLite.
- **Storage or Redis failure:** an escaping infrastructure error stops the worker. No ACK is sent for an outcome that failed to commit; restart the worker after fixing the failure.
- **Consumer falls behind:** messages remain in Redis; inspect group lag/pending and reduce replay rate. Stream retention is unbounded in this prototype. Redis uses AOF with a volume; `everysec` persistence still allows recent data loss under abrupt failures.

Before production, add bounded retention/backlog policies, monitoring and alerts, stronger availability/backups, model/schema versioning, drift checks, a cost-based threshold, and load tests. At 100x input rate, measure preprocessing and per-record commit costs before choosing batching or additional workers; a shared database would be needed beyond this single-worker SQLite design. Makefile and clean-environment verification remain unfinished.
