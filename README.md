# SignalWatch

Session-level risk scoring from device, sensor, and client telemetry.

## How to run it

**Prerequisites:** Docker with the Compose plugin (or Docker Desktop in Linux-container mode), GNU Make, and internet access for the first image build. Start Docker before running commands. Host Python is not required for the container pipeline. The image uses **Python 3.12.8**, Redis is **7.4.12**, and Python dependencies are pinned in [requirements.txt](requirements.txt).

Install Docker using the [official platform instructions](https://docs.docker.com/get-started/get-docker/). On Windows, if Docker or Make is missing, PowerShell installation commands are:

```powershell
winget install --id Docker.DockerDesktop --exact
winget install --id GnuWin32.Make --exact
```

Open Docker Desktop and a new terminal after installation. If GnuWin32 Make is not on PATH, add it for that PowerShell session with `$env:Path += ";${env:ProgramFiles(x86)}\GnuWin32\bin"`.

From a fresh checkout, open a terminal in the repository root and run, in order:

```sh
docker version
docker compose version
make --version
make run
```

`make run` builds the Python image, waits for healthy Redis, and starts one consumer and a one-shot producer. It uses the included [model artifact](models/model.joblib); **no retraining is required**. Logs stay attached to the terminal. The producer sends 4,430 rows and exits normally; the consumer keeps running. A service that exits with an error stops the Compose run.

On the supplied CSV with fresh state, expect **4,422 scored and 8 rejected sessions**, followed by a consumer idle summary. The malformed sessions are logged and processing continues. After this summary, open another terminal in the same checkout and run:

```sh
make export
```

Inspect these host files:

- `outputs/scored_sessions.csv`: includes `session_id` and `risk_score`.
- `outputs/rejected_sessions.csv`: includes the reason and raw payload.

The continuously updated SQLite database lives in Docker's `app_data` volume at `/data/scored_sessions.sqlite3`; CSV files are exported snapshots. Keeping database locking inside Linux avoids cross-platform file-locking issues with Windows bind mounts.

Other commands:

| Command | Purpose |
| --- | --- |
| `make status` | Show running and exited services; producer exit code 0 is normal |
| `make logs` | Follow the latest consumer logs |
| `make test` | Build and run five focused validation/ACK-ordering tests without Redis |
| `make stop` | Stop and remove containers; keep Redis/SQLite volumes and output files |

For Redis diagnostics with default names:

```sh
docker compose exec redis redis-cli XINFO GROUPS sessions
docker compose exec redis redis-cli XPENDING sessions scorers
```

Lag and pending should reach zero after processing. Ctrl+C in the `make run` terminal stops the attached run; `make stop` removes its containers. Starting again replays the file and resumes pending work, while output keys prevent duplicate rows. Preserve SQLite together with Redis progress. To rescore with another model, use a new group and output database.

### Configuration

Compose reads shell variables or an optional project-root `.env`. Native Python reads shell variables through [scripts/config.py](scripts/config.py). Defaults work without creating a config file.

| Variable | Container default |
| --- | --- |
| `REDIS_URL` | `redis://redis:6379/0`; native Python defaults to localhost and `REDIS_PORT` |
| `REDIS_PORT` | `6379`, bound to host loopback |
| `REDIS_STREAM` | `sessions` |
| `REPLAY_RATE` | `100` rows/second; native Python defaults to `10`; `0` disables pacing |
| `STREAM_CSV` | `stream_sessions.csv` |
| `MODEL_PATH` | `models/model.joblib` |
| `OUTPUT_DB` | `/data/scored_sessions.sqlite3`; native Python defaults to `outputs/scored_sessions.sqlite3` |
| `EXPORT_DIR` | `outputs` |
| `CONSUMER_GROUP` | `scorers` |
| `CONSUMER_NAME` | `worker-1` |
| `CLAIM_IDLE_MS` | `60000`; idle pending messages become eligible for reclaim |

Relative container paths resolve from `/app`. SQLite is persisted under `/data`; `./outputs` is mounted at `/app/outputs` for exported CSVs. Use the same settings in each terminal; `.env` is convenient for this. For native Python, start Redis with `docker compose up -d redis`, use the localhost Redis URL, and run `python -m scripts.consumer` / `python -m scripts.producer` in separate terminals after installing the pinned requirements.

Verified using an isolated checkout with the pending changes applied, fresh Redis/SQLite volumes, and Linux containers: 4,422 scored, 8 rejected, zero lag/pending, CSV exports, and all five tests passed. Tested with Docker Engine 29.9.2, Compose 5.6.1, and GNU Make 3.81. The included model was not retrained.

### Optional training

Training is separate from running the stream. With Python 3.12.8, these PowerShell commands reproduce CV and replace the model artifact:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/create_folds.py
.\.venv\Scripts\python.exe -m scripts.train
```

Training writes `reports/cv_metrics.csv`, `reports/evaluation.png`, `outputs/cv_predictions.csv`, and `models/model.joblib`. Rebuild the application image after changing the artifact. Historical comparison results are read by the notebook rather than retrained by `train.py`.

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

Before production, add bounded retention/backlog policies, monitoring and alerts, stronger availability/backups, model/schema versioning, drift checks, a cost-based threshold, and load tests.

At 100x input rate, benchmark ingestion, preprocessing/inference, and result writes first; that load has not been tested. Depending on the bottleneck, consider batched scoring, additional workers, or a sink supporting concurrent writes. Kafka is an option when partitioned replay, longer event retention, or replicated event storage are requirements; higher input rate alone does not establish the need to replace Redis. Multi-host workers could publish results to a database or an output topic, depending on query and delivery requirements. These are possible next designs, not measured guarantees for this prototype.

The application image bundles shared code and the trained artifact; Compose keeps Redis and SQLite in named volumes and exports CSVs to a host directory.
