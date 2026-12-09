"""Environment configuration for replay; relative paths start at the project root."""

import math
import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REDIS_URL = os.getenv(
    'REDIS_URL', f"redis://localhost:{os.getenv('REDIS_PORT', '6379')}/0",
)
REDIS_STREAM = os.getenv('REDIS_STREAM', 'sessions')
STREAM_CSV = PROJECT_ROOT / os.getenv('STREAM_CSV', 'stream_sessions.csv')
REPLAY_RATE = float(os.getenv('REPLAY_RATE', '10'))  # 0 means no replay delay.
if not math.isfinite(REPLAY_RATE) or REPLAY_RATE < 0:
    raise ValueError('REPLAY_RATE must be a finite number greater than or equal to 0.')

MODEL_PATH = PROJECT_ROOT / os.getenv('MODEL_PATH', 'models/model.joblib')
OUTPUT_DB = PROJECT_ROOT / os.getenv('OUTPUT_DB', 'outputs/scored_sessions.sqlite3')
EXPORT_DIR = PROJECT_ROOT / os.getenv('EXPORT_DIR', 'outputs')
CONSUMER_GROUP = os.getenv('CONSUMER_GROUP', 'scorers')
CONSUMER_NAME = os.getenv('CONSUMER_NAME', 'worker-1')
CLAIM_IDLE_MS = int(os.getenv('CLAIM_IDLE_MS', '60000'))
if CLAIM_IDLE_MS <= 0:
    raise ValueError('CLAIM_IDLE_MS must be greater than 0.')
