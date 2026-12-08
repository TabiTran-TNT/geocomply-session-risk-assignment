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
