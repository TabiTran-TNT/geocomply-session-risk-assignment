"""Score Redis Stream records; commit each outcome before acknowledging delivery."""

from collections import Counter
from contextlib import closing
import json
import math
import sqlite3
import time

import joblib
import pandas as pd
from redis import Redis
from redis.exceptions import RedisError, ResponseError

from scripts.config import (
    CLAIM_IDLE_MS, CONSUMER_GROUP, CONSUMER_NAME, MODEL_PATH, OUTPUT_DB,
    REDIS_STREAM, REDIS_URL,
)
from scripts.validation import InvalidSession, validate_session


def open_database(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    database = sqlite3.connect(path)
    database.execute('''
        CREATE TABLE IF NOT EXISTS results (
            stream TEXT NOT NULL,
            message_id TEXT NOT NULL,
            session_id TEXT,
            status TEXT NOT NULL CHECK (status IN ('scored', 'rejected')),
            risk_score REAL,
            error TEXT,
            raw_payload TEXT NOT NULL,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            PRIMARY KEY (stream, message_id),
            UNIQUE (stream, session_id)
        )
    ''')
    database.commit()
    return database


def process_message(client, database, pipeline, message_id, fields):
    """Reject known data errors; let inference/storage errors stop without ACK."""
    raw_payload = fields.get('payload', '')
    session = None
    score, error = None, None
    try:
        try:
            session = json.loads(raw_payload)
        except (ValueError, TypeError) as cause:
            raise InvalidSession('payload: invalid JSON.') from cause
        session = validate_session(session)
    except InvalidSession as cause:
        status, error = 'rejected', str(cause)
    else:
        score = float(pipeline.predict_proba(pd.DataFrame([session]))[0, 1])
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise RuntimeError('The model returned an invalid risk score.')
        status = 'scored'

    session_id = session.get('session_id') if isinstance(session, dict) else None
    if not isinstance(session_id, str) or not session_id.strip():
        session_id = None
    # The first outcome wins for a session within a stream and a fixed model.
    with database:
        inserted = database.execute('''
            INSERT INTO results
                (stream, message_id, session_id, status, risk_score, error, raw_payload)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT DO NOTHING
        ''', (REDIS_STREAM, message_id, session_id, status, score, error, raw_payload)).rowcount
    # A crash between commit and ACK causes redelivery; unique keys prevent duplicates.
    client.xack(REDIS_STREAM, CONSUMER_GROUP, message_id)
    if inserted and status == 'rejected':
        print(f'Rejected {session_id or message_id}: {error}', flush=True)
    return status if inserted else 'duplicate'


def main():
    # Fail before receiving any messages if the artifact cannot be loaded.
    pipeline = joblib.load(MODEL_PATH)['pipeline']
    if not callable(getattr(pipeline, 'predict_proba', None)):
        raise ValueError('The artifact must contain a pipeline with predict_proba().')
    with closing(open_database(OUTPUT_DB)) as database, Redis.from_url(
        REDIS_URL, decode_responses=True, socket_connect_timeout=5, socket_timeout=5,
    ) as client:
        try:
            client.xgroup_create(REDIS_STREAM, CONSUMER_GROUP, id='0', mkstream=True)
        except ResponseError as error:
            if not str(error).startswith('BUSYGROUP'):
                raise
        print(f'Ready: {CONSUMER_NAME}, stream={REDIS_STREAM}, group={CONSUMER_GROUP}', flush=True)
        counts = Counter()
        last_reported = 0
        claim_cursor, next_claim = '0-0', 0.0
        while True:
            messages = []
            if time.monotonic() >= next_claim:
                claim_cursor, messages, _ = client.xautoclaim(
                    REDIS_STREAM, CONSUMER_GROUP, CONSUMER_NAME,
                    min_idle_time=CLAIM_IDLE_MS, start_id=claim_cursor, count=10,
                )
                next_claim = time.monotonic() + 1
            if not messages:
                response = client.xreadgroup(
                    CONSUMER_GROUP, CONSUMER_NAME, {REDIS_STREAM: '>'}, count=10, block=1000,
                )
                messages = response[0][1] if response else []
            if not messages and counts.total() != last_reported:
                print(f'Waiting for sessions; processed {counts.total()}: {dict(counts)}', flush=True)
                last_reported = counts.total()
            for message_id, fields in messages:
                outcome = process_message(client, database, pipeline, message_id, fields)
                counts[outcome] += 1
                if counts.total() % 100 == 0:
                    print(f'Processed {counts.total()}: {dict(counts)}', flush=True)
                    last_reported = counts.total()


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('Consumer stopped; unfinished messages remain pending.', flush=True)
    except (RedisError, sqlite3.Error, OSError) as error:
        raise SystemExit(f'Consumer stopped: {error}') from error
