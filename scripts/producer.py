"""Replay raw CSV sessions into a Redis Stream, one record per message."""

import csv
import json
import time

from redis import Redis
from redis.exceptions import RedisError

from scripts.config import REDIS_STREAM, REDIS_URL, REPLAY_RATE, STREAM_CSV


def main():
    published = 0
    try:
        with Redis.from_url(
            REDIS_URL,
            socket_connect_timeout=5, socket_timeout=5,
        ) as client:
            client.ping()
            with STREAM_CSV.open(encoding='utf-8-sig', newline='') as handle:
                started = time.monotonic()
                for session in csv.DictReader(handle):
                    if published and REPLAY_RATE > 0:
                        next_send = started + published / REPLAY_RATE
                        time.sleep(max(0.0, next_send - time.monotonic()))
                    # Preserve malformed telemetry for the worker to handle.
                    client.xadd(REDIS_STREAM, {'payload': json.dumps(session, ensure_ascii=False)})
                    published += 1
                    if published % 100 == 0:
                        print(f'Published {published} sessions to {REDIS_STREAM}', flush=True)
    except (RedisError, OSError) as error:
        raise SystemExit(f'Producer stopped: {error}') from error
    elapsed = time.monotonic() - started
    print(f'Finished: published {published} sessions to {REDIS_STREAM} in {elapsed:.1f}s', flush=True)


if __name__ == '__main__':
    main()
