"""Validate raw session records before learned preprocessing can hide bad values."""

import math

import pandas as pd

from scripts.features import (
    CATEGORICAL_COLUMNS, NUMERIC_COLUMNS, SENSORS,
    inspect_sensor_payload, sensor_stat_issue,
)


class InvalidSession(ValueError):
    """An expected data error that should reject only the current record."""


def validate_session(session):
    """Return a copy with optional numeric fields present; reuse EDA sensor checks."""
    if not isinstance(session, dict):
        raise InvalidSession('Session payload must be a JSON object.')
    session = dict(session)
    for column in ['session_id', 'event_ts', *CATEGORICAL_COLUMNS]:
        value = session.get(column)
        if not isinstance(value, str) or not value.strip():
            raise InvalidSession(f'{column}: expected a non-empty string.')
    for column in ['sensor_payload', 'granted_permissions']:
        if not isinstance(session.get(column), str):
            raise InvalidSession(f'{column}: expected a string.')

    for column in NUMERIC_COLUMNS:
        value = session.get(column)
        missing = value is None or (isinstance(value, str) and not value.strip())
        if missing and column in ['sensor_consistency', 'battery_level']:
            session[column] = None
            continue
        if missing or isinstance(value, bool) or not isinstance(value, (str, int, float)):
            raise InvalidSession(f'{column}: expected a finite number, got {value!r}.')
        try:
            number = pd.to_numeric(value, errors='raise')
        except (ValueError, TypeError) as error:
            raise InvalidSession(f'{column}: invalid number {value!r}.') from error
        if not math.isfinite(number):
            raise InvalidSession(f'{column}: expected a finite number, got {value!r}.')

    if pd.isna(pd.to_datetime(session['event_ts'], errors='coerce', utc=True)):
        raise InvalidSession('event_ts: invalid timestamp.')
    status, payload = inspect_sensor_payload(session['sensor_payload'])
    if status != 'ok':
        raise InvalidSession(f'sensor_payload: {status}.')
    for sensor in SENSORS:
        if sensor not in payload:
            continue
        stats = payload[sensor]
        if not isinstance(stats, dict):
            raise InvalidSession(f'sensor_payload: {sensor} statistics must be an object.')
        for stat in ['mean', 'var', 'n']:
            issue = sensor_stat_issue(stats.get(stat), stat)
            if issue:
                raise InvalidSession(f'sensor_payload: {sensor}.{stat}: {issue}.')
    return session
