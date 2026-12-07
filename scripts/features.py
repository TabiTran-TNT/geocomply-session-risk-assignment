"""Shared EDA parsers and session feature extraction; no fitted preprocessing."""

import json
import math
import re

import numpy as np
import pandas as pd


NUMERIC_COLUMNS = [
    'handshake_ms', 'retry_count', 'sensor_consistency', 'session_duration_s',
    'scan_duration_ms', 'visible_network_count', 'battery_level',
    'storage_free_ratio', 'ram_used_ratio', 'process_count', 'step_ratio',
    'noise_a', 'noise_b', 'noise_c',
]
CATEGORICAL_COLUMNS = ['connection_type', 'os_family', 'app_build_channel']
SENSORS = ['accel', 'baro', 'grav', 'gyro', 'light', 'mag', 'prox', 'rot']
PERMISSIONS = [
    'accounts', 'camera', 'contacts', 'loc.coarse', 'loc.fine',
    'net.state', 'phone.state', 'sms', 'storage.read', 'wifi.state',
]

# These patterns and the three parser functions below come from 01_eda.ipynb.
version_pattern = re.compile(r'\bgcapp[ /-]+v?(\d+)\.(\d+)\.(\d+)\b', re.IGNORECASE)
os_pattern = re.compile(r'\bos_[a-z0-9]+\b', re.IGNORECASE)
channel_pattern = re.compile(r'\b(stable|beta|internal)\b', re.IGNORECASE)


def inspect_sensor_payload(value):
    if pd.isna(value):
        return 'missing', None
    try:
        payload = json.loads(value)
    except (TypeError, ValueError):
        return 'invalid_json', None
    if not isinstance(payload, dict):
        return 'not_an_object', None
    return 'ok', payload


def permission_tokens(value):
    if pd.isna(value):
        return []
    return [token.strip().lower() for token in value.split(';') if token.strip()]


def inspect_client_ua(value):
    text = '' if pd.isna(value) else value.strip()
    version = version_pattern.search(text)
    os_match = os_pattern.search(text)
    channel = channel_pattern.search(text)
    return {
        'ua_version': '.'.join(version.groups()) if version else None,
        'ua_os': os_match.group(0).lower() if os_match else None,
        'ua_channel': channel.group(0).lower() if channel else None,
    }


def sensor_stat_issue(value, stat):
    """The same statistic checks used in the EDA sensor audit."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return f'{stat}_missing_or_not_numeric'
    if not math.isfinite(value):
        return f'{stat}_not_finite'
    if stat == 'var' and value < 0:
        return 'negative_variance'
    if stat == 'n' and (value < 0 or value != int(value)):
        return 'invalid_sample_count'
    return None


def extract_features(sessions, include_sensors=True):
    """Return one feature row per input row, preserving its index.

    Sensor absence remains NaN. Invalid sensor payloads/statistics or timestamps
    raise ValueError; the future stream consumer must catch it per record.
    No labels, IDs, learned imputation, encoding, or scaling enter this function.
    """
    features = sessions[NUMERIC_COLUMNS].apply(pd.to_numeric, errors='coerce')
    for column in CATEGORICAL_COLUMNS:
        features[column] = sessions[column].str.strip().str.lower()
    for column in ['sensor_consistency', 'battery_level']:
        features[f'{column}_missing'] = features[column].isna().astype(int)

    # Same UTC parsing and reported-hour conversion as the EDA timestamp cell.
    event_time = pd.to_datetime(sessions['event_ts'], errors='coerce', utc=True)
    reported_hour = pd.to_numeric(sessions['hour_of_day'], errors='coerce')
    if event_time.isna().any():
        raise ValueError('Missing or invalid event_ts.')
    for name, hour in [('event_hour', event_time.dt.hour), ('reported_hour', reported_hour)]:
        features[f'{name}_sin'] = np.sin(2 * np.pi * hour / 24)
        features[f'{name}_cos'] = np.cos(2 * np.pi * hour / 24)
    features['event_weekday'] = event_time.dt.day_of_week.astype(str)

    permission_sets = sessions['granted_permissions'].map(permission_tokens).map(set)
    for permission in PERMISSIONS:
        features[f'permission_{permission}'] = permission_sets.map(
            lambda values: int(permission in values)
        )
    features['permission_count'] = permission_sets.map(len)

    ua_extracted = pd.DataFrame(
        sessions['client_ua'].map(inspect_client_ua).tolist(), index=sessions.index
    )
    for position, part in enumerate(['major', 'minor', 'patch']):
        features[f'version_{part}'] = ua_extracted['ua_version'].map(
            lambda value: value.split('.')[position] if value else None
        )

    if include_sensors:
        # Keep parser failures distinct from valid JSON with an absent sensor.
        inspections = sessions['sensor_payload'].map(inspect_sensor_payload)
        sensor_rows = []
        for row_index, (status, payload) in inspections.items():
            if status != 'ok':
                raise ValueError(f'Invalid sensor_payload at row {row_index}: {status}.')
            sensor_features = {}
            for sensor in SENSORS:
                present = sensor in payload
                sensor_features[f'{sensor}_present'] = int(present)
                stats = payload.get(sensor, {})
                if not isinstance(stats, dict):
                    raise ValueError(f'Invalid {sensor} statistics at row {row_index}.')
                for stat in ['mean', 'var', 'n']:
                    value = stats.get(stat, np.nan)
                    if present and sensor_stat_issue(value, stat):
                        raise ValueError(f'Invalid {sensor}.{stat} at row {row_index}.')
                    sensor_features[f'{sensor}_{stat}'] = float(value)
            sensor_features['sensor_count'] = len(payload)
            sensor_rows.append(sensor_features)
        features = pd.concat(
            [features, pd.DataFrame(sensor_rows, index=sessions.index)], axis=1
        )

    return features
