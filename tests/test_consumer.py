"""Check rejection boundaries and output/ACK ordering without a Redis server."""

from contextlib import closing
import csv
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

import numpy as np
from redis.exceptions import ConnectionError

from scripts.consumer import open_database, process_message
from scripts.validation import InvalidSession, validate_session


class ConsumerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source = Path(__file__).resolve().parents[1] / 'stream_sessions.csv'
        with source.open(encoding='utf-8-sig', newline='') as handle:
            cls.session = next(csv.DictReader(handle))

    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / 'results.sqlite3'
        self.database = open_database(self.path)
        self.addCleanup(self.database.close)
        self.client = Mock()
        self.pipeline = Mock()
        self.pipeline.predict_proba.return_value = np.array([[0.7, 0.3]])
        self.fields = {'payload': json.dumps(self.session)}

    def test_missing_is_distinct_from_bad_numeric_or_sensor_data(self):
        session = dict(self.session, battery_level='', sensor_payload='{}')
        self.assertIsNone(validate_session(session)['battery_level'])
        self.assertEqual(session['battery_level'], '')
        for changes in [
            {'handshake_ms': 'N/A'}, {'retry_count': '-'}, {'event_ts': ''},
            {'sensor_payload': '{broken'}, {'battery_level': 'NaN'},
            {'sensor_payload': '{"accel":{"mean":0,"var":-1,"n":2}}'},
        ]:
            with self.subTest(changes=changes), self.assertRaises(InvalidSession):
                validate_session(dict(self.session, **changes))

    def test_bad_record_is_saved_and_acked_without_calling_model(self):
        for number, payload in enumerate(['{broken', '[]', json.dumps(dict(self.session, handshake_ms='N/A'))]):
            outcome = process_message(self.client, self.database, self.pipeline, f'1-{number}', {'payload': payload})
            self.assertEqual(outcome, 'rejected')
        self.pipeline.predict_proba.assert_not_called()
        self.assertEqual(self.client.xack.call_count, 3)
        rows = self.database.execute('SELECT status, risk_score, error FROM results').fetchall()
        self.assertEqual(len(rows), 3)
        self.assertTrue(all(status == 'rejected' and score is None and error for status, score, error in rows))

    def test_commit_precedes_ack_and_redelivery_does_not_duplicate_output(self):
        def disconnect_after_commit(*args):
            with closing(sqlite3.connect(self.path)) as observer:
                self.assertEqual(observer.execute('SELECT COUNT(*) FROM results').fetchone()[0], 1)
            raise ConnectionError('Simulated disconnect after commit, before ACK')

        self.client.xack.side_effect = disconnect_after_commit
        with self.assertRaises(ConnectionError):
            process_message(self.client, self.database, self.pipeline, '1-0', self.fields)
        self.client.xack.side_effect = None
        self.assertEqual(process_message(self.client, self.database, self.pipeline, '1-0', self.fields), 'duplicate')
        self.assertEqual(process_message(self.client, self.database, self.pipeline, '2-0', self.fields), 'duplicate')
        self.assertEqual(self.database.execute('SELECT COUNT(*) FROM results').fetchone()[0], 1)

    def test_storage_failure_does_not_ack(self):
        with closing(sqlite3.connect(f'{self.path.as_uri()}?mode=ro', uri=True)) as readonly:
            with self.assertRaises(sqlite3.OperationalError):
                process_message(self.client, readonly, self.pipeline, '1-0', self.fields)
        self.client.xack.assert_not_called()

    def test_unexpected_model_failure_does_not_ack_or_reject(self):
        self.pipeline.predict_proba.side_effect = RuntimeError('Model failure')
        with self.assertRaises(RuntimeError):
            process_message(self.client, self.database, self.pipeline, '1-0', self.fields)
        self.client.xack.assert_not_called()
        self.assertEqual(self.database.execute('SELECT COUNT(*) FROM results').fetchone()[0], 0)


if __name__ == '__main__':
    unittest.main()
