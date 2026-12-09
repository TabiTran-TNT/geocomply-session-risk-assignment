"""Export a consistent SQLite snapshot as scored and rejected CSV files."""

import csv
import sqlite3

from scripts.config import EXPORT_DIR, OUTPUT_DB


def main():
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(f'{OUTPUT_DB.as_uri()}?mode=ro', uri=True) as database:
        database.execute('BEGIN')
        for status, filename, columns in [
            ('scored', 'scored_sessions.csv', 'stream, message_id, session_id, risk_score'),
            ('rejected', 'rejected_sessions.csv', 'stream, message_id, session_id, error, raw_payload'),
        ]:
            cursor = database.execute(f'SELECT {columns} FROM results WHERE status = ? ORDER BY rowid', (status,))
            rows = cursor.fetchall()
            path = EXPORT_DIR / filename
            with path.open('w', encoding='utf-8', newline='') as handle:
                writer = csv.writer(handle)
                writer.writerow([column[0] for column in cursor.description])
                writer.writerows(rows)
            print(f'Exported {len(rows)} records to {path}', flush=True)


if __name__ == '__main__':
    main()
