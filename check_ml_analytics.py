
from database.db import get_connection
from contextlib import closing

with closing(get_connection()) as connection:

    print("\n========== MESSAGE SCANS ==========")

    total = connection.execute("""
        SELECT COUNT(*)
        FROM scan_history
        WHERE scan_type = 'message'
    """).fetchone()[0]

    print("Total message scans:", total)

    print("\n========== ML STATUS ==========")

    statuses = connection.execute("""
        SELECT ml_status, COUNT(*) AS total
        FROM scan_history
        WHERE scan_type = 'message'
        GROUP BY ml_status
    """).fetchall()

    for row in statuses:
        print(dict(row))

    print("\n========== ML PREDICTIONS ==========")

    predictions = connection.execute("""
        SELECT ml_prediction, COUNT(*) AS total
        FROM scan_history
        WHERE scan_type = 'message'
          AND ml_status = 'available'
        GROUP BY ml_prediction
    """).fetchall()

    for row in predictions:
        print(dict(row))

    print("\n===================================")
