
import sqlite3
import json

from datetime import datetime
from contextlib import closing

from config import Config


# --------------------------------------------------
# DATABASE CONNECTION
# --------------------------------------------------

def get_connection():
    """Create a connection to the SQLite database."""

    Config.DATABASE_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    connection = sqlite3.connect(
        str(Config.DATABASE_PATH)
    )

    connection.row_factory = sqlite3.Row

    return connection


# --------------------------------------------------
# INITIALIZE DATABASE
# --------------------------------------------------

def initialize_database():
    """
    Create the scan history table and safely migrate
    existing databases to support ML, URL expansion,
    and domain intelligence.
    """

    with closing(get_connection()) as connection:

        connection.execute("""
            CREATE TABLE IF NOT EXISTS scan_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                scan_type TEXT NOT NULL,
                input_value TEXT NOT NULL,
                domain TEXT,
                risk_score INTEGER NOT NULL,
                risk_level TEXT NOT NULL,
                reasons TEXT,
                recommendation TEXT,
                scanned_at TEXT NOT NULL
            )
        """)

        existing_columns = {
            row["name"]
            for row in connection.execute(
                "PRAGMA table_info(scan_history)"
            ).fetchall()
        }

        new_columns = {
            "ml_status": "TEXT",
            "ml_prediction": "TEXT",
            "ml_scam_probability": "REAL",
            "ml_legitimate_probability": "REAL",

            "destination_url": "TEXT",
            "redirect_chain": "TEXT",
            "expansion_status": "TEXT",

            # Domain Intelligence
            "domain_intelligence": "TEXT"
        }

        for column_name, column_type in new_columns.items():

            if column_name not in existing_columns:

                connection.execute(
                    f"ALTER TABLE scan_history "
                    f"ADD COLUMN {column_name} {column_type}"
                )

        connection.commit()


# --------------------------------------------------
# SAVE SCAN
# --------------------------------------------------

def save_scan(result, scan_type, input_value):
    """
    Save rule-based, ML, shortened URL and
    Domain Intelligence scan results.
    """

    reasons = result.get("reasons", [])

    if not isinstance(reasons, list):
        reasons = [str(reasons)]

    redirect_chain = result.get("redirect_chain", [])

    if not isinstance(redirect_chain, list):
        redirect_chain = []

    domain_intelligence = result.get("domain_intelligence")

    if isinstance(domain_intelligence, dict):
        domain_intelligence = json.dumps(domain_intelligence)
    else:
        domain_intelligence = None

    with closing(get_connection()) as connection:

        cursor = connection.execute("""
            INSERT INTO scan_history (
                scan_type,
                input_value,
                domain,
                risk_score,
                risk_level,
                reasons,
                recommendation,
                scanned_at,
                ml_status,
                ml_prediction,
                ml_scam_probability,
                ml_legitimate_probability,
                destination_url,
                redirect_chain,
                expansion_status,
                domain_intelligence
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            scan_type,
            input_value,
            result.get("domain", ""),
            int(result.get("risk_score", 0)),
            result.get("risk_level", "Unknown"),
            json.dumps(reasons),
            result.get("recommendation", ""),
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),

            result.get("ml_status"),
            result.get("ml_prediction"),
            result.get("ml_scam_probability"),
            result.get("ml_legitimate_probability"),

            result.get("destination_url", ""),
            json.dumps(redirect_chain),
            result.get("expansion_status", ""),

            domain_intelligence
        ))

        connection.commit()

        return cursor.lastrowid


# --------------------------------------------------
# GET SCAN HISTORY
# --------------------------------------------------

def get_scan_history(limit=100):
    """Retrieve the latest scan records."""

    with closing(get_connection()) as connection:

        records = connection.execute("""
            SELECT *
            FROM scan_history
            ORDER BY id DESC
            LIMIT ?
        """, (limit,)).fetchall()

        return [dict(record) for record in records]


# --------------------------------------------------
# GET SCAN BY ID
# --------------------------------------------------

def get_scan_by_id(scan_id):
    """Retrieve one scan using its ID."""

    with closing(get_connection()) as connection:

        record = connection.execute("""
            SELECT *
            FROM scan_history
            WHERE id = ?
        """, (scan_id,)).fetchone()

        return dict(record) if record else None


# --------------------------------------------------
# TOTAL SCANS
# --------------------------------------------------

def get_total_scans():
    """Return the total number of scans."""

    with closing(get_connection()) as connection:

        result = connection.execute("""
            SELECT COUNT(*) AS total
            FROM scan_history
        """).fetchone()

        return result["total"]


# --------------------------------------------------
# RISK STATISTICS
# --------------------------------------------------

def get_risk_statistics():
    """Return scan counts grouped by risk level."""

    with closing(get_connection()) as connection:

        records = connection.execute("""
            SELECT risk_level, COUNT(*) AS total
            FROM scan_history
            GROUP BY risk_level
        """).fetchall()

        return {
            record["risk_level"]: record["total"]
            for record in records
        }


# --------------------------------------------------
# SCAN CATEGORY STATISTICS
# --------------------------------------------------

def get_scan_type_statistics():
    """Return scan counts grouped by scan category."""

    with closing(get_connection()) as connection:

        records = connection.execute("""
            SELECT scan_type, COUNT(*) AS total
            FROM scan_history
            GROUP BY scan_type
            ORDER BY total DESC
        """).fetchall()

        return {
            record["scan_type"]: record["total"]
            for record in records
        }


# --------------------------------------------------
# DELETE ALL SCANS
# --------------------------------------------------

def delete_all_scans():
    """Delete all scan history records when requested."""

    with closing(get_connection()) as connection:

        connection.execute("DELETE FROM scan_history")

        connection.commit()


# --------------------------------------------------
# DELETE INDIVIDUAL SCAN
# --------------------------------------------------

def delete_scan(scan_id):

    with closing(get_connection()) as connection:

        cursor = connection.execute("""
            DELETE FROM scan_history
            WHERE id = ?
        """, (scan_id,))

        connection.commit()

        return cursor.rowcount > 0


# --------------------------------------------------
# DAILY SCAN TREND
# --------------------------------------------------

def get_daily_scan_trend(days=7):
    """Return daily scan counts for the last specified number of days."""

    with closing(get_connection()) as connection:

        records = connection.execute("""
            SELECT
                date(scanned_at) AS scan_date,
                COUNT(*) AS total
            FROM scan_history
            WHERE date(scanned_at) >= date('now', 'localtime', ?)
              AND date(scanned_at) <= date('now', 'localtime')
            GROUP BY date(scanned_at)
            ORDER BY scan_date ASC
        """, (f"-{days - 1} days",)).fetchall()

        return {
            record["scan_date"]: record["total"]
            for record in records
        }


# --------------------------------------------------
# MONTHLY SCAN TREND
# --------------------------------------------------

def get_monthly_scan_trend(months=6):
    """Return monthly scan counts for the last specified number of months."""

    with closing(get_connection()) as connection:

        records = connection.execute("""
            SELECT
                strftime('%Y-%m', scanned_at) AS scan_month,
                COUNT(*) AS total
            FROM scan_history
            WHERE date(scanned_at) >=
                  date('now', 'localtime', 'start of month', ?)
              AND date(scanned_at) <= date('now', 'localtime')
            GROUP BY strftime('%Y-%m', scanned_at)
            ORDER BY scan_month ASC
        """, (f"-{months - 1} months",)).fetchall()

        return {
            record["scan_month"]: record["total"]
            for record in records
        }


# --------------------------------------------------
# MACHINE LEARNING STATISTICS
# --------------------------------------------------

def get_ml_statistics():
    """Return actual ML prediction statistics from stored scan records."""

    with closing(get_connection()) as connection:

        result = connection.execute("""
            SELECT
                COUNT(*) AS total_message_scans,

                SUM(
                    CASE WHEN ml_status = 'available'
                    THEN 1 ELSE 0 END
                ) AS ml_processed,

                SUM(
                    CASE WHEN ml_status IS NULL
                    OR ml_status != 'available'
                    THEN 1 ELSE 0 END
                ) AS ml_unavailable,

                SUM(
                    CASE WHEN ml_status = 'available'
                    AND LOWER(ml_prediction) = 'scam'
                    THEN 1 ELSE 0 END
                ) AS scam_predictions,

                SUM(
                    CASE WHEN ml_status = 'available'
                    AND LOWER(ml_prediction) = 'legitimate'
                    THEN 1 ELSE 0 END
                ) AS legitimate_predictions

            FROM scan_history
            WHERE scan_type = 'message'
        """).fetchone()

        return {
            "total_message_scans": result["total_message_scans"] or 0,
            "ml_processed": result["ml_processed"] or 0,
            "ml_unavailable": result["ml_unavailable"] or 0,
            "scam_predictions": result["scam_predictions"] or 0,
            "legitimate_predictions": result["legitimate_predictions"] or 0
        }


# --------------------------------------------------
# RULE-BASED VS ML COMPARISON
# --------------------------------------------------

def get_ml_comparison_statistics():
    """
    Compare rule-based risk levels with ML predictions
    for message scans where ML processing was available.

    This does not calculate model accuracy.
    """

    risk_levels = [
        "High",
        "Medium",
        "Low"
    ]

    predictions = [
        "Scam",
        "Legitimate"
    ]

    comparison_matrix = {
        risk: {
            prediction: 0
            for prediction in predictions
        }
        for risk in risk_levels
    }

    with closing(get_connection()) as connection:

        records = connection.execute("""
            SELECT
                LOWER(TRIM(risk_level)) AS risk_level,
                LOWER(TRIM(ml_prediction)) AS ml_prediction,
                COUNT(*) AS total

            FROM scan_history

            WHERE scan_type = 'message'
              AND ml_status = 'available'
              AND LOWER(TRIM(ml_prediction)) IN (
                  'scam',
                  'legitimate'
              )

            GROUP BY
                LOWER(TRIM(risk_level)),
                LOWER(TRIM(ml_prediction))

            ORDER BY risk_level, ml_prediction
        """).fetchall()

        comparison_rows = []

        for record in records:

            risk_value = record["risk_level"]
            prediction_value = record["ml_prediction"]
            count = record["total"]

            if risk_value in ("high", "high risk"):
                risk_label = "High"

            elif risk_value in ("medium", "medium risk"):
                risk_label = "Medium"

            elif risk_value in ("low", "low risk"):
                risk_label = "Low"

            else:
                risk_label = None

            if prediction_value == "scam":
                prediction_label = "Scam"

            elif prediction_value == "legitimate":
                prediction_label = "Legitimate"

            else:
                prediction_label = None

            if risk_label and prediction_label:
                comparison_matrix[risk_label][prediction_label] += count

            comparison_rows.append({
                "risk_level": risk_label or risk_value.title(),
                "ml_prediction": prediction_label or prediction_value.title(),
                "total": count
            })

        processed_result = connection.execute("""
            SELECT COUNT(*) AS total
            FROM scan_history
            WHERE scan_type = 'message'
              AND ml_status = 'available'
              AND LOWER(TRIM(ml_prediction)) IN (
                  'scam',
                  'legitimate'
              )
        """).fetchone()

        total_compared = processed_result["total"] or 0

    return {
        "total_compared": total_compared,
        "risk_levels": risk_levels,
        "predictions": predictions,
        "matrix": comparison_matrix,
        "rows": comparison_rows
    }


# --------------------------------------------------
# DATABASE TESTING
# --------------------------------------------------

if __name__ == "__main__":

    initialize_database()

    with closing(get_connection()) as connection:

        print("\nMESSAGE SCANS:")

        print(connection.execute(
            "SELECT COUNT(*) FROM scan_history WHERE scan_type = ?",
            ("message",)
        ).fetchone()[0])

        print("\nML STATUS:")

        for row in connection.execute("""
            SELECT ml_status, COUNT(*) AS total
            FROM scan_history
            WHERE scan_type = 'message'
            GROUP BY ml_status
        """):
            print(dict(row))

        print("\nML PREDICTIONS:")

        for row in connection.execute("""
            SELECT ml_prediction, COUNT(*) AS total
            FROM scan_history
            WHERE scan_type = 'message'
              AND ml_status = 'available'
            GROUP BY ml_prediction
        """):
            print(dict(row))

        print("\nDATABASE COLUMNS:")

        columns = connection.execute(
            "PRAGMA table_info(scan_history)"
        ).fetchall()

        for column in columns:
            print(column["name"])

    print("\nML STATISTICS:")
    print(get_ml_statistics())

    print("\nRULE-BASED VS ML COMPARISON:")
    print(get_ml_comparison_statistics())
