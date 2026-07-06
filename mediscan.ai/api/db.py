"""
Database utility for MediScan AI — prediction logging
Author: Fiza Rashid | github.com/fizarashid456
"""

import json
import psycopg2

DB_CONFIG = {
    "host": "localhost",
    "database": "mediscan_db",
    "user": "postgres",
    "password": "your_password"
}


def get_connection():
    return psycopg2.connect(**DB_CONFIG)


def setup_db():
    """Create the predictions table if it doesn't exist."""
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id SERIAL PRIMARY KEY,
            filename VARCHAR(255),
            diagnosis VARCHAR(50) NOT NULL,
            confidence FLOAT NOT NULL,
            all_scores JSONB,
            created_at TIMESTAMP DEFAULT NOW()
        );
    """)
    conn.commit()
    cur.close(); conn.close()


def log_prediction(filename: str, diagnosis: str, confidence: float, all_scores: dict):
    """Log a single prediction result to the database."""
    try:
        conn = get_connection()
        cur = conn.cursor()
        cur.execute(
            "INSERT INTO predictions (filename, diagnosis, confidence, all_scores) VALUES (%s, %s, %s, %s)",
            (filename, diagnosis, confidence, json.dumps(all_scores))
        )
        conn.commit()
        cur.close(); conn.close()
    except Exception as e:
        print(f"[DB] Logging error: {e}")


def get_history(limit: int = 20):
    """Return the most recent predictions."""
    try:
        conn = get_connection()
        cur = conn.cursor()
        cur.execute(
            "SELECT filename, diagnosis, confidence, all_scores, created_at "
            "FROM predictions ORDER BY created_at DESC LIMIT %s",
            (limit,)
        )
        rows = cur.fetchall()
        cur.close(); conn.close()
        return [
            {
                "filename": r[0],
                "diagnosis": r[1],
                "confidence": r[2],
                "all_scores": r[3],
                "created_at": r[4].isoformat() if r[4] else None,
            }
            for r in rows
        ]
    except Exception as e:
        print(f"[DB] History fetch error: {e}")
        return []
