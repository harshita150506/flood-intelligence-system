"""Dual-dialect SQL persistence manager (SQLite zero-config default + MySQL 8 support)."""

from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
import sqlite3
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
from urllib.parse import unquote, urlparse


_SQLITE_STATEMENTS = [
    """
    CREATE TABLE IF NOT EXISTS stations (
        station_id TEXT PRIMARY KEY,
        station_name TEXT NOT NULL,
        basin_name TEXT NOT NULL,
        low_threshold_m REAL NOT NULL DEFAULT 18.0,
        moderate_threshold_m REAL NOT NULL DEFAULT 20.0,
        high_threshold_m REAL NOT NULL DEFAULT 22.0,
        critical_threshold_m REAL NOT NULL DEFAULT 25.0,
        created_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS telemetry_readings (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        station_id TEXT NOT NULL,
        recorded_at TEXT NOT NULL,
        water_level_m REAL NOT NULL,
        source TEXT NOT NULL DEFAULT 'cwc_historical',
        UNIQUE (station_id, recorded_at),
        FOREIGN KEY (station_id) REFERENCES stations(station_id) ON DELETE CASCADE
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_telemetry_station_time
    ON telemetry_readings (station_id, recorded_at)
    """,
    """
    CREATE TABLE IF NOT EXISTS prediction_audit_logs (
        id TEXT PRIMARY KEY,
        station_id TEXT NOT NULL,
        mode TEXT NOT NULL,
        scenario_id TEXT,
        reference_timestamp TEXT NOT NULL,
        current_water_level REAL NOT NULL,
        predicted_water_level_1h REAL NOT NULL,
        predicted_water_level_3h REAL NOT NULL,
        expected_change_1h REAL NOT NULL,
        expected_change_3h REAL NOT NULL,
        water_level_trend TEXT NOT NULL,
        flood_risk_level TEXT NOT NULL,
        inference_ms REAL NOT NULL,
        created_at TEXT NOT NULL,
        FOREIGN KEY (station_id) REFERENCES stations(station_id) ON DELETE CASCADE
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_audit_station_created
    ON prediction_audit_logs (station_id, created_at)
    """,
    """
    CREATE TABLE IF NOT EXISTS flood_alerts (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        prediction_id TEXT NOT NULL,
        station_id TEXT NOT NULL,
        risk_level TEXT NOT NULL,
        alert_status TEXT NOT NULL,
        peak_projected_level REAL NOT NULL,
        acknowledged INTEGER NOT NULL DEFAULT 0,
        acknowledged_at TEXT,
        created_at TEXT NOT NULL,
        FOREIGN KEY (prediction_id) REFERENCES prediction_audit_logs(id) ON DELETE CASCADE,
        FOREIGN KEY (station_id) REFERENCES stations(station_id) ON DELETE CASCADE
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_alerts_station_ack
    ON flood_alerts (station_id, acknowledged, created_at)
    """,
]


class DatabaseManager:
    """Manages connections, schema setup, telemetry time-window queries, audit logs, and alerts."""

    def __init__(self, database_url: str) -> None:
        self.database_url = database_url
        if database_url.startswith("mysql://") or database_url.startswith("mysql+pymysql://"):
            self.dialect = "mysql"
            self.sqlite_path: Optional[Path] = None
        elif database_url.startswith("sqlite:///"):
            self.dialect = "sqlite"
            raw_path = database_url[len("sqlite:///") :]
            self.sqlite_path = Path(raw_path)
        else:
            raise ValueError(f"Unsupported DATABASE_URL scheme: {database_url}")

    def _connect(self):
        if self.dialect == "sqlite":
            assert self.sqlite_path is not None
            self.sqlite_path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(str(self.sqlite_path), check_same_thread=False)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON")
            conn.execute("PRAGMA journal_mode = WAL")
            return conn

        try:
            import pymysql
            import pymysql.cursors
        except ImportError as exc:
            raise RuntimeError(
                "MySQL DATABASE_URL configured, but 'pymysql' is not installed. Run: pip install pymysql"
            ) from exc

        parsed = urlparse(self.database_url.replace("mysql+pymysql://", "mysql://", 1))
        return pymysql.connect(
            host=parsed.hostname or "localhost",
            port=parsed.port or 3306,
            user=unquote(parsed.username or "root"),
            password=unquote(parsed.password or ""),
            database=(parsed.path or "/flood_intelligence").lstrip("/"),
            charset="utf8mb4",
            cursorclass=pymysql.cursors.DictCursor,
            autocommit=False,
        )

    @contextmanager
    def transaction(self):
        conn = self._connect()
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _sql(self, query: str) -> str:
        return query.replace("?", "%s") if self.dialect == "mysql" else query

    def init_schema(self) -> None:
        if self.dialect == "sqlite":
            with self.transaction() as conn:
                for stmt in _SQLITE_STATEMENTS:
                    conn.execute(stmt)
        else:
            schema_file = Path(__file__).resolve().parent / "schema_mysql.sql"
            raw_sql = schema_file.read_text(encoding="utf-8")
            statements = [
                s.strip()
                for s in raw_sql.split(";")
                if s.strip() and not s.strip().startswith("--")
            ]
            with self.transaction() as conn:
                with conn.cursor() as cur:
                    for stmt in statements:
                        cur.execute(stmt)

    def ensure_station(
        self,
        station_id: str,
        station_name: str,
        basin_name: str,
        low: float,
        moderate: float,
        high: float,
        critical: float,
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        insert_kw = "INSERT OR IGNORE" if self.dialect == "sqlite" else "INSERT IGNORE"
        sql = self._sql(
            f"""
            {insert_kw} INTO stations (
                station_id, station_name, basin_name,
                low_threshold_m, moderate_threshold_m, high_threshold_m, critical_threshold_m, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """
        )
        with self.transaction() as conn:
            cur = conn.cursor()
            cur.execute(sql, (station_id, station_name, basin_name, low, moderate, high, critical, now))

    def count_telemetry(self, station_id: str) -> int:
        sql = self._sql("SELECT COUNT(*) AS cnt FROM telemetry_readings WHERE station_id = ?")
        with self.transaction() as conn:
            cur = conn.cursor()
            cur.execute(sql, (station_id,))
            row = cur.fetchone()
            return int(row["cnt"] if isinstance(row, dict) or hasattr(row, "keys") else row[0])

    def seed_telemetry_if_empty(self, station_id: str, rows: Iterable[Tuple[str, float]]) -> int:
        if self.count_telemetry(station_id) > 0:
            return 0
        insert_kw = "INSERT OR IGNORE" if self.dialect == "sqlite" else "INSERT IGNORE"
        sql = self._sql(
            f"{insert_kw} INTO telemetry_readings (station_id, recorded_at, water_level_m, source) VALUES (?, ?, ?, 'cwc_historical')"
        )
        payload = [(station_id, ts, float(val)) for ts, val in rows]
        with self.transaction() as conn:
            cur = conn.cursor()
            cur.executemany(sql, payload)
        return len(payload)

    def insert_telemetry_reading(
        self,
        station_id: str,
        recorded_at: str,
        water_level_m: float,
        source: str = "live_sensor",
    ) -> bool:
        """Insert a telemetry reading idempotently; returns False if timestamp already existed."""
        insert_kw = "INSERT OR IGNORE" if self.dialect == "sqlite" else "INSERT IGNORE"
        sql = self._sql(
            f"{insert_kw} INTO telemetry_readings (station_id, recorded_at, water_level_m, source) VALUES (?, ?, ?, ?)"
        )
        with self.transaction() as conn:
            cur = conn.cursor()
            cur.execute(sql, (station_id, recorded_at, float(water_level_m), source))
            return cur.rowcount > 0

    def get_recent_telemetry(self, station_id: str, limit: int = 25) -> List[Dict[str, Any]]:
        """Fetch the latest ``limit`` readings ordered oldest -> newest using composite index."""
        sql = self._sql(
            """
            SELECT station_id, recorded_at, water_level_m, source
            FROM telemetry_readings
            WHERE station_id = ?
            ORDER BY recorded_at DESC
            LIMIT ?
            """
        )
        with self.transaction() as conn:
            cur = conn.cursor()
            cur.execute(sql, (station_id, int(limit)))
            rows = [dict(r) for r in cur.fetchall()]
        rows.reverse()
        return rows

    def get_latest_recorded_at(self, station_id: str) -> Optional[str]:
        sql = self._sql(
            "SELECT recorded_at FROM telemetry_readings WHERE station_id = ? ORDER BY recorded_at DESC LIMIT 1"
        )
        with self.transaction() as conn:
            cur = conn.cursor()
            cur.execute(sql, (station_id,))
            row = cur.fetchone()
            return dict(row)["recorded_at"] if row else None

    def list_stations(self) -> List[Dict[str, Any]]:
        sql = """
            SELECT s.*,
                   (SELECT COUNT(*) FROM telemetry_readings t WHERE t.station_id = s.station_id) AS reading_count
            FROM stations s
            ORDER BY s.station_id
        """
        with self.transaction() as conn:
            cur = conn.cursor()
            cur.execute(sql)
            return [dict(r) for r in cur.fetchall()]

    def insert_audit_and_alert(
        self,
        audit_entry: Dict[str, Any],
        alert_entry: Optional[Dict[str, Any]] = None,
    ) -> Optional[int]:
        """Atomically persist prediction audit record and optional high/critical flood alert."""
        audit_sql = self._sql(
            """
            INSERT INTO prediction_audit_logs (
                id, station_id, mode, scenario_id, reference_timestamp,
                current_water_level, predicted_water_level_1h, predicted_water_level_3h,
                expected_change_1h, expected_change_3h, water_level_trend,
                flood_risk_level, inference_ms, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """
        )
        alert_sql = self._sql(
            """
            INSERT INTO flood_alerts (
                prediction_id, station_id, risk_level, alert_status,
                peak_projected_level, acknowledged, created_at
            ) VALUES (?, ?, ?, ?, ?, 0, ?)
            """
        )
        with self.transaction() as conn:
            cur = conn.cursor()
            cur.execute(
                audit_sql,
                (
                    audit_entry["id"],
                    audit_entry["station_id"],
                    audit_entry["mode"],
                    audit_entry.get("scenario_id"),
                    audit_entry["reference_timestamp"],
                    audit_entry["current_water_level"],
                    audit_entry["predicted_water_level_1h"],
                    audit_entry["predicted_water_level_3h"],
                    audit_entry["expected_change_1h"],
                    audit_entry["expected_change_3h"],
                    audit_entry["water_level_trend"],
                    audit_entry["flood_risk_level"],
                    audit_entry["inference_ms"],
                    audit_entry["executed_at"],
                ),
            )
            if alert_entry is not None:
                cur.execute(
                    alert_sql,
                    (
                        audit_entry["id"],
                        audit_entry["station_id"],
                        alert_entry["risk_level"],
                        alert_entry["alert_status"],
                        alert_entry["peak_projected_level"],
                        audit_entry["executed_at"],
                    ),
                )
                return int(cur.lastrowid)
        return None

    def get_audit_logs(self, limit: int = 50) -> List[Dict[str, Any]]:
        sql = self._sql(
            """
            SELECT id, station_id, mode, scenario_id, reference_timestamp,
                   current_water_level, predicted_water_level_1h, predicted_water_level_3h,
                   expected_change_1h, expected_change_3h, water_level_trend,
                   flood_risk_level, inference_ms, created_at AS executed_at
            FROM prediction_audit_logs
            ORDER BY created_at DESC
            LIMIT ?
            """
        )
        with self.transaction() as conn:
            cur = conn.cursor()
            cur.execute(sql, (int(limit),))
            return [dict(r) for r in cur.fetchall()]

    def list_alerts(self, limit: int = 30) -> List[Dict[str, Any]]:
        sql = self._sql(
            """
            SELECT id, prediction_id, station_id, risk_level, alert_status,
                   peak_projected_level, acknowledged, acknowledged_at, created_at
            FROM flood_alerts
            ORDER BY acknowledged ASC, created_at DESC
            LIMIT ?
            """
        )
        with self.transaction() as conn:
            cur = conn.cursor()
            cur.execute(sql, (int(limit),))
            rows = [dict(r) for r in cur.fetchall()]
            for row in rows:
                row["acknowledged"] = bool(row["acknowledged"])
            return rows

    def acknowledge_alert(self, alert_id: int) -> Optional[Dict[str, Any]]:
        now = datetime.now(timezone.utc).isoformat()
        update_sql = self._sql(
            "UPDATE flood_alerts SET acknowledged = 1, acknowledged_at = ? WHERE id = ?"
        )
        select_sql = self._sql(
            "SELECT id, prediction_id, station_id, risk_level, alert_status, peak_projected_level, acknowledged, acknowledged_at, created_at FROM flood_alerts WHERE id = ?"
        )
        with self.transaction() as conn:
            cur = conn.cursor()
            cur.execute(update_sql, (now, int(alert_id)))
            if cur.rowcount == 0:
                return None
            cur.execute(select_sql, (int(alert_id),))
            row = cur.fetchone()
            if not row:
                return None
            data = dict(row)
            data["acknowledged"] = bool(data["acknowledged"])
            return data

    def summary_counts(self) -> Dict[str, Any]:
        with self.transaction() as conn:
            cur = conn.cursor()
            cur.execute("SELECT COUNT(*) AS cnt FROM telemetry_readings")
            t_row = cur.fetchone()
            cur.execute("SELECT COUNT(*) AS cnt FROM prediction_audit_logs")
            a_row = cur.fetchone()
            cur.execute("SELECT COUNT(*) AS cnt FROM flood_alerts WHERE acknowledged = 0")
            al_row = cur.fetchone()

        def _val(r) -> int:
            return int(r["cnt"] if isinstance(r, dict) or hasattr(r, "keys") else r[0])

        return {
            "database_dialect": self.dialect,
            "database_connected": True,
            "telemetry_rows": _val(t_row),
            "audit_log_rows": _val(a_row),
            "active_alerts": _val(al_row),
        }
