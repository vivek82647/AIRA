import sqlite3
import os
import secrets

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "aira.db")

# If DATABASE_URL is set (e.g. Render PostgreSQL add-on), use Postgres.
# Otherwise fall back to local SQLite file — nothing else in app.py changes.
DATABASE_URL = os.environ.get("DATABASE_URL")
USE_POSTGRES = bool(DATABASE_URL)

if USE_POSTGRES:
    import psycopg2
    # Render sometimes gives "postgres://" — psycopg2 needs "postgresql://"
    if DATABASE_URL.startswith("postgres://"):
        DATABASE_URL = DATABASE_URL.replace("postgres://", "postgresql://", 1)


class _PGCursor:
    """Wraps a psycopg2 cursor so existing app.py code (written for sqlite3,
    using '?' placeholders and cur.lastrowid) keeps working unchanged."""

    def __init__(self, real_cursor):
        self._cur = real_cursor
        self.lastrowid = None

    def execute(self, query, params=()):
        import psycopg2.errors

        pg_query = query.replace("?", "%s")
        is_insert = pg_query.strip().upper().startswith("INSERT")
        if is_insert and "RETURNING" not in pg_query.upper():
            pg_query += " RETURNING id"
        try:
            self._cur.execute(pg_query, params)
            if is_insert:
                row = self._cur.fetchone()
                self.lastrowid = row[0] if row else None
        except psycopg2.errors.UndefinedColumn:
            # table has no "id" column -> rollback then retry without RETURNING
            self._cur.connection.rollback()
            self._cur.execute(query.replace("?", "%s"), params)
            self.lastrowid = None
        except Exception:
            # real errors (e.g. UniqueViolation on duplicate roll/email) must
            # propagate so app.py's except blocks can show a friendly message.
            # Roll back so the connection isn't left in "aborted transaction"
            # state for whatever runs next on it.
            self._cur.connection.rollback()
            raise
        return self

    def fetchone(self):
        return self._cur.fetchone()

    def fetchall(self):
        return self._cur.fetchall()

    @property
    def rowcount(self):
        return self._cur.rowcount


class _PGConnection:
    def __init__(self, real_conn):
        self._conn = real_conn

    def cursor(self):
        return _PGCursor(self._conn.cursor())

    def commit(self):
        self._conn.commit()

    def rollback(self):
        self._conn.rollback()

    def close(self):
        self._conn.close()

    def execute(self, query, params=()):
        # used once in sqlite path for PRAGMA; harmless no-op for postgres
        pass


def connect_db():
    if USE_POSTGRES:
        raw = psycopg2.connect(DATABASE_URL)
        return _PGConnection(raw)

    # timeout= makes sqlite retry for up to 30s instead of raising
    # "database is locked" almost immediately when another thread is writing.
    conn = sqlite3.connect(DB_PATH, check_same_thread=False, timeout=30)
    conn.execute("PRAGMA foreign_keys = ON")
    # WAL lets readers run concurrently with a writer, which matters a lot
    # under gunicorn's gthread worker where multiple requests share one process.
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=30000")
    return conn


def init_db():
    """Creates tables if they don't exist + inserts default admin (safe to call every startup)."""
    conn = connect_db()
    cur = conn.cursor()

    if USE_POSTGRES:
        cur.execute("""
            CREATE TABLE IF NOT EXISTS institutions (
                id SERIAL PRIMARY KEY,
                name TEXT,
                email TEXT UNIQUE,
                password TEXT
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id SERIAL PRIMARY KEY,
                name TEXT,
                email TEXT UNIQUE,
                password TEXT,
                role TEXT,
                institution_id INTEGER
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS students (
                id SERIAL PRIMARY KEY,
                name TEXT,
                roll TEXT UNIQUE,
                batch TEXT,
                encoding BYTEA,
                institution_id INTEGER DEFAULT 1
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS attendance (
                id SERIAL PRIMARY KEY,
                name TEXT,
                roll TEXT,
                date TEXT,
                time TEXT,
                confidence REAL,
                institution_id INTEGER DEFAULT 1
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS registration_links (
                id SERIAL PRIMARY KEY,
                token TEXT UNIQUE,
                institution_id INTEGER,
                batch TEXT,
                created_at TEXT,
                expires_at TEXT,
                is_active INTEGER DEFAULT 1
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS cameras (
                id SERIAL PRIMARY KEY,
                institution_id INTEGER,
                room_name TEXT,
                rtsp_url TEXT,
                is_active INTEGER DEFAULT 1,
                created_at TEXT
            )
        """)
        # api_key existing institutions won't have this column yet -> add it
        # safely (IF NOT EXISTS is supported on Postgres 9.6+ / Neon).
        cur.execute("ALTER TABLE institutions ADD COLUMN IF NOT EXISTS api_key TEXT")
        cur.execute("""
            INSERT INTO institutions (id, name, email, password)
            VALUES (1, 'Demo Institute', 'admin@aira.com', '1234')
            ON CONFLICT (id) DO NOTHING
        """)
        # Manually inserting id=1 does NOT advance institutions_id_seq, so the
        # next INSERT INTO institutions (no explicit id) would also try id=1
        # and crash with "duplicate key ... institutions_pkey". Sync it here.
        cur.execute("""
            SELECT setval('institutions_id_seq', COALESCE((SELECT MAX(id) FROM institutions), 1))
        """)
        cur.execute("""
            INSERT INTO users (name, email, password, role, institution_id)
            VALUES ('Admin', 'admin@aira.com', '1234', 'admin', 1)
            ON CONFLICT (email) DO NOTHING
        """)
    else:
        cur.execute("""
            CREATE TABLE IF NOT EXISTS institutions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT,
                email TEXT UNIQUE,
                password TEXT
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT,
                email TEXT UNIQUE,
                password TEXT,
                role TEXT,
                institution_id INTEGER
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS students (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT,
                roll TEXT UNIQUE,
                batch TEXT,
                encoding BLOB,
                institution_id INTEGER DEFAULT 1
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS attendance (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT,
                roll TEXT,
                date TEXT,
                time TEXT,
                confidence REAL,
                institution_id INTEGER DEFAULT 1
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS registration_links (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                token TEXT UNIQUE,
                institution_id INTEGER,
                batch TEXT,
                created_at TEXT,
                expires_at TEXT,
                is_active INTEGER DEFAULT 1
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS cameras (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                institution_id INTEGER,
                room_name TEXT,
                rtsp_url TEXT,
                is_active INTEGER DEFAULT 1,
                created_at TEXT
            )
        """)
        # SQLite has no "ADD COLUMN IF NOT EXISTS" -> check manually.
        cur.execute("PRAGMA table_info(institutions)")
        existing_cols = [row[1] for row in cur.fetchall()]
        if "api_key" not in existing_cols:
            cur.execute("ALTER TABLE institutions ADD COLUMN api_key TEXT")
        cur.execute("INSERT OR IGNORE INTO institutions (id, name, email, password) VALUES (1, 'Demo Institute', 'admin@aira.com', '1234')")
        cur.execute("INSERT OR IGNORE INTO users (name, email, password, role, institution_id) VALUES ('Admin', 'admin@aira.com', '1234', 'admin', 1)")

    # Backfill: any institution without an api_key yet (existing rows from
    # before this column existed, or created some other way) gets one now.
    cur.execute("SELECT id FROM institutions WHERE api_key IS NULL")
    for (row_id,) in cur.fetchall():
        cur.execute(
            "UPDATE institutions SET api_key=? WHERE id=?",
            (secrets.token_urlsafe(24), row_id)
        )

    conn.commit()
    conn.close()


if __name__ == "__main__":
    init_db()
    print("✅ Database initialized (Postgres)" if USE_POSTGRES else f"✅ SQLite database initialized at: {DB_PATH}")
