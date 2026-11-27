"""PostgreSQL owns machine evidence and serialized review revisions."""

from pathlib import Path

import psycopg
from psycopg.rows import dict_row
from psycopg.sql import SQL, Identifier
from psycopg.types.json import Jsonb

RESULT_TABLES = ("yolo_results", "sam3_results", "comparison_results")


class Store:
    def __init__(self, dsn):
        self.dsn = dsn

    def connect(self):
        return psycopg.connect(self.dsn, row_factory=dict_row)

    def initialize(self):
        with self.connect() as conn:
            conn.execute(Path(__file__).with_name("schema.sql").read_text(encoding="utf-8"))

    def check(self):
        with self.connect() as conn:
            for table in (
                "sessions",
                "frames",
                "review_events",
                "approved_hvac_frame_annotations",
                *RESULT_TABLES,
            ):
                if not conn.execute(
                    "SELECT to_regclass(%s) AS name", ("hvac." + table,)
                ).fetchone()["name"]:
                    raise RuntimeError(
                        "Run --init-db to initialize or upgrade the dedicated HVAC database."
                    )

    def create_session(self, session, source):
        with self.connect() as conn:
            conn.execute(
                "INSERT INTO hvac.sessions VALUES (%s, %s, 'processing', NULL)",
                (session, Jsonb(source)),
            )

    def finish(self, session, error):
        with self.connect() as conn:
            conn.execute(
                "UPDATE hvac.sessions SET status=%s, error=%s WHERE session_id=%s",
                ("incomplete" if error else "complete", error, session),
            )

    def sessions(self):
        with self.connect() as conn:
            return conn.execute("SELECT * FROM hvac.sessions ORDER BY session_id").fetchall()

    def insert_frame(self, session, frame, index, evidence, yolo, sam, comparison):
        with self.connect() as conn:
            conn.execute(
                "INSERT INTO hvac.frames VALUES (%s, %s, %s, %s, %s, %s, %s)",
                (session, frame, index, *(Jsonb(x) for x in (evidence, yolo, sam, comparison))),
            )
            for table, result in zip(RESULT_TABLES, (yolo, sam, comparison), strict=True):
                conn.execute(
                    SQL("INSERT INTO {} (session_id, frame_id, result) VALUES (%s, %s, %s)").format(
                        Identifier("hvac", table)
                    ),
                    (session, frame, Jsonb(result)),
                )

    def frames(self, session):
        with self.connect() as conn:
            return conn.execute(
                "SELECT frame_id FROM hvac.frames WHERE session_id=%s ORDER BY source_frame_index",
                (session,),
            ).fetchall()

    def frame(self, conn, session, frame, *, lock=False):
        query = "SELECT * FROM hvac.frames WHERE session_id=%s AND frame_id=%s"
        if lock:
            query += " FOR UPDATE"
        row = conn.execute(query, (session, frame)).fetchone()
        if row is None:
            raise ValueError("Frame does not exist in this session.")
        return row

    def latest(self, conn, session, frame):
        return conn.execute(
            """SELECT * FROM hvac.review_events WHERE session_id=%s AND frame_id=%s
               ORDER BY revision DESC LIMIT 1""",
            (session, frame),
        ).fetchone()

    def snapshot(self, session, frame):
        with self.connect() as conn:
            conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
            return (
                self.frame(conn, session, frame),
                self.latest(conn, session, frame),
                self.approved(conn, session, frame),
            )

    def review(self, session, frame, expected, request, reviewer, decision, *, image_hash=None):
        with self.connect() as conn:
            row = self.frame(conn, session, frame, lock=True)
            if image_hash is not None and row["evidence"]["input_sha256"] != image_hash:
                raise ValueError("The frame image changed. Reload it before reviewing.")
            prior = conn.execute(
                """SELECT * FROM hvac.review_events
                   WHERE session_id=%s AND frame_id=%s AND request_id=%s""",
                (session, frame, request),
            ).fetchone()
            if prior:
                if (prior["revision"], prior["reviewer"], prior["decision"]) != (
                    expected + 1,
                    reviewer,
                    decision,
                ):
                    raise ValueError("Review request was already used. Reload this frame.")
                return
            current = self.latest(conn, session, frame)
            revision = current["revision"] if current else 0
            if expected != revision:
                raise ValueError("This frame was reviewed elsewhere. Reload it before editing.")
            key = (session, frame, revision + 1)
            event = conn.execute(
                """INSERT INTO hvac.review_events
                   (session_id, frame_id, revision, request_id, reviewer, decision)
                   VALUES (%s, %s, %s, %s, %s, %s) RETURNING reviewed_at""",
                (*key, request, reviewer, Jsonb(decision)),
            ).fetchone()
            if decision["outcome"] in {"unassessable", "reject_suggestions"}:
                conn.execute(
                    "DELETE FROM hvac.approved_hvac_frame_annotations WHERE session_id=%s AND frame_id=%s",
                    (session, frame),
                )
            else:
                conn.execute(
                    """INSERT INTO hvac.approved_hvac_frame_annotations VALUES (%s, %s, %s, %s, %s, %s)
                       ON CONFLICT (session_id, frame_id) DO UPDATE SET
                       revision=EXCLUDED.revision, reviewer=EXCLUDED.reviewer,
                       approved_at=EXCLUDED.approved_at, annotations=EXCLUDED.annotations""",
                    (*key, reviewer, event["reviewed_at"], Jsonb(decision["annotations"])),
                )

    def approved(self, conn, session, frame):
        return conn.execute(
            """SELECT * FROM hvac.approved_hvac_frame_annotations
               WHERE session_id=%s AND frame_id=%s""",
            (session, frame),
        ).fetchone()


class Research:
    def __init__(self, dsn):
        self.dsn = dsn

    def initialize(self):
        with psycopg.connect(self.dsn) as conn:
            conn.execute(Path(__file__).with_name("research.sql").read_text(encoding="utf-8"))

    def pipe_prompt(self):
        with psycopg.connect(self.dsn, row_factory=dict_row) as conn:
            rows = conn.execute(
                """SELECT source_id, title, url, notes, sam3_phrases
                   FROM research.pipe_insulation ORDER BY source_id"""
            ).fetchall()
        phrases = [phrase for row in rows for phrase in row["sam3_phrases"]]
        if not phrases or any(
            not isinstance(phrase, str) or not phrase.strip() for phrase in phrases
        ):
            raise ValueError("Configure SAM 3 phrases in the pipe-insulation research table.")
        return {"case": "pipe_insulation", "phrases": list(dict.fromkeys(phrases)), "sources": rows}
