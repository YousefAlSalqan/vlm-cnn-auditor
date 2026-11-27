CREATE SCHEMA IF NOT EXISTS hvac;

CREATE TABLE IF NOT EXISTS hvac.sessions (
    session_id uuid PRIMARY KEY,
    source jsonb NOT NULL,
    status text NOT NULL CHECK (status IN ('processing', 'complete', 'incomplete')),
    error text
);

CREATE TABLE IF NOT EXISTS hvac.frames (
    session_id uuid NOT NULL REFERENCES hvac.sessions,
    frame_id text NOT NULL,
    source_frame_index integer NOT NULL CHECK (source_frame_index >= 0),
    evidence jsonb NOT NULL,
    yolo_result jsonb NOT NULL,
    sam3_result jsonb NOT NULL,
    comparison_result jsonb NOT NULL,
    PRIMARY KEY (session_id, frame_id),
    UNIQUE (session_id, source_frame_index)
);

CREATE TABLE IF NOT EXISTS hvac.review_events (
    session_id uuid NOT NULL,
    frame_id text NOT NULL,
    revision integer NOT NULL CHECK (revision > 0),
    request_id uuid NOT NULL,
    reviewer text NOT NULL,
    reviewed_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    decision jsonb NOT NULL,
    PRIMARY KEY (session_id, frame_id, revision),
    UNIQUE (session_id, frame_id, request_id),
    FOREIGN KEY (session_id, frame_id) REFERENCES hvac.frames
);

CREATE TABLE IF NOT EXISTS hvac.approved_hvac_frame_annotations (
    session_id uuid NOT NULL,
    frame_id text NOT NULL,
    revision integer NOT NULL,
    reviewer text NOT NULL,
    approved_at timestamptz NOT NULL,
    annotations jsonb NOT NULL CHECK (jsonb_typeof(annotations) = 'array'),
    PRIMARY KEY (session_id, frame_id),
    FOREIGN KEY (session_id, frame_id) REFERENCES hvac.frames,
    FOREIGN KEY (session_id, frame_id, revision) REFERENCES hvac.review_events
);

CREATE TABLE IF NOT EXISTS hvac.yolo_results (
    session_id uuid NOT NULL,
    frame_id text NOT NULL,
    recorded_at timestamptz DEFAULT clock_timestamp(),
    result jsonb NOT NULL,
    PRIMARY KEY (session_id, frame_id),
    FOREIGN KEY (session_id, frame_id) REFERENCES hvac.frames
);

CREATE TABLE IF NOT EXISTS hvac.sam3_results (
    session_id uuid NOT NULL,
    frame_id text NOT NULL,
    recorded_at timestamptz DEFAULT clock_timestamp(),
    result jsonb NOT NULL,
    PRIMARY KEY (session_id, frame_id),
    FOREIGN KEY (session_id, frame_id) REFERENCES hvac.frames
);

CREATE TABLE IF NOT EXISTS hvac.comparison_results (
    session_id uuid NOT NULL,
    frame_id text NOT NULL,
    recorded_at timestamptz DEFAULT clock_timestamp(),
    result jsonb NOT NULL,
    PRIMARY KEY (session_id, frame_id),
    FOREIGN KEY (session_id, frame_id) REFERENCES hvac.frames
);

INSERT INTO hvac.yolo_results (session_id, frame_id, recorded_at, result)
SELECT session_id, frame_id, NULL, yolo_result FROM hvac.frames ON CONFLICT DO NOTHING;

INSERT INTO hvac.sam3_results (session_id, frame_id, recorded_at, result)
SELECT session_id, frame_id, NULL, sam3_result FROM hvac.frames ON CONFLICT DO NOTHING;

INSERT INTO hvac.comparison_results (session_id, frame_id, recorded_at, result)
SELECT session_id, frame_id, NULL, comparison_result FROM hvac.frames ON CONFLICT DO NOTHING;
