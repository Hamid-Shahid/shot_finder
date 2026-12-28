CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_trgm;

CREATE TABLE IF NOT EXISTS users (
    id   bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    name text NOT NULL UNIQUE
);

-- Where videos come from: a local folder now, Google Drive later.
CREATE TABLE IF NOT EXISTS sources (
    id         bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    user_id    bigint NOT NULL REFERENCES users ON DELETE CASCADE,
    kind       text NOT NULL,
    location   text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE (user_id, kind, location)
);

CREATE TABLE IF NOT EXISTS videos (
    id           bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    user_id      bigint NOT NULL REFERENCES users ON DELETE CASCADE,
    source_id    bigint NOT NULL REFERENCES sources ON DELETE CASCADE,
    source_key   text NOT NULL,              -- path inside the folder, or a Drive file id later
    filename     text NOT NULL,
    size_bytes   bigint NOT NULL,
    fingerprint  text NOT NULL,
    duration_s   double precision,
    status       text NOT NULL DEFAULT 'waiting'
                 CHECK (status IN ('waiting', 'processing', 'done', 'failed', 'duplicate', 'missing')),
    stage        text,
    progress     real NOT NULL DEFAULT 0,
    error        text,
    -- Which model finished each stage. A changed model in config.yaml redoes only that stage.
    speech_model text,
    text_model   text,
    frames_key   text,
    image_model  text,
    created_at   timestamptz NOT NULL DEFAULT now(),
    indexed_at   timestamptz,
    UNIQUE (source_id, source_key)
);
CREATE INDEX IF NOT EXISTS videos_fingerprint ON videos (user_id, fingerprint);

CREATE TABLE IF NOT EXISTS speech_segments (
    id       bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    video_id bigint NOT NULL REFERENCES videos ON DELETE CASCADE,
    start_s  double precision NOT NULL,
    end_s    double precision NOT NULL,
    text       text NOT NULL,                -- as the speech model wrote it; the AI searches this
    roman      text NOT NULL,                -- what the user reads
    search_key text NOT NULL                 -- roman with spelling differences removed
);
CREATE INDEX IF NOT EXISTS speech_segments_video ON speech_segments (video_id, start_s);
CREATE INDEX IF NOT EXISTS speech_segments_key ON speech_segments USING gin (search_key gin_trgm_ops);

CREATE TABLE IF NOT EXISTS frames (
    id       bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    video_id bigint NOT NULL REFERENCES videos ON DELETE CASCADE,
    start_s  double precision NOT NULL,
    end_s    double precision NOT NULL,      -- how long the picture stays about the same
    thumb    text NOT NULL
);
CREATE INDEX IF NOT EXISTS frames_video ON frames (video_id, start_s);

-- Vectors live apart from the text and pictures, so a search model can be replaced
-- without touching the videos. No fixed size, because each model has its own.
CREATE TABLE IF NOT EXISTS speech_vectors (
    segment_id bigint NOT NULL REFERENCES speech_segments ON DELETE CASCADE,
    model      text NOT NULL,
    -- Hindi script is best for English searches, Roman for Roman Hindi/Urdu searches.
    roman      boolean NOT NULL,
    embedding  vector NOT NULL,
    PRIMARY KEY (segment_id, model, roman)
);

CREATE TABLE IF NOT EXISTS frame_vectors (
    frame_id  bigint NOT NULL REFERENCES frames ON DELETE CASCADE,
    model     text NOT NULL,
    embedding vector NOT NULL,
    PRIMARY KEY (frame_id, model)
);
