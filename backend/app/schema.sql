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

-- Faces. This is private data about real people, so it all goes when a person is forgotten or
-- the video is removed.
CREATE TABLE IF NOT EXISTS people (
    id         bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    user_id    bigint NOT NULL REFERENCES users ON DELETE CASCADE,
    name       text,                         -- given by the user; empty for "Person 12"
    created_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS people_user ON people (user_id);

-- The user did not want to name this person, in the videos known at that time. In a new video the
-- same person can matter more, so then the app asks again.
CREATE TABLE IF NOT EXISTS people_skipped (
    person_id bigint NOT NULL REFERENCES people ON DELETE CASCADE,
    video_id  bigint NOT NULL REFERENCES videos ON DELETE CASCADE,
    PRIMARY KEY (person_id, video_id)
);

-- The user said that this person is not the other one, who has a name.
CREATE TABLE IF NOT EXISTS people_different (
    person_id bigint NOT NULL REFERENCES people ON DELETE CASCADE,
    other_id  bigint NOT NULL REFERENCES people ON DELETE CASCADE,
    PRIMARY KEY (person_id, other_id)
);

CREATE TABLE IF NOT EXISTS faces (
    id        bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    video_id  bigint NOT NULL REFERENCES videos ON DELETE CASCADE,
    person_id bigint REFERENCES people ON DELETE SET NULL, -- empty when too unclear or seen too little
    group_no  integer,                       -- clear faces of one person in one video share a number
    time_s    double precision NOT NULL,
    box       real[] NOT NULL,               -- left, top, width, height, as parts of the picture
    clear     real NOT NULL,                 -- how sharp the face is
    alike     real,                          -- how much it is like the person, 1 is the same
    file      text NOT NULL,                 -- picture of the person; the face alone is next to it
    model     text NOT NULL,
    embedding vector NOT NULL
);
CREATE INDEX IF NOT EXISTS faces_video ON faces (video_id, time_s);
CREATE INDEX IF NOT EXISTS faces_person ON faces (person_id);

-- What each person looks like in each picture: clothes, glasses, what they hold.
CREATE TABLE IF NOT EXISTS face_looks (
    face_id   bigint NOT NULL REFERENCES faces ON DELETE CASCADE,
    model     text NOT NULL,
    embedding vector NOT NULL,
    PRIMARY KEY (face_id, model)
);

ALTER TABLE videos ADD COLUMN IF NOT EXISTS face_model text;
ALTER TABLE videos ADD COLUMN IF NOT EXISTS look_model text;
-- The version of the file before this one. It is kept until its names are used for the new faces.
ALTER TABLE videos ADD COLUMN IF NOT EXISTS replaces bigint REFERENCES videos ON DELETE SET NULL;
