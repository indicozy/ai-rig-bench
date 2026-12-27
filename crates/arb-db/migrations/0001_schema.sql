-- arb-db schema v1. Source of truth: ai-perf-db/tech-design.md section 8.2 (subset; tables not listed here come later).
-- Conventions: integer primary keys inside; public_id on exposed rows; timestamps are UTC ISO strings.
-- Missing values stay NULL. A default is never written in place of a missing value.
-- Private columns (never exported): raw_document.author_handle, raw_document.content.

CREATE TABLE source (
    id              INTEGER PRIMARY KEY,
    slug            TEXT NOT NULL UNIQUE,
    kind            TEXT NOT NULL CHECK (kind IN ('github_discussion', 'github_issue', 'repo_table', 'hf_dataset',
                                                  'openbenchmarking', 'localscore', 'reviewer_table',
                                                  'contribution', 'owner_run')),
    name            TEXT NOT NULL,
    url             TEXT,
    licence         TEXT,
    terms_url       TEXT,
    terms_checked_at TEXT,
    terms_note      TEXT,
    publish_mode    TEXT NOT NULL DEFAULT 'blocked' CHECK (publish_mode IN ('full', 'link_only', 'blocked')),
    attribution     TEXT,
    active          INTEGER NOT NULL DEFAULT 1 CHECK (active IN (0, 1))
);

CREATE TABLE raw_document (
    id              INTEGER PRIMARY KEY,
    source_id       INTEGER NOT NULL REFERENCES source(id),
    external_id     TEXT NOT NULL,
    url             TEXT,
    author_handle   TEXT,               -- PRIVATE
    created_at_src  TEXT,
    edited_at_src   TEXT,
    fetched_at      TEXT,
    content_sha256  TEXT,
    content         TEXT,               -- PRIVATE: body text, never exported
    content_type    TEXT,
    status          TEXT NOT NULL DEFAULT 'current' CHECK (status IN ('current', 'superseded', 'deleted_at_source')),
    UNIQUE (source_id, external_id)
);

CREATE TABLE task (
    id              INTEGER PRIMARY KEY,
    slug            TEXT NOT NULL UNIQUE,
    modality        TEXT NOT NULL,
    output_kind     TEXT,
    name            TEXT NOT NULL,
    description     TEXT
);

CREATE TABLE engine (
    id              INTEGER PRIMARY KEY,
    name            TEXT NOT NULL UNIQUE
);

CREATE TABLE engine_version (
    id              INTEGER PRIMARY KEY,
    dedup_key       TEXT NOT NULL UNIQUE,
    engine_id       INTEGER NOT NULL REFERENCES engine(id),
    version         TEXT,
    build_hash      TEXT,
    build_number    INTEGER,
    backend         TEXT,               -- raw string as published, e.g. 'CUDA,Vulkan'
    compute_api     TEXT CHECK (compute_api IS NULL OR compute_api IN ('cuda', 'vulkan', 'rocm', 'metal', 'sycl', 'cpu', 'other'))
);

CREATE TABLE model (
    id              INTEGER PRIMARY KEY,
    dedup_key       TEXT NOT NULL UNIQUE,
    name            TEXT NOT NULL,
    params_b        REAL
);

CREATE TABLE model_variant (
    id              INTEGER PRIMARY KEY,
    dedup_key       TEXT NOT NULL UNIQUE,
    model_id        INTEGER NOT NULL REFERENCES model(id),
    format          TEXT CHECK (format IS NULL OR format IN ('gguf', 'safetensors', 'mlx', 'exl2', 'onnx', 'other')),
    quant_label     TEXT,
    size_gib        REAL                -- as stated by the source, not a byte count
);

CREATE TABLE settings (
    id              INTEGER PRIMARY KEY,
    dedup_key       TEXT NOT NULL UNIQUE,
    ngl             INTEGER,
    split_mode      TEXT CHECK (split_mode IS NULL OR split_mode IN ('none', 'layer', 'row', 'tensor')),
    tensor_split    TEXT,
    main_gpu        INTEGER,
    kv_type_k       TEXT,
    kv_type_v       TEXT,
    flash_attn      INTEGER CHECK (flash_attn IS NULL OR flash_attn IN (0, 1)),
    n_batch         INTEGER,
    n_ubatch        INTEGER,
    n_threads       INTEGER,
    ctx_size        INTEGER,
    use_mmap        INTEGER CHECK (use_mmap IS NULL OR use_mmap IN (0, 1)),
    device          TEXT,
    extra           TEXT NOT NULL DEFAULT '{}' CHECK (json_valid(extra))
);

CREATE TABLE hw_config (
    id                      INTEGER PRIMARY KEY,
    slug                    TEXT NOT NULL UNIQUE,
    signature               TEXT NOT NULL,
    primary_accelerator_id  INTEGER,    -- accelerator catalog not yet loaded; always NULL for now
    total_vram_gb           REAL,
    n_accelerators          INTEGER NOT NULL
);

CREATE TABLE hw_config_item (
    id              INTEGER PRIMARY KEY,
    hw_config_id    INTEGER NOT NULL REFERENCES hw_config(id),
    raw_name        TEXT NOT NULL,
    accelerator_id  INTEGER,            -- NULL until matched to a catalog entry
    count           INTEGER NOT NULL DEFAULT 1,
    UNIQUE (hw_config_id, raw_name)
);

CREATE TABLE machine (
    id              INTEGER PRIMARY KEY,
    public_id       TEXT NOT NULL UNIQUE,
    origin_key      TEXT,               -- PRIVATE
    cpu_name        TEXT,
    ram_gb          REAL,
    ram_type        TEXT,
    ram_speed_mhz   INTEGER,
    ram_channels    INTEGER,
    os_family       TEXT,
    os_detail       TEXT,
    driver_version  TEXT,
    form            TEXT CHECK (form IS NULL OR form IN ('desktop', 'laptop', 'cloud', 'vm', 'sbc', 'unknown')),
    notes_private   TEXT                -- PRIVATE
);

CREATE TABLE result (
    id                  INTEGER PRIMARY KEY,
    public_id           TEXT NOT NULL UNIQUE,
    dedup_key           TEXT NOT NULL UNIQUE,      -- sha256(source, comment, occurrence, row line)
    -- provenance
    source_id           INTEGER NOT NULL REFERENCES source(id),
    raw_document_id     INTEGER NOT NULL REFERENCES raw_document(id),
    comment_occurrence  INTEGER NOT NULL,          -- n-th row of this comment in the input file
    row_sha256          TEXT NOT NULL,
    source_url          TEXT NOT NULL,
    comment_created_at  TEXT NOT NULL,
    fetched_at          TEXT,                      -- NULL: the parsed file carries no fetch time
    loaded_at           TEXT NOT NULL,
    parser_version      TEXT,                      -- NULL: the parsed file carries no parser version
    loader_version      TEXT NOT NULL,
    licence             TEXT,
    publish_mode        TEXT NOT NULL CHECK (publish_mode IN ('full', 'link_only', 'blocked')),
    discussion_no       INTEGER,
    -- what ran
    model_id            INTEGER REFERENCES model(id),
    model_variant_id    INTEGER REFERENCES model_variant(id),
    model_raw           TEXT,
    params_b            REAL,
    size_gib            REAL,
    engine_version_id   INTEGER NOT NULL REFERENCES engine_version(id),
    settings_id         INTEGER NOT NULL REFERENCES settings(id),
    hw_config_id        INTEGER REFERENCES hw_config(id),  -- NULL when hardware mentions are not exactly one
    machine_id          INTEGER REFERENCES machine(id),
    -- the measurement (one number per row)
    test_name           TEXT NOT NULL,
    test_kind           TEXT NOT NULL CHECK (test_kind IN ('pp', 'tg')),
    tokens              INTEGER NOT NULL,
    depth               INTEGER,
    tps_mean            REAL NOT NULL,
    tps_stddev          REAL,
    peak_vram_mb        REAL,
    power_w             REAL,
    -- D10/D11 fields
    output_kind         TEXT NOT NULL DEFAULT 'unknown'
                        CHECK (output_kind IN ('prose', 'json', 'code', 'tool_call', 'other', 'unknown')),
    grammar             INTEGER CHECK (grammar IS NULL OR grammar IN (0, 1)),
    spec_draft_model    TEXT,
    status              TEXT NOT NULL DEFAULT 'ok' CHECK (status IN ('ok', 'oom', 'crash')),
    row_weight          REAL CHECK (row_weight IS NULL OR (row_weight >= 0 AND row_weight <= 1)),
    review_state        TEXT NOT NULL DEFAULT 'unreviewed'
                        CHECK (review_state IN ('unreviewed', 'accepted', 'edited', 'rejected')),
    extra               TEXT NOT NULL DEFAULT '{}' CHECK (json_valid(extra))
);

CREATE INDEX result_source ON result(source_id);
CREATE INDEX result_engine ON result(engine_version_id);
CREATE INDEX result_model ON result(model_variant_id);

CREATE TABLE result_gpu (
    id              INTEGER PRIMARY KEY,
    result_id       INTEGER NOT NULL REFERENCES result(id),
    gpu_index       INTEGER NOT NULL,
    accelerator_id  INTEGER,
    raw_name        TEXT,
    pcie_gen        INTEGER,
    pcie_width      INTEGER,
    power_limit_w   REAL,
    layers_assigned INTEGER,
    vram_used_mb    REAL,
    is_egpu         INTEGER CHECK (is_egpu IS NULL OR is_egpu IN (0, 1)),
    UNIQUE (result_id, gpu_index)
);

CREATE TABLE quality_score (
    id                  INTEGER PRIMARY KEY,
    model_id            INTEGER NOT NULL REFERENCES model(id),
    model_variant_id    INTEGER REFERENCES model_variant(id),
    quant_bucket        TEXT,
    task_id             INTEGER REFERENCES task(id),
    benchmark           TEXT NOT NULL,
    metric              TEXT NOT NULL,
    value               REAL NOT NULL,
    scale_min           REAL,
    scale_max           REAL,
    source_id           INTEGER NOT NULL REFERENCES source(id),
    raw_document_id     INTEGER REFERENCES raw_document(id),
    measured_on         TEXT,
    status              TEXT NOT NULL DEFAULT 'draft' CHECK (status IN ('draft', 'review', 'published', 'rejected'))
);
