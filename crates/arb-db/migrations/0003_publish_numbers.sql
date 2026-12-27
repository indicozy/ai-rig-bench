-- arb-db schema v3: publish_mode gains 'numbers' (numbers + settings + source link; raw text never exported).
-- 'full' is retired: any existing 'full' becomes 'numbers'. 'link_only' keeps url + model/hardware, no numeric results.
-- SQLite cannot alter a CHECK constraint, so source and result are rebuilt (SQLite 12-step procedure).
-- Views are dropped before the rebuild and recreated at the end with the new publish semantics.
-- Run by migrate() with foreign_keys OFF (required for the rebuild); migrate() checks foreign_key_check before commit.

DROP VIEW public_quality_score;
DROP VIEW public_result;
DROP VIEW public_source;

CREATE TABLE source_new (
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
    publish_mode    TEXT NOT NULL DEFAULT 'blocked' CHECK (publish_mode IN ('numbers', 'link_only', 'blocked')),
    publish_mode_decided TEXT,          -- decision reference and date, e.g. 'D2, 2026-12-15'
    attribution     TEXT,
    active          INTEGER NOT NULL DEFAULT 1 CHECK (active IN (0, 1))
);

INSERT INTO source_new (id, slug, kind, name, url, licence, terms_url, terms_checked_at, terms_note,
                        publish_mode, publish_mode_decided, attribution, active)
SELECT id, slug, kind, name, url, licence, terms_url, terms_checked_at, terms_note,
       CASE publish_mode WHEN 'full' THEN 'numbers' ELSE publish_mode END, NULL, attribution, active
FROM source;

DROP TABLE source;
ALTER TABLE source_new RENAME TO source;

CREATE TABLE result_new (
    id                  INTEGER PRIMARY KEY,
    public_id           TEXT NOT NULL UNIQUE,
    dedup_key           TEXT NOT NULL UNIQUE,
    source_id           INTEGER NOT NULL REFERENCES source(id),
    raw_document_id     INTEGER NOT NULL REFERENCES raw_document(id),
    comment_occurrence  INTEGER NOT NULL,
    row_sha256          TEXT NOT NULL,
    source_url          TEXT NOT NULL,
    comment_created_at  TEXT NOT NULL,
    fetched_at          TEXT,
    loaded_at           TEXT NOT NULL,
    parser_version      TEXT,
    loader_version      TEXT NOT NULL,
    licence             TEXT,
    publish_mode        TEXT NOT NULL CHECK (publish_mode IN ('numbers', 'link_only', 'blocked')),
    discussion_no       INTEGER,
    model_id            INTEGER REFERENCES model(id),
    model_variant_id    INTEGER REFERENCES model_variant(id),
    model_raw           TEXT,
    params_b            REAL,
    size_gib            REAL,
    engine_version_id   INTEGER NOT NULL REFERENCES engine_version(id),
    settings_id         INTEGER NOT NULL REFERENCES settings(id),
    hw_config_id        INTEGER REFERENCES hw_config(id),
    machine_id          INTEGER REFERENCES machine(id),
    test_name           TEXT NOT NULL,
    test_kind           TEXT NOT NULL CHECK (test_kind IN ('pp', 'tg')),
    tokens              INTEGER NOT NULL,
    depth               INTEGER,
    tps_mean            REAL NOT NULL,
    tps_stddev          REAL,
    peak_vram_mb        REAL,
    power_w             REAL,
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

INSERT INTO result_new (id, public_id, dedup_key, source_id, raw_document_id, comment_occurrence, row_sha256,
    source_url, comment_created_at, fetched_at, loaded_at, parser_version, loader_version, licence, publish_mode,
    discussion_no, model_id, model_variant_id, model_raw, params_b, size_gib, engine_version_id, settings_id,
    hw_config_id, machine_id, test_name, test_kind, tokens, depth, tps_mean, tps_stddev, peak_vram_mb, power_w,
    output_kind, grammar, spec_draft_model, status, row_weight, review_state, extra)
SELECT id, public_id, dedup_key, source_id, raw_document_id, comment_occurrence, row_sha256,
    source_url, comment_created_at, fetched_at, loaded_at, parser_version, loader_version, licence,
    CASE publish_mode WHEN 'full' THEN 'numbers' ELSE publish_mode END,
    discussion_no, model_id, model_variant_id, model_raw, params_b, size_gib, engine_version_id, settings_id,
    hw_config_id, machine_id, test_name, test_kind, tokens, depth, tps_mean, tps_stddev, peak_vram_mb, power_w,
    output_kind, grammar, spec_draft_model, status, row_weight, review_state, extra
FROM result;

DROP TABLE result;
ALTER TABLE result_new RENAME TO result;

CREATE INDEX result_source ON result(source_id);
CREATE INDEX result_engine ON result(engine_version_id);
CREATE INDEX result_model ON result(model_variant_id);

-- Views (recreated; semantics per publish_mode of the source row).
-- numbers: every column. link_only: url, model, hardware and engine only; measurement and settings columns are NULL.
-- blocked: no row at all.

CREATE VIEW public_source AS
SELECT slug, kind, name, url, licence, publish_mode, attribution
FROM source
WHERE publish_mode IN ('numbers', 'link_only');

CREATE VIEW public_result AS
SELECT
    r.public_id,
    s.slug              AS source_slug,
    s.publish_mode      AS publish_mode,
    r.source_url,
    r.comment_created_at,
    r.discussion_no,
    r.licence,
    m.name              AS model_name,
    r.model_raw,
    r.params_b,
    r.size_gib,
    mv.quant_label,
    mv.format           AS model_format,
    e.name              AS engine,
    ev.version          AS engine_version,
    ev.build_hash,
    ev.build_number,
    ev.backend,
    ev.compute_api,
    hc.slug             AS hardware,
    hc.n_accelerators,
    CASE WHEN s.publish_mode = 'numbers' THEN st.ngl END          AS ngl,
    CASE WHEN s.publish_mode = 'numbers' THEN st.split_mode END   AS split_mode,
    CASE WHEN s.publish_mode = 'numbers' THEN st.tensor_split END AS tensor_split,
    CASE WHEN s.publish_mode = 'numbers' THEN st.main_gpu END     AS main_gpu,
    CASE WHEN s.publish_mode = 'numbers' THEN st.kv_type_k END    AS kv_type_k,
    CASE WHEN s.publish_mode = 'numbers' THEN st.kv_type_v END    AS kv_type_v,
    CASE WHEN s.publish_mode = 'numbers' THEN st.flash_attn END   AS flash_attn,
    CASE WHEN s.publish_mode = 'numbers' THEN st.n_batch END      AS n_batch,
    CASE WHEN s.publish_mode = 'numbers' THEN st.n_ubatch END     AS n_ubatch,
    CASE WHEN s.publish_mode = 'numbers' THEN st.n_threads END    AS n_threads,
    CASE WHEN s.publish_mode = 'numbers' THEN st.ctx_size END     AS ctx_size,
    CASE WHEN s.publish_mode = 'numbers' THEN st.use_mmap END     AS use_mmap,
    CASE WHEN s.publish_mode = 'numbers' THEN st.device END       AS device,
    CASE WHEN s.publish_mode = 'numbers' THEN st.extra END        AS settings_extra,
    r.test_name,
    r.test_kind,
    CASE WHEN s.publish_mode = 'numbers' THEN r.tokens END        AS tokens,
    CASE WHEN s.publish_mode = 'numbers' THEN r.depth END         AS depth,
    CASE WHEN s.publish_mode = 'numbers' THEN r.tps_mean END      AS tps_mean,
    CASE WHEN s.publish_mode = 'numbers' THEN r.tps_stddev END    AS tps_stddev,
    CASE WHEN s.publish_mode = 'numbers' THEN r.peak_vram_mb END  AS peak_vram_mb,
    CASE WHEN s.publish_mode = 'numbers' THEN r.power_w END       AS power_w,
    r.output_kind,
    r.grammar,
    r.spec_draft_model,
    r.status,
    CASE WHEN s.publish_mode = 'numbers' THEN r.row_weight END    AS row_weight,
    CASE WHEN s.publish_mode = 'numbers' THEN r.extra END         AS extra
FROM result r
JOIN source s                   ON s.id = r.source_id
JOIN engine_version ev          ON ev.id = r.engine_version_id
JOIN engine e                   ON e.id = ev.engine_id
JOIN settings st                ON st.id = r.settings_id
LEFT JOIN model m               ON m.id = r.model_id
LEFT JOIN model_variant mv      ON mv.id = r.model_variant_id
LEFT JOIN hw_config hc          ON hc.id = r.hw_config_id
WHERE s.publish_mode IN ('numbers', 'link_only')
  AND r.review_state <> 'rejected';

CREATE VIEW public_quality_score AS
SELECT
    q.id,
    s.slug              AS source_slug,
    m.name              AS model_name,
    mv.quant_label,
    q.quant_bucket,
    t.slug              AS task,
    q.benchmark,
    q.metric,
    q.value,
    q.scale_min,
    q.scale_max,
    q.measured_on
FROM quality_score q
JOIN source s                   ON s.id = q.source_id
JOIN model m                    ON m.id = q.model_id
LEFT JOIN model_variant mv      ON mv.id = q.model_variant_id
LEFT JOIN task t                ON t.id = q.task_id
WHERE s.publish_mode = 'numbers'
  AND q.status = 'published';
