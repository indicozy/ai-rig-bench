-- Public read path (tech-design 8.6): exports read only these views.
-- Each view lists its columns explicitly, so private columns (raw_document.content,
-- raw_document.author_handle, machine.origin_key, machine.notes_private) cannot leak through SELECT *.
-- A row is public only when its source is publish_mode 'full' and it has not been rejected.

CREATE VIEW public_source AS
SELECT slug, kind, name, url, licence, publish_mode, attribution
FROM source
WHERE publish_mode = 'full';

CREATE VIEW public_result AS
SELECT
    r.public_id,
    s.slug              AS source_slug,
    r.source_url,
    r.comment_created_at,
    r.discussion_no,
    r.licence,
    r.publish_mode,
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
    st.ngl,
    st.split_mode,
    st.tensor_split,
    st.main_gpu,
    st.kv_type_k,
    st.kv_type_v,
    st.flash_attn,
    st.n_batch,
    st.n_ubatch,
    st.n_threads,
    st.ctx_size,
    st.use_mmap,
    st.device,
    st.extra            AS settings_extra,
    r.test_name,
    r.test_kind,
    r.tokens,
    r.depth,
    r.tps_mean,
    r.tps_stddev,
    r.peak_vram_mb,
    r.power_w,
    r.output_kind,
    r.grammar,
    r.spec_draft_model,
    r.status,
    r.row_weight,
    r.extra
FROM result r
JOIN source s                   ON s.id = r.source_id
JOIN engine_version ev          ON ev.id = r.engine_version_id
JOIN engine e                   ON e.id = ev.engine_id
JOIN settings st                ON st.id = r.settings_id
LEFT JOIN model m               ON m.id = r.model_id
LEFT JOIN model_variant mv      ON mv.id = r.model_variant_id
LEFT JOIN hw_config hc          ON hc.id = r.hw_config_id
WHERE s.publish_mode = 'full'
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
WHERE s.publish_mode = 'full'
  AND q.status = 'published';
