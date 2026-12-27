# arb.sqlite stats

## Rows per table

| table | rows |
|---|---:|
| source | 1 |
| raw_document | 805 |
| result | 6868 |
| engine | 1 |
| engine_version | 629 |
| model | 129 |
| model_variant | 168 |
| settings | 311 |
| hw_config | 119 |
| hw_config_item | 119 |
| machine | 0 |
| result_gpu | 0 |
| task | 0 |
| quality_score | 0 |

## Unresolved

- results with hardware mentions != 1 (hw_config NULL): 3933
- hardware items not matched to an accelerator catalog entry: 119

## Rows per backend (raw engine_version.backend)

| backend | rows |
|---|---:|
| CUDA | 2141 |
| Vulkan | 1867 |
| ROCm | 711 |
| SYCL | 458 |
| Metal | 374 |
| RPC,Vulkan | 272 |
| CUDA,Vulkan | 154 |
| (null) | 135 |
| Vulkan,BLAS | 129 |
| CUDA,RPC | 100 |
| ROCm,RPC | 93 |
| CPU | 84 |
| MTL,BLAS | 76 |
| ROCm,Vulkan | 64 |
| Vulkan,RPC | 54 |
| Metal,BLAS | 46 |
| SYCL,BLAS | 32 |
| BLAS,MTL | 10 |
| OPENVINO | 10 |
| OpenCL | 10 |
| RPC | 10 |
| Vulkan,ZenDNN | 8 |
| **Vulkan** | 4 |
| BLAS | 4 |
| CUDA,BLAS | 4 |
| ROCm,Vulkan,BLAS | 4 |
| RPC,SYCL | 4 |
| **ROCm** | 2 |
| **SYCL** | 2 |
| CPU? | 2 |
| ROCm,BLAS,RPC | 2 |
| Vulkan,BLAS,RPC | 2 |

## Public export (data/export/)

Written by `arb-pipeline export` from the `public_*` views (schema v3). Publish mode of `llamacpp-discussions`: `numbers`
(licence "GitHub ToS D.3: numbers + link; text not republished", decided "D2, 2026-12-15").

| view | rows |
|---|---:|
| public_source | 1 |
| public_result | 6868 |
| public_quality_score | 0 |

Publish modes: `numbers` exports every column of the result (measurements, settings, source link); `link_only` exports
url, model, engine and hardware with measurement and settings columns NULL; `blocked` exports nothing.

## Export safety

- The export reads only the `public_*` views. Private columns (raw_document.content, raw_document.author_handle,
  machine.origin_key, machine.notes_private) are not in any view, and the export refuses any column whose name
  contains body, author, content, origin_key or notes_private.
- CSV formula injection: a text cell that starts with `=`, `+`, `-`, `@`, tab or CR gets a leading single quote
  before RFC 4180 quoting, so spreadsheets show it as text. Numbers are not affected. JSONL values are unchanged.
- Tests: crates/arb-db/tests/arb_db.rs (sentinel text in raw_document, no private column names, link_only nulls,
  blocked exports nothing) and the unit test in crates/arb-db/src/export.rs (`=HYPERLINK("x")`, `-cmd`).
