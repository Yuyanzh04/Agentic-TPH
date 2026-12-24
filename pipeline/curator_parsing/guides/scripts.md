# Python and script guide

When `run_shell` is available, use it as the direct Python and command-line
entry point. `inspect_environment` reports installed libraries, the writable
article workspace/output root, and exact supplied `source_path` values. Open
those original files directly from Python; original mounts are read-only. Write
scripts, extracted JSON, PNG renders, and logs inside the workspace. No separate
script registration call is required. `read_workspace` reads text results from
any regular file inside the current run output root.

For a PDF image, use PyMuPDF on the supplied path and save only the needed
rendered page/crop to the workspace. Pass that image path and the original
`source_path` plus page to `read_image`; the host creates provenance internally.
For a large record batch, save a JSON array or `{"records": [...],
"evidence_ids": [...]}` and call `record_facts(records_path="records.json")`.
The same source/evidence validation used for inline records still applies.

Use libraries reported by `inspect_environment`; do not install packages. Do not
edit parser code, save over an original, recalculate formulas, infer labels, or
silently filter rows. Generated output is not original source evidence unless a
native read tool attaches the supplied source locator.

When `run_shell` is unavailable but the restricted `write_code`/`run_code`
Python tools are exposed, they are a fallback for calculations and table
transforms. Their helper functions include `article_file`, `iter_table_rows`,
`read_table_cell`, and `export_table_rows`. Set `analysis_result` when a
structured result is useful, and inspect only the output range needed for the
extraction.
