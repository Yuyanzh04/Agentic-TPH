# Native table guide

Use this guide for XLSX, XLSM, XLS, CSV, TSV, and cataloged native tables. DOCX or
PPTX embedded tables must be routed here after their object is cataloged.

## Calls

| Task | Call |
| --- | --- |
| Small table | read_table(unit_id="table-1", read_mode="full") |
| Large-table structure | inspect_table(unit_id="table-1") |
| Inventory page | read_table_report(inventory_id="inventory-1", kind="blocks", offset=0, limit=20) |
| Physical row range | read_rows(unit_id="table-1", read_mode="selected_range", start=101, limit=100, include_cell_metadata=true) |
| Mapped copy | collect_table(unit_id="table-1", columns={"cdr3": 3, "peptide": 5}, start_row=101, end_row=200) |
| Heterogeneous blocks | collect_table_blocks(inventory_id="inventory-1", blocks=[...]) |

For a small relevant table, read it directly. For a large table, inspect its structure, then copy or read the rows containing requested observations and the headers, notes, and units needed to interpret them. Keep large payloads in saved table results rather than replaying every cell in model context.

preview is orientation. full or selected_range reports the actual scope.
Keep blanks, zeroes, dates, formulas, cached values, styles, and physical
positions. Formula text and cached values are separate evidence; never
recalculate or overwrite the source workbook.

## Block confirmation

collect_table_blocks needs the returned structure_id, one-based inclusive
start_row/end_row, integer column indices, and source-backed confirmation:

    {"structure_id":"structure-1","start_row":2,"end_row":101,"columns":{"cdr3":3,"peptide":5},"confirmation":{"basis":"Rows 1-2 define the columns","field_meanings":{"cdr3":"source CDR3","peptide":"source peptide"},"source_refs":[{"kind":"header","row":1,"values":["id","cdr3","peptide"]}]}}

If extraction needs a custom calculation, load script first and use its complete
analysis_result; stdout or a dataframe preview is not coverage.

## Wide assay tables and linked fields

Copying a wide table is not the same as extracting its TCR-pMHC observations.
When columns represent antigen, peptide-MHC, assay condition, or sample groups,
read all header levels, merged header spans, legends, and footnotes first.
Declare the source-backed meaning of each relevant column group. Names such as
c08 or c09 preserve cells but do not establish peptide or MHC identity.

If the source defines a count matrix of experimentally selected clonotypes,
materialize one observation for each source-supported row/condition combination.
Preserve the count as a measurement; a nonzero count is not a universal positive
threshold. Use the author's assay and selection definition for association
status. Keep zero, blank, not-tested, and unlabelled conditions distinct.

A peptide name may be linked to its sequence in another source table, and an
assay MHC may be defined in a header or methods. Make only explicit, unambiguous
source-backed joins; preserve references for both ends. Do not substitute donor
genotype for the MHC used by the assay. If no unique mapping exists, retain the
original observation and request review rather than inventing a pair.

Use the script guide when reshaping or joining is needed. Save complete mapped
observations with physical row/column provenance, not only a dataframe preview.
For a table whose rows are requested records, extract relevant row/condition combinations and preserve unmapped peptide/MHC fields as unknown. Do not silently omit rows carrying requested observations.

## Cross-material reading notes

Working notes can help navigate a table across files, but are optional. When a field depends on another source, read the relevant header, caption, method, or definition and cite the original observation.

## Errors and completion

Continue from the returned physical range or next_offset. Use one-based integer
bounds from inspect_table; do not guess ranges. If formula cache is missing,
report both formula and cached values. If a row mapping is unclear, reread its
header/note; do not infer field names from biology.

After copying, retain the returned row and coverage counts. Apply one shared set_record_contract declaration where source-backed field meanings need mapping. Record actual tool failures as execution gaps.


Both collect_table and collect_table_blocks return a run_id and copy counts.
Read exact saved records or coverage with read_table_report(run_id=..., kind="records"
or "coverage", offset=0, limit=5), then follow next_offset. Full copied rows remain
in saved results; do not request or repeat the entire record batch in model context.
