# Evidence and direct delivery guide

Use this guide when field mapping, labels, or conflicts need interpretation. Call
strict_requirements only when downstream eligibility is part of the task. For
source extraction, preserve supported raw records with missing fields instead of
adding eligibility checks or inventing values.
Save source-grounded records directly. Their source locations and evidence links
are retained automatically; there is no per-record admission review or page-by-page
registration step. Use an explicit field mapping only when a source-specific mapping
is needed for the requested output. To revise an
existing row, pass its exact observation_id and only the fields supported by the
new read; record_facts merges those supplied fields, while field_evidence_ids and
field_provenance apply to the changed fields only. A findings/submit summary does
not persist field values or evidence. If a source header is
noncanonical, use set_record_contract with the exact raw key, canonical target,
evidence_ids, and a source-based reason; do not rely on the host to guess the
mapping.

For the main pair fields, use these canonical targets when the source supports
them: cdr3_alpha, cdr3_beta, peptide, and mhc. Common source alternatives may be
mapped explicitly, but an unfamiliar field remains unmapped until the source
meaning is clear. An explicit mapping does not trigger a second model verdict.

The authoritative rules for labels, author thresholds, secondary positive data,
and constructed negatives are the `data_contract.md` section included in the
system prompt. Map each source claim to its actual scope with the contract's
evidence kinds (`record_positive`, `source_row_positive`, or `table_positive`)
and matching `label_attribution`; keep `group_only` scoped to a group. This guide
specifies declaration fields and source references; it adds no label eligibility
criteria.

Save records with source evidence first. Attach one shared
declaration to a table, figure group, or record batch:

    {"source_unit_ids":["OBSERVED_TABLE_ID"],"semantic_evidence":[{"evidence_nature":"experimental","association_status":"positive","reason":"The authors identify these listed pairs as positive training examples."}]}

Call set_record_contract with record_ids or source_unit_ids. Source IDs and
locators may be omitted when the host can inherit the record's actual read
receipts. Keep original values. Use evidence_role="observation" for the target
relationship and evidence_role="context" for ancillary measurements; context
must not determine the target label.

Cite the supplied source unit that supports the claim. The host retains its
article, page/table/figure locator, and read receipt with the record; do not add a
separate locator or provenance declaration when that automatic source link is clear.
A narrower character span, cell, or image box is useful only when it resolves a
real ambiguity or distinguishes claims within the same source unit.

Missing nature, label, peptide, or MHC stays null with a source-based reason.
Do not infer a peptide from an antigen gene, a positive label from prediction,
or CDR3 endpoints from convention. A field mapping must name an actual raw key,
canonical target, evidence IDs, and reason. semantic_evidence_mode="replace" is
only for a deliberate complete revision; append preserves earlier evidence.

## Source-defined standardized sequences

Use normalization_rules to inspect the current article's definition table.
Register a definition only after reading the exact source statement or native
row that supplies the name-to-sequence or boundary relationship. The
source_quote must occur in the cited observed evidence. Then normalize the saved
record field with its definition_id. The receipt is separate from the immutable
source literal and carries both raw-field evidence and interpretation evidence.

Peptide aliases stay article-scoped. MHC names require an explicit paper chain
sequence or a saved resolve_mhc_reference result for the exact allele cited by
the article. Copy its sequence and complete mhc_sequence_source into the
definition. An HLA shorthand, unresolved lookup, inferred class-II partner, or
pseudosequence is not a definition. For TCR endpoints, identify the
exact record, field, chain, clone/variant, source convention, and both boundary
statements. The target name is anchor_inclusive_junction: IMGT CDR3 itself
excludes the conserved anchor positions, so the terms are not interchangeable.
A paper that only says “IMGT CDR3” does not establish a terminal F or W.
Conflicting definitions stay unresolved and must not be selected by recency.

## Saving large batches

`record_facts` requires a nonempty `records` array. When a source yields many
records, submit bounded consecutive batches that fit the current response budget
(start with roughly 10--25 records and reduce the batch when fields or evidence
are large). When the active read context identifies one source, the host attaches
its evidence and locator to saved fields. When several sources could support a
record, link only the evidence that supports it. Save the records needed for the
requested extraction; do not put a whole table or dataframe into one
`record_facts` call.

If a response is truncated, contains an empty tool-call argument, or fails JSON
parsing, treat it as an execution failure: retry from the saved observations with
a smaller batch. For wide or large tables, prefer `collect_table`,
`collect_table_blocks`, or a complete `write_code`/`run_code` result to preserve
raw rows, then use `record_facts` only for bounded source-grounded batches. Do
not replace a failed batch with an empty call, inferred values, or a human-review
request.

Use assess_sources when a concrete source disposition needs to be saved. A missing field or incomplete pair can be delivered with its actual source evidence and unknown value; only an unread necessary source or an actual tool failure leaves execution unfinished. Preserve contradictory claims and defer only conflicts that change identity, pairing, experimental interpretation, or a collected measurement. Direct delivery has no per-record approval or second-model correction loop.

Before declaring a conflict, check that both claims refer to the same entity,
assay, condition, statistic, and preprocessing. Representative plots, aggregate
statistics, raw values, and background-corrected values can be distinct
observations. Preserve their scopes; do not force them into one value or infer a
conversion that the source does not provide.

For defer_review, set impact to identity, pairing, experimental_interpretation,
or measurement only when reason explains the record decision a human must make.
Use impact="none" for an incidental annotation difference; it saves a source note.
Example: text and table give different residue positions for the same unambiguous
peptide/MHC. Preserve both positions and deliver the record; no human decision is
needed. A position conflict that actually changes a mutation/variant identity is
different: explain that identity impact explicitly. Do not infer impact from the
field name alone. Put nonblocking notes in source_limitations, never unresolved.


## Resume from saved evidence

Reuse existing records and read receipts directly. Continue only when a specific
requested value is unsupported and another source read could change the result.
Source locations and evidence links are attached by the host; do not run a
row-by-row admission review or register every page. A visual result with no
requested observations is local to that view and does not require a separate
page assessment. Submit supported records and actual execution gaps.


## Continuous measurements and allele evidence

Keep every row of a continuous assay, including WT and control rows, with its
original value, unit, assay, numerical direction and source location. Apply the
authoritative label contract included in the system prompt, and keep each label
tied to its actual record/table/row evidence scope. Distinct assays or conditions
are separate observations: do not transfer a functional result to a binding row
or a result between assays. For example, when one table defines TCR clones
(`tcr_id`, `cdr3_alpha`, `cdr3_beta`, `mhc`) and another figure or table tests
each clone against multiple candidate peptides (such as an overlapping peptide
scan or mutant panel), save one observation record per tested `(tcr_id, peptide)`
condition (`auto_join_article_records` links the clone's CDR3/V/J/MHC by `tcr_id`)
rather than overwriting the single clone row in-place with a short motif. Do not infer a label solely from numeric direction
or measured affinity. If the paper has a possible typo or conflicting values,
preserve both source-grounded observations and defer the discrepancy for manual
review; do not correct or drop either value.

Map a specific allele to the observed source that actually prints its resolution.
A table printing A*02 does not establish A*02:01 through clone-name knowledge.
If the linked full text states the allele for the same experimental construct,
read that statement and bind its observed evidence ID to that exact field.
For an existing literal field, call record_facts with observation_id, fields
containing only that unchanged field value, and field_evidence_ids containing
its corrected source IDs. This repairs field_provenance and the source binding
while preserving other fields. set_record_contract changes semantic declarations
and canonical mappings; a whole-record evidence reference or a finding summary
does not repair the literal field's source binding.
