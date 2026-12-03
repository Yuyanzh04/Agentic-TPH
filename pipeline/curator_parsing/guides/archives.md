# Archive guide

Archives are cataloged unopened. When useful, use this guide, then call:

    unzip_source(unit_id="archive-1")

The result registers actual child source units. Read a child only when it may contain requested evidence; use its format-specific tools as needed. A nested archive can be opened the same way.

Keep the returned member paths, child IDs, statuses, and failure evidence. If a
member repeats a separately stored source, mark only the observed repeat as
duplicate with related_source_units naming the retained source and a reason
explaining the observed equivalence. The retained source must have read evidence;
the duplicate needs no independent read. No hash computation is required.
If extraction fails, assess the selected
archive as skipped with the returned archive-result evidence:

    assess_sources(unit_ids=["archive-1"], evidence_ids=["<returned archive_result.unit_id>"], reason="Archive extraction failed: <observed error>", disposition="skipped")

Do not call an archive damaged from its filename. A failed member may coexist
with readable children; read the children and close only the failed scope.
Policy-excluded GIF/video/FCS/AB1/EMF/WMF children are outside scope and do not
make the article partial.

