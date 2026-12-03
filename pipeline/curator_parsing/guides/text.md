# Native document and text guide

Use this guide for DOCX, PPTX, HTML, XML, TXT, Markdown, JSON, JSONL, and SEQ
native text. For an embedded table or image, use its object-specific reader when it contains requested information; surrounding text does not expose the object contents.

## Routes

When a required field is missing, first use the exact scientific name or field term
to locate candidate passages instead of reading every page in order:

    search_source_text(query="peptide", unit_ids=["SOURCE_UNIT_ID"], max_results=2, offset=0)

The search response is only a locator preview; a source unit may have multiple
matching positions. The default result page has two matching units. `max_results` is only an upper
bound because the serialized preview budget may make a page smaller; follow
`next_offset` only when additional matches could supply or change a requested field. It does not count as
reading or evidence and does not close source coverage. Follow `next_read.unit_id`
and its unit-local offset with `read_text` to inspect the exact passage and save
its observed evidence.

    read_text(unit_id="SOURCE_UNIT_ID", read_mode="full", offset=0, max_chars=3000)

For HTML/XML, a figure caption or link is not the figure's pixels. If the
caption points to needed values absent from native text, inspect the registered
asset links or archive members and acquire the original figure/table. Repeated
searches of the same text cannot recover values that exist only in that image.
Route the acquired image to the visual reader with the caption and headers.

Use source tools to recover scientific content; read_history is for old
decisions or an exact original receipt that source/record tools cannot supply.
Do not page through repeated author lists, abstracts, or locator metadata just
because their complete originals remain available.

For a long source, use selected_range and continue at next_offset. Keep source
IDs and character spans. DOCX paragraphs may split words into XML runs; use the
native joined paragraph and retained run locations. PPTX text keeps slide and
shape locations. HTML/XML keeps section, block, or XPath locations.

SEQ is literal text. Never translate, trim, infer amino acids, pair chains, or
assign a label from the extension. Use script for bounded bulk JSON/JSONL
processing and keep original keys and source ranges.

## Errors and completion

If an object is absent from a text view, inspect the catalog and route its
object unit. Do not treat neighboring text as a caption without a clear link. Check XML namespaces and nested text/tails when they affect a requested value. Preserve encoding, superscript, unit, and sequence ambiguity; do not silently repair it. Keep observed source IDs and locators with saved findings.

