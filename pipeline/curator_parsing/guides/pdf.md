# PDF guide

Use the supplied file directly. `inspect_environment` reports the exact
read-only `source_path`; `run_shell` starts in the writable article workspace.
For text and page ranges, native PDF readers retain physical page and character
locators. For a relevant figure or scanned table, Python/PyMuPDF may render the
needed page or crop directly from that path into a workspace PNG, then
`read_image(workspace_path=..., source_path=..., page=..., question=...)` sends
it to the configured visual reader. The host assigns its internal evidence ID
and original page locator; there is no page/unit registration prerequisite.
Original PDFs remain read-only.

## Find and read text

Search one PDF with its asset ID, or omit `asset_id` to search the supplied text
catalog and PDFs:

    search_source_text(query="MAGE-A3", asset_id="ASSET_ID", max_results=2)

A PDF match returns a bounded snippet, original physical page, and full-text
character offsets. Search is a locator only. Read the match when its text is
needed as evidence:

    read_text(asset_id="ASSET_ID", char_start=12000, char_end=12400)

Or read selected physical pages directly:

    read_text(asset_id="ASSET_ID", page_start=12, page_end=14, max_chars=12000)

Continue at `next_char_start` only when the remaining text can change a requested
field. Historical sessions still accept their saved unit IDs.

## Figures and tables

Do not render every page. If native text is incomplete or reading order obscures
a relevant figure/table, render only its source page and useful crop. Use original
PDF coordinates for a focused crop and keep the legend/caption context that
supports the requested value. Native table row/cell anchors and source page/row/
column locators remain available for structured table extraction.
