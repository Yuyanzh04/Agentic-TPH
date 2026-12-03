# Image and figure guide

Read figures, scanned tables, and complex plots when their pixels can change a
requested value or interpretation. Do not render every page or classify every
file just to close a catalog checklist.

## Direct file-path reading

When `run_shell` is available, `inspect_environment` gives the supplied original
`source_path` and writable workspace. Use Python/PyMuPDF to open the original PDF
read-only and render only the relevant physical page or crop into the workspace.
Then call:

    read_image(
        workspace_path="recovery-page-4.png",
        source_path="<exact path from inspect_environment>",
        page=4,
        question="Read the table values and row labels needed for the extraction.",
    )

The host validates the workspace image and source path, attaches the page
locator, and assigns an internal evidence ID automatically. No page/unit
registration or request number is needed to read that image. Use the returned
observation as source evidence; the generated image itself is not a new article
source. Original source mounts are read-only.

If `run_shell` is unavailable, use the native `render_region` tool for an
in-scope source, then use its returned observation with `read_image`. This is a
fallback for runs without direct shell access.

## Focused follow-up

For a concrete unclear glyph, `inspect_glyph` or `transcribe_region` can use the
observation returned by `read_image` or `render_region`. Use these only when the
glyph itself remains unclear; a visual reading does not require transcription
metadata. If a crop is too narrow, render a wider crop that keeps the relevant
panel, row, legend, and caption together. Avoid rerendering the same pixels.

Keep source values literal. Record readable fields even when another field is
unclear; use null only for values the source does not state. Preserve axes,
units, legends, entities, controls, sample size, statistics, normalization, and
sample scope when they affect the requested fields. Do not infer labels from bar
geometry or transfer results between distinct assays or conditions.

## Typical examples

- **Deciding which figures to read**: Use figure captions and text references to
  focus on figures that supply missing sequences or assay readouts (e.g., when a
  table gives TCR clones and epitope positions like `27-35` while a figure shows
  the overlapping peptide scan). Skip pure gating, clustering/UMAP, or summary
  plots whose pairs are already fully extracted from tables.
- **Assay bar/line charts with sequence labels**: For plots testing a TCR clone
  across multiple peptides (such as overlapping 15-mer or mutant scans where a
  core motif may be highlighted in red/bold), report each bar/point's **complete
  axis label sequence**, any **highlighted substring**, and its **response level
  (e.g. elevated/positive bar vs. zero/baseline)** together. When cropping a
  zoomed region for small rotated labels, keep the subplot's bars/points and
  axis labels in the same crop rather than cropping a label-only strip.

For multi-frame TIFF, read frames that contain requested evidence and keep their
one-based frame locators. Unsupported GIF/video/raw experimental formats are
format exclusions, not image-reading failures.

