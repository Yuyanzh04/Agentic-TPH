# Curator Agent & Source-Verified Extraction

## Four-Source Discovery & Extraction (`pipeline.curator_agent`)

1. **Public immune-receptor databases (`query_public_databases`)**: Standardizes records from `IEDB`, `VDJdb`, and `McPAS-TCR` across human HLA class I/II and non-human MHC class I/II.
2. **Article text and figures**: Searches bibliographic metadata across `Europe PMC`, `PubMed`, `OpenAlex`, `Crossref`, and `Semantic Scholar`, merges preprints and peer-reviewed versions of record by `DOI`/`PMID`, and reads open-access full text from `Europe PMC`, supplied local files, or a caller-configured `DocumentAcquisitionProvider`, indexing sequence/MHC regions and extracting prose and rasterized figure evidence.
3. **Supplementary files**: Copies spreadsheet rows (`XLSX`, `CSV`, `TSV`) deterministically in Python with cell-level coordinates (`sheet`, `row`, `column`) and links $\alpha$ and $\beta$ chains across tables via shared author-reported clone identifiers.
4. **Article-linked external repositories (`discover_external_repositories`, `inspect_external_repository`, `parse_external_repository`)**: Processes tabular datasets deposited on `Zenodo`, `GitHub`, `NCBI GEO`, and `Figshare` in an isolated workspace while retaining parent study provenance.

## Pluggable Document Acquisition & Copyright Compliance (`connectors.literature_acquisition.provider`)

Open-source Agentic-TPH ships `OpenAccessDocumentProvider` as the default `DocumentAcquisitionProvider`:
- **Built-in open-access scope**: Fetches allowlisted open-access full text (`Europe PMC`) and public data repositories (`Zenodo`, `Figshare`, `Dryad`, `NCBI GEO`, `GitHub`, `IEDB`, `VDJdb`, `McPAS-TCR`, `RCSB PDB`) or reads user-supplied local files (`--input-files` / `--existing-inputs`).
- **Subscription & publisher-hosted content**: Commercial publisher URLs return `PROVIDER_NOT_CONFIGURED` without issuing scraping requests. To integrate licensed institutional or publisher TDM APIs, implement `DocumentAcquisitionProvider.fetch_document(request: DocumentFetchRequest) -> DocumentFetchResult` and set `CURATOR_DOCUMENT_PROVIDER=your_package.module:ProviderClass` in `.env`. Users are solely responsible for ensuring that any custom provider complies with copyright law, institutional licenses, and publisher Terms of Service.

## Sequence & MHC Standardization (`pipeline.curator_science`)

- Raw peptide and CDR3 sequences are stripped of outer whitespace and uppercased without rewriting internal residues or inferring unstated terminal `C`/`F`/`W` anchors.
- Resolved MHC class I alleles and class II $\alpha/\beta$ pairs are mapped to 34-position binding-groove pseudosequences following NetMHCpan 4.1 and NetMHCIIpan 4.0.
- Positive binding records follow the four cumulative completeness levels (`Level I`: peptide + CDR3$\beta$; `Level II`: + resolved MHC allele; `Level III`: + paired CDR3$\alpha$; `Level IV`: + full-length $\alpha/\beta$ variable domains).
