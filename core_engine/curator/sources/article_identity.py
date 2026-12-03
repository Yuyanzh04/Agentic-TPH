"""Authoritative article identity, resolved from identifiers rather than prose.

The discovery agent proposes *which* paper to look at.  It must never author
that paper's identity: when it lacks the real record it emits a fluent,
domain-plausible title instead, and everything downstream -- triage, download,
parsing, evaluation -- then operates on a paper that does not exist.

Identity therefore always comes from the identifier.  A claimed title is
evidence to be checked against the authoritative record, never a substitute
for it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Any, Protocol

# Below this normalised-title similarity the claimed title is treated as a
# different paper.  Real records differ from stored ones by punctuation,
# HTML entities, trailing periods and subtitle truncation, which all stay far
# above this line; fabricated titles land near zero.
TITLE_MATCH_THRESHOLD = 0.75

VERIFIED = "VERIFIED"
TITLE_MISMATCH = "TITLE_MISMATCH"
IDENTIFIER_UNRESOLVED = "IDENTIFIER_UNRESOLVED"
IDENTIFIER_CONFLICT = "IDENTIFIER_CONFLICT"
RETRYABLE_IDENTITY_FAILURE = "RETRYABLE_IDENTITY_FAILURE"
NO_IDENTIFIER = "NO_IDENTIFIER"

#: Statuses that must not reach parsing.  ``TITLE_MISMATCH`` is deliberately
#: absent: the paper is real and the identifier resolved, so the repair is to
#: overwrite the fabricated title, not to discard a legitimate article.
#: ``IDENTIFIER_CONFLICT`` is present for the opposite reason: two identifiers
#: naming two different papers means we do not know which article this is, and
#: no title can settle it.
QUARANTINE_STATUSES = frozenset({IDENTIFIER_UNRESOLVED, IDENTIFIER_CONFLICT, NO_IDENTIFIER})

_MARKUP = re.compile(r"<[^>]+>")
_NON_ALNUM = re.compile(r"[^a-z0-9]+")

# Prose an LLM emits when it could not retrieve a record.  These never appear
# in a real title, so they are conclusive on their own.
_PLACEHOLDER_MARKERS = (
    "not retrieved",
    "not available",
    "metadata unavailable",
    "details from pubmed",
    "full metadata",
    "due to truncation",
    "no title",
    "unknown title",
    "placeholder",
)


class MetadataResolver(Protocol):
    """The subset of EntrezFetcher this module needs."""

    def fetch_articles(self, article_ids: list[str], batch_size: int = 50) -> list[Any]: ...

    def resolve_article_metadata(
        self, *, doi: str | None = None, title: str | None = None
    ) -> Any | None: ...


def normalize_title(value: object) -> str:
    """Reduce a title to comparable form: no markup, no punctuation, no case."""
    text = _MARKUP.sub(" ", str(value or ""))
    text = text.replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">")
    return _NON_ALNUM.sub(" ", text.casefold()).strip()


def title_similarity(claimed: object, authoritative: object) -> float:
    left = normalize_title(claimed)
    right = normalize_title(authoritative)
    if not left or not right:
        return 0.0
    if left == right:
        return 1.0
    # Stored titles are frequently truncated to a fixed width by workspace
    # directory naming, so a genuine prefix must not read as a mismatch.
    shorter, longer = sorted((left, right), key=len)
    if len(shorter) >= 40 and longer.startswith(shorter):
        return 1.0
    return SequenceMatcher(None, left, right).ratio()


def looks_like_placeholder_title(value: object) -> bool:
    """True when the title is an agent's apology rather than a paper's name."""
    text = str(value or "").strip()
    if not text:
        return True
    lowered = text.casefold()
    if any(marker in lowered for marker in _PLACEHOLDER_MARKERS):
        return True
    # A title that is mostly a bracketed aside is a note, not a title.
    return bool(re.fullmatch(r"\[.*\]", text.strip()))


@dataclass(frozen=True, slots=True)
class ArticleIdentityVerdict:
    status: str
    claimed_title: str
    authoritative_title: str | None = None
    authoritative: Any | None = None
    similarity: float = 0.0
    resolved_by: str = "none"
    reason: str = ""
    placeholder_title: bool = False
    #: Which record each identifier named, populated only when they disagree.
    identifier_conflict: dict[str, str] = field(default_factory=dict)

    @property
    def requires_quarantine(self) -> bool:
        return self.status in QUARANTINE_STATUSES

    @property
    def requires_title_repair(self) -> bool:
        return self.status == TITLE_MISMATCH

    def as_dict(self) -> dict[str, Any]:
        return {
            "identity_status": self.status,
            "identity_claimed_title": self.claimed_title,
            "identity_authoritative_title": self.authoritative_title,
            "identity_title_similarity": round(self.similarity, 4),
            "identity_resolved_by": self.resolved_by,
            "identity_reason": self.reason,
            "identity_placeholder_title": self.placeholder_title,
            "identity_identifier_conflict": dict(self.identifier_conflict or {}),
            "identity_requires_quarantine": self.requires_quarantine,
            "identity_requires_title_repair": self.requires_title_repair,
        }


IdentityVerdict = ArticleIdentityVerdict


def _clean(value: object) -> str:
    return str(value or "").strip()


def normalize_doi(value: object) -> str:
    """Normalize the DOI spellings emitted by publishers and discovery tools."""
    normalized = _clean(value).casefold()
    normalized = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", normalized)
    normalized = normalized.removeprefix("doi:").strip()
    return normalized.rstrip(".,;:")


def _resolve_by_pmid(resolver: MetadataResolver, pmid: str) -> tuple[Any | None, Exception | None]:
    try:
        found = resolver.fetch_articles([pmid]) or []
    except Exception as exc:
        return None, exc
    for article in found:
        if _clean(getattr(article, "pmid", "")) == pmid:
            return article, None
    return None, None


def _resolve_by_doi(resolver: MetadataResolver, doi: str) -> tuple[Any | None, Exception | None]:
    try:
        return resolver.resolve_article_metadata(doi=doi), None
    except Exception as exc:
        return None, exc


def _records_name_different_papers(left: Any, right: Any) -> bool:
    """Whether two resolved records are demonstrably two different papers.

    Only fields both records actually carry can contradict each other, so a
    record that simply omits a DOI never counts as disagreeing about one.
    """
    left_pmid, right_pmid = _clean(getattr(left, "pmid", "")), _clean(getattr(right, "pmid", ""))
    if left_pmid and right_pmid and left_pmid != right_pmid:
        return True
    left_doi = normalize_doi(getattr(left, "doi", ""))
    right_doi = normalize_doi(getattr(right, "doi", ""))
    if left_doi and right_doi and left_doi != right_doi:
        return True
    left_title, right_title = (
        _clean(getattr(left, "title", "")),
        _clean(getattr(right, "title", "")),
    )
    if left_title and right_title:
        return title_similarity(left_title, right_title) < TITLE_MATCH_THRESHOLD
    return False


def _conflict_evidence(
    pmid_value: str,
    doi_value: str,
    record: Any,
    resolved_by: str,
    counterpart: Any | None = None,
) -> dict[str, str]:
    evidence = {
        "candidate_pmid": pmid_value,
        "candidate_doi": doi_value,
        "resolved_by": resolved_by,
        "record_pmid": _clean(getattr(record, "pmid", "")),
        "record_doi": normalize_doi(getattr(record, "doi", "")),
        "record_title": _clean(getattr(record, "title", "")),
    }
    if counterpart is not None:
        evidence["counterpart_pmid"] = _clean(getattr(counterpart, "pmid", ""))
        evidence["counterpart_doi"] = normalize_doi(getattr(counterpart, "doi", ""))
        evidence["counterpart_title"] = _clean(getattr(counterpart, "title", ""))
    return evidence


#: PDB mints its own DOIs (``10.2210/pdb8ryq/pdb``).  They are never deposited in
#: PubMed or Crossref, so the generic resolvers report them as unresolvable and
#: the entry is quarantined -- even though a wwPDB accession is about as
#: authoritative as an identifier gets.  These entries are TCR-pMHC crystal and
#: cryo-EM structures, i.e. precisely the data this pipeline exists to collect.
_PDB_DOI_RE = re.compile(r"^10\.2210/pdb([0-9a-z]{4,8})/pdb$", re.IGNORECASE)

RCSB_ENTRY_URL = "https://data.rcsb.org/rest/v1/core/entry/{pdb_id}"


@dataclass(frozen=True)
class PdbEntryRecord:
    """The subset of a wwPDB entry that identity verification needs."""

    title: str
    pmid: str = ""
    doi: str = ""
    pdb_id: str = ""
    polymer_entity_count: int | None = None


def pdb_id_from_doi(doi: object) -> str:
    """Return the wwPDB id a DOI names, or an empty string."""
    cleaned = _clean(doi).lower().removeprefix("https://doi.org/").removeprefix("doi:")
    match = _PDB_DOI_RE.match(cleaned)
    return match.group(1).upper() if match else ""


def _resolve_by_pdb_doi(doi: str, *, timeout: int = 20) -> PdbEntryRecord | None:
    """Resolve a wwPDB DOI against the RCSB entry service."""
    return _resolve_by_pdb_accession(pdb_id_from_doi(doi), timeout=timeout)


def _resolve_by_pdb_accession(pdb_id: str, *, timeout: int = 20) -> PdbEntryRecord | None:
    """Resolve a wwPDB accession against the RCSB entry service.

    Structure entries reach the pipeline with no DOI and no PMID of their own:
    RCSB carries a citation only once the structure has a published paper, and
    entry 9CWY has neither.  The accession is then the only identity the record
    has, and refusing it would quarantine exactly the TCR-pMHC structures this
    pipeline exists to collect.
    """
    pdb_id = _clean(pdb_id).upper()
    if not pdb_id:
        return None

    import json as _json
    import urllib.request as _request

    try:
        with _request.urlopen(RCSB_ENTRY_URL.format(pdb_id=pdb_id), timeout=timeout) as response:
            payload = _json.load(response)
    except Exception:
        return None
    if not isinstance(payload, dict):
        return None

    title = _clean((payload.get("struct") or {}).get("title"))
    if not title:
        return None

    citation = payload.get("citation") or []
    first = citation[0] if citation and isinstance(citation[0], dict) else {}
    return PdbEntryRecord(
        title=title,
        pmid=_clean(first.get("pdbx_database_id_pub_med")),
        doi=_clean(first.get("pdbx_database_id_doi")),
        pdb_id=pdb_id,
        polymer_entity_count=(payload.get("rcsb_entry_info") or {}).get("polymer_entity_count"),
    )


def verify_article_identity(
    *,
    claimed_title: object,
    pmid: object = None,
    doi: object = None,
    pdb_id: object = None,
    resolver: MetadataResolver | None = None,
) -> ArticleIdentityVerdict:
    """Check a claimed title against the record its identifier resolves to.

    The identifier is the identity.  A claimed title only ever confirms or
    contradicts it, so an article with no resolvable identifier has no identity
    at all and cannot be admitted on the strength of its title.
    """
    claimed = _clean(claimed_title)
    placeholder = looks_like_placeholder_title(claimed)
    pmid_value = _clean(pmid)
    doi_value = normalize_doi(doi)
    pdb_value = _clean(pdb_id).upper() or pdb_id_from_doi(doi_value)

    if not pmid_value and not doi_value and not pdb_value:
        return ArticleIdentityVerdict(
            status=NO_IDENTIFIER,
            claimed_title=claimed,
            reason=(
                "Candidate carries no PMID, DOI or wwPDB accession; "
                "an agent-supplied title is not an identity."
            ),
            placeholder_title=placeholder,
        )

    authoritative = None
    resolved_by = "none"

    # wwPDB accessions authenticate themselves, so this runs ahead of the
    # generic resolvers and also covers the case where none was supplied.
    if pdb_value:
        authoritative = _resolve_by_pdb_accession(pdb_value)
        if authoritative is not None:
            resolved_by = "pdb"

    if authoritative is None and resolver is None:
        return ArticleIdentityVerdict(
            status=RETRYABLE_IDENTITY_FAILURE,
            claimed_title=claimed,
            reason="No metadata resolver was available to authenticate the identifier; retry when it is available.",
            placeholder_title=placeholder,
        )

    resolver_errors: list[Exception] = []
    conflict: dict[str, str] = {}
    if authoritative is None and pmid_value:
        authoritative, error = _resolve_by_pmid(resolver, pmid_value)
        if error is not None:
            resolver_errors.append(error)
        if authoritative is not None:
            resolved_by = "pmid"

    # A PMID that resolves is not evidence that the pair agrees.  When the
    # candidate also carries a DOI, the pair has to be reconciled before the
    # record is treated as this article's identity: a candidate whose PMID
    # points at an unrelated paper otherwise gets reported as a fabricated
    # title, which sends the repair at the one field that was correct.
    if authoritative is not None and resolved_by == "pmid" and doi_value:
        record_doi = normalize_doi(getattr(authoritative, "doi", ""))
        if record_doi and record_doi != doi_value:
            conflict = _conflict_evidence(pmid_value, doi_value, authoritative, "pmid")
        elif not record_doi:
            # The PMID record does not cross-reference a DOI, so it cannot
            # confirm or contradict the pair on its own.  Resolve the DOI too.
            counterpart, error = _resolve_by_doi(resolver, doi_value)
            if error is not None:
                resolver_errors.append(error)
            if counterpart is not None and _records_name_different_papers(
                authoritative, counterpart
            ):
                conflict = _conflict_evidence(
                    pmid_value, doi_value, authoritative, "pmid", counterpart=counterpart
                )

    if authoritative is None and doi_value:
        authoritative, error = _resolve_by_doi(resolver, doi_value)
        if error is not None:
            resolver_errors.append(error)
        if authoritative is not None:
            resolved_by = "doi"
            # The DOI answered where the PMID did not.  A PMID the record
            # disowns is still a contradiction, not a missing identifier.
            record_pmid = _clean(getattr(authoritative, "pmid", ""))
            if pmid_value and record_pmid and record_pmid != pmid_value:
                conflict = _conflict_evidence(pmid_value, doi_value, authoritative, "doi")

    if conflict:
        return ArticleIdentityVerdict(
            status=IDENTIFIER_CONFLICT,
            claimed_title=claimed,
            authoritative_title=_clean(getattr(authoritative, "title", "")),
            authoritative=authoritative,
            similarity=title_similarity(claimed, _clean(getattr(authoritative, "title", ""))),
            resolved_by=resolved_by,
            reason=(
                f"pmid={pmid_value} and doi={doi_value} name different papers; "
                "which article this record is cannot be settled from the identifiers."
            ),
            placeholder_title=placeholder,
            identifier_conflict=conflict,
        )

    if authoritative is None:
        if pmid_value:
            identifier = f"pmid={pmid_value}"
        elif doi_value:
            identifier = f"doi={doi_value}"
        else:
            identifier = f"pdb={pdb_value}"
        if resolver_errors:
            return ArticleIdentityVerdict(
                status=RETRYABLE_IDENTITY_FAILURE,
                claimed_title=claimed,
                reason=(
                    f"Authoritative identity lookup for {identifier} failed transiently: "
                    f"{type(resolver_errors[0]).__name__}: {resolver_errors[0]}"
                ),
                placeholder_title=placeholder,
            )
        return ArticleIdentityVerdict(
            status=IDENTIFIER_UNRESOLVED,
            claimed_title=claimed,
            reason=f"Identifier {identifier} did not resolve to any authoritative record.",
            placeholder_title=placeholder,
        )

    authoritative_title = _clean(getattr(authoritative, "title", ""))
    similarity = title_similarity(claimed, authoritative_title)

    if placeholder or similarity < TITLE_MATCH_THRESHOLD:
        reason = (
            "Claimed title is agent placeholder prose."
            if placeholder
            else f"Claimed title disagrees with the authoritative record (similarity={similarity:.2f})."
        )
        return ArticleIdentityVerdict(
            status=TITLE_MISMATCH,
            claimed_title=claimed,
            authoritative_title=authoritative_title,
            authoritative=authoritative,
            similarity=similarity,
            resolved_by=resolved_by,
            reason=reason,
            placeholder_title=placeholder,
        )

    return ArticleIdentityVerdict(
        status=VERIFIED,
        claimed_title=claimed,
        authoritative_title=authoritative_title,
        authoritative=authoritative,
        similarity=similarity,
        resolved_by=resolved_by,
        reason="Claimed title agrees with the authoritative record.",
        placeholder_title=False,
    )
