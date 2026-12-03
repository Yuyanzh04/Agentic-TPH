"""Content and response validation for literature downloads.

The gate asks whether a response carries article full text the parser can
read, not whether it is a PDF.  A publisher that serves its article as JATS
XML or as a full-text HTML page has delivered the article; refusing it as a
failed download loses text that was already in hand.

Detection accepts HTML only when its semantic article region contains enough
readable body paragraphs after abstract, publisher-summary, reference, and
metadata regions are excluded.  Section-like words alone are not evidence:
structured abstracts can label their fields "Methods", "Results", and
"Conclusion" inside an article-shaped page.  Paywall wording does not veto a
page whose article-body structure is present; an abstract-only access page is
not promoted to full text.
"""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
import re
from html.parser import HTMLParser
from urllib.parse import urljoin, urlsplit

from .contracts import DownloadStatus


HTML_MARKERS = (
    b"<html",
    b"<!doctype html",
    b"<body",
    b"<form",
    b"<title",
)
AUTH_MARKERS = (
    "login",
    "sign in",
    "institutional access",
    "single sign-on",
    "shibboleth",
    "access denied",
    "unauthorized",
    "forbidden",
    "subscribe",
    "purchase",
)
BLOCK_MARKERS = (
    "captcha",
    "recaptcha",
    "cloudflare",
    "checking your browser",
    "proof-of-work",
    "too many requests",
    "rate limit",
    "challenge",
)


#: What a validated body turned out to be.  ``download_success`` stays a plain
#: boolean; this says which of the three acceptable shapes was delivered so a
#: consumer can pick a reader instead of assuming pypdf.
ARTICLE_PDF = "article_pdf"
FULLTEXT_XML = "fulltext_xml"
FULLTEXT_HTML = "fulltext_html"
LANDING_OR_CHALLENGE = "landing_or_challenge"
JPEG_IMAGE = "jpeg_image"

#: Section terms used by the loose HTML fallback when no semantic article
#: body wrapper is available.  They are not sufficient when a wrapper exists:
#: structured abstract fields can use the same labels.
_SECTION_MARKERS = (
    "materials and methods",
    "methods",
    "results",
    "discussion",
    "conclusion",
    "references",
    "acknowledg",
    "supplementary material",
    "data availability",
)

#: Minimum extracted prose characters and section headings required for the
#: fallback HTML full-text check (separating full articles from short link-resolver shells).
_MIN_FULLTEXT_CHARS = 2_000
_MIN_SECTION_MARKERS = 2

#: Reading the whole body to classify it is wasted work past this point; no
#: article needs more than this much markup to show its section structure.
_CLASSIFY_BYTE_LIMIT = 4_000_000

#: Semantic main-body wrappers used by PMC and publisher full-text pages.  A
#: body wrapper alone is not enough: its readable paragraphs must remain after
#: abstract, references, author metadata, figures, and access furniture are
#: excluded below.
_ARTICLE_BODY_ROLE_MARKERS = (
    "article-body",
    "article-content",
    "articlebody",
    "full-text",
    "fulltext",
)
_BODY_EXCLUSION_ROLE_MARKERS = (
    "abstract",
    # Publisher reading services may put a structured abstract in an
    # article-summary container inside an otherwise article-like wrapper.
    "article-summary",
    "ref-list",
    "reference-list",
    "references",
    "bibliography",
    "fn-group",
    "footnote",
    "contrib-info",
    "contrib-group",
    "author-information",
    "author-info",
    "author-contribution",
    "author-contrib",
    "author-notes",
    "article-meta",
    "front-matter",
    "metadata",
    "kwd-group",
    "keyword",
    "historyarticle-meta",
    "float-group",
    "floats-group",
    "fig-group",
    "figure-group",
    "table-wrap",
    "acknowledg",
    "funding",
)
_VOID_HTML_TAGS = {
    "area",
    "base",
    "br",
    "col",
    "embed",
    "hr",
    "img",
    "input",
    "link",
    "meta",
    "param",
    "source",
    "track",
    "wbr",
}

#: Bibliographic index hosts (such as PubMed abstract pages) that render
#: abstracts, reference lists, and related-article links without hosting full text.
_INDEX_HOSTS = {
    "pubmed.ncbi.nlm.nih.gov",
    "www.ncbi.nlm.nih.gov/pubmed",
    "scholar.google.com",
    "www.semanticscholar.org",
    "api.semanticscholar.org",
    "www.scopus.com",
    "www.webofscience.com",
}


def is_index_host(url: str) -> bool:
    """Whether a URL points at an article index rather than an article."""

    from urllib.parse import urlsplit

    parsed = urlsplit(str(url or ""))
    host = parsed.netloc.lower()
    if host in _INDEX_HOSTS:
        return True
    return f"{host}{parsed.path}".lower().startswith("www.ncbi.nlm.nih.gov/pubmed")


class _HtmlEvidenceParser(HTMLParser):
    """Collect bounded structural evidence from an HTML article page."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.meta: dict[str, str] = {}
        self.roles: list[str] = []
        self.anchors: list[tuple[str, str]] = []
        self.headings: list[str] = []
        self.non_abstract_headings: list[str] = []
        self.article_body_region_count = 0
        self.article_body_paragraph_count = 0
        self.article_body_paragraph_chars = 0
        self._context_stack: list[tuple[str, bool, bool, list[str] | None]] = []
        self._anchor_href = ""
        self._anchor_text: list[str] = []
        self._heading_tag = ""
        self._heading_text: list[str] = []
        self._heading_excluded = False

    @staticmethod
    def _normalized_role(role: str) -> str:
        return re.sub(r"[^a-z0-9]+", "-", role.casefold()).strip("-")

    @classmethod
    def _is_article_body_role(cls, role: str) -> bool:
        # Publisher navigation often labels a link or input "full-text". These
        # controls advertise the article but do not contain its body.
        tag_name = str(role).split(None, 1)[0].casefold() if role else ""
        if tag_name in {"a", "button", "input", "label", "option", "select"}:
            return False
        normalized = cls._normalized_role(role)
        return any(marker in normalized for marker in _ARTICLE_BODY_ROLE_MARKERS)

    @classmethod
    def _is_excluded_body_role(cls, role: str) -> bool:
        normalized = cls._normalized_role(role)
        return any(marker in normalized for marker in _BODY_EXCLUSION_ROLE_MARKERS)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        name = tag.lower()
        values = {str(key).lower(): str(value or "") for key, value in attrs}
        role = " ".join(
            filter(
                None,
                (name, values.get("id"), values.get("class"), values.get("itemprop")),
            )
        ).casefold()
        body_role = self._is_article_body_role(role)
        interactive = name in {"a", "button", "input", "label", "option", "select"}
        if (
            name in {"article", "section", "main"}
            or body_role
            or (
                not interactive
                and any(
                    marker in role
                    for marker in (
                        "abstract",
                        "full-text",
                        "fulltext",
                        "article-body",
                        "article-content",
                    )
                )
            )
        ):
            self.roles.append(role)

        parent_in_body = self._context_stack[-1][1] if self._context_stack else False
        parent_excluded = self._context_stack[-1][2] if self._context_stack else False
        in_article_body = parent_in_body or body_role
        excluded_role = self._is_excluded_body_role(role)
        excluded_tag = name in {"aside", "footer", "header", "nav", "script", "style", "noscript"}
        excluded = parent_excluded or excluded_role or excluded_tag
        if body_role:
            self.article_body_region_count += 1
        paragraph = [] if name == "p" and in_article_body and not excluded else None
        if name not in _VOID_HTML_TAGS:
            self._context_stack.append((name, in_article_body, excluded, paragraph))

        if name == "meta":
            key = values.get("name") or values.get("property") or values.get("itemprop")
            if key and values.get("content"):
                self.meta[key.casefold()] = values["content"]
        if name == "a" and values.get("href"):
            self._anchor_href = values["href"]
            self._anchor_text = []
        if name in {"h1", "h2", "h3", "h4", "h5", "h6"}:
            self._heading_tag = name
            self._heading_text = []
            self._heading_excluded = excluded

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.handle_starttag(tag, attrs)
        self.handle_endtag(tag)

    def handle_data(self, data: str) -> None:
        if self._anchor_href:
            self._anchor_text.append(data)
        if self._heading_tag:
            self._heading_text.append(data)
        if self._context_stack and not self._context_stack[-1][2]:
            for _, _, _, paragraph in self._context_stack:
                if paragraph is not None:
                    paragraph.append(data)

    def handle_endtag(self, tag: str) -> None:
        name = tag.lower()
        if name == "a":
            self._finish_anchor()
        if name == self._heading_tag:
            self._finish_heading()
        for index in range(len(self._context_stack) - 1, -1, -1):
            if self._context_stack[index][0] == name:
                for _, _, _, paragraph in reversed(self._context_stack[index:]):
                    if paragraph is not None:
                        self._finish_body_paragraph(paragraph)
                del self._context_stack[index:]
                break

    def _finish_anchor(self) -> None:
        if self._anchor_href:
            self.anchors.append((self._anchor_href, " ".join(self._anchor_text).strip()))
        self._anchor_href = ""
        self._anchor_text = []

    def _finish_heading(self) -> None:
        heading = " ".join(self._heading_text).strip()
        if heading:
            self.headings.append(heading)
            if not self._heading_excluded:
                self.non_abstract_headings.append(heading)
        self._heading_tag = ""
        self._heading_text = []
        self._heading_excluded = False

    def _finish_body_paragraph(self, paragraph: list[str]) -> None:
        text = re.sub(r"\s+", " ", "".join(paragraph)).strip()
        if text:
            self.article_body_paragraph_count += 1
            self.article_body_paragraph_chars += len(text)

    def finish_open_body_paragraphs(self) -> None:
        """Count readable body paragraphs whose publisher HTML omitted closing tags."""

        for _, _, _, paragraph in reversed(self._context_stack):
            if paragraph is not None:
                self._finish_body_paragraph(paragraph)
        self._context_stack.clear()


def _html_evidence(content: bytes) -> _HtmlEvidenceParser:
    parser = _HtmlEvidenceParser()
    try:
        parser.feed(bytes(content)[:_CLASSIFY_BYTE_LIMIT].decode("utf-8", errors="ignore"))
        parser.close()
        parser.finish_open_body_paragraphs()
    except Exception:
        # A malformed page should fall back to the existing high-recall
        # classifier rather than make a successful download unreadable.
        return _HtmlEvidenceParser()
    return parser


_SUBSCRIPTION_PREVIEW_NOTICE = "this is a preview of subscription content"
_CORE_ARTICLE_SECTION_TITLES = {
    "background",
    "case presentation",
    "conclusion",
    "conclusions",
    "discussion",
    "experimental design",
    "experimental procedures",
    "introduction",
    "materials and methods",
    "methods",
    "observations",
    "results",
    "results and discussion",
    "study design",
}
_PREVIEW_NONBODY_ROLE_MARKERS = (
    *_BODY_EXCLUSION_ROLE_MARKERS,
    "access",
    "buybox",
    "caption",
    "data-availability",
    "ethics",
    "figure",
    "peer-review",
    "preview",
    "related",
    "recommendation",
    "rights",
    "similar",
    "source-data",
    "subscription",
    "supplementary",
)


def _is_preview_nonbody_node(node: object) -> bool:
    attrs = getattr(node, "attrs", {})
    if not isinstance(attrs, dict):
        attrs = {}
    values = [str(getattr(node, "name", "") or "")]
    for key in ("id", "class", "itemprop", "role", "data-title"):
        value = attrs.get(key, "")
        values.extend(str(item) for item in value) if isinstance(value, list) else values.append(
            str(value)
        )
    role = re.sub(r"[^a-z0-9]+", "-", " ".join(values).casefold())
    return any(marker in role for marker in _PREVIEW_NONBODY_ROLE_MARKERS)


def _has_substantive_html_body_section(content: bytes) -> bool:
    """Require a core section and prose, not abstract/access/caption text."""

    from bs4 import BeautifulSoup

    soup = BeautifulSoup(bytes(content)[:_CLASSIFY_BYTE_LIMIT], "html.parser")
    for heading in soup.find_all(re.compile(r"^h[2-6]$")):
        title = re.sub(r"\s+", " ", heading.get_text(" ", strip=True)).casefold()
        title = re.sub(r"^\s*\d+(?:\.\d+)*[\s.)-]*", "", title).replace("&", "and")
        if title not in _CORE_ARTICLE_SECTION_TITLES:
            continue
        section = heading.find_parent("section")
        if section is None or any(
            _is_preview_nonbody_node(node) for node in [section, *section.parents]
        ):
            continue
        paragraphs = []
        for paragraph in section.find_all("p"):
            path = []
            parent = paragraph.parent
            while parent is not None and parent is not section:
                path.append(parent)
                parent = parent.parent
            if any(_is_preview_nonbody_node(node) for node in path):
                continue
            value = re.sub(r"\s+", " ", paragraph.get_text(" ", strip=True)).strip()
            if value:
                paragraphs.append(value)
        if len(paragraphs) >= 2 and sum(map(len, paragraphs)) >= 500:
            return True
    return False


class _FulltextAssetLinkParser(HTMLParser):
    """Collect linked article assets only from semantic main/article regions.

    Publisher chrome and reference lists are excluded. Images count as figure
    assets only when their DOM ancestor is an explicit figure element or a
    figure-like container; arbitrary page images such as logos are ignored.
    """

    _VOID = frozenset(
        {
            "area",
            "base",
            "br",
            "col",
            "embed",
            "hr",
            "img",
            "input",
            "link",
            "meta",
            "param",
            "source",
            "track",
            "wbr",
        }
    )
    _REFERENCE_MARKERS = (
        "ref-list",
        "reference-list",
        "references",
        "bibliography",
        "citation-list",
        "cited-by",
        "similar-articles",
    )
    _ARTICLE_BODY_MARKERS = (
        "article-body",
        "article-content",
        "articlebody",
        "article-section",
        "full-text",
        "fulltext",
        "main-article-body",
    )
    _IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".gif", ".svg", ".webp", ".eps")
    _ATTACHMENT_SUFFIXES = (
        ".xlsx",
        ".xls",
        ".csv",
        ".tsv",
        ".zip",
        ".docx",
        ".doc",
        ".pptx",
        ".ppt",
        ".txt",
        ".xml",
    )

    def __init__(self, base_url: str, limit: int) -> None:
        super().__init__(convert_charrefs=True)
        self.base_url = base_url
        self.limit = max(1, int(limit))
        self.stack: list[dict[str, object]] = []
        self.open_anchors: list[dict[str, object]] = []
        self.links: list[dict[str, str]] = []
        self._figure_number = 0

    @staticmethod
    def _role(name: str, values: dict[str, str]) -> str:
        return " ".join(
            (
                name,
                values.get("id", ""),
                values.get("class", ""),
                values.get("itemprop", ""),
                values.get("role", ""),
            )
        ).casefold()

    @classmethod
    def _is_reference(cls, role: str) -> bool:
        normalized = re.sub(r"[^a-z0-9]+", "-", role.casefold())
        return any(marker in normalized for marker in cls._REFERENCE_MARKERS)

    @classmethod
    def _is_article_body(cls, role: str) -> bool:
        normalized = re.sub(r"[^a-z0-9]+", "-", role.casefold())
        return any(marker in normalized for marker in cls._ARTICLE_BODY_MARKERS)

    @classmethod
    def _is_figure(cls, name: str, values: dict[str, str]) -> bool:
        if name == "figure":
            return True
        identifier = values.get("id", "").casefold()
        classes = set(values.get("class", "").casefold().split())
        itemprop = values.get("itemprop", "").casefold().split()
        return (
            identifier.startswith(("fig", "figure"))
            or bool(classes.intersection({"fig", "figure", "figure-wrap", "figure-container"}))
            or "figure" in itemprop
        )

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        name = tag.casefold()
        values = {str(key).casefold(): str(value or "") for key, value in attrs}
        parent = self.stack[-1] if self.stack else {}
        role = self._role(name, values)
        parent_excluded = bool(parent.get("excluded"))
        excluded = (
            parent_excluded
            or name in {"header", "nav", "footer", "script", "style", "noscript"}
            or self._is_reference(role)
        )
        in_scope = (
            bool(parent.get("in_scope"))
            or name in {"main", "article"}
            or self._is_article_body(role)
        )
        scope = parent.get("scope")
        if name in {"main", "article"}:
            scope = f"{name}#{values.get('id')}" if values.get("id") else name
        elif self._is_article_body(role):
            class_name = values.get("class", "").split()
            marker = next(
                (
                    item
                    for item in class_name
                    if any(token in item.casefold() for token in self._ARTICLE_BODY_MARKERS)
                ),
                "article-body",
            )
            scope = f"{name}.{marker}"
        figure = parent.get("figure")
        owns_figure = False
        if in_scope and not excluded and self._is_figure(name, values):
            self._figure_number += 1
            identifier = values.get("id") or f"figure[{self._figure_number}]"
            figure = {"id": identifier, "text": [], "images": [], "anchors": [], "scope": scope}
            owns_figure = True
        context: dict[str, object] = {
            "name": name,
            "in_scope": in_scope,
            "excluded": excluded,
            "scope": scope,
            "figure": figure,
            "figure_owner": owns_figure,
        }

        if name == "img" and in_scope and not excluded and isinstance(figure, dict):
            href = values.get("src") or values.get("data-src") or values.get("data-original") or ""
            if not href and values.get("srcset"):
                href = values["srcset"].split(",", 1)[0].strip().split(" ", 1)[0]
            if href:
                figure.setdefault("images", []).append(
                    {"href": href, "label": values.get("alt") or values.get("title") or ""}
                )

        if name == "a" and values.get("href"):
            self.open_anchors.append(
                {
                    "href": values["href"],
                    "title": values.get("title") or values.get("aria-label") or "",
                    "text": [],
                    "in_scope": in_scope and not excluded,
                    "figure": figure if in_scope and not excluded else None,
                    "scope": scope,
                }
            )

        if name not in self._VOID:
            self.stack.append(context)

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.handle_starttag(tag, attrs)
        if tag.casefold() not in self._VOID:
            self.handle_endtag(tag)

    def handle_data(self, data: str) -> None:
        if self.open_anchors:
            self.open_anchors[-1].setdefault("text", []).append(data)
        if self.stack:
            figure = self.stack[-1].get("figure")
            if isinstance(figure, dict):
                figure.setdefault("text", []).append(data)

    def handle_endtag(self, tag: str) -> None:
        name = tag.casefold()
        if name == "a" and self.open_anchors:
            self._finish_anchor(self.open_anchors.pop())
        match = next(
            (i for i in range(len(self.stack) - 1, -1, -1) if self.stack[i].get("name") == name),
            None,
        )
        if match is None:
            return
        removed = self.stack[match:]
        del self.stack[match:]
        for context in reversed(removed):
            if context.get("figure_owner"):
                figure = context.get("figure")
                if isinstance(figure, dict):
                    self._finish_figure(figure)

    @staticmethod
    def _label(anchor: dict[str, object]) -> str:
        text = " ".join("".join(anchor.get("text", [])).split())
        return (text or str(anchor.get("title") or anchor.get("href") or ""))[:240]

    def _absolute(self, href: str) -> str:
        url = urljoin(self.base_url, href.strip())
        parsed = urlsplit(url)
        if parsed.scheme.casefold() not in {"http", "https"} or not parsed.netloc:
            return ""
        if href.strip().startswith("#"):
            return ""
        return url

    def _append(self, href: str, *, label: str, kind: str, source_location: str) -> None:
        url = self._absolute(href)
        if (
            not url
            or len(self.links) >= self.limit
            or any(str(row.get("url")) == url for row in self.links)
        ):
            return
        self.links.append(
            {
                "url": url,
                "label": " ".join(label.split())[:240],
                "kind": kind,
                "link_kind": kind,
                "observed_href": href,
                "source_location": source_location,
                "origin": "html",
            }
        )

    def _finish_anchor(self, anchor: dict[str, object]) -> None:
        if not anchor.get("in_scope"):
            return
        href = str(anchor.get("href") or "").strip()
        if not href:
            return
        label = self._label(anchor)
        figure = anchor.get("figure")
        if isinstance(figure, dict):
            path = urlsplit(urljoin(self.base_url, href)).path.casefold()
            if (
                path.endswith(self._IMAGE_SUFFIXES)
                or "/figure/" in path
                or re.search(r"/(?:fig|figure)[^/]*(?:/|$)", path)
            ):
                figure.setdefault("anchors", []).append({"href": href, "label": label})
            return

        resolved_url = urljoin(self.base_url, href)
        low = (href + " " + label + " " + str(anchor.get("title") or "")).casefold()
        path = urlsplit(resolved_url).path.casefold()
        zenodo_dataset_marker = bool(
            re.search(
                r"(?:10\.5281/zenodo\.\d+|zenodo\.org/(?:records?|record|api/records)/\d+)",
                resolved_url,
                re.IGNORECASE,
            )
        )
        attachment_marker = any(
            marker in low for marker in ("supplement", "supporting", "source data", "attachment")
        )
        pdf_marker = ".pdf" in path or "download pdf" in low or low.strip().endswith(" pdf")
        if zenodo_dataset_marker:
            kind = "external_dataset"
        elif attachment_marker or path.endswith(self._ATTACHMENT_SUFFIXES):
            kind = "attachment"
        elif pdf_marker:
            kind = "pdf"
            # A naked external PDF in article prose may be a cited paper. Only
            # expose it when the anchor text/title says PDF/download, or it is
            # a same-host PDF route nested under this article's path.
            url = urljoin(self.base_url, href)
            same_host = urlsplit(url).netloc.casefold() == urlsplit(self.base_url).netloc.casefold()
            base_path = urlsplit(self.base_url).path.rstrip("/")
            anchor_text = (label + " " + str(anchor.get("title") or "")).casefold()
            explicit_pdf_label = "pdf" in anchor_text or "download" in anchor_text
            same_article_pdf = (
                same_host and bool(base_path) and path.startswith(base_path + "/pdf/")
            )
            if ".pdf" in path and not (explicit_pdf_label or same_article_pdf):
                return
        elif any(marker in low for marker in ("full-text", "fulltext", "full text")):
            kind = "article"
        else:
            return
        scope = str(anchor.get("scope") or "article")
        self._append(href, label=label, kind=kind, source_location=f"{scope}/a")

    def finish_open_contexts(self) -> None:
        """Retain figures when a publisher page omits a closing tag."""
        for anchor in reversed(self.open_anchors):
            self._finish_anchor(anchor)
        self.open_anchors.clear()
        for context in reversed(self.stack):
            if context.get("figure_owner"):
                figure = context.get("figure")
                if isinstance(figure, dict):
                    self._finish_figure(figure)
        self.stack.clear()

    def _finish_figure(self, figure: dict[str, object]) -> None:
        identifier = str(figure.get("id") or "figure")
        caption = " ".join("".join(figure.get("text", [])).split())
        caption = re.sub(r"\bOpen in a new tab\b", "", caption, flags=re.IGNORECASE).strip()
        label = caption[:240] or identifier
        source = f"figure#{identifier}"
        for item in figure.get("images", []):
            if isinstance(item, dict) and item.get("href"):
                self._append(
                    str(item["href"]),
                    label=label or str(item.get("label") or ""),
                    kind="figure",
                    source_location=source + "/img",
                )
        for item in figure.get("anchors", []):
            if isinstance(item, dict) and item.get("href"):
                self._append(
                    str(item["href"]),
                    label=str(item.get("label") or label),
                    kind="figure",
                    source_location=source + "/a",
                )


def extract_fulltext_asset_links(
    content: bytes, *, base_url: str = "", limit: int = 64
) -> list[dict[str, str]]:
    """Discover article PDF, supplementary, and figure links in saved fulltext HTML.

    Unlike landing-page discovery, this only accepts links within main,
    article, or an explicit article-body wrapper. It can therefore be run
    over an already acquired local HTML asset during resume without another
    network request. Figure images are taken from figure DOM nodes only.
    """
    parser = _FulltextAssetLinkParser(base_url, limit)
    try:
        parser.feed(bytes(content).decode("utf-8", errors="ignore"))
        parser.close()
        parser.finish_open_contexts()
    except (OSError, ValueError, TypeError, KeyError):
        return []
    return parser.links[: max(1, int(limit))]


def extract_article_links(
    content: bytes, *, base_url: str = "", limit: int = 32
) -> list[dict[str, str]]:
    """Expose bounded article/PDF/supplement links found on a landing page."""
    evidence = _html_evidence(content)
    links: list[dict[str, str]] = []
    seen_urls: set[str] = set()
    for href, label in evidence.anchors:
        url = urljoin(base_url, href)
        parsed = urlsplit(url)
        if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc:
            continue
        hint = f"{href} {label}".casefold()
        if not any(
            marker in hint
            for marker in (
                "full-text",
                "fulltext",
                "full text",
                ".pdf",
                "download pdf",
                "supplement",
                "supporting",
                "source data",
                "attachment",
                ".xml",
            )
        ):
            continue
        if any(
            marker in hint for marker in ("supplement", "supporting", "source data", "attachment")
        ):
            kind = "attachment"
        elif ".pdf" in hint or "download pdf" in hint:
            kind = "pdf"
        else:
            kind = "article"
        if url in seen_urls:
            continue
        seen_urls.add(url)
        links.append({"url": url, "label": " ".join(label.split())[:240], "kind": kind})
        if len(links) >= max(1, int(limit)):
            break
    return links


def extract_article_metadata(
    content: bytes, *, base_url: str = "", limit: int = 8
) -> dict[str, str]:
    """Return bounded article metadata links observed in HTML ``meta`` tags."""
    evidence = _html_evidence(content)
    metadata: dict[str, str] = {}
    for key in ("citation_pdf_url", "citation_fulltext_html_url", "citation_abstract_html_url"):
        value = urljoin(base_url, evidence.meta.get(key, ""))
        parsed = urlsplit(value)
        if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc:
            continue
        metadata[key] = value
        if len(metadata) >= max(1, int(limit)):
            break
    return metadata


def is_article_landing_page(content: bytes, content_type: str = "", url: str = "") -> bool:
    """Recognise an abstract/article landing page with links to the body.

    This uses page structure rather than a DOI or provider name: an abstract
    region, navigational full-text/PDF/attachment links, and no substantive
    article sections.  A real full-text page can still contain paywall words;
    it is accepted when the shared content validator sees its body structure.
    """
    lowered_type = str(content_type or "").lower()
    head = bytes(content)[:16_384].lower()
    if "html" not in lowered_type and not any(marker in head for marker in HTML_MARKERS):
        return False
    visible_text = extract_markup_text(bytes(content)[:_CLASSIFY_BYTE_LIMIT]).casefold()
    if _SUBSCRIPTION_PREVIEW_NOTICE in visible_text and not _has_substantive_html_body_section(
        content
    ):
        return True
    evidence = _html_evidence(content)
    roles = evidence.roles
    abstract = any("abstract" in role for role in roles) or "citation_abstract" in evidence.meta
    non_abstract = [
        role
        for role in roles
        if "abstract" not in role
        and not any(marker in role for marker in ("footnote", "author-information", "citation"))
    ]
    links = extract_article_links(content, base_url=url)
    has_body_link = bool(links) or any(
        any(
            marker in f"{href} {label}".casefold()
            for marker in (
                "full-text",
                "fulltext",
                "full text",
                ".pdf",
                "download pdf",
                "supplement",
                "supporting",
                "source data",
                "attachment",
                ".xml",
            )
        )
        for href, label in evidence.anchors
    )
    has_fulltext_region = any(_HtmlEvidenceParser._is_article_body_role(role) for role in roles)
    substantive_headings = any(
        "abstract" not in heading.casefold()
        and any(marker in heading.casefold() for marker in _SECTION_MARKERS)
        for heading in evidence.non_abstract_headings
    )
    return (
        abstract
        and has_body_link
        and not has_fulltext_region
        and not substantive_headings
        and len(non_abstract) <= 1
    )


_TAG_RE = re.compile(rb"<[^>]+>")
_SCRIPT_RE = re.compile(rb"<(script|style|noscript)\b.*?</\1>", re.IGNORECASE | re.DOTALL)
_OAI_PMH_ROOT_RE = re.compile(rb"<(?:[a-z_][\w.-]*:)?oai-pmh(?=[\s>])", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class ContentValidation:
    """Validation evidence without treating headers or HTTP status as proof."""

    status: DownloadStatus
    reason: str
    bytes_received: int
    page_count: int | None = None
    content_type: str = ""
    content_kind: str = ARTICLE_PDF
    text_chars: int = 0
    section_markers: int = 0

    @property
    def valid(self) -> bool:
        return self.status is DownloadStatus.SUCCESS


def validate_jpeg_asset_bytes(
    content: bytes | bytearray | memoryview,
    *,
    content_type: str = "",
    url: str = "",
) -> ContentValidation:
    """Validate a JPEG media asset without classifying it as article text.

    This deliberately stays separate from ``validate_article_bytes``: a JPEG
    can be a readable source image, but it is never article full text.
    """
    try:
        body = bytes(content)
    except (OSError, ValueError, TypeError):
        body = b""
    received = len(body)
    if not body:
        return ContentValidation(
            status=DownloadStatus.HTML_OR_CHALLENGE,
            reason="The response body is empty, not a JPEG image.",
            bytes_received=0,
            content_type=str(content_type or ""),
            content_kind=LANDING_OR_CHALLENGE,
        )

    try:
        from PIL import Image
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(BytesIO(body)) as image:
                if image.format != "JPEG":
                    raise ValueError(
                        f"decoded image format is {image.format or 'unknown'}, not JPEG"
                    )
                image.verify()
            # verify() checks container integrity without decoding pixels. Load
            # a second instance so corrupt scan data cannot pass as readable.
            with Image.open(BytesIO(body)) as image:
                if image.format != "JPEG":
                    raise ValueError(
                        f"decoded image format is {image.format or 'unknown'}, not JPEG"
                    )
                image.load()
    except Exception as exc:
        blocked = is_automation_blocked(body, content_type)
        status = (
            DownloadStatus.AUTOMATION_BLOCKED_BROWSER_AVAILABLE
            if blocked
            else DownloadStatus.HTML_OR_CHALLENGE
        )
        reason = (
            "The response is a login or automation challenge, not a JPEG image."
            if blocked
            else f"The response is not a decodable JPEG image ({type(exc).__name__})."
        )
        return ContentValidation(
            status=status,
            reason=reason,
            bytes_received=received,
            content_type=str(content_type or ""),
            content_kind=LANDING_OR_CHALLENGE,
        )

    return ContentValidation(
        status=DownloadStatus.SUCCESS,
        reason="The response decodes as a JPEG image; it is a media asset, not article full text.",
        bytes_received=received,
        content_type=str(content_type or ""),
        content_kind=JPEG_IMAGE,
    )


def extract_markup_text(content: bytes) -> str:
    """Strip markup and scripts so section headings can be counted."""

    body = bytes(content)[:_CLASSIFY_BYTE_LIMIT]
    body = _SCRIPT_RE.sub(b" ", body)
    text = _TAG_RE.sub(b" ", body).decode("utf-8", errors="ignore")
    return re.sub(r"\s+", " ", text).strip()


def _section_marker_count(text: str) -> int:
    lowered = text.lower()
    return sum(1 for marker in _SECTION_MARKERS if marker in lowered)


def _is_oai_pmh_document(content: bytes) -> bool:
    """Recognize an OAI-PMH root after an optional XML prolog, without parsing DTDs."""

    payload = bytes(content)
    if payload.startswith(b"\xef\xbb\xbf"):
        payload = payload[3:]
    payload = payload.lstrip()
    while payload.startswith((b"<?", b"<!--")):
        terminator = b"?>" if payload.startswith(b"<?") else b"-->"
        end = payload.find(terminator)
        if end < 0:
            return False
        payload = payload[end + len(terminator) :].lstrip()
    return _OAI_PMH_ROOT_RE.match(payload) is not None


def _jats_article_body(content: bytes) -> bytes | None:
    """Return an explicit JATS article body, including PMC OAI records.

    The PMC OAI-PMH service wraps a namespaced JATS article in ``OAI-PMH``;
    require its reuse set and exactly one article before treating that wrapper
    as a scientific body.  This inspects the complete input bytes directly and never
    resolves an external DTD or entity.
    """

    payload = bytes(content)
    stripped = payload.lstrip()
    lowered = stripped.lower()
    is_oai = _is_oai_pmh_document(payload)
    if is_oai:
        if (
            re.search(
                rb"<(?:[A-Za-z_][\w.-]*:)?setSpec(?:\s[^>]*)?>\s*pmc-open\s*</(?:[A-Za-z_][\w.-]*:)?setSpec\s*>",
                payload,
                re.IGNORECASE | re.DOTALL,
            )
            is None
        ):
            return None
    elif not lowered.startswith((b"<?xml", b"<!doctype", b"<article", b"<pmc-articleset")):
        return None

    article_open = re.compile(rb"<(?:[A-Za-z_][\w.-]*:)?article(?=[\s>])", re.IGNORECASE)
    articles = list(article_open.finditer(payload))
    if not articles or (is_oai and len(articles) != 1):
        return None
    article = articles[0]
    closing_article = re.search(
        rb"</(?:[A-Za-z_][\w.-]*:)?article\s*>",
        payload[article.start() :],
        re.IGNORECASE,
    )
    if closing_article is None:
        return None
    article_bytes = payload[article.start() : article.start() + closing_article.end()]
    body_match = re.search(
        rb"<(?:[A-Za-z_][\w.-]*:)?body\b[^>]*>(.*?)</(?:[A-Za-z_][\w.-]*:)?body\s*>",
        article_bytes,
        re.IGNORECASE | re.DOTALL,
    )
    if body_match is None or not extract_markup_text(body_match.group(1)):
        return None
    return body_match.group(1)


def _looks_like_jats(head: bytes) -> bool:
    """Whether the response is a JATS document or PMC OAI record."""

    payload = bytes(head)[:_CLASSIFY_BYTE_LIMIT]
    lowered = payload.lstrip().lower()
    if b"<html" in lowered:
        return False
    if _is_oai_pmh_document(payload):
        return True
    if not lowered.startswith((b"<?xml", b"<!doctype", b"<article", b"<pmc-articleset")):
        return False
    return (
        re.search(rb"<(?:[A-Za-z_][\w.-]*:)?article(?=[\s>])", payload, re.IGNORECASE) is not None
        or b"<pmc-articleset" in lowered
    )


def classify_article_content(
    content: bytes, content_type: str = "", url: str = ""
) -> tuple[str, int, int]:
    """Classify a non-PDF body, returning its kind, text size and heading count."""

    body = bytes(content)
    if url and is_index_host(url):
        text = extract_markup_text(body)
        return LANDING_OR_CHALLENGE, len(text), _section_marker_count(text)
    if _looks_like_jats(body):
        # A JATS/OAI record stays in the XML branch even when it contains only
        # front matter or is not reusable; never fall through to loose HTML
        # heading heuristics for an abstract or metadata record.
        article_body = _jats_article_body(body)
        if article_body is None:
            return LANDING_OR_CHALLENGE, 0, 0
        text = extract_markup_text(article_body)
        if text:
            return FULLTEXT_XML, len(text), _section_marker_count(text)
        return LANDING_OR_CHALLENGE, 0, 0
    # Publisher landing pages often contain the paper title, abstract, author
    # metadata, and navigation labels such as "Results" or "Supplementary".
    # Those words can satisfy the broad section-marker heuristic below even
    # though the article body is absent.  Use the structural landing-page
    # evidence before accepting the loose text fallback; this keeps the
    # original page available for link discovery without presenting it as
    # article full text.
    if is_article_landing_page(body, content_type, url):
        text = extract_markup_text(body)
        return LANDING_OR_CHALLENGE, len(text), _section_marker_count(text)
    text = extract_markup_text(body)
    markers = _section_marker_count(text)
    evidence = _html_evidence(body)
    if evidence.article_body_region_count:
        # Semantic body wrappers are common on PMC pages.  They can also
        # contain only an abstract and references, so count readable
        # paragraphs only after excluding those non-body regions.
        if (
            evidence.article_body_paragraph_count >= 2
            and evidence.article_body_paragraph_chars >= _MIN_FULLTEXT_CHARS
        ):
            return FULLTEXT_HTML, len(text), markers
        return LANDING_OR_CHALLENGE, len(text), markers
    if len(text) >= _MIN_FULLTEXT_CHARS and markers >= _MIN_SECTION_MARKERS:
        return FULLTEXT_HTML, len(text), markers
    return LANDING_OR_CHALLENGE, len(text), markers


def looks_like_fulltext(content: bytes, content_type: str = "", url: str = "") -> bool:
    """Whether the body carries article full text the parser can read."""

    return classify_article_content(content, content_type, url)[0] in {FULLTEXT_XML, FULLTEXT_HTML}


def _body_text(content: bytes, limit: int = 16_384) -> str:
    return content[:limit].decode("utf-8", errors="ignore").lower()


def is_html_or_challenge(content: bytes, content_type: str = "") -> bool:
    """Return whether a non-PDF body looks like HTML, login, or a challenge."""

    lowered_type = str(content_type or "").lower()
    if "html" in lowered_type or "xhtml" in lowered_type:
        return True
    lowered_bytes = content[:16_384].lower()
    if any(marker in lowered_bytes for marker in HTML_MARKERS):
        return True
    text = lowered_bytes.decode("utf-8", errors="ignore")
    return any(marker in text for marker in AUTH_MARKERS + BLOCK_MARKERS)


def is_automation_blocked(content: bytes, content_type: str = "") -> bool:
    """Identify a browser/challenge response without attempting to bypass it."""

    text = _body_text(content)
    lowered_type = str(content_type or "").lower()
    return ("html" in lowered_type and any(marker in text for marker in BLOCK_MARKERS)) or any(
        marker in text for marker in BLOCK_MARKERS
    )


def classify_non_pdf_response(
    *,
    http_status: int | None = None,
    content_type: str = "",
    content: bytes = b"",
    url: str = "",
) -> DownloadStatus:
    """Classify a response before any browser fallback is considered."""

    if http_status == 429 or any(
        marker in _body_text(content) for marker in ("too many requests", "rate limit")
    ):
        return DownloadStatus.RATE_LIMITED
    if http_status in {401, 407, 451}:
        return DownloadStatus.AUTH_REQUIRED
    if http_status == 403:
        return DownloadStatus.AUTOMATION_BLOCKED_BROWSER_AVAILABLE
    # Ahead of the challenge check: publishers print "subscribe" and load
    # Cloudflare scripts on pages that still carry the whole article, and a
    # challenge page never carries a full section structure.
    if looks_like_fulltext(content, content_type, url):
        return DownloadStatus.SUCCESS
    if is_automation_blocked(content, content_type):
        return DownloadStatus.AUTOMATION_BLOCKED_BROWSER_AVAILABLE
    return DownloadStatus.HTML_OR_CHALLENGE


def _readable_page_count(content: bytes) -> int | None:
    """Best-effort page parsing used as evidence, never as a false success."""

    try:
        from pypdf import PdfReader
    except (OSError, ValueError, TypeError, KeyError):
        return None
    try:
        return len(PdfReader(BytesIO(content), strict=False).pages)
    except Exception:
        # Some valid publisher PDFs use features not supported by the optional
        # parser version.  The independent header/EOF checks remain the gate.
        return None


def validate_article_bytes(
    content: bytes | bytearray | memoryview,
    *,
    content_type: str = "",
    expected_length: int | None = None,
    url: str = "",
) -> ContentValidation:
    """Validate a downloaded body: a PDF, article XML, or full-text HTML."""

    try:
        body = bytes(content)
    except (OSError, ValueError, TypeError):
        body = b""
    received = len(body)
    if not body:
        return ContentValidation(
            status=DownloadStatus.TRUNCATED_PDF,
            reason="The response body is empty.",
            bytes_received=0,
            content_type=str(content_type or ""),
        )

    stripped = body.lstrip()
    if not stripped.startswith(b"%PDF"):
        kind, text_chars, markers = classify_article_content(body, content_type, url)
        if kind in {FULLTEXT_XML, FULLTEXT_HTML}:
            return ContentValidation(
                status=DownloadStatus.SUCCESS,
                reason=(
                    f"The body is article full text as {kind}: {text_chars} characters of text "
                    f"across {markers} of the expected section headings."
                ),
                bytes_received=received,
                content_type=str(content_type or ""),
                content_kind=kind,
                text_chars=text_chars,
                section_markers=markers,
            )
        status = classify_non_pdf_response(content=body, content_type=content_type, url=url)
        return ContentValidation(
            status=status,
            reason=(
                "The response body is neither a PDF nor article full text: "
                f"{text_chars} characters of text across {markers} of the expected section headings."
            ),
            bytes_received=received,
            content_type=str(content_type or ""),
            content_kind=LANDING_OR_CHALLENGE,
            text_chars=text_chars,
            section_markers=markers,
        )

    if expected_length is not None and expected_length > received:
        return ContentValidation(
            status=DownloadStatus.TRUNCATED_PDF,
            reason=f"The body ended at {received} bytes; expected {expected_length}.",
            bytes_received=received,
            content_type=str(content_type or ""),
        )

    eof_index = body.rfind(b"%%EOF")
    if eof_index < 0:
        return ContentValidation(
            status=DownloadStatus.TRUNCATED_PDF,
            reason="The PDF has no %%EOF marker.",
            bytes_received=received,
            content_type=str(content_type or ""),
        )
    if received - eof_index > 4096:
        return ContentValidation(
            status=DownloadStatus.TRUNCATED_PDF,
            reason="The %%EOF marker is not near the end of the body.",
            bytes_received=received,
            content_type=str(content_type or ""),
        )

    page_count = _readable_page_count(body)
    return ContentValidation(
        status=DownloadStatus.SUCCESS,
        reason="The body has a %PDF signature and a terminal %%EOF marker.",
        bytes_received=received,
        page_count=page_count,
        content_type=str(content_type or ""),
    )


def validate_article_file(
    path: str | Path, *, expected_length: int | None = None
) -> ContentValidation:
    """Read and validate a stored article body without trusting its extension."""

    file_path = Path(path)
    try:
        content = file_path.read_bytes()
    except Exception as exc:
        return ContentValidation(
            status=DownloadStatus.TRUNCATED_PDF,
            reason=f"Could not read the stored article body: {exc}",
            bytes_received=0,
        )
    return validate_article_bytes(content, expected_length=expected_length)


__all__ = [
    "ARTICLE_PDF",
    "ContentValidation",
    "FULLTEXT_HTML",
    "FULLTEXT_XML",
    "LANDING_OR_CHALLENGE",
    "classify_article_content",
    "classify_non_pdf_response",
    "extract_article_links",
    "extract_article_metadata",
    "extract_fulltext_asset_links",
    "extract_markup_text",
    "is_automation_blocked",
    "is_article_landing_page",
    "is_index_host",
    "is_html_or_challenge",
    "looks_like_fulltext",
    "validate_article_bytes",
    "validate_article_file",
]
