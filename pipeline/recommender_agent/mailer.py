"""Pluggable report delivery interface for RecommenderAgent.

Provides:
- `ReportDeliveryProvider` protocol for custom delivery integrations (e.g., SMTP,
  webhook, lab ticket system), configured via `RECOMMENDER_DELIVERY_PROVIDER`.
- `FileStagingDeliveryProvider` (default): records idempotent preview/staged
  delivery manifests into `SharedWorkspace` without sending emails.
- `SmtpDeliveryProvider` (optional): environment-configured SMTP transport
  attaching `report.pdf` (when present) and `report_markdown_path` only when
  explicitly enabled via `--allow-send-email`. Zero sender addresses, relays,
  or credentials are stored in source code.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from email.message import EmailMessage
from email.utils import formataddr
import hashlib
import importlib
import json
import os
from pathlib import Path
import smtplib
from typing import Any, Protocol, runtime_checkable

from pipeline.workspace.store import SharedWorkspace


def _env_map(env_file: Path | None = None) -> dict[str, str]:
    merged: dict[str, str] = {}
    if env_file is not None and env_file.is_file():
        try:
            from dotenv import dotenv_values

            for k, v in dotenv_values(env_file).items():
                if k and v is not None:
                    merged[str(k)] = str(v).strip().strip("\"'")
        except ImportError:
            for raw in env_file.read_text(encoding="utf-8", errors="replace").splitlines():
                line = raw.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, val = line.split("=", 1)
                if key.strip():
                    merged[key.strip()] = val.strip().strip("\"'")
    for k, v in os.environ.items():
        if k and v is not None:
            merged[str(k)] = str(v).strip().strip("\"'")
    return merged


@dataclass(frozen=True, slots=True)
class MailTransportConfig:
    host: str = ""
    port: int = 587
    username: str = ""
    password: str = ""
    sender_address: str = ""
    sender_name: str = "Agentic-TPH Recommender"
    use_starttls: bool = True
    use_ssl: bool = False
    timeout_seconds: int = 30

    @classmethod
    def from_env(cls, env_file: Path | None = None) -> "MailTransportConfig":
        vals = _env_map(env_file)
        return cls(
            host=vals.get("RECOMMENDER_MAIL_HOST", ""),
            port=int(vals.get("RECOMMENDER_MAIL_PORT") or "587"),
            username=vals.get("RECOMMENDER_MAIL_USER", ""),
            password=vals.get("RECOMMENDER_MAIL_PASSWORD", ""),
            sender_address=vals.get("RECOMMENDER_MAIL_FROM", ""),
            sender_name=vals.get("RECOMMENDER_MAIL_FROM_NAME", "Agentic-TPH Recommender"),
            use_starttls=vals.get("RECOMMENDER_MAIL_STARTTLS", "true").lower()
            in {"1", "true", "yes", "on"},
            use_ssl=vals.get("RECOMMENDER_MAIL_SSL", "false").lower() in {"1", "true", "yes", "on"},
            timeout_seconds=int(vals.get("RECOMMENDER_MAIL_TIMEOUT") or "30"),
        )

    def is_configured(self) -> bool:
        return bool(
            self.host.strip() and self.sender_address.strip() and "@" in self.sender_address
        )


def build_idempotency_key(researcher_id: str, target_ids: list[str]) -> str:
    canonical = f"{researcher_id.strip()}::" + ",".join(sorted(str(t) for t in target_ids))
    return "brief-" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:20]


@runtime_checkable
class ReportDeliveryProvider(Protocol):
    """Protocol for delivering or staging personalized recommendation reports."""

    def deliver(
        self,
        *,
        draft: Mapping[str, Any],
        email_draft_path: Path,
        target_ids: list[str],
        mode: str = "stage",
        recipient_override: str | None = None,
    ) -> dict[str, Any]:
        """Deliver, stage, or preview one recommendation brief and return a receipt dict."""


def _base_entry(
    *,
    draft: Mapping[str, Any],
    email_draft_path: Path,
    target_ids: list[str],
    recipient: str,
) -> dict[str, Any]:
    return {
        "researcher_id": str(draft["researcher_id"]),
        "recipient": recipient or None,
        "target_ids": list(target_ids),
        "subject": draft["subject"],
        "email_draft_path": str(email_draft_path),
        "report_markdown_path": draft.get("report_markdown_path"),
        "report_html_path": draft.get("report_html_path"),
        "report_pdf_path": draft.get("report_pdf_path"),
    }


def _build_email_message(
    *,
    config: MailTransportConfig,
    draft: Mapping[str, Any],
    recipient: str,
) -> EmailMessage:
    rid = str(draft["researcher_id"])
    msg = EmailMessage()
    msg["Subject"] = str(draft["subject"])
    msg["From"] = formataddr((config.sender_name, config.sender_address))
    msg["To"] = formataddr((str(draft.get("recipient_name") or rid), recipient))
    msg.set_content(str(draft["body_text"]))
    if draft.get("body_html"):
        msg.add_alternative(str(draft["body_html"]), subtype="html")

    pdf_raw = str(draft.get("report_pdf_path") or "").strip()
    if pdf_raw:
        pdf_path = Path(pdf_raw)
        if pdf_path.is_file():
            msg.add_attachment(
                pdf_path.read_bytes(),
                maintype="application",
                subtype="pdf",
                filename=f"{rid}_recommendation_report.pdf",
            )

    md_raw = str(draft.get("report_markdown_path") or "").strip()
    if md_raw:
        md_path = Path(md_raw)
        if md_path.is_file():
            msg.add_attachment(
                md_path.read_bytes(),
                maintype="text",
                subtype="markdown",
                filename=f"{rid}_recommendation_report.md",
            )
    return msg


class FileStagingDeliveryProvider:
    """Default open-source delivery provider: previews or stages drafts without sending email."""

    def __init__(self, *, shared_repo: SharedWorkspace | None = None) -> None:
        self.shared_repo = shared_repo

    def deliver(
        self,
        *,
        draft: Mapping[str, Any],
        email_draft_path: Path,
        target_ids: list[str],
        mode: str = "stage",
        recipient_override: str | None = None,
    ) -> dict[str, Any]:
        if mode not in {"preview", "stage", "send"}:
            raise ValueError(f"unsupported dispatch mode: {mode!r}")
        rid = str(draft["researcher_id"])
        recipient = str(recipient_override or draft.get("recipient_email") or "").strip()
        idem_key = build_idempotency_key(rid, target_ids)
        existing = (
            self.shared_repo.read_delivery_outbox().get(idem_key)
            if self.shared_repo is not None
            else None
        )
        if existing and existing.get("status") == "sent":
            return {
                "researcher_id": rid,
                "idempotency_key": idem_key,
                "status": "already_sent_skipped",
                "recipient": existing.get("recipient"),
            }
        entry_base = _base_entry(
            draft=draft,
            email_draft_path=email_draft_path,
            target_ids=target_ids,
            recipient=recipient,
        )
        if mode == "preview":
            return {**entry_base, "idempotency_key": idem_key, "status": "preview_ready"}
        status = "staged" if mode == "stage" else "staged_send_gate_disabled"
        record = {**entry_base, "status": status}
        if self.shared_repo is not None:
            self.shared_repo.upsert_delivery_outbox(idem_key, record)
        return {**record, "idempotency_key": idem_key}


class SmtpDeliveryProvider:
    """Optional SMTP delivery provider configured strictly via environment variables."""

    def __init__(
        self,
        config: MailTransportConfig,
        *,
        allow_send: bool = False,
        shared_repo: SharedWorkspace | None = None,
    ) -> None:
        self.config = config
        self.allow_send = bool(allow_send)
        self.shared_repo = shared_repo

    def deliver(
        self,
        *,
        draft: Mapping[str, Any],
        email_draft_path: Path,
        target_ids: list[str],
        mode: str = "stage",
        recipient_override: str | None = None,
    ) -> dict[str, Any]:
        if mode not in {"preview", "stage", "send"}:
            raise ValueError(f"unsupported dispatch mode: {mode!r}")
        rid = str(draft["researcher_id"])
        recipient = str(recipient_override or draft.get("recipient_email") or "").strip()
        idem_key = build_idempotency_key(rid, target_ids)

        existing = (
            self.shared_repo.read_delivery_outbox().get(idem_key)
            if self.shared_repo is not None
            else None
        )
        if existing and existing.get("status") == "sent":
            return {
                "researcher_id": rid,
                "idempotency_key": idem_key,
                "status": "already_sent_skipped",
                "recipient": existing.get("recipient"),
            }

        entry_base = _base_entry(
            draft=draft,
            email_draft_path=email_draft_path,
            target_ids=target_ids,
            recipient=recipient,
        )
        if mode == "preview":
            return {**entry_base, "idempotency_key": idem_key, "status": "preview_ready"}

        if mode == "stage" or not self.allow_send:
            status = "staged" if mode == "stage" else "staged_send_gate_disabled"
            record = {**entry_base, "status": status}
            if self.shared_repo is not None:
                self.shared_repo.upsert_delivery_outbox(idem_key, record)
            return {**record, "idempotency_key": idem_key}

        if not recipient or "@" not in recipient:
            record = {**entry_base, "status": "skipped_missing_recipient"}
            if self.shared_repo is not None:
                self.shared_repo.upsert_delivery_outbox(idem_key, record)
            return {**record, "idempotency_key": idem_key}

        if not self.config.is_configured():
            record = {**entry_base, "status": "failed_transport_unconfigured"}
            if self.shared_repo is not None:
                self.shared_repo.upsert_delivery_outbox(idem_key, record)
            return {**record, "idempotency_key": idem_key}

        msg = _build_email_message(config=self.config, draft=draft, recipient=recipient)
        try:
            smtp_cls = smtplib.SMTP_SSL if self.config.use_ssl else smtplib.SMTP
            with smtp_cls(
                self.config.host, self.config.port, timeout=self.config.timeout_seconds
            ) as client:
                if self.config.use_starttls and not self.config.use_ssl:
                    client.starttls()
                if self.config.username and self.config.password:
                    client.login(self.config.username, self.config.password)
                client.send_message(msg)
            record = {**entry_base, "status": "sent"}
        except Exception as exc:
            record = {**entry_base, "status": "failed", "error": str(exc)}

        if self.shared_repo is not None:
            self.shared_repo.upsert_delivery_outbox(idem_key, record)
        return {**record, "idempotency_key": idem_key}


def load_delivery_provider(
    spec: str | None = None,
    *,
    env_file: Path | None = None,
    config: MailTransportConfig | None = None,
    allow_send: bool = False,
    shared_repo: SharedWorkspace | None = None,
) -> ReportDeliveryProvider:
    """Resolve a `ReportDeliveryProvider` from `RECOMMENDER_DELIVERY_PROVIDER` or built-in defaults.

    - Unset / `"staging"` / `"file"`: returns `FileStagingDeliveryProvider` (no email sent),
      unless `allow_send=True` and `MailTransportConfig` is configured, in which case
      `SmtpDeliveryProvider` is used.
    - `"smtp"`: returns `SmtpDeliveryProvider`.
    - `"package.module:factory_or_class"`: dynamically imports and validates a custom provider.
    """
    vals = _env_map(env_file)
    resolved = str(spec or vals.get("RECOMMENDER_DELIVERY_PROVIDER") or "").strip()
    mail_cfg = config if config is not None else MailTransportConfig.from_env(env_file)
    if not resolved or resolved.lower() == "default":
        if allow_send:
            return SmtpDeliveryProvider(mail_cfg, allow_send=True, shared_repo=shared_repo)
        return FileStagingDeliveryProvider(shared_repo=shared_repo)
    if resolved.lower() in {"staging", "file"}:
        return FileStagingDeliveryProvider(shared_repo=shared_repo)
    if resolved.lower() == "smtp":
        return SmtpDeliveryProvider(mail_cfg, allow_send=allow_send, shared_repo=shared_repo)
    if ":" not in resolved:
        raise ValueError(
            "RECOMMENDER_DELIVERY_PROVIDER must follow 'package.module:factory_or_class' format"
        )
    module_name, attr_name = resolved.split(":", 1)
    module = importlib.import_module(module_name.strip())
    factory = getattr(module, attr_name.strip())
    provider = factory() if callable(factory) else factory
    if not isinstance(provider, ReportDeliveryProvider):
        raise TypeError(
            f"Loaded provider {resolved!r} does not implement ReportDeliveryProvider.deliver"
        )
    return provider


class RecommenderMailer:
    """Thin backward-compatible facade wrapping a `ReportDeliveryProvider`."""

    def __init__(
        self,
        config: MailTransportConfig | None = None,
        *,
        allow_send: bool = False,
        shared_repo: SharedWorkspace | None = None,
        provider: ReportDeliveryProvider | None = None,
    ) -> None:
        self.config = config if config is not None else MailTransportConfig()
        self.allow_send = bool(allow_send)
        self.shared_repo = shared_repo
        self.provider: ReportDeliveryProvider = (
            provider
            if provider is not None
            else (
                SmtpDeliveryProvider(
                    self.config, allow_send=self.allow_send, shared_repo=shared_repo
                )
                if self.allow_send or self.config.is_configured()
                else FileStagingDeliveryProvider(shared_repo=shared_repo)
            )
        )

    def dispatch_brief(
        self,
        *,
        email_draft_path: Path,
        target_ids: list[str],
        mode: str = "stage",
        recipient_override: str | None = None,
    ) -> dict[str, Any]:
        draft = json.loads(email_draft_path.read_text(encoding="utf-8"))
        if mode == "send" and not self.allow_send:
            rid = str(draft.get("researcher_id") or "")
            idem_key = build_idempotency_key(researcher_id=rid, target_ids=target_ids)
            existing = (
                self.shared_repo.read_delivery_outbox().get(idem_key)
                if self.shared_repo is not None
                else None
            )
            if existing and existing.get("status") == "sent":
                return {
                    "researcher_id": rid,
                    "idempotency_key": idem_key,
                    "status": "already_sent_skipped",
                    "recipient": existing.get("recipient"),
                }
            entry_base = _base_entry(
                draft=draft,
                email_draft_path=email_draft_path,
                target_ids=target_ids,
                recipient=str(recipient_override or draft.get("recipient_email") or "").strip(),
            )
            record = {**entry_base, "status": "staged_send_gate_disabled"}
            if self.shared_repo is not None:
                self.shared_repo.upsert_delivery_outbox(idem_key, record)
            return {**record, "idempotency_key": idem_key}
        return self.provider.deliver(
            draft=draft,
            email_draft_path=email_draft_path,
            target_ids=target_ids,
            mode=mode,
            recipient_override=recipient_override,
        )


__all__ = [
    "FileStagingDeliveryProvider",
    "MailTransportConfig",
    "RecommenderMailer",
    "ReportDeliveryProvider",
    "SmtpDeliveryProvider",
    "build_idempotency_key",
    "load_delivery_provider",
]
