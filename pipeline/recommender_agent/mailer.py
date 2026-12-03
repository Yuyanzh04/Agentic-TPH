"""Sanitized, environment-configured report delivery client for RecommenderAgent.

All connection parameters come strictly from environment variables (`RECOMMENDER_MAIL_*`);
no sender addresses, relays, or credentials are stored in source code.
"""

from __future__ import annotations

import hashlib
import json
import os
import smtplib
from dataclasses import dataclass
from email.message import EmailMessage
from email.utils import formataddr
from pathlib import Path
from typing import Any

from dotenv import dotenv_values

from pipeline.workspace.store import SharedRepository


def _env_map(env_file: Path | None = None) -> dict[str, str]:
    merged: dict[str, str] = {}
    if env_file is not None and env_file.is_file():
        for k, v in dotenv_values(env_file).items():
            if k and v is not None:
                merged[str(k)] = str(v).strip().strip("\"'")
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


class RecommenderMailer:
    """Idempotent report staging and optional live mail dispatch."""

    def __init__(
        self,
        config: MailTransportConfig,
        *,
        allow_send: bool = False,
        shared_repo: SharedRepository | None = None,
    ) -> None:
        self.config = config
        self.allow_send = bool(allow_send)
        self.shared_repo = shared_repo

    def dispatch_brief(
        self,
        *,
        email_draft_path: Path,
        target_ids: list[str],
        mode: str = "stage",
        recipient_override: str | None = None,
    ) -> dict[str, Any]:
        if mode not in {"preview", "stage", "send"}:
            raise ValueError(f"unsupported dispatch mode: {mode!r}")
        draft = json.loads(email_draft_path.read_text(encoding="utf-8"))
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

        entry_base: dict[str, Any] = {
            "researcher_id": rid,
            "recipient": recipient or None,
            "target_ids": list(target_ids),
            "subject": draft["subject"],
            "email_draft_path": str(email_draft_path),
            "report_markdown_path": draft.get("report_markdown_path"),
            "report_html_path": draft.get("report_html_path"),
        }

        if mode == "preview":
            return {
                **entry_base,
                "idempotency_key": idem_key,
                "status": "preview_ready",
            }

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

        msg = EmailMessage()
        msg["Subject"] = str(draft["subject"])
        msg["From"] = formataddr((self.config.sender_name, self.config.sender_address))
        msg["To"] = formataddr((str(draft.get("recipient_name") or rid), recipient))
        msg.set_content(str(draft["body_text"]))
        if draft.get("body_html"):
            msg.add_alternative(str(draft["body_html"]), subtype="html")

        md_path = Path(str(draft.get("report_markdown_path") or ""))
        if md_path.is_file():
            msg.add_attachment(
                md_path.read_bytes(),
                maintype="text",
                subtype="markdown",
                filename=f"{rid}_recommendation_report.md",
            )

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
