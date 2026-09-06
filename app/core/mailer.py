"""Outbound email with two backends.

``EMAIL_BACKEND=console`` (default) writes the message to the application log —
right for development, where the password-reset link can be copied from the
terminal.  ``EMAIL_BACKEND=smtp`` sends through ``SMTP_HOST`` using STARTTLS
(or implicit TLS on port 465).  Sending is synchronous ``smtplib``; callers
run it in a worker thread so the event loop is not blocked.
"""

from __future__ import annotations

import logging
import smtplib
from dataclasses import dataclass
from email.message import EmailMessage

from app.config import Settings, get_settings
from app.exceptions import ServiceUnavailableError

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Email:
    """A plain-text message."""

    to: str
    subject: str
    body: str


def send_email(message: Email, settings: Settings | None = None) -> None:
    """Delivers ``message`` with the configured backend.

    Raises:
        ServiceUnavailableError: SMTP backend selected but not configured, or
            the SMTP server rejected the connection/message.
    """
    settings = settings or get_settings()
    if settings.email_backend == "console":
        logger.info(
            "EMAIL (console backend — not sent)\n  To: %s\n  Subject: %s\n%s",
            message.to, message.subject, "\n".join(f"  {line}" for line in message.body.splitlines()),
        )
        return

    if not settings.smtp_host:
        raise ServiceUnavailableError("Email is not configured: set SMTP_HOST (or EMAIL_BACKEND=console).")

    msg = EmailMessage()
    msg["From"] = settings.smtp_from or settings.smtp_username or f"no-reply@{settings.smtp_host}"
    msg["To"] = message.to
    msg["Subject"] = message.subject
    msg.set_content(message.body)

    try:
        if settings.smtp_port == 465:
            server: smtplib.SMTP = smtplib.SMTP_SSL(settings.smtp_host, settings.smtp_port, timeout=20)
        else:
            server = smtplib.SMTP(settings.smtp_host, settings.smtp_port, timeout=20)
        with server:
            if settings.smtp_port != 465 and settings.smtp_use_tls:
                server.starttls()
            if settings.smtp_username:
                server.login(settings.smtp_username, settings.smtp_password)
            server.send_message(msg)
    except (OSError, smtplib.SMTPException) as exc:
        logger.error("SMTP delivery to %s failed: %s", message.to, exc)
        raise ServiceUnavailableError("The email could not be sent. Try again later.") from exc

    logger.info("Email sent to %s: %s", message.to, message.subject)
