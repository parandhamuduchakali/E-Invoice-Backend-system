"""Client for the NIC e-invoice API (and GSPs that proxy it unchanged).

Implements the three calls the application needs — authenticate, register,
cancel — plus the lookup used to recover from a duplicate rejection, against
the API NIC documents for e-invoice schema 1.1:

    POST {base}/eivital/v1.04/auth              login, returns AuthToken + Sek
    POST {base}/eicore/v1.03/Invoice            register a document
    POST {base}/eicore/v1.03/Invoice/Cancel     cancel an IRN
    GET  {base}/eicore/v1.03/Invoice/irn/{irn}  fetch a registration

Session handling
----------------
The auth token is valid for six hours and is shared by every request in the
process, so it is fetched once and reused behind a lock: a burst of
submissions on a cold process must produce one login, not twenty. A ``1005``
(invalid token) response re-authenticates once and replays the request, because
a token can also be invalidated at the portal's end before it expires.

Retries
-------
Only transport failures and ``5xx`` are retried, with exponential backoff.
A document the portal *understood* and refused is never retried: the answer
will not change until the data does. Registration is safe to retry despite not
being idempotent, because a resend of an already-registered document comes back
as ``2150``, which this client resolves into the existing IRN.

Tested against the documented protocol, not against a live portal: this file
has no sandbox credentials in CI, so :mod:`tests.test_irp` drives it through a
fake transport that performs the real crypto. Run it against the NIC sandbox
before trusting it with a live GSTIN.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
from pathlib import Path
from typing import Any

import httpx

from app.core.irp import crypto
from app.core.irp.base import (
    CANCEL_REASONS,
    DUPLICATE_IRN_CODE,
    IrpCancellation,
    IrpConfigurationError,
    IrpRegistration,
    IrpRejectedError,
    IrpUnavailableError,
)

logger = logging.getLogger(__name__)

AUTH_PATH = "/eivital/v1.04/auth"
REGISTER_PATH = "/eicore/v1.03/Invoice"
CANCEL_PATH = "/eicore/v1.03/Invoice/Cancel"
FETCH_PATH = "/eicore/v1.03/Invoice/irn/{irn}"

# The portal says "authentication failed / token invalid" with these; both mean
# "log in again and try once more" rather than "give up".
_REAUTH_CODES = {"1005", "1006", "1007"}

# Re-authenticate this long before the token's stated expiry, so a request is
# never sent with a token that expires while it is in flight.
_TOKEN_SKEW_SECONDS = 120


class NicIrpClient:
    """Talks to the NIC Invoice Registration Portal on behalf of one GSTIN.

    Args:
        base_url: Portal root, e.g. ``https://einv-apisandbox.nic.in``.
        client_id: GSP/API client id.
        client_secret: GSP/API client secret.
        username: Portal API username for the taxpayer.
        password: Portal API password for the taxpayer.
        gstin: The GSTIN the credentials belong to.
        public_key_path: File holding NIC's public key or certificate.
        public_key_pem: The key or certificate itself, as an alternative to a
            path — used for credentials stored per workspace.
        timeout_seconds: Per-request timeout.
        max_attempts: Total tries for a retryable failure (1 = no retry).
        transport: Injected for tests; ``None`` uses the real network.

    Raises:
        IrpConfigurationError: A required setting is missing or the key file
            cannot be read. Raised at construction so a misconfigured
            deployment fails when it starts, not on a user's first submission.
    """

    name = "nic"

    def __init__(
        self,
        *,
        base_url: str,
        client_id: str,
        client_secret: str,
        username: str,
        password: str,
        gstin: str,
        public_key_path: str = "",
        public_key_pem: str | bytes | None = None,
        timeout_seconds: int = 30,
        max_attempts: int = 3,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        missing = [
            name
            for name, value in (
                ("IRP_BASE_URL", base_url),
                ("IRP_CLIENT_ID", client_id),
                ("IRP_CLIENT_SECRET", client_secret),
                ("IRP_USERNAME", username),
                ("IRP_PASSWORD", password),
                ("IRP_GSTIN", gstin),
                ("IRP_PUBLIC_KEY_PATH", public_key_path or public_key_pem),
            )
            if not value
        ]
        if missing:
            raise IrpConfigurationError(
                "IRP_BACKEND=nic needs " + ", ".join(missing) + " to be set."
            )

        if public_key_pem:
            # Workspace credentials store the key itself: a path means nothing
            # across containers.
            material = public_key_pem.encode("utf-8") if isinstance(public_key_pem, str) else public_key_pem
            try:
                self._public_key = crypto.load_public_key(material)
            except ValueError as exc:
                raise IrpConfigurationError(f"IRP public key is unreadable: {exc}") from exc
        else:
            key_file = Path(public_key_path)
            try:
                self._public_key = crypto.load_public_key(key_file.read_bytes())
            except FileNotFoundError as exc:
                raise IrpConfigurationError(f"IRP public key not found at '{key_file}'.") from exc
            except ValueError as exc:
                raise IrpConfigurationError(f"IRP public key at '{key_file}' is unreadable: {exc}") from exc

        self._base_url = base_url.rstrip("/")
        self._client_id = client_id
        self._client_secret = client_secret
        self._username = username
        self._password = password
        self._gstin = gstin
        self._max_attempts = max(1, max_attempts)

        self._http = httpx.AsyncClient(
            base_url=self._base_url,
            timeout=timeout_seconds,
            transport=transport,
            headers={"Accept": "application/json"},
        )
        self._auth_lock = asyncio.Lock()
        self._token: str | None = None
        self._sek: bytes | None = None
        self._token_expiry: float = 0.0

    # -- authentication -----------------------------------------------------

    async def _authenticate(self) -> None:
        """Logs in and stores the auth token and session encryption key."""
        app_key = crypto.new_app_key()
        body = {
            "Data": crypto.rsa_encrypt(
                self._public_key, _auth_payload(self._username, self._password, app_key)
            )
        }
        response = await self._send("POST", AUTH_PATH, body, headers=self._auth_headers())
        data = _unwrap_status(response, context="Authentication")

        try:
            self._sek = crypto.aes_decrypt(app_key, data["Sek"])
            self._token = data["AuthToken"]
        except (KeyError, ValueError) as exc:
            raise IrpUnavailableError(f"Authentication response was not usable: {exc}") from exc

        # TokenExpiry is a wall-clock string in the portal's timezone, which is
        # not worth parsing across environments: the documented lifetime is six
        # hours, so a conservative local clock is both simpler and safer.
        self._token_expiry = asyncio.get_running_loop().time() + 6 * 3600 - _TOKEN_SKEW_SECONDS
        logger.info("Authenticated with the IRP as %s.", self._gstin)

    async def _ensure_session(self, *, force: bool = False) -> tuple[str, bytes]:
        """Returns a live (token, sek), logging in if needed."""
        async with self._auth_lock:
            expired = asyncio.get_running_loop().time() >= self._token_expiry
            if force or expired or self._token is None or self._sek is None:
                await self._authenticate()
            if self._token is None or self._sek is None:
                # _authenticate either sets both or raises; reaching here means
                # the portal returned a success envelope with no session in it.
                raise IrpUnavailableError("Authentication succeeded but the portal issued no session.")
            return self._token, self._sek

    def _auth_headers(self, token: str | None = None) -> dict[str, str]:
        headers = {
            "client_id": self._client_id,
            "client_secret": self._client_secret,
            "Gstin": self._gstin,
            "user_name": self._username,
        }
        if token:
            headers["AuthToken"] = token
        return headers

    # -- transport ----------------------------------------------------------

    async def _send(
        self,
        method: str,
        path: str,
        body: dict[str, Any] | None,
        *,
        headers: dict[str, str],
    ) -> dict[str, Any]:
        """One HTTP call with retries for transport failures and ``5xx``.

        Raises:
            IrpUnavailableError: Every attempt failed, or the body was not JSON.
        """
        last_error: Exception | None = None
        for attempt in range(1, self._max_attempts + 1):
            try:
                response = await self._http.request(method, path, json=body, headers=headers)
            except httpx.HTTPError as exc:
                last_error = exc
                logger.warning("IRP %s %s failed (attempt %d): %s", method, path, attempt, exc)
            else:
                if response.status_code < 500:
                    try:
                        return response.json()
                    except ValueError as exc:
                        raise IrpUnavailableError(
                            f"The IRP answered {response.status_code} with a non-JSON body."
                        ) from exc
                last_error = IrpUnavailableError(f"The IRP answered {response.status_code}.")
                logger.warning("IRP %s %s -> %d (attempt %d)", method, path, response.status_code, attempt)

            if attempt < self._max_attempts:
                await asyncio.sleep(min(2 ** (attempt - 1), 8))

        raise IrpUnavailableError(
            f"The IRP did not answer after {self._max_attempts} attempts: {last_error}"
        )

    async def _call(self, path: str, payload: dict[str, Any], *, context: str) -> dict[str, Any]:
        """An authenticated, encrypted POST, re-authenticating once if needed."""
        for attempt in (1, 2):
            token, sek = await self._ensure_session(force=attempt == 2)
            envelope = {"Data": crypto.encrypt_json(sek, payload)}
            response = await self._send("POST", path, envelope, headers=self._auth_headers(token))

            try:
                data = _unwrap_status(response, context=context)
            except IrpRejectedError as exc:
                if attempt == 1 and exc.code in _REAUTH_CODES:
                    logger.info("IRP rejected the token (%s); re-authenticating.", exc.code)
                    continue
                raise

            if isinstance(data, str):
                try:
                    return crypto.decrypt_json(sek, data)
                except ValueError as exc:
                    raise IrpUnavailableError(f"{context} response could not be decrypted: {exc}") from exc
            return data

        raise IrpUnavailableError(f"{context} failed after re-authenticating.")

    # -- IrpClient ----------------------------------------------------------

    async def register(self, payload: dict[str, Any], *, seller_gstin: str) -> IrpRegistration:
        """Registers an INV-01 document, resolving a duplicate into its IRN."""
        if seller_gstin != self._gstin:
            raise IrpRejectedError(
                f"This deployment's IRP credentials are for {self._gstin}, but the invoice's "
                f"seller GSTIN is {seller_gstin}.",
                code="2148",
            )
        try:
            data = await self._call(REGISTER_PATH, payload, context="Registration")
        except IrpRejectedError as exc:
            if exc.code == DUPLICATE_IRN_CODE:
                return await self._resolve_duplicate(payload, exc)
            raise
        return _registration_from(data)

    async def cancel(
        self, irn: str, *, reason_code: str, remarks: str, seller_gstin: str
    ) -> IrpCancellation:
        """Cancels a registered IRN."""
        if reason_code not in CANCEL_REASONS:
            raise IrpRejectedError(
                f"'{reason_code}' is not a cancellation reason the portal accepts.", code="2286"
            )
        data = await self._call(
            CANCEL_PATH,
            {"Irn": irn, "CnlRsn": reason_code, "CnlRem": remarks},
            context="Cancellation",
        )
        return IrpCancellation(irn=data.get("Irn", irn), cancel_date=str(data.get("CancelDate", "")))

    async def fetch(self, irn: str, *, seller_gstin: str) -> IrpRegistration | None:
        """Looks up a registration by IRN; None when the portal has no such IRN."""
        token, sek = await self._ensure_session()
        response = await self._send(
            "GET", FETCH_PATH.format(irn=irn), None, headers=self._auth_headers(token)
        )
        try:
            data = _unwrap_status(response, context="Lookup")
        except IrpRejectedError:
            return None

        if isinstance(data, str):
            try:
                data = crypto.decrypt_json(sek, data)
            except ValueError:
                return None
        return _registration_from(data)

    async def aclose(self) -> None:
        """Closes the HTTP connection pool."""
        await self._http.aclose()

    # -- internals ----------------------------------------------------------

    async def _resolve_duplicate(
        self, payload: dict[str, Any], rejection: IrpRejectedError
    ) -> IrpRegistration:
        """Turns a ``2150 Duplicate IRN`` into the registration that already exists.

        The document *is* registered, so failing here would leave the invoice
        permanently un-recordable after a retried or double-clicked submission.
        The IRN is derivable from the document itself, so it is recomputed and
        looked up.
        """
        from app.core import gst  # local import: avoids a cycle at module load

        try:
            doc = payload["DocDtls"]
            day, month, year = str(doc["Dt"]).split("/")
            irn = gst.compute_irn(
                payload["SellerDtls"]["Gstin"],
                gst.financial_year(f"{year}-{month}-{day}"),
                doc["Typ"],
                doc["No"],
            )
        except (KeyError, ValueError) as exc:
            raise IrpRejectedError(
                "The IRP reported a duplicate but the document is missing the fields needed to "
                "identify the existing IRN.",
                code=DUPLICATE_IRN_CODE,
            ) from exc

        existing = await self.fetch(irn, seller_gstin=self._gstin)
        if existing is None:
            raise IrpRejectedError(
                f"The IRP reports this document is already registered as {irn}, but would not "
                "return it. Look it up on the portal and record it manually.",
                code=DUPLICATE_IRN_CODE,
            ) from rejection

        logger.info("IRP reported a duplicate; resolved the existing IRN %s.", irn)
        return IrpRegistration(
            irn=existing.irn,
            ack_no=existing.ack_no,
            ack_date=existing.ack_date,
            signed_invoice=existing.signed_invoice,
            signed_qr_code=existing.signed_qr_code,
            status=existing.status,
            duplicate=True,
        )


def _auth_payload(username: str, password: str, app_key: bytes) -> bytes:
    """The JSON the portal expects inside the RSA envelope."""
    return json.dumps(
        {
            "UserName": username,
            "Password": password,
            "AppKey": base64.b64encode(app_key).decode("ascii"),
            "ForceRefreshAccessToken": False,
        },
        separators=(",", ":"),
    ).encode("utf-8")


def _unwrap_status(response: dict[str, Any], *, context: str) -> Any:
    """Returns the ``Data`` of a successful portal response.

    Raises:
        IrpRejectedError: ``Status`` was not ``1``; carries the portal's first
            error code so callers can single out a duplicate or a dead token.
        IrpUnavailableError: The body did not look like a portal response.
    """
    if not isinstance(response, dict) or "Status" not in response:
        raise IrpUnavailableError(f"{context}: the IRP returned an unrecognised body.")

    if str(response.get("Status")) == "1":
        return response.get("Data")

    errors = response.get("ErrorDetails") or []
    if isinstance(errors, dict):
        errors = [errors]
    first = errors[0] if errors else {}
    code = str(first.get("ErrorCode") or first.get("error_cd") or "") or None
    message = (
        "; ".join(
            str(e.get("ErrorMessage") or e.get("error_desc") or e.get("Desc") or "").strip()
            for e in errors
            if isinstance(e, dict)
        ).strip("; ")
        or str(response.get("ErrorMessage") or "The IRP rejected the request.")
    )
    raise IrpRejectedError(f"{context} refused by the IRP: {message}", code=code)


def _registration_from(data: Any) -> IrpRegistration:
    """Maps the portal's registration payload onto :class:`IrpRegistration`.

    Raises:
        IrpUnavailableError: No IRN in a response the portal called successful.
    """
    if not isinstance(data, dict) or not data.get("Irn"):
        raise IrpUnavailableError("The IRP reported success but returned no IRN.")
    return IrpRegistration(
        irn=str(data["Irn"]),
        ack_no=str(data.get("AckNo", "")),
        ack_date=str(data.get("AckDt", "")),
        signed_invoice=data.get("SignedInvoice"),
        signed_qr_code=data.get("SignedQRCode"),
        status=str(data.get("Status", "ACT")),
    )
