"""GST reference-data endpoints.

Routes
------
GET /api/v1/gst/state-codes        List of GST state codes and names.
GET /api/v1/gst/validate-gstin     Validate a GSTIN's format and check digit.
"""

from __future__ import annotations

from fastapi import APIRouter, Query
from pydantic import BaseModel

from app.core import gst
from app.schemas.gst import GstStateCodeResponse

router = APIRouter(prefix="/gst", tags=["GST"])


class GstinValidationResponse(BaseModel):
    """Result of validating a GSTIN.

    Attributes:
        gstin: Normalised GSTIN (upper-case) when valid, else the input.
        valid: Whether format and check character are correct.
        state_code: Embedded 2-digit state code when valid.
        state_name: Matching state name when valid.
        error: Reason the GSTIN is invalid, if any.
    """

    gstin: str
    valid: bool
    state_code: str | None = None
    state_name: str | None = None
    error: str | None = None


@router.get(
    "/state-codes",
    response_model=list[GstStateCodeResponse],
    summary="List GST state codes",
)
async def list_state_codes() -> list[GstStateCodeResponse]:
    """Return the GSTN enumerated list of 2-digit state codes."""
    return [
        GstStateCodeResponse(code=code, name=name)
        for code, name in sorted(gst.GST_STATE_CODES.items())
    ]


@router.get(
    "/validate-gstin",
    response_model=GstinValidationResponse,
    summary="Validate a GSTIN",
)
async def validate_gstin(
    gstin: str = Query(min_length=1, max_length=20, description="GSTIN to validate"),
) -> GstinValidationResponse:
    """Check a GSTIN's structure and mod-36 check character.

    Args:
        gstin: The GSTIN to validate (any case).

    Returns:
        Validation result including the embedded state when valid.
    """
    try:
        normalised = gst.validate_gstin(gstin)
    except ValueError as exc:
        return GstinValidationResponse(gstin=gstin, valid=False, error=str(exc))

    state_code = gst.gstin_state_code(normalised)
    return GstinValidationResponse(
        gstin=normalised,
        valid=True,
        state_code=state_code,
        state_name=gst.GST_STATE_CODES[state_code],
    )
