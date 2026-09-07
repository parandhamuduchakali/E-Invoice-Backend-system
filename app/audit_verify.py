"""Verifies the audit trail's hash chain from the command line.

    python -m app.audit_verify

Exit status 0 when every hashed row verifies and links to its predecessor, 1
when the chain is broken (the first bad row and the reason are printed), so it
can run from cron or a deploy pipeline. ``GET /api/v1/audit/integrity`` gives
an admin the same answer over HTTP.
"""

from __future__ import annotations

import asyncio
import sys

from app.database import AsyncSessionLocal
from app.services.audit_service import verify_chain


async def _main() -> int:
    async with AsyncSessionLocal() as session:
        report = await verify_chain(session)
    if report.intact:
        print(f"audit trail intact: {report.hashed} hashed of {report.checked} rows verify and link.")
        return 0
    print(
        f"AUDIT TRAIL BROKEN at row {report.broken_at}: {report.reason} "
        f"({report.hashed} hashed of {report.checked} rows checked)."
    )
    return 1


if __name__ == "__main__":
    sys.exit(asyncio.run(_main()))
