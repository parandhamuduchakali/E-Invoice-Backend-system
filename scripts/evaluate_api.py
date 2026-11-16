"""Run isolated API regression checks and optionally send numeric results to Logfire.

    python -m scripts.evaluate_api --logfire
    python -m scripts.evaluate_api --auth-only --logfire

This grades in-process tests, not production uptime or real SMTP/IRP delivery.
Only suite names, numeric scores and pass/fail counts leave this process.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run_checks(auth_only: bool) -> tuple[int, dict]:
    targets = (
        ["tests/test_auth.py", "tests/test_password_reset.py", "tests/test_hardening.py"]
        if auth_only
        else ["tests"]
    )
    env = dict(
        os.environ,
        DEBUG="false",
        LOGFIRE_ENABLED="false",
        LOGFIRE_SEND_TO_LOGFIRE="false",
        EMAIL_BACKEND="console",
        ENVIRONMENT="development",
    )
    with tempfile.TemporaryDirectory(prefix="einvoice-api-eval-") as temporary:
        junit = Path(temporary, "results.xml")
        result = subprocess.run(
            [sys.executable, "-m", "pytest", *targets, "-q", f"--junitxml={junit}"],
            cwd=ROOT,
            env=env,
            text=True,
            encoding="utf-8",
            errors="replace",
            capture_output=True,
        )
        if not junit.exists():
            # No traceback/configuration dump is exported to the observability provider.
            return result.returncode or 1, {
                "error": "Test runner did not produce a report.",
                "passed": 0,
                "failed": 1,
                "skipped": 0,
                "groups": [],
            }
        groups: dict[str, dict] = {}
        for case in ET.parse(junit).iter("testcase"):
            group = case.attrib.get("classname", "tests.unknown").split(".")[-1]
            # Class names come from repository test code, never request/test parameters.
            current = groups.setdefault(
                group,
                {
                    "case": group,
                    "passed_count": 0,
                    "failed_count": 0,
                    "skipped_count": 0,
                    "duration_ms": 0.0,
                },
            )
            state = (
                "failed_count"
                if case.find("failure") is not None or case.find("error") is not None
                else "skipped_count"
                if case.find("skipped") is not None
                else "passed_count"
            )
            current[state] += 1
            current["duration_ms"] += float(case.attrib.get("time", 0)) * 1000
        for group in groups.values():
            tested = group["passed_count"] + group["failed_count"]
            group["score"] = group["passed_count"] / tested if tested else None
            group["passed"] = tested > 0 and group["failed_count"] == 0
        return result.returncode, {
            "scope": "Isolated regression tests; external services are simulated or mocked unless a test explicitly says otherwise.",
            "passed": sum(g["passed_count"] for g in groups.values()),
            "failed": sum(g["failed_count"] for g in groups.values()),
            "skipped": sum(g["skipped_count"] for g in groups.values()),
            "groups": list(groups.values()),
        }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--auth-only", action="store_true")
    parser.add_argument("--logfire", action="store_true")
    parser.add_argument(
        "--output", type=Path, default=ROOT / ".qa-verification/api-evaluation.json"
    )
    args = parser.parse_args(argv)
    code, report = run_checks(args.auth_only)
    if args.logfire:
        from app.config import get_settings
        from app.core import observability

        observability.configure(get_settings())
        observability.record_evaluation(
            "auth-api-regression" if args.auth_only else "all-api-regression",
            [g for g in report["groups"] if g["score"] is not None],
        )
        observability.flush()
        report["logfire_ingestion"] = observability.delivery_status()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
