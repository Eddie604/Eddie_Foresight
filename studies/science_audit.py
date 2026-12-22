"""Standalone CLI audit script for Rinko v3 cross-domain transfer & negative controls."""

import json
from rinko.science.audit import run_transfer_audit


def main() -> None:
    report = run_transfer_audit(seed=727)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
