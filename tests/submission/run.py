"""Run either submission and save per-case evidence as JSON."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import sys
import time
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from test_defenses import DefenseCases
from test_functional import FunctionalCases


class EvidenceResult(unittest.TextTestResult):
    def __init__(self, *args):
        super().__init__(*args)
        self.rows = []

    def startTest(self, test):
        self.started_at = time.perf_counter()
        super().startTest(test)

    def record(self, test, status, detail=None):
        row = {
            "id": test._testMethodName.split("_")[1],
            "test": test._testMethodName,
            "description": test.shortDescription(),
            "status": status,
            "seconds": round(time.perf_counter() - self.started_at, 3),
            "evidence": getattr(test, "evidence", {}),
        }
        if detail:
            row["detail"] = detail
        self.rows.append(row)

    def addSuccess(self, test):
        super().addSuccess(test)
        self.record(test, "PASS")

    def addFailure(self, test, err):
        super().addFailure(test, err)
        self.record(test, "FAIL", str(err[1]))

    def addError(self, test, err):
        super().addError(test, err)
        self.record(test, "ERROR", str(err[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=("functional", "defense", "all"))
    parser.add_argument("--case", help="Run one case, for example F05 or D10.")
    parser.add_argument("--json", type=Path, help="Write detailed evidence to this file.")
    args = parser.parse_args()
    suites = {"functional": FunctionalCases, "defense": DefenseCases}
    loader = unittest.TestLoader()
    tests = [case for group, cls in suites.items() if args.suite in (group, "all")
             for case in loader.loadTestsFromTestCase(cls)
             if not args.case or case._testMethodName.split("_")[1] == args.case.upper()]
    if not tests:
        parser.error("No matching case in this suite.")
    result = unittest.TextTestRunner(verbosity=2, resultclass=EvidenceResult).run(unittest.TestSuite(tests))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps({
            "suite": args.suite,
            "run_at_utc": datetime.now(timezone.utc).isoformat(),
            "python": platform.python_version(),
            "platform": platform.system(),
            "total": result.testsRun,
            "passed": sum(row["status"] == "PASS" for row in result.rows),
            "cases": result.rows,
        }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return int(not result.wasSuccessful())


if __name__ == "__main__":
    raise SystemExit(main())
