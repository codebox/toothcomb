"""Export a finished analysis to JSON: python -m export <job id> [-o file]"""
import argparse
import json
import sys
from pathlib import Path

from config import Config
from db.sqlite_database import SQLiteDatabase
from domain.types import JobId
from export.analysis_export import ExportError, build_export


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m export", description="Export a finished analysis to JSON.")
    parser.add_argument("job_id")
    parser.add_argument("-o", "--output", help="output file (default work/export/<job id>.json)")
    args = parser.parse_args(argv)

    config = Config()
    database = SQLiteDatabase(config.get("paths.db"))
    try:
        export = build_export(database, JobId(args.job_id))
    except ExportError as e:
        print(f"Export failed: {e}", file=sys.stderr)
        return 1

    out = Path(args.output or f"work/export/{args.job_id}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(export, indent=2, ensure_ascii=False))

    annotations = [a for p in export["parts"] for a in p["annotations"]]
    failed = sum(1 for a in annotations if (a["fact_check"] or {}).get("status") == "failed")
    findings = len((export["review"] or {}).get("findings", []))
    print(f"Wrote {out}: {len(export['parts'])} parts, {len(annotations)} annotations "
          f"({failed} failed fact checks), {findings} review findings")
    return 0


if __name__ == "__main__":
    sys.exit(main())
