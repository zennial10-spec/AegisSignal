"""Counterfactual replay report from recorded session logs.

Usage (from anywhere; the package under pc/ is added to sys.path):

    python eval/report.py runs/*.jsonl --out eval/report
    python eval/report.py --no-plots runs/session-....jsonl

Writes report.json, report.md, report.html and (unless --no-plots) PNG trade-off
plots. The report replays variant policies on the recorded track snapshots and also
prints the actual closed-loop numbers for each log.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pc"))

from adaptive_crossing.replay import write_report  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("logs", nargs="+", help="session JSONL log(s)")
    parser.add_argument("--out", default=str(ROOT / "eval" / "report"), help="output directory")
    parser.add_argument("--no-plots", action="store_true", help="skip matplotlib plots")
    args = parser.parse_args(argv)

    missing = [p for p in args.logs if not Path(p).exists()]
    if missing:
        print(f"missing log(s): {', '.join(missing)}", file=sys.stderr)
        return 2
    result = write_report(args.logs, args.out, write_plots=not args.no_plots)
    print(f"wrote {args.out}/report.html ({len(result['variants'])} policy variants, {len(args.logs)} log(s))")
    print()
    print(f"{'variant':<26} {'needed':>6} {'missed':>6} {'req':>4} {'grant':>5} {'delay_s':>7} {'unnec':>5} {'rate':>5}")
    for row in result["variants"]:
        rate = "n/a" if row["unnecessary_rate"] is None else f"{row['unnecessary_rate']:.2f}"
        print(
            f"{row['variant']:<26} {row['phases_needing_extension']:>6} {row['missed_phases']:>6}"
            f" {row['requests']:>4} {row['granted']:>5} {row['added_delay_s']:>7.1f}"
            f" {row['unnecessary']:>5} {rate:>5}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
