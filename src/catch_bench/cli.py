"""Command-line entry points for CATCH-Compose."""

import argparse
import json
import sys

from .baselines import encoding
from .io import output_file, write_rows
from .run import TRACKS, WINDOW, answer, commit, requests
from .score import score


def main():
    parser = argparse.ArgumentParser(prog="catch-bench", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("setup-tokenizer", help="cache the frozen o200k_base tokenizer")
    commands.add_parser(
        "routes", help="list built-in routes and their access envelopes"
    )
    c = commands.add_parser(
        "commit", help="run the query-independent phase on trajectories"
    )
    c.add_argument("--trajectories", required=True)
    c.add_argument("--policy", default=WINDOW, help="built-in name or module:function")
    c.add_argument("--track", choices=("pre", "post", "hybrid"))
    c.add_argument(
        "--compressor", help="checkpoint memory-update function, module:function"
    )
    c.add_argument("--out", required=True)
    r = commands.add_parser(
        "prepare", help="reveal probes and build the shared action-stage messages"
    )
    r.add_argument("--commits", required=True)
    r.add_argument("--probes", required=True)
    r.add_argument(
        "--readout", help="module:function for a custom post or hybrid policy"
    )
    r.add_argument(
        "--planner", help="executor-style planner function for generated-query routes"
    )
    r.add_argument("--out", required=True)
    e = commands.add_parser(
        "answer", help="call a local executor function on each prepared request"
    )
    e.add_argument("--requests", required=True)
    e.add_argument(
        "--executor", required=True, help="module:function or file.py:function"
    )
    e.add_argument("--out", required=True)
    s = commands.add_parser("score", help="score predictions after the run is frozen")
    s.add_argument("--probes", required=True)
    s.add_argument("--gold", required=True)
    s.add_argument("--predictions", required=True)
    s.add_argument(
        "--output",
        help="write JSON including case and pair details; stdout shows the summary",
    )
    args = parser.parse_args()
    try:
        if args.command == "routes":
            for route, track in TRACKS.items():
                print(f"{track:6}  {route}")
        elif args.command == "setup-tokenizer":
            print(encoding().name)
        elif args.command == "commit":
            write_rows(
                args.out,
                commit(args.trajectories, args.policy, args.track, args.compressor),
            )
        elif args.command == "prepare":
            write_rows(
                args.out,
                requests(args.commits, args.probes, args.readout, args.planner),
            )
        elif args.command == "answer":
            write_rows(args.out, answer(args.requests, args.executor))
        else:
            report = score(args.probes, args.gold, args.predictions)
            if args.output:
                with output_file(args.output) as handle:
                    json.dump(report, handle, indent=2, ensure_ascii=False)
                    handle.write("\n")
            summary = {
                k: v
                for k, v in report.items()
                if k not in ("pair_rows", "variant_rows")
            }
            print(json.dumps(summary, indent=2))
    except (OSError, ValueError, ImportError, AttributeError, KeyError) as error:
        parser.exit(2, f"catch-bench: {error}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
