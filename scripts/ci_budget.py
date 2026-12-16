"""Budget bookkeeping for the CI TabPFN workflow.

usage:    append the numeric fields of get_api_usage to a JSONL log (never the token)
capture:  read a command's stdout from stdin and append its JSON lines to a log
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
from pathlib import Path


def now() -> str:
    return dt.datetime.now(dt.UTC).isoformat(timespec="seconds")


def usage(args: argparse.Namespace) -> None:
    from tabpfn_client.service_wrapper import ServiceClient

    response = ServiceClient.get_api_usage(os.environ["TABPFN_TOKEN"])
    numeric = {k: v for k, v in response.items() if isinstance(v, (int, float))}
    row = {"at": now(), "request": args.request, "phase": args.phase, **numeric}
    with Path(args.out).open("a") as fh:
        fh.write(json.dumps(row) + "\n")
    print(json.dumps(row))


def guard(args: argparse.Namespace) -> None:
    """Exit non-zero unless today's and this month's remaining tokens cover the cap."""
    from tabpfn_client.service_wrapper import ServiceClient

    u = ServiceClient.get_api_usage(os.environ["TABPFN_TOKEN"])
    daily_left = u["daily_token_limit"] - u["daily_tokens_used"]
    monthly_left = u["monthly_token_limit"] - u["monthly_tokens_used"]
    print(json.dumps({"cap": args.cap, "daily_left": daily_left, "monthly_left": monthly_left}))
    if args.cap > daily_left or args.cap > monthly_left:
        raise SystemExit("cap exceeds remaining daily or monthly budget; not starting")


def capture(args: argparse.Namespace) -> None:
    rows = []
    for line in sys.stdin:
        sys.stdout.write(line)
        line = line.strip()
        if line.startswith("{"):
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    with Path(args.out).open("a") as fh:
        fh.writelines(json.dumps({"at": now(), "request": args.request, **row}) + "\n" for row in rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("usage", "capture"):
        p = sub.add_parser(name)
        p.add_argument("--request", required=True)
        p.add_argument("--out", required=True)
        if name == "usage":
            p.add_argument("--phase", required=True)
    sub.add_parser("guard").add_argument("--cap", type=float, required=True)
    args = parser.parse_args()
    {"usage": usage, "capture": capture, "guard": guard}[args.cmd](args)


if __name__ == "__main__":
    main()
