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
    """Check that today's and this month's remaining tokens cover the cap.

    Default: exit non-zero when they don't. With --soft, write BUDGET_OK=true/false
    to $GITHUB_ENV instead, so a scheduled check can wait for the daily reset
    without failing (and without emailing a failure every hour).
    """
    from tabpfn_client.service_wrapper import ServiceClient

    u = ServiceClient.get_api_usage(os.environ["TABPFN_TOKEN"])
    daily_left = u["daily_token_limit"] - u["daily_tokens_used"]
    monthly_left = u["monthly_token_limit"] - u["monthly_tokens_used"]
    ok = args.cap <= daily_left and args.cap <= monthly_left
    print(json.dumps({"cap": args.cap, "daily_left": daily_left, "monthly_left": monthly_left, "ok": ok}))
    if args.soft:
        with Path(os.environ["GITHUB_ENV"]).open("a") as fh:
            fh.write(f"BUDGET_OK={'true' if ok else 'false'}\n")
        return
    if not ok:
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
    g = sub.add_parser("guard")
    g.add_argument("--cap", type=float, required=True)
    g.add_argument("--soft", action="store_true")
    args = parser.parse_args()
    {"usage": usage, "capture": capture, "guard": guard}[args.cmd](args)


if __name__ == "__main__":
    main()
