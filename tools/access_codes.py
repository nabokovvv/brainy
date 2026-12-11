"""Owner's tool for access codes: create a batch to sell, grant, revoke, list.

    python tools/access_codes.py create --days 30 --count 10 --note funpay
    python tools/access_codes.py create --days 30 --count 10 --links askbrainy_com_bot
    python tools/access_codes.py grant  --chat 215324216 --days 30
    python tools/access_codes.py revoke --chat 215324216
    python tools/access_codes.py status --chat 215324216
    python tools/access_codes.py list

Codes are printed ONCE, at creation: only their hashes are stored, so a lost
code cannot be shown again (create a new one). The database is the one the bot
reads (ACCESS_DB_PATH, default ~/.local/state/brainy/access.sqlite3); the bot
sees a grant or a revoke within a minute, without a restart.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from brainy_core.access import AccessStore  # noqa: E402

_DEFAULT_DB = "~/.local/state/brainy/access.sqlite3"


def _open(path: str) -> AccessStore:
    db = Path(path).expanduser()
    db.parent.mkdir(parents=True, exist_ok=True)
    store = AccessStore(str(db))
    db.chmod(0o600)
    return store


def _date(moment: float) -> str:
    return time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(moment))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Access codes for Brainy.")
    parser.add_argument(
        "--db", default=os.environ.get("ACCESS_DB_PATH", _DEFAULT_DB), help="access database"
    )
    commands = parser.add_subparsers(dest="command", required=True)

    create = commands.add_parser("create", help="new codes, printed once")
    create.add_argument("--days", type=int, required=True)
    create.add_argument("--count", type=int, default=1)
    create.add_argument("--note", default="", help="where they are sold, for your records")
    create.add_argument(
        "--links", metavar="BOT_USERNAME", help="also print t.me links that redeem on tap"
    )

    grant = commands.add_parser("grant", help="give a chat days without a code")
    grant.add_argument("--chat", type=int, required=True)
    grant.add_argument("--days", type=int, required=True)

    revoke = commands.add_parser("revoke", help="end a chat's access now")
    revoke.add_argument("--chat", type=int, required=True)

    status = commands.add_parser("status", help="when a chat's access ends")
    status.add_argument("--chat", type=int, required=True)

    commands.add_parser("list", help="codes: days, note, redeemed by whom")

    args = parser.parse_args(argv)
    store = _open(args.db)
    try:
        if args.command == "create":
            for code in store.create_codes(args.days, args.count, note=args.note):
                if args.links:
                    print(f"{code}\thttps://t.me/{args.links.lstrip('@')}?start={code}")
                else:
                    print(code)
        elif args.command == "grant":
            print(f"chat {args.chat}: access until {_date(store.grant(args.chat, args.days))}")
        elif args.command == "revoke":
            print(f"chat {args.chat}: {'revoked' if store.revoke(args.chat) else 'had no access'}")
        elif args.command == "status":
            until = store.paid_until(args.chat)
            if until > time.time():
                print(f"chat {args.chat}: access until {_date(until)}")
            else:
                print(f"chat {args.chat}: free mode")
        elif args.command == "list":
            records = store.codes()
            used = sum(1 for record in records if record.redeemed_by is not None)
            for record in records:
                state = (
                    f"redeemed by {record.redeemed_by} at {_date(record.redeemed_at or 0)}"
                    if record.redeemed_by is not None
                    else "unused"
                )
                print(
                    f"{record.code_hash[:12]}  {record.days:>4}d  {_date(record.created_at)}"
                    f"  {record.note or '-':<12}  {state}"
                )
            print(f"total {len(records)}, redeemed {used}, unused {len(records) - used}")
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    finally:
        store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
