"""누출 화자 대장(`lib.leak_ledger`)을 사람이 보고 상태를 바꾸는 작은 CLI. **대장 파일 하나만 만진다**(DB·합성·요청에는 닿지 않는다).

    python -m scripts.qc_leak_ledger list [--state-dir output/qc_cycle] [--dry-run] [--state 새로걸림 ...]
    python -m scripts.qc_leak_ledger set 참조교체대기 spk001 spk002 ... [--state-dir D] [--dry-run] [--by 이름] [--note 메모]

상태: 새로걸림 · 알림보냄 · 참조후보있음 · 참조교체대기 · 교체완료 · 제외 (러너는 사람이 정한 상태를 덮어쓰지 않는다). 대장에 없는 화자는 만들지 않는다(exit 2).
러너와 같은 잠금(`<파일>.lock`)을 쓰므로 러너가 바퀴 중이어도 안전하다. 종료 코드: 0 정상 · 2 인자·대장 오류(깨진 파일 포함 — 덮어쓰지 않는다).
"""

from __future__ import annotations

import argparse
import getpass
import sys
import time
from pathlib import Path

_SRC = str(Path(__file__).resolve().parents[1])
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from lib import leak_ledger as LL  # noqa: E402

PROJECT = Path(__file__).resolve().parents[2]


def login_name() -> str:
    """로그인 이름(passwd 에 uid 가 없는 컨테이너에서는 getpass 가 KeyError — 그때는 unknown)."""
    try:
        return getpass.getuser()
    except Exception:  # noqa: BLE001
        return "unknown"


def main(argv: list[str] | None = None) -> int:
    """CLI."""
    ap = argparse.ArgumentParser(prog="qc_leak_ledger", description=__doc__.split("\n")[0])
    ap.add_argument("--state-dir", default=str(PROJECT / "output" / "qc_cycle"))
    ap.add_argument("--dry-run", action="store_true", help="leak_ledger.dryrun.jsonl 을 대상으로")
    sub = ap.add_subparsers(dest="cmd", required=True)
    ls = sub.add_parser("list", help="대장 출력(TSV)")
    ls.add_argument("--state", nargs="*", choices=LL.STATES, default=None, help="이 상태만")
    st = sub.add_parser("set", help="화자들의 상태를 바꾼다")
    st.add_argument("status", choices=LL.STATES)
    st.add_argument("speakers", nargs="+")
    st.add_argument("--by", default=None, help="이력에 남길 이름(기본: 로그인 이름, 알 수 없으면 unknown)")
    st.add_argument("--note", default=None, help="메모(없으면 그대로)")
    args = ap.parse_args(argv)
    path = LL.ledger_path(args.state_dir, not args.dry_run)
    try:
        if args.cmd == "list":
            entries = LL.load(path)
            print("\t".join(("speaker_id", "state", "leak", "n", "leak_rate", "ref_end_punct", "first_seen", "notified_at", "note")))
            for d in sorted(entries.values(), key=lambda d: (LL.STATES.index(d["state"]), -float(d.get("leak_rate") or 0), d["speaker_id"])):
                if args.state and d["state"] not in args.state:
                    continue
                print("\t".join(str(x) for x in (d["speaker_id"], d["state"], d.get("leak"), d.get("n"), d.get("leak_rate"), d.get("ref_end_punct"),
                                                 d.get("first_seen"), d.get("notified_at") or "", d.get("note") or "")))
            return 0
        now = time.strftime("%Y-%m-%d %H:%M:%S")
        with LL.locked(path):
            entries = LL.load(path)
            missing = [s for s in args.speakers if s not in entries]
            if missing:
                print(f"대장에 없는 화자 {len(missing)}명: {', '.join(missing[:10])} — 아무것도 바꾸지 않았다", file=sys.stderr)
                return 2
            for s in args.speakers:
                LL.set_state(entries, s, args.status, now, args.by or login_name(), args.note)
            LL.save(path, entries)
        print(f"{len(args.speakers)}명을 {args.status} 로 바꿨다 ({path.name})")
        return 0
    except (LL.LedgerError, ValueError) as e:
        print(f"오류: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
