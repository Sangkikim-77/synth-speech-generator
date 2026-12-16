'실패 발화 기록·재시도 상태 (스키마 v5 `utt_failures`'

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from lib.text import PUNCT_MODES, PUNCT_PERIODS, PUNCT_PERIODS_QE, synth_pron

if TYPE_CHECKING:   # 런타임 import 는 하지 않는다 — lib.db 가 이 모듈의 classify_error 를 쓰므로 순환이 된다
    from lib.db import Db

KIND_EMPTY_AUDIO = "empty_audio"
KIND_SAMPLE_RATE = "sample_rate"
KIND_TIMEOUT = "timeout"
KIND_OOM = "oom"
KIND_SERVER = "server_error"
KIND_DECODE = "decode"
KIND_OTHER = "other"

KIND_SILENT = "silent_audio"        # R1 무음: 유성 프레임 없음 또는 피크가 임계 미만
KIND_TRUNCATED = "truncated_audio"  # R2 잘림: 너무 짧거나 길이 ÷ 추정 길이가 임계 미만(종료 토큰을 너무 일찍 냄)
KIND_RUNAWAY = "runaway_tail"       # R3 상한 폭주: 토큰 상한에 닿았고 끝 무음이 임계 초과(뒤를 무음으로 채움)
BAD_AUDIO_KINDS = (KIND_SILENT, KIND_TRUNCATED, KIND_RUNAWAY)
ERR_SILENT, ERR_TRUNCATED, ERR_RUNAWAY = "silent audio", "truncated audio", "runaway tail"   # 에러 문자열 머리(classify_error 가 본다)
ERROR_KINDS = (KIND_EMPTY_AUDIO, KIND_SAMPLE_RATE, KIND_TIMEOUT, KIND_OOM, KIND_SERVER, KIND_DECODE, KIND_OTHER, *BAD_AUDIO_KINDS)
RETRY_STATES = ("none", "requested", "queued", "done", "failed_again")
REQUESTABLE = ("none", "failed_again")           # 요청할 수 있는 상태(계약 §3-1) — 이 상태에 더해 retry_utt_id IS NULL · 재시도 불가가 아닐 것(REQUESTABLE_SQL)
REFUSE_PREFIX = "재시도 불가: "                    # failed_again 으로 닫은 사유의 머리(계약 §3-4)
ORIGIN_SEP = " | 원래: "                          # 사유 뒤에 원래 에러를 붙일 때 구분자(사유가 거듭 덧붙지 않게 마지막 구분자 뒤만 원래 에러로 본다)
REPEAT_FAIL = "반복 실패"                          # planner 의 반복 실패 닫기 사유 「반복 실패(<분류>)」의 머리(계약 §3-4 v1.2)
REOPEN_PREFIX = "재열기: "                         # 반복 실패로 닫힌 행을 한 번 다시 연 표시 — 「재시도 불가: 」 자리만 바꾼다(사유·원래 에러는 뒤에 그대로, 계약 §3-7)
AUTO_REQUESTER = "auto:"
ACCEPT_PREFIX = "채택: "
REFUSE_SQL = ("retry_state='failed_again', error=LEFT(CONCAT(%s, %s, %s, SUBSTRING_INDEX(COALESCE(error, ''), %s, -1)), 512)")

# 처리할 수 없으면 원래 상태로 되돌린다(`revert_accept_request`). 계약 §3-10. ENUM 의 **맨 끝**에 더한 값이라 RETRY_STATES(v5 재시도 고리 5종)는 그대로 둔다.
ACCEPT_REQUESTED = "accept_requested"
RETRY_STATE_ENUM = (*RETRY_STATES, ACCEPT_REQUESTED)   # utt_failures.retry_state ENUM 의 정의 순서(v7) — schema/synth_speech.sql·lib.db 이행이 이것과 같다(test_accept_request 가 대조)
ACCEPT_SCHEMA_VERSION = 7                              # 이 상태 값이 ENUM 에 생긴 스키마 판 — 그 아래 판에 'accept_requested' 를 쓰면 1265(엄격 모드)로 거부된다
ACCEPT_MONITOR_REASON = "모니터에서 사람이 문제 없음으로 판단"   # 모니터 요청을 planner 가 채택할 때 error 「채택: <사유> | 원래: …」 에 들어가는 사유(모니터는 사유를 받지 않는다)
ACCEPT_MONITOR_WHO = "monitor"                         # 요청 행의 requested_by 가 비었을 때 채택자로 쓰는 값


LIKE_ESCAPE = "!"      # LIKE 이스케이프 문자 — `ESCAPE '!'` 로 명시한다(모니터와 같은 문자). `\\` 는 NO_BACKSLASH_ESCAPES 세션에서 보통 글자라 쓰지 않는다(`ESCAPE '\\'` 는 거기서 1210)


def like_escape(text: str) -> str:
    """LIKE 패턴 안에서 문자 그대로 쓰도록 `!`·`%`·`_` 앞에 `!` 를 붙인다(`ESCAPE '!'` 와 짝)."""
    return text.replace(LIKE_ESCAPE, LIKE_ESCAPE * 2).replace("%", LIKE_ESCAPE + "%").replace("_", LIKE_ESCAPE + "_")


# 요청 가능 조건의 **정본**(계약 §3-1 v1.1) — 모니터도 이것을 import 한다. 상태 + 재시도 발화가 아직 없고(이미 새 행으로 이어졌다) + 재시도 불가로 닫힌 행이 아닐 것.
# error 가 NULL 이면 불가 사유가 없으니 요청 가능. 자리표시자 1개 = REFUSED_LIKE.
REQUESTABLE_SQL = ("retry_state IN ('none','failed_again') AND retry_utt_id IS NULL"
                   f" AND (error IS NULL OR error NOT LIKE %s ESCAPE '{LIKE_ESCAPE}')")
REFUSED_LIKE = like_escape(REFUSE_PREFIX) + "%"


def is_accepted(error: str | None, retry_state: str | None) -> bool:
    """사람이 채택한 행인가(계약 §3-9) — `done` 이고 error 가 「채택: 」로 시작. 채택 행은 retry_utt_id = 자기 utt_id(발화 자신이 성공 결과)·audio_path NULL 이다."""
    return retry_state == "done" and str(error or "").startswith(ACCEPT_PREFIX)



# utt_failures 의 열만 본다(모니터 계정은 그 표 SELECT 뿐이다):
#   ① 상태 none·failed_again — 이미 requested·queued(재시도 중)·accept_requested·done 인 행은 빠진다(재시도와의 경합은 이 조건이 곧 UPDATE 의 WHERE 라 한쪽만 이긴다)
#   ② 「재시도 불가」로 닫힌 행·「재열기」 행도 들어간다(사람이 들어 보고 문제없다면 닫힌 이유와 무관하게 채택한다) — error 머리로 빼는 것은 이미 채택된 행(「채택: 」)뿐
#   ③ 재시도 발화가 아직 없다 ④ 거부 판정 3종 ⑤ 보관 소리 경로가 있다(NULL·빈 문자열 아님).
# 같은 조건을 파이썬으로 본 것이 `accept_row_reason`(CLI·planner 의 판정)이다 — 둘 다 아래 상수(ACCEPTABLE_STATES·BAD_AUDIO_KINDS·ACCEPT_PREFIX)에서만 만들고
# test_accept_request 가 DB 로 같은 집합인지 대조한다. 자리표시자 수 == len(acceptable_params()) 도 시험으로 고정(모니터는 둘이 다르면 단추를 끈다).
# 이 표만으로 볼 수 없는 조건(발화 failed · 파일 실재 · 같은 문장의 다른 행 · 배치·원장 대조 · 소리 형식)은 planner 가 처리할 때 보고, 안 맞으면 원래 상태로 되돌린다.
ACCEPTABLE_STATES = ("none", "failed_again")
ACCEPTED_LIKE = like_escape(ACCEPT_PREFIX) + "%"
ACCEPTABLE_SQL = (f"retry_state IN ({','.join(repr(s) for s in ACCEPTABLE_STATES)}) AND retry_utt_id IS NULL"
                  f" AND error_kind IN ({','.join(['%s'] * len(BAD_AUDIO_KINDS))}) AND audio_path IS NOT NULL AND audio_path <> ''"
                  f" AND (error IS NULL OR error NOT LIKE %s ESCAPE '{LIKE_ESCAPE}')")


def acceptable_params() -> tuple[str, ...]:
    """`ACCEPTABLE_SQL` 의 자리표시자 값(순서 그대로 — `BAD_AUDIO_KINDS` 3개 + 「채택: 」 LIKE 패턴 1개 = 4개). 모니터는 이 튜플을 WHERE 자리에 그대로 이어 붙인다.

    예: `UPDATE utt_failures SET retry_state='accept_requested', requested_at=…, requested_by=%s WHERE utt_id IN (%s,…) AND ` + ACCEPTABLE_SQL
        파라미터 (요청자, *utt_ids, *acceptable_params())
    """
    return (*BAD_AUDIO_KINDS, ACCEPTED_LIKE)


def accept_row_reason(row: Mapping[str, Any], states: Sequence[str] = ACCEPTABLE_STATES) -> str | None:
    """utt_failures 한 행이 채택 조건(`ACCEPTABLE_SQL` 과 같은 것 — 상태는 `states`)에 맞으면 None, 아니면 건너뜀 사유(CLI 출력 문구 그대로).

    row 에는 error_kind·retry_state·retry_utt_id·audio_path·error 가 있어야 한다. 사유는 이 순서로 처음 걸린 것 하나: 분류 → 상태 → 재시도 발화 → 보관 경로 → 채택 표시.
    states: 모니터 요청은 `ACCEPTABLE_STATES`, 요청을 처리하는 planner 는 (`ACCEPT_REQUESTED`,), CLI 는 둘을 합친 것(`lib.accept.CLI_STATES`).
    """
    if row["error_kind"] not in BAD_AUDIO_KINDS:
        return f"분류 {row['error_kind']}(거부 판정 3종이 아님 — 소리가 없다)"
    if row["retry_state"] not in states:
        return f"재시도 상태 {row['retry_state']}(요청·진행 중이거나 끝남)"
    if row["retry_utt_id"] is not None:
        return "재시도 발화가 이미 있음(retry_utt_id)"
    if row["audio_path"] is None:
        return "보관 소리 없음(audio_path NULL)"
    if row["audio_path"] == "":
        return "보관 소리 없음(audio_path 빈 문자열)"
    if str(row["error"] or "").startswith(ACCEPT_PREFIX):
        return "이미 채택된 행(error 「채택: 」)"
    return None


def is_acceptable(row: Mapping[str, Any]) -> bool:
    """모니터가 「실패 아님」 요청을 보낼 수 있는 행인가 — `ACCEPTABLE_SQL` 의 파이썬 판정(화면 단추를 켤지 정할 때). 서버(DB)의 판정이 최종이다."""
    return accept_row_reason(row) is None


def is_accept_requested(row: Mapping[str, Any]) -> bool:
    """채택 요청을 받아 planner 처리를 기다리는 행인가(`retry_state='accept_requested'`). 재시도 요청·자동 재시도·재열기·mark_bad_audio·reconcile 어느 것도 이 행을 건드리지 않는다."""
    return row.get("retry_state") == ACCEPT_REQUESTED


def revert_accept_request(cur: Any, utt_id: int) -> int:
    """처리할 수 없는 채택 요청을 원래 상태로 되돌린다(호출자의 트랜잭션 안에서). 되돌린 행 수(0 또는 1 — 이미 accept_requested 가 아니면 0).

    원래 상태는 요청 때 덮였으므로 error 로 정한다: 「재시도 불가: 」로 시작하면 failed_again, 아니면 none. 지금 코드에서 요청할 수 있는 행(`ACCEPTABLE_SQL` —
    retry_utt_id NULL)이 failed_again 이 되는 길은 `refuse_retry`(error 머리 「재시도 불가: 」) 하나뿐이라 이 규칙으로 원래 값이 돌아온다. error·audio_path 는 건드리지 않는다.
    requested_at·requested_by 는 채택을 요청한 시각·사람 그대로 남는다(그 전 값은 요청 때 이미 덮였다 — 「마지막으로 이 행에 무엇을 요청했나」).
    """
    cur.execute(f"UPDATE utt_failures SET retry_state=IF(COALESCE(error, '') LIKE %s ESCAPE '{LIKE_ESCAPE}', 'failed_again', 'none')"
                " WHERE utt_id=%s AND retry_state=%s", (REFUSED_LIKE, int(utt_id), ACCEPT_REQUESTED))
    return int(cur.rowcount)


def classify_error(error: str | None) -> str:
    """에러 문자열 → 분류(`error_kind`, 필터용). 어댑터·작업자가 쓰는 문자열 형태가 정본이다 — 모르는 것은 other.

    empty_audio: `empty audio`·`빈 오디오`·`empty response` · sample_rate: `sample_rate X != Y` · timeout: 문자열에 timed out/timeout
    · oom: `oom…` · server_error: `http NNN: …`·`http: …`(연결 실패)·`tts: …`·`missing output` · decode: `decode: …`·다채널 응답
    · silent_audio: `silent audio…` · truncated_audio: `truncated audio…` · runaway_tail: `runaway tail…`(작업자 거부 판정·mark_bad_audio) · other: 그 밖.
    timeout 은 http 접두보다 먼저 본다(`http: … Read timed out` 은 서버 오류가 아니라 시간 초과). 거부 판정 머리는 맨 먼저 본다(뒤에 붙는 측정값 문구가 다른 규칙에 걸리지 않게).
    """
    e = (error or "").strip()
    low = e.lower()
    for head, kind in ((ERR_SILENT, KIND_SILENT), (ERR_TRUNCATED, KIND_TRUNCATED), (ERR_RUNAWAY, KIND_RUNAWAY)):
        if low.startswith(head):
            return kind
    if low.startswith(("empty audio", "empty response")) or e.startswith("빈 오디오"):
        return KIND_EMPTY_AUDIO
    if low.startswith("sample_rate"):
        return KIND_SAMPLE_RATE
    if "timed out" in low or "timeout" in low:
        return KIND_TIMEOUT
    if low.startswith("oom"):
        return KIND_OOM
    if low.startswith(("http", "tts:", "missing output")):
        return KIND_SERVER
    if low.startswith("decode") or e.startswith("다채널"):
        return KIND_DECODE
    return KIND_OTHER


def bad_audio_streak(chain: Sequence[tuple[int, str]], utt_id: int) -> tuple[int, str | None]:
    """같은 (화자, text_id) 의 실패 행들 [(utt_id, error_kind)] 에서, utt_id 를 끝으로 거꾸로 **연속된** 거부 판정 실패(BAD_AUDIO_KINDS) 수와 utt_id 자신의 분류.

    재시도 발화는 늘 더 큰 utt_id 를 받으므로(id_alloc 단조 증가) utt_id 순서가 곧 실패 순서다. utt_id 보다 큰 행(그 뒤의 실패)은 보지 않는다.
    다른 분류(timeout 등)가 끼면 거기서 끊긴다. utt_id 자신이 거부 판정 실패가 아니면 (0, 그 분류).
    """
    kinds = sorted((int(u), k) for u, k in chain if int(u) <= int(utt_id))
    own = next((k for u, k in kinds if u == int(utt_id)), None)
    n = 0
    for _u, k in reversed(kinds):
        if k not in BAD_AUDIO_KINDS:
            break
        n += 1
    return n, own


PRON_COMMA_KINDS = (KIND_TRUNCATED,)


def retry_pron(error_kind: str | None, pron: str | None, mode: str = PUNCT_PERIODS) -> str | None:
    'failures'
    if mode not in PUNCT_MODES:
        raise ValueError(f"알 수 없는 pron_punct {mode!r} — {PUNCT_MODES} 중 하나")   # 오타가 조용히 마침표만으로 떨어지지 않게
    return synth_pron(pron, mode if mode == PUNCT_PERIODS_QE else PUNCT_PERIODS) if error_kind in PRON_COMMA_KINDS else pron


def auto_request(db: Db, infra_id: str, kinds: Sequence[str], delay_sec: int, limit: int, dry_run: bool = False) -> int:
    'planner 의 자동 재시도 요청(계약 §3-8'
    if not kinds or limit <= 0:
        return 0
    where = (f"infra_id=%s AND error_kind IN ({','.join(['%s'] * len(kinds))}) AND {REQUESTABLE_SQL}"
             f" AND (error IS NULL OR error NOT LIKE %s ESCAPE '{LIKE_ESCAPE}') AND failed_at <= NOW() - INTERVAL %s SECOND")
    args = [infra_id, *kinds, REFUSED_LIKE, like_escape(REOPEN_PREFIX) + "%", int(delay_sec)]

    def run(cur: Any) -> int:
        if dry_run:
            cur.execute(f"SELECT COUNT(*) AS n FROM (SELECT utt_id FROM utt_failures WHERE {where} ORDER BY utt_id LIMIT %s) t", (*args, int(limit)))
            return int(cur.fetchone()["n"])
        cur.execute("UPDATE utt_failures SET retry_state='requested', requested_at=NOW(), requested_by=LEFT(CONCAT(%s, error_kind), 64)"
                    f" WHERE {where} ORDER BY utt_id LIMIT %s", (AUTO_REQUESTER, *args, int(limit)))
        return int(cur.rowcount)

    return db.call_with_retry(run)


def reopen_closed(db: Db, utt_ids: Sequence[int] | None = None, requester_prefix: str | None = None,
                  requested_by: str = "cli", dry_run: bool = True) -> dict[str, Any]:
    '반복 실패로 닫힌 행을 **한 번** 다시 `requested` 로 연다(계약 §3-7'
    where = ["f.retry_state='failed_again'", "f.retry_utt_id IS NULL", f"f.error LIKE %s ESCAPE '{LIKE_ESCAPE}'"]
    args: list[Any] = [like_escape(REFUSE_PREFIX + REPEAT_FAIL + "(") + "%"]
    if utt_ids:
        where.append("f.utt_id IN (" + ",".join(["%s"] * len(utt_ids)) + ")")
        args += [int(u) for u in utt_ids]
    if requester_prefix:
        where.append(f"f.requested_by LIKE %s ESCAPE '{LIKE_ESCAPE}'")
        args.append(like_escape(requester_prefix) + "%")
    reopened_like = like_escape(REOPEN_PREFIX) + "%"

    def run(cur: Any) -> dict[str, Any]:
        cur.execute("SELECT f.utt_id, f.error_kind, u.pron, EXISTS(SELECT 1 FROM utt_failures p WHERE p.speaker_id=f.speaker_id AND p.text_id=f.text_id"
                    f" AND p.error LIKE %s ESCAPE '{LIKE_ESCAPE}') AS reopened FROM utt_failures f LEFT JOIN utterances u ON u.utt_id=f.utt_id"
                    " WHERE " + " AND ".join(where) + " ORDER BY f.utt_id", (reopened_like, *args))
        found = cur.fetchall()
        ids: list[int] = []
        out: dict[str, Any] = {"matched": len(found), "skipped_kind": {}, "skipped_no_change": 0, "skipped_reopened": 0}
        for r in found:
            kind = r["error_kind"]
            if kind not in PRON_COMMA_KINDS:
                out["skipped_kind"][kind] = out["skipped_kind"].get(kind, 0) + 1
            elif retry_pron(kind, r["pron"]) == r["pron"]:
                out["skipped_no_change"] += 1
            elif r["reopened"]:
                out["skipped_reopened"] += 1
            else:
                ids.append(int(r["utt_id"]))
        n = 0
        if not dry_run and ids:
            cur.execute(f"UPDATE utt_failures f SET f.retry_state='requested', f.requested_at=NOW(), f.requested_by=%s,"
                        f" f.error=LEFT(CONCAT(%s, SUBSTRING(f.error, {len(REFUSE_PREFIX) + 1})), 512)"
                        " WHERE " + " AND ".join([*where, "f.utt_id IN (" + ",".join(["%s"] * len(ids)) + ")"]),
                        (requested_by[:64], REOPEN_PREFIX, *args, *ids))
            n = int(cur.rowcount)
        return {**out, "reopenable": len(ids), "updated": n, "utt_ids": ids[:20]}

    return db.call_with_retry(run)


def record_failures(cur: Any, failed: Sequence[tuple[int, str | None]], node: str | None, gpu: str | None,
                    worker_id: str | None, audio_paths: Mapping[int, str] | None = None) -> None:
    """실패 발화 [(utt_id, error)] 를 utt_failures 에 넣는다 — **호출자의 트랜잭션 안에서**(commit_synth, utterances UPDATE 뒤).

    나머지 열(batch_id·화자·text_id·길이·token_cap)은 방금 갱신한 utterances 행에서 가져온다. 이미 있으면(이행 채우기와의 겹침) 건드리지 않는다
    (`ON DUPLICATE KEY UPDATE utt_id=utt_id`(자기 자신) — INSERT IGNORE 는 다른 오류도 삼켜서 쓰지 않는다).
    audio_paths {utt_id: 보관 경로}(v6): 거부된 소리를 보관한 발화만 audio_path 를 채운다 — 그 밖(다른 실패·보관 못 함)은 NULL. 보관 대상이 아닌 분류(`BAD_AUDIO_KINDS` 밖)에
    경로가 오면 ValueError(보관은 거부 판정 3종만). 경로 형태 검증은 호출자(`lib.storage.is_failed_relpath`)가 한다.
    """
    if not failed:
        return
    audio_paths = audio_paths or {}
    for uid, err in failed:
        if uid in audio_paths and classify_error(err) not in BAD_AUDIO_KINDS:
            raise ValueError(f"보관 대상이 아닌 실패에 audio_path 가 주어졌다: utt {uid} ({classify_error(err)})")
    cur.executemany(
        "INSERT INTO utt_failures (utt_id, infra_id, batch_id, speaker_id, text_id, node, gpu, worker_id, error, error_kind,"
        " est_sec, n_syllables, token_cap, failed_at, audio_path)"
        " SELECT u.utt_id, u.infra_id, u.batch_id, u.speaker_id, u.text_id, %s, %s, %s, u.error, %s, u.est_sec, u.n_syllables,"
        " u.token_cap, NOW(), %s FROM utterances u WHERE u.utt_id=%s ON DUPLICATE KEY UPDATE utt_failures.utt_id=utt_failures.utt_id",
        [(node, gpu, worker_id, classify_error(err), audio_paths.get(uid), uid) for uid, err in failed],
    )


def retry_done_audio(cur: Any, first_utt_id: int, last_utt_id: int) -> list[str]:
    """이 범위의 재시도 발화가 **성공(synthesized)** 해 곧 done 으로 닫힐 원래 행의 보관 파일 경로(audio_path) 목록(v6).

    `sync_retry_results`(범위 지정) **앞에서**, 같은 트랜잭션 안에서 부른다 — 그 UPDATE 가 audio_path 를 NULL 로 비우므로 비운 뒤에는 어느 파일인지 잃는다.
    호출자는 **커밋이 성공한 뒤** 이 경로의 파일을 지운다(롤백되면 행이 그대로 보관 경로를 가리키므로 파일도 남아야 한다).
    """
    cur.execute("SELECT f.audio_path AS p FROM utt_failures f JOIN utterances u ON u.utt_id=f.retry_utt_id"
                " WHERE f.retry_state='queued' AND u.status='synthesized' AND f.audio_path IS NOT NULL"
                " AND f.retry_utt_id BETWEEN %s AND %s", (first_utt_id, last_utt_id))
    return [str(r["p"]) for r in cur.fetchall()]


def sync_retry_results(cur: Any, first_utt_id: int | None = None, last_utt_id: int | None = None) -> int:
    """`queued` 인 원래 행을 재시도 발화의 확정 결과로 닫는다 — synthesized → done · failed → failed_again. 닫은 행 수.

    first/last_utt_id 를 주면 그 범위의 재시도 발화만(작업자가 배치를 확정할 때 — 같은 트랜잭션). 안 주면 전체(이행 뒤 한 번 더 맞추기).
    아직 planned 인 발화는 건드리지 않는다.
    v6: 범위를 준 경우(작업자 확정) **done 으로 닫는 행의 audio_path 를 NULL 로 비운다**(파일은 호출자가 `retry_done_audio` 로 미리 받아 커밋 뒤에 지운다). failed_again 은 그대로 둔다.
    범위를 안 준 전체 맞추기(`reconcile_failures` — 이행 직후 옛 작업자가 남긴 틈)는 열을 건드리지 않는다: 파일을 지울 저장소 경로를 모르는 자리에서 NULL 로 만들면 고아 파일이 생기고,
    스키마 이행 전(열이 없는) DB 에서도 돌아야 한다.
    """
    sql = ("UPDATE utt_failures f JOIN utterances u ON u.utt_id=f.retry_utt_id"
           " SET f.retry_state=IF(u.status='synthesized', 'done', 'failed_again')")
    where = " WHERE f.retry_state='queued' AND u.status IN ('synthesized', 'failed')"
    if first_utt_id is None or last_utt_id is None:
        cur.execute(sql + where)
    else:
        cur.execute(sql + ", f.audio_path=IF(u.status='synthesized', NULL, f.audio_path)" + where + " AND f.retry_utt_id BETWEEN %s AND %s",
                    (first_utt_id, last_utt_id))
    return int(cur.rowcount)


def refuse_retry(cur: Any, where_sql: str, args: Sequence[Any], reason: str) -> int:
    """where_sql 에 맞는 `requested`·`queued` 행을 failed_again + 에러 「재시도 불가: <사유>」 로 닫는다(원래 에러는 ` | 원래: ` 뒤에 남긴다). 닫은 행 수.

    where_sql 은 호출자가 만든 고정 조건(`utt_id=%s` 등)이다 — 사용자 입력을 문자열로 넣지 않는다.
    """
    cur.execute(f"UPDATE utt_failures SET {REFUSE_SQL} WHERE retry_state IN ('requested', 'queued') AND ({where_sql})",
                (REFUSE_PREFIX, reason, ORIGIN_SEP, ORIGIN_SEP, *args))
    return int(cur.rowcount)


def fail_retry_links(cur: Any, first_utt_id: int, last_utt_id: int, reason: str) -> int:
    """재시도 배치가 통째로 실패했을 때(fail_batch·회수 소진) — 그 배치의 재시도 발화들을 **보통 실패처럼** 만들고(utterances failed + utt_failures 새 행 `none`) 원래 `queued` 행을
    failed_again 으로 닫는다(retry_utt_id 는 그대로). 새 행은 「재시도했는데 또 실패」 와 같은 모양이라 다시 요청할 수 있다. 닫은 원래 행 수."""
    sel = "f.retry_state='queued' AND f.retry_utt_id BETWEEN %s AND %s"
    cur.execute("UPDATE utterances u JOIN utt_failures f ON f.retry_utt_id=u.utt_id SET u.status='failed', u.error=%s WHERE " + sel,
                (reason[:512], first_utt_id, last_utt_id))
    cur.execute(
        "INSERT INTO utt_failures (utt_id, infra_id, batch_id, speaker_id, text_id, node, gpu, worker_id, error, error_kind, est_sec, n_syllables,"
        " token_cap, failed_at) SELECT u.utt_id, u.infra_id, u.batch_id, u.speaker_id, u.text_id, b.node, b.gpu_index, b.worker_id, %s, %s, u.est_sec,"
        " u.n_syllables, NULL, NOW() FROM utt_failures f JOIN utterances u ON u.utt_id=f.retry_utt_id JOIN batches b ON b.batch_id=u.batch_id WHERE " + sel
        + " ON DUPLICATE KEY UPDATE utt_failures.utt_id=utt_failures.utt_id",
        (reason[:512], classify_error(reason), first_utt_id, last_utt_id))
    return refuse_retry(cur, "retry_state='queued' AND retry_utt_id BETWEEN %s AND %s", (first_utt_id, last_utt_id),
                        f"재시도 배치 실패({reason})")


def request_retry(db: Db, utt_ids: Sequence[int] | None = None, error_kinds: Sequence[str] | None = None,
                  requested_by: str = "cli", dry_run: bool = False) -> dict[str, Any]:
    """재시도 요청(계약 §3-1 과 같은 UPDATE). utt_ids 또는 error_kinds 중 **하나**로 고른다.

    UPDATE utt_failures SET retry_state='requested', requested_at=NOW(), requested_by=%s
    WHERE (utt_id IN (…) | error_kind IN (…)) AND retry_state IN ('none','failed_again') AND retry_utt_id IS NULL
      AND (error IS NULL OR error NOT LIKE '재시도 불가: %' ESCAPE '!')      (조건의 정본 = REQUESTABLE_SQL)

    재시도 불가로 닫힌 행·이미 재시도 발화가 생긴 행은 요청을 거부한다(0행 — matched 에도 안 센다). dry_run 이면 바꾸지 않고 해당 행만 센다. 반환 {matched, updated, utt_ids(앞 20개)}. Raises: ValueError(조건이 없거나 둘 다).
    """
    if bool(utt_ids) == bool(error_kinds):
        raise ValueError("--utt-id 와 --error-kind 중 정확히 하나를 준다")
    col, vals = ("utt_id", [int(v) for v in utt_ids or ()]) if utt_ids else ("error_kind", [str(v) for v in error_kinds or ()])
    marks = ",".join(["%s"] * len(vals))
    where = f"{col} IN ({marks}) AND {REQUESTABLE_SQL}"
    vals = [*vals, REFUSED_LIKE]

    def run(cur: Any) -> dict[str, Any]:
        cur.execute(f"SELECT utt_id FROM utt_failures WHERE {where} ORDER BY utt_id", vals)
        ids = [int(r["utt_id"]) for r in cur.fetchall()]
        n = 0
        if not dry_run and ids:
            cur.execute(f"UPDATE utt_failures SET retry_state='requested', requested_at=NOW(), requested_by=%s WHERE {where}",
                        (requested_by[:64], *vals))
            n = int(cur.rowcount)
        return {"matched": len(ids), "updated": n, "utt_ids": ids[:20]}

    return db.call_with_retry(run)
