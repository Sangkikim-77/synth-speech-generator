'시드된 DB 위에서 모든 모니터링 API 응답을 JSON 으로 덤프하고 페이지 HTML 을 저장한다 (JS 점검용).'

import contextlib
import json
import sys
import tempfile
from datetime import timedelta
from pathlib import Path

sys.path.insert(0, "/app/src")
from lib.monitor_page import PAGE_HTML  # noqa: E402
from lib.monitor_retry import RetryWriter  # noqa: E402
from tests import monitorkit as kit  # noqa: E402
from tests.conftest import write_ref_audio  # noqa: E402
from tests.dbkit import create_database, drop_database  # noqa: E402

out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/app/output/monitor_js_check")
out.mkdir(parents=True, exist_ok=True)
(out / "page.html").write_text(PAGE_HTML, encoding="utf-8")
db, creds = create_database()
tmp = Path(tempfile.mkdtemp())
try:
    info = kit.seed_all(db, tmp / "storage")
    kit.create_failures_table(db)          # 실패 탭: 원본 schema(v5)의 utt_failures 를 그대로 다시 만든다(시드만 시험용)
    kit.seed_failures(db)
    kit.seed_chains(db)                    # 재시도 사슬(N회째)·재시도 불가·숨김 행
    kit.seed_success_chains(db)            # 재시도 성공 사슬(「재시도 성공」 필터) — 기본 보기 건수는 변하지 않는다
    cfg = kit.make_cfg(deadline=(info["now"].date() + timedelta(days=91)).isoformat(), project__target_hours=100)
    src = kit.make_source(creds, audio_root=str(tmp / "storage"))
    app = kit.make_app(cfg, [src], ref_roots=[tmp / "output"],
                       retry=RetryWriter(creds))                      # 일회성 DB 라 접속 정보는 root — 열 단위 권한 계정은 test_monitor_failures.py 가 시험한다
    c = app.test_client()
    legacy = contextlib.ExitStack()
    legacy.enter_context(kit.canon_patch("absent"))       # 채택 정본 없음 = 파이프라인 반영 전 — 아래 기존 덤프는 채택 기능이 꺼진 모양이다(정본이 HEAD 에 생겨도 같은 모양으로 고정)
    urls = {
        "snapshot": "/api/monitoring/snapshot", "daily": "/api/monitoring/daily?days=14",
        "daemons": "/api/monitoring/daemons", "deadline": "/api/monitoring/deadline", "bins": "/api/monitoring/bins",
        "speaker_stats": "/api/monitoring/speaker_stats", "listen_speakers": "/api/monitoring/listen_speakers?limit=20",
        "speaker_utterances": "/api/monitoring/speaker_utterances?speaker=spk_a&limit=100",
        "health": "/api/monitoring/health",
    }
    for k, u in urls.items():
        r = c.get(u)
        assert r.status_code == 200, (k, r.status_code)
        (out / f"{k}.json").write_text(json.dumps(r.get_json(), ensure_ascii=False), encoding="utf-8")
    # 실패 탭: 재시도 켜짐 / 꺼짐(DB_RETRY_* 없음) / 재시도 요청 응답 / 스키마 v4(표 없음)
    off = kit.make_app(cfg, [src], ref_roots=[tmp / "output"]).test_client()
    fl = {"failures": c.get("/api/monitoring/failures?limit=50&offset=0"), "failures_noretry": off.get("/api/monitoring/failures?limit=50&offset=0"),
          "failures_succeeded": c.get("/api/monitoring/failures?limit=50&offset=0&view_state=succeeded"),
          "retry": c.post("/api/monitoring/retry", json={"utt_ids": [1005, 3001], "requested_by": "점검"})}
    kit.seed_fail_audio(db, tmp / "storage")      # 실패한 소리(v6): audio_path 열을 더하고 3001·3006 에 실제 소리 파일 — 위 덤프(v5 모양) 뒤라 다른 덤프는 그대로다
    src.mdb._cache.clear()
    fl["failures_failaudio"] = c.get("/api/monitoring/failures?limit=50&offset=0")
    fa = [i["fail_audio_url"] for i in fl["failures_failaudio"].get_json()["items"] if i["fail_audio_url"]]
    assert fa and all(c.get(u).status_code == 200 for u in fa), fa      # 덤프에 실린 「실패한 소리」 주소는 실제로 열린다
    legacy.close()
    # 채택(실패 아님): v7 ENUM + 계약 고정값 정본 + 채택 중·채택됨·닫힌 행·XSS 행. 3001·3006 은 거부 판정 분류로 바꿔 채택 대상이 된다(소리 파일은 위에서 만들었다)
    kit.set_accept_enum(db, True)

    def seed_accept(cur):
        cur.execute("UPDATE utt_failures SET error_kind='runaway_tail', error='runaway tail: trail 900 ms' WHERE utt_id=3001")
        cur.execute("UPDATE utt_failures SET error_kind='silent_audio', error='silent audio: peak -80 dBFS' WHERE utt_id=3006")
        for uid, kind, err, st, succ, ap in (
                (7001, "truncated_audio", "truncated audio: 0.3 s", "accept_requested", None, "_failed_audio/spk_a/100/7001.flac"),            # 채택 중
                (7002, "runaway_tail", "채택: 들어 보니 정상 | 원래: runaway tail: trail 900 ms", "done", 7002, None),                           # 채택됨(문장은 utterances 7002)
                (7003, "runaway_tail", "재시도 불가: 반복 실패(runaway_tail) | 원래: runaway tail", "failed_again", None, "_failed_audio/spk_a/100/7003.flac"),   # 닫힌 행 — 채택 가능
                (7004, "silent_audio", "<b>silent audio</b>", "none", None, "_failed_audio/spk_a/100/7004.flac")):                              # XSS 문장
            cur.execute("INSERT INTO utt_failures (utt_id, infra_id, batch_id, speaker_id, text_id, node, gpu, worker_id, error, error_kind, est_sec, n_syllables, token_cap,"
                        " failed_at, retry_state, retry_utt_id, audio_path) VALUES (%s,%s,100,'spk_a',%s,'node-a','0','w1',%s,%s,2.0,5,300,NOW() - INTERVAL %s SECOND,%s,%s,%s)",
                        (uid, kit.INFRA, f"a{uid}", err, kind, uid - 6900, st, succ, ap))
        cur.execute("INSERT INTO utterances (utt_id, batch_id, seq, infra_id, speaker_id, bin_id, text_id, text, n_syllables, est_sec, status, filepath, file_bytes, duration_sec, sample_rate)"
                    " VALUES (7002,100,902,%s,'spk_a',2,'a7002','채택된 문장입니다.',10,2.0,'synthesized','spk_a/100/7002.flac',5000,2.0,24000)", (kit.INFRA,))
        cur.execute("INSERT INTO utterances (utt_id, batch_id, seq, infra_id, speaker_id, bin_id, text_id, text, n_syllables, est_sec, status, error) VALUES"
                    " (7004,100,904,%s,'spk_a',2,'a7004','<img src=x onerror=alert(1)>',10,2.0,'failed','silent')", (kit.INFRA,))
    kit.run(db, seed_accept)
    for rel in ("_failed_audio/spk_a/100/7001.flac", "_failed_audio/spk_a/100/7003.flac", "_failed_audio/spk_a/100/7004.flac", "spk_a/100/7002.flac"):
        f = tmp / "storage" / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        write_ref_audio(f, 0.3)
    src.mdb._cache.clear()
    with kit.canon_patch("contract"):
        q = "/api/monitoring/failures?limit=50&offset=0"
        fl["failures_accept"] = c.get(q)
        fl["failures_accepted"] = c.get(q + "&view_state=accepted")
        fl["accept"] = c.post("/api/monitoring/accept", json={"utt_ids": [3001, 7003, 7001], "requested_by": "점검"})
    with kit.canon_patch("absent"):
        fl["failures_accept_off"] = c.get(q)                   # 같은 DB·같은 앱인데 정본이 없으면(정본·계약 고정값을 뺀 상태) 채택 기능이 꺼진다
    db.call_with_retry(lambda cur: cur.execute("DROP TABLE utt_failures"))
    src.mdb._cache.clear()
    fl["failures_v4"] = c.get("/api/monitoring/failures?limit=50&offset=0")
    for k, r in fl.items():
        assert r.status_code == 200, (k, r.status_code)
        (out / f"{k}.json").write_text(json.dumps(r.get_json(), ensure_ascii=False), encoding="utf-8")
    print("dumped", sorted(urls), sorted(fl))
finally:
    drop_database(db, creds)
