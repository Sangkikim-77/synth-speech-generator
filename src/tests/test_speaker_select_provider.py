"""화자 선별 — 크롤 DB 공급자(가짜 DB 행) (LLD §16-2·§16-4)."""

from __future__ import annotations

import pytest

from lib.speaker_select import config as C
from lib.speaker_select.providers import Funnel, get_provider
from lib.speaker_select.providers import crawl_db as P

GOOD = "오늘 아침 회의에서 새로운 계획을 발표했습니다."


def row(sid, ch=1, spk="SPEAKER_00", text=GOOD, dur=8.0, whisper=None, transcript=None, job=None):
    return {"segment_id": sid, "job_id": job if job is not None else sid // 3, "seg_index": sid, "channel_id": ch,
            "speaker_id": f"ch{ch}_{spk}", "audio_path": f"/x/{sid}.flac", "duration": dur,
            "start_time": 10.0 * sid, "end_time": 10.0 * sid + dur, "source_url": f"http://h/p/ep{sid // 3}.mp3?x=1",
            "transcript": transcript or text,
            "text_whisper": whisper if whisper is not None else text, "text_nemotron": text, "text_qwen3_asr": text}


def provider(rows, **over):
    over = {"raw_root": None, **over}
    cfg = C.load(overrides={"provider": {"crawl_db": over}})
    return P.CrawlDBProvider(cfg["provider"]["crawl_db"], seed=1, fetch=lambda: iter(rows),
                             totals=lambda: {"clips": 999, "speakers": 99}, platforms=lambda: {1: "radio"})


def test_scan_funnel_candidates_anchors_schema():
    rows = [row(i, dur=6.0 + (i % 5) * 0.5) for i in range(1, 13)]                    # 화자 A: 전사 통과 12개
    rows += [row(100 + i, spk="SPEAKER_01", text="음 그러니까 그렇죠.") for i in range(4)]   # 화자 B: 간투사만
    rows += [row(200, ch=2, spk="SPEAKER_00", whisper="")]                              # 전사 누락
    rows += [row(300, ch=3, text="2024년 계획입니다.")]                                  # 숫자
    f = Funnel()
    out = list(provider(rows).scan(f))
    cands = [r for r in out if r["role"] == "candidate"]
    anchors = [r for r in out if r["role"] == "anchor"]
    assert len(cands) == 8 and len(anchors) == 4                                         # 후보 ≤8, 앵커 = 남은 4개
    assert {r["speaker_key"] for r in out} == {"crawl_speech:1:ch1_SPEAKER_00"}
    assert not ({r["clip_uid"] for r in cands} & {r["clip_uid"] for r in anchors})
    c = cands[0]
    assert c["source"] == "crawl_speech" and c["group"] == "crawl_speech:1" and c["platform"] == "radio"
    assert "source_type" not in c
    assert set(c["source_ref"]) == {"channel_id", "speaker_id", "segment_id", "job_id", "seg_index", "start_time",
                                    "end_time"} and "_source_url" not in c and "context" not in c
    assert c["ref_text"] == GOOD and c["text"]["complete"] and c["text"]["max_cer"] == 0.0
    assert all(a["ref_text"] is None and a["text"] == {} for a in anchors)
    assert abs(cands[0]["duration"] - 8.0) <= abs(cands[-1]["duration"] - 8.0)          # 8 s 에 가까운 것 우선
    st = {s["stage"].split("(")[0]: s for s in f.to_dict()["stages"]}
    assert st["크롤 DB 전체"]["speakers"] == 99
    assert st["DB 1차 필터"]["clips"] == 17 and st["DB 1차 필터"]["speakers"] == 3
    assert f.to_dict()["reasons"]["전사 신뢰도"] == {"간투사": 4, "숫자": 1}
    assert f.to_dict()["reasons"]["DB 1차 필터"] == {"전사누락": 1}


def test_scan_is_deterministic_and_order_independent():
    rows = [row(i, spk=f"SPEAKER_{i % 3}") for i in range(1, 40)]
    a = [r["clip_uid"] for r in provider(rows).scan(Funnel())]
    b = [r["clip_uid"] for r in provider(list(reversed(rows))).scan(Funnel())]
    assert a == b


def test_require_complete():
    rows = [row(1, text="오늘 회의를 시작합니다"), row(2, text="오늘 회의를 시작합니다.")]
    f = Funnel()
    out = [r for r in provider(rows, require_complete=True).scan(f) if r["role"] == "candidate"]
    assert [r["source_ref"]["segment_id"] for r in out] == [2]
    assert f.to_dict()["reasons"]["전사 신뢰도"] == {"미완결문장": 1}


def test_complete_sentence_ranked_first():
    rows = [row(1, text="오늘 회의를 시작합니다"), row(2, text="오늘 회의를 시작합니다.")]
    out = [r for r in provider(rows, candidates_per_speaker=1).scan(Funnel()) if r["role"] == "candidate"]
    assert out[0]["source_ref"]["segment_id"] == 2


def test_get_provider_and_speaker_key():
    cfg = C.load()
    assert get_provider("crawl_db", cfg).source == "crawl_speech"
    with pytest.raises(ValueError):
        get_provider("nope", cfg)
    assert P.speaker_key(5, "ch5_SPEAKER_01") == "crawl_speech:5:ch5_SPEAKER_01"


def test_connect_reads_env(monkeypatch):
    seen = {}

    class FakePyMySQL:
        @staticmethod
        def connect(**kw):
            seen.update(kw)
            return "conn"

    import sys
    monkeypatch.setitem(sys.modules, "pymysql", FakePyMySQL)
    for k, v in {"X_HOST": "h", "X_PORT": "3307", "X_USER": "u", "X_PASSWORD": "p", "X_NAME": "d"}.items():
        monkeypatch.setenv(k, v)
    assert P.connect("X_") == "conn"
    assert seen["host"] == "h" and seen["port"] == 3307 and seen["database"] == "d"


class FakeCursor:
    def __init__(self, db):
        self.db = db
        self.res = []

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def execute(self, sql, args=None):
        self.db.sql.append(sql)
        if "MIN(segment_id)" in sql:
            self.res = [(1, 25)]
        elif "COUNT(*)" in sql:
            self.res = [(100, 7)]
        elif "FROM channels" in sql:
            self.res = [(1, "radio")]
        elif "job_id IN" in sql:
            self.res = [(r["job_id"], r["start_time"], r["end_time"]) for r in self.db.rows if r["job_id"] in args]
        else:
            lo, hi = args[0], args[1]
            self.res = [tuple(r[c] for c in P.COLS) for r in self.db.rows if lo <= r["segment_id"] < hi]

    def fetchone(self):
        return self.res[0]

    def fetchall(self):
        return self.res


class FakeConn:
    def __init__(self, rows):
        self.rows, self.sql, self.closed = rows, [], False

    def cursor(self):
        return FakeCursor(self)

    def close(self):
        self.closed = True


def test_db_path_select_only_chunks(monkeypatch):
    rows = [row(i) for i in range(1, 26)]
    conn = FakeConn(rows)
    monkeypatch.setattr(P, "connect", lambda prefix: conn)
    cfg = C.load(overrides={"provider": {"crawl_db": {"chunk_ids": 10, "sleep_sec": 0, "raw_root": None}}})
    prov = P.CrawlDBProvider(cfg["provider"]["crawl_db"], seed=0)
    out = list(prov.scan(Funnel()))
    assert len([r for r in out if r["role"] == "candidate"]) == 8
    assert all(s.lstrip().upper().startswith("SELECT") for s in conn.sql)                # 쓰기 없음
    assert sum("segment_id >= %s" in s for s in conn.sql) == 3 and conn.closed
    assert prov.meta["segment_id_range"] == [1, 25] and "db_query_finished_at" in prov.meta
    conn2 = FakeConn(rows)
    monkeypatch.setattr(P, "connect", lambda prefix: conn2)
    cfg2 = C.load(overrides={"provider": {"crawl_db": {"chunk_ids": 10, "sleep_sec": 0, "id_range": [5, 9],
                                                        "raw_root": None}}})
    prov2 = P.CrawlDBProvider(cfg2["provider"]["crawl_db"], seed=0)
    ids = {r["source_ref"]["segment_id"] for r in prov2.scan(Funnel())}
    assert ids <= set(range(5, 9)) and prov2.meta["segment_id_range"] == [5, 8]


def test_neighbor_gaps():
    segs = [(0.0, 5.0), (5.4, 10.0), (10.2, 15.0), (14.8, 20.0)]
    assert P.neighbor_gaps(segs, 5.4, 10.0) == (pytest.approx(0.4), pytest.approx(0.2))
    assert P.neighbor_gaps(segs, 0.0, 5.0)[0] is None
    assert P.neighbor_gaps(segs, 14.8, 20.0) == (pytest.approx(-0.2), None)     # 겹침 → 음수


def test_diverse_anchors_prefers_distinct_jobs():
    recs = [{"source_ref": {"job_id": j}, "i": k} for k, j in enumerate([1, 1, 1, 2, 2, 3])]
    out = P.CrawlDBProvider._diverse_anchors(recs, 4)
    assert [r["source_ref"]["job_id"] for r in out] == [1, 2, 3, 1]


def test_build_raw_index_and_basename(tmp_path):
    for d, f in (("radio/progA", "ep1.mp3"), ("radio/progB", "ep2.MP3"), ("radio/progB", "dup.mp3"),
                 ("radio/progC", "dup.mp3"), ("podcast/p", "x.m4a")):
        (tmp_path / d).mkdir(parents=True, exist_ok=True)
        (tmp_path / d / f).write_bytes(b"")
    idx = P.build_raw_index(str(tmp_path))
    assert P.build_raw_index(str(tmp_path / "missing")) == {}
    assert set(idx) == {"ep1.mp3", "ep2.MP3", "x.m4a"}                              # 모호한 dup 제외
    assert P.url_basename("http://h/a/b/ep1.mp3?vod=1") == "ep1.mp3"


def test_context_attached_with_neighbors(monkeypatch):
    rows = [row(i, job=7) for i in (30, 31, 32)]
    rows[1]["source_url"] = "http://h/p/other.m4a"
    nb = {7: [(300.0, 308.0), (308.3, 318.3), (320.0, 328.0), (330.0, 338.0)]}
    cfg = C.load(overrides={"provider": {"crawl_db": {"candidates_per_speaker": 3}}})
    prov = P.CrawlDBProvider(cfg["provider"]["crawl_db"], seed=1, fetch=lambda: iter(rows),
                             totals=lambda: {"clips": 3, "speakers": 1}, neighbors=lambda jobs: nb,
                             platforms=lambda: {}, raw_index=lambda: {"ep10.mp3": "/raw/ep10.mp3", "other.m4a": "/raw/other.m4a"},
                             job_paths=lambda jobs: {})
    out = {r["source_ref"]["segment_id"]: r for r in prov.scan(Funnel())}
    c30 = out[30]["context"]
    assert c30["path"] == "/raw/ep10.mp3" and c30["start"] == 300.0 and c30["ext_before"] == 0.5
    assert c30["ext_after"] == pytest.approx(0.25)                                   # 틈 0.3 − guard 0.05
    assert "context" not in out[31]                                                  # m4a 는 못 읽음
    assert prov.meta["context"] == {"context_ok": 2, "no_raw": 0, "undecodable": 1, "via_job_path": 0}


def test_context_prefers_job_local_path(tmp_path):
    raw = tmp_path / "ep.mp3"
    raw.write_bytes(b"")
    rows = [row(30, job=7)]
    cfg = C.load(overrides={"provider": {"crawl_db": {"candidates_per_speaker": 1}}})
    prov = P.CrawlDBProvider(cfg["provider"]["crawl_db"], seed=1, fetch=lambda: iter(rows),
                             totals=lambda: {"clips": 1, "speakers": 1}, neighbors=lambda jobs: {},
                             platforms=lambda: {}, raw_index=lambda: {}, job_paths=lambda jobs: {7: str(raw)})
    out = list(prov.scan(Funnel()))
    assert out[0]["context"]["path"] == str(raw) and prov.meta["context"]["via_job_path"] == 1
    prov2 = P.CrawlDBProvider(cfg["provider"]["crawl_db"], seed=1, fetch=lambda: iter(rows),
                              totals=lambda: {"clips": 1, "speakers": 1}, neighbors=lambda jobs: {},
                              platforms=lambda: {}, raw_index=lambda: {}, job_paths=lambda jobs: {})
    assert "context" not in list(prov2.scan(Funnel()))[0] and prov2.meta["context"]["no_raw"] == 1
