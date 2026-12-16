"""품질 평가 시험 도구 — 일회성 MySQL 위에 화자·배치·발화·소리 파일을 만들고, 운영 합성 표의 지문(CHECKSUM·행 수)을 뜬다."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from lib.db import Db
from lib.qc_repo import QC_TABLES

INFRA = "qc-infra"
N_SPK, N_BATCH, N_PER = 25, 6, 5          # 화자 25(누출 우연 기대치에 21 이상 필요) × 배치 6 × 배치당 5 = 화자당 30
TEXTS = ("오늘은 날씨가 정말 좋습니다", "내일 아침에 회의가 있습니다", "저는 어제 친구를 만났습니다", "이번 주말에 여행을 가려고 합니다",
         "점심으로 김치찌개를 먹었습니다", "도서관에서 책을 빌려 왔습니다")


def spk_id(i: int) -> str:
    """화자 id."""
    return f"qs{i:03d}"


HAN = "가나다라마바사아자차카타파하거너더러머버서어저처커터퍼허고노도로모보소오조초코토포호"


def ref_text(i: int) -> str:
    """화자 i 의 ref_text — 화자마다 끝말이 서로 다른(결정적 의사난수) 한글 18음절이라 누출 우연 기대치가 낮다."""
    import random

    rng = random.Random(1000 + i)
    return "참조 문장입니다 " + "".join(rng.choice(HAN) for _ in range(18))


def text_of(s: int, b: int, k: int) -> str:
    """발화 본문 — 화자·배치·순번마다 다르다."""
    return f"{TEXTS[(s + b + k) % len(TEXTS)]} {s}{b}{k}번째"


def populate(db: Db, root: Path, n_spk: int = N_SPK, n_batch: int = N_BATCH, n_per: int = N_PER, write_audio: bool = True) -> dict[str, Any]:
    """화자·배치·발화(전부 synthesized)·agg_speaker_bin 을 직접 INSERT 하고 소리 파일을 쓴다. 반환 {utt_ids: {speaker: [ids]}, n}."""
    utt = 0
    ids: dict[str, list[int]] = {}
    wave = (0.1 * np.sin(2 * np.pi * 200 * np.arange(2400) / 24000)).astype(np.float32)   # 0.1 s

    def run(cur: Any) -> None:
        nonlocal utt
        for s in range(n_spk):
            sid = spk_id(s)
            cur.execute("INSERT INTO speakers (speaker_id, infra_id, ref_text, ref_audio_blob, ref_audio_sha256) VALUES (%s, %s, %s, %s, %s)",
                        (sid, INFRA, ref_text(s), b"x", "0" * 64))
            ids[sid] = []
            for b in range(n_batch):
                first = utt + 1
                cur.execute("INSERT INTO batches (infra_id, speaker_id, bin_id, n_utts, est_audio_sec, status, first_utt_id, last_utt_id, n_ok, n_failed,"
                            " config_version) VALUES (%s, %s, %s, %s, 10, 'synthesized', %s, %s, %s, 0, 'v')", (INFRA, sid, b % 3, n_per, first, first + n_per - 1, n_per))
                batch_id = cur.lastrowid
                for k in range(n_per):
                    utt += 1
                    rel = f"{sid}/{batch_id}/{utt}.flac"
                    cur.execute("INSERT INTO utterances (utt_id, batch_id, seq, infra_id, speaker_id, bin_id, text_id, text, n_syllables, est_sec, status,"
                                " filepath, duration_sec, config_version, hit_token_limit) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, 12, 3.0, 'synthesized',"
                                " %s, 3.0, %s, %s)", (utt, batch_id, k, INFRA, sid, b % 3, f"t{utt}", text_of(s, b, k), rel, f"cv{b % 2}", int(k == 0 and b == 0)))
                    ids[sid].append(utt)
                    if write_audio:
                        p = root / rel
                        p.parent.mkdir(parents=True, exist_ok=True)
                        sf.write(p, wave, 24000, format="FLAC")
                cur.execute("INSERT INTO agg_speaker_bin (speaker_id, bin_id, infra_id, synth_sec, synth_utts, pass_sec, qc_sec) VALUES (%s, %s, %s, 12.5, 5, 7.5, 7.5)"
                            " ON DUPLICATE KEY UPDATE synth_sec=synth_sec+12.5, synth_utts=synth_utts+5", (sid, b % 3, INFRA))

    db.call_with_retry(run)
    return {"ids": ids, "n": utt}


def snapshot(db: Db) -> dict[str, tuple[Any, int]]:
    """qc_* 가 아닌 모든 표의 (CHECKSUM, 행 수) — 평가 전후 같아야 한다. agg_speaker_bin.updated_at 은 ON UPDATE 라 아무 갱신도 CHECKSUM 에 드러난다."""
    names = db.call_with_retry(lambda cur: (cur.execute("SELECT TABLE_NAME AS t FROM information_schema.TABLES WHERE TABLE_SCHEMA=DATABASE() ORDER BY 1"),
                                            [r["t"] for r in cur.fetchall()])[1])
    out: dict[str, tuple[Any, int]] = {}
    for t in names:
        if t in QC_TABLES:
            continue

        def q(cur: Any, t: str = t) -> tuple[Any, int]:
            cur.execute(f"CHECKSUM TABLE `{t}`")
            ck = cur.fetchone()["Checksum"]
            cur.execute(f"SELECT COUNT(*) AS n FROM `{t}`")
            return ck, int(cur.fetchone()["n"])

        out[t] = db.call_with_retry(q)
    return out


def write_script(path: Path, hyps: dict[int, str | dict[str, Any]]) -> Path:
    """가짜 받아쓰기 script JSON(키 = str(utt_id))."""
    path.write_text(json.dumps({str(k): v for k, v in hyps.items()}, ensure_ascii=False), encoding="utf-8")
    return path


def truth_script(db: Db, path: Path, over: dict[int, Any] | None = None) -> Path:
    """모든 발화에 정답(목표 텍스트 그대로)을 돌려주는 script — over 의 utt_id 만 바꾼다."""
    rows = db.call_with_retry(lambda cur: (cur.execute("SELECT utt_id, text FROM utterances"), list(cur.fetchall()))[1])
    hyps: dict[int, Any] = {int(r["utt_id"]): r["text"] for r in rows}
    hyps.update(over or {})
    return write_script(path, hyps)


class SqlSpy:
    """pymysql 커서의 execute·executemany 를 가로채 문장을 기록한다(시험 전용). 쓰기 문장이 qc_* 밖을 건드렸는지 모든 연결에서 잡는다."""

    WRITE = ("INSERT", "UPDATE", "DELETE", "REPLACE", "ALTER", "DROP", "CREATE", "TRUNCATE", "RENAME")

    def __init__(self, monkeypatch: Any) -> None:
        import pymysql.cursors as pc

        self.stmts: list[str] = []
        cls = pc.DictCursor
        orig_exec, orig_many = cls.execute, cls.executemany
        spy = self

        def execute(cur: Any, q: Any, args: Any = None) -> Any:
            spy.stmts.append(" ".join(str(q).split()))
            return orig_exec(cur, q, args)

        def executemany(cur: Any, q: Any, args: Any) -> Any:
            spy.stmts.append(" ".join(str(q).split()))
            return orig_many(cur, q, args)

        monkeypatch.setattr(cls, "execute", execute)
        monkeypatch.setattr(cls, "executemany", executemany)

    def writes(self) -> list[str]:
        """기록된 쓰기 문장(대문자 첫 단어가 WRITE 에 있는 것)."""
        return [s for s in self.stmts if s.split(" ", 1)[0].upper() in self.WRITE]

    # 쓰기 문장의 **대상 표**(첫 표) — 문장 어디에 `qc_` 글자가 있든(열 이름 qc_sec · 부분 질의 FROM qc_samples) 대상 표만 본다(QE1-04).
    TARGET = re.compile(
        r"^\s*(?:INSERT(?:\s+IGNORE)?\s+INTO|REPLACE\s+INTO|UPDATE(?:\s+IGNORE)?|DELETE\s+FROM|ALTER\s+TABLE|DROP\s+TABLE(?:\s+IF\s+EXISTS)?|"
        r"CREATE\s+TABLE(?:\s+IF\s+NOT\s+EXISTS)?|TRUNCATE(?:\s+TABLE)?|RENAME\s+TABLE)\s+`?(\w+)`?", re.IGNORECASE)

    @classmethod
    def target_of(cls, stmt: str) -> str | None:
        """쓰기 문장의 대상 표 이름(해석 못 하면 None — 호출자는 그것을 qc 가 아닌 것으로 취급한다: fail-closed)."""
        m = cls.TARGET.match(stmt)
        return m.group(1).lower() if m else None

    def non_qc_writes(self) -> list[str]:
        """쓰기 문장 중 대상 표가 qc_runs·qc_samples·qc_speaker_roll 이 아닌 것(해석 못 한 쓰기 포함 — 있으면 안 된다)."""
        return [s for s in self.writes() if self.target_of(s) not in QC_TABLES]
