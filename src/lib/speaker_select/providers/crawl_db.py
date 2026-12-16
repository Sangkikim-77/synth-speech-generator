'크롤 DB(crawl_speech.segments) 후보 공급자'

from __future__ import annotations

import bisect
import hashlib
import heapq
import os
import time
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator
from urllib.parse import urlparse

from ..textfilter import judge_texts
from . import Funnel

SOURCE = "crawl_speech"
MODEL_COLS = ("text_whisper", "text_nemotron", "text_qwen3_asr")
COLS = ("segment_id", "job_id", "seg_index", "channel_id", "speaker_id", "audio_path", "duration",
        "start_time", "end_time", "source_url", "transcript") + MODEL_COLS
DB_FILTER_SQL = (
    "overlap_detected=0 AND demucs_removed=0 AND sepreformer_applied=0 "
    "AND language=%s AND duration BETWEEN %s AND %s "
    "AND text_whisper IS NOT NULL AND text_nemotron IS NOT NULL AND text_qwen3_asr IS NOT NULL"
)
DECODABLE = (".mp3", ".wav", ".flac", ".ogg")      # libsndfile 로 읽히는 원본만 문맥으로 쓴다(m4a/mp4 제외)


def connect(prefix: str = "DB_"):
    import pymysql

    e = os.environ
    return pymysql.connect(host=e[prefix + "HOST"], port=int(e.get(prefix + "PORT", 3306)),
                           user=e[prefix + "USER"], password=e[prefix + "PASSWORD"],
                           database=e[prefix + "NAME"], charset="utf8mb4", read_timeout=600,
                           autocommit=True)


def _h(seed: int, sid: int) -> int:
    return int.from_bytes(hashlib.blake2b(f"{seed}:{sid}".encode(), digest_size=8).digest(), "big")


def speaker_key(channel_id: int, speaker_id: str) -> str:
    return f"{SOURCE}:{channel_id}:{speaker_id}"


def url_basename(url: str) -> str:
    return os.path.basename(urlparse(url or "").path)


def build_raw_index(root: str) -> dict[str, str]:
    'raw_root 아래 전 파일 → {basename: path}. 같은 이름이 둘 이상이면 모호해 뺀다.'
    idx: dict[str, str] = {}
    dup: set[str] = set()
    if os.path.isdir(root):
        for dirpath, _dirs, files in os.walk(root):
            for f in files:
                if f in idx:
                    dup.add(f)
                idx[f] = os.path.join(dirpath, f)
    for f in dup:
        idx.pop(f, None)
    return idx


def neighbor_gaps(segs: list[tuple[float, float]], start: float, end: float) -> tuple[float | None, float | None]:
    """같은 에피소드 세그먼트 [(start, end)](화자 무관) 중 자기 자신을 뺀 앞·뒤 이웃과의 틈(초).

    앞 틈 = start − (start 이전에 시작한 세그먼트들의 최대 end), 뒤 틈 = (start 이후 시작한 최소 start) − end.
    이웃이 없으면 None(파일 경계까지 자유). 겹치면 음수.
    """
    segs = sorted(segs)
    starts = [s for s, _ in segs]
    i = bisect.bisect_left(starts, start)
    prev_end = max((e for s, e in segs[:i]), default=None)
    j = i
    while j < len(segs) and abs(segs[j][0] - start) < 1e-6 and abs(segs[j][1] - end) < 1e-6:
        j += 1
    nxt = [s for s, _ in segs[j:] if s > start - 1e-6]
    gap_prev = None if prev_end is None else start - prev_end
    gap_next = None if not nxt else min(nxt) - end
    return gap_prev, gap_next


class CrawlDBProvider:
    source = SOURCE

    def __init__(self, cfg: dict, seed: int = 0,
                 fetch: Callable[[], Iterable[dict]] | None = None,
                 totals: Callable[[], dict] | None = None,
                 neighbors: Callable[[list[int]], dict[int, list[tuple[float, float]]]] | None = None,
                 raw_index: Callable[[], dict[str, str]] | None = None,
                 job_paths: Callable[[list[int]], dict[int, str]] | None = None,
                 platforms: Callable[[], dict[int, str]] | None = None):
        """fetch/totals/neighbors/raw_index/job_paths/platforms 는 테스트 주입용. None 이면 실제 DB·파일시스템."""
        self.cfg = cfg
        self.seed = seed
        self._fetch = fetch
        self._totals = totals
        self._neighbors = neighbors
        self._raw_index = raw_index
        self._job_paths = job_paths
        self._platforms = platforms
        self._platform: dict[int, str] = {}
        self.meta: dict = {}

    # --- DB 읽기 --------------------------------------------------------
    def _db_rows(self) -> Iterator[dict]:
        c = self.cfg
        conn = connect(c["env_prefix"])
        try:
            with conn.cursor() as cur:
                cur.execute("SELECT MIN(segment_id), MAX(segment_id) FROM segments")
                lo, hi = cur.fetchone()
            self.meta["segment_id_range"] = [lo, hi]
            self.meta["db_query_started_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
            step = int(c["chunk_ids"])
            sql = (f"SELECT {', '.join(COLS)} FROM segments WHERE segment_id >= %s AND segment_id < %s "
                   f"AND {DB_FILTER_SQL}")
            dlo, dhi = c["duration_sec"]
            if c.get("id_range"):
                lo, hi = int(c["id_range"][0]), int(c["id_range"][1]) - 1
                self.meta["segment_id_range"] = [lo, hi]
            for start in range(int(lo), int(hi) + 1, step):
                with conn.cursor() as cur:
                    cur.execute(sql, (start, min(start + step, int(hi) + 1), c["language"], float(dlo), float(dhi)))
                    for r in cur.fetchall():
                        yield dict(zip(COLS, r, strict=True))
                time.sleep(float(c["sleep_sec"]))
            self.meta["db_query_finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        finally:
            conn.close()

    def _db_platforms(self) -> dict[int, str]:
        """channels.platform"""

        conn = connect(self.cfg["env_prefix"])
        try:
            with conn.cursor() as cur:
                cur.execute("SELECT channel_id, platform FROM channels")
                return {int(c): (p or "unknown") for c, p in cur.fetchall()}
        finally:
            conn.close()

    def _db_totals(self) -> dict:
        conn = connect(self.cfg["env_prefix"])
        try:
            with conn.cursor() as cur:
                cur.execute("SELECT COUNT(*), COUNT(DISTINCT channel_id, speaker_id) FROM segments")
                n, s = cur.fetchone()
            return {"clips": int(n), "speakers": int(s)}
        finally:
            conn.close()

    def _db_neighbors(self, job_ids: list[int]) -> dict[int, list[tuple[float, float]]]:
        """에피소드별 전 세그먼트 (start, end) — 화자·필터 무관(SELECT 만, job_id 인덱스)."""
        out: dict[int, list[tuple[float, float]]] = defaultdict(list)
        conn = connect(self.cfg["env_prefix"])
        try:
            for i in range(0, len(job_ids), 300):
                batch = job_ids[i:i + 300]
                with conn.cursor() as cur:
                    cur.execute("SELECT job_id, start_time, end_time FROM segments WHERE job_id IN ("
                                + ",".join(["%s"] * len(batch)) + ")", batch)
                    for j, s, e in cur.fetchall():
                        out[int(j)].append((float(s), float(e)))
                time.sleep(float(self.cfg["sleep_sec"]))
        finally:
            conn.close()
        return out

    def _db_job_paths(self, job_ids: list[int]) -> dict[int, str]:
        """jobs.local_path — 원본 에피소드 파일 경로(크롤러가 기록). SELECT 만."""
        out: dict[int, str] = {}
        conn = connect(self.cfg["env_prefix"])
        try:
            for i in range(0, len(job_ids), 1000):
                batch = job_ids[i:i + 1000]
                with conn.cursor() as cur:
                    cur.execute("SELECT job_id, local_path FROM jobs WHERE job_id IN ("
                                + ",".join(["%s"] * len(batch)) + ")", batch)
                    out.update({int(j): p for j, p in cur.fetchall() if p})
        finally:
            conn.close()
        return out

    # --- 문맥 ------------------------------------------------------------
    def _attach_context(self, recs: list[dict]) -> dict:
        c = self.cfg
        stats = {"context_ok": 0, "no_raw": 0, "undecodable": 0, "via_job_path": 0}
        if not c.get("raw_root") or not recs:
            return stats
        jobs = sorted({r["source_ref"]["job_id"] for r in recs})
        jp = (self._job_paths or self._db_job_paths)(jobs)
        idx = None
        nb = (self._neighbors or self._db_neighbors)(jobs)
        mx, guard = float(c["context_max_ext_sec"]), float(c["context_guard_sec"])
        for r in recs:
            sr = r["source_ref"]
            url = r.pop("_source_url", "")
            path = jp.get(sr["job_id"])
            if path and os.path.exists(path):
                stats["via_job_path"] += 1
            else:
                if idx is None:            # 크롤러 경로가 없을 때만 파일명 색인(느슨한 대체)
                    idx = (self._raw_index or (lambda: build_raw_index(c["raw_root"])))()
                path = idx.get(url_basename(url))
            if not path:
                stats["no_raw"] += 1
                continue
            if not path.lower().endswith(DECODABLE):
                stats["undecodable"] += 1
                continue
            gp, gn = neighbor_gaps(nb.get(sr["job_id"], []), sr["start_time"], sr["end_time"])
            eb = mx if gp is None else max(0.0, min(mx, gp - guard))
            ea = mx if gn is None else max(0.0, min(mx, gn - guard))
            r["context"] = {"path": path, "start": sr["start_time"], "end": sr["end_time"],
                            "ext_before": round(eb, 3), "ext_after": round(ea, 3)}
            stats["context_ok"] += 1
        return stats

    # --- 공급 --------------------------------------------------------
    def scan(self, funnel: Funnel) -> Iterator[dict]:
        c = self.cfg
        k_cand, k_anchor = int(c["candidates_per_speaker"]), int(c["anchors_per_speaker"])
        keep_anchor = 4 * k_anchor + k_cand                # 회차 다양화를 위한 여분 표본
        fillers = frozenset(c["fillers"])
        punct = frozenset(c["allowed_punct"])
        tot = (self._totals or self._db_totals)()
        self._platform = (self._platforms or self._db_platforms)()
        funnel.stage("크롤 DB 전체", tot["clips"], tot["speakers"])

        n_db = n_text = 0
        spk_db: set[str] = set()
        cands: dict[str, list] = defaultdict(list)     # 최소 힙 — 상위 k_cand 유지
        anchors: dict[str, list] = defaultdict(list)   # bottom-k 해시 표본(결정적)
        rows = self._fetch() if self._fetch else self._db_rows()
        for r in rows:
            key = speaker_key(r["channel_id"], r["speaker_id"])
            texts = {m: r.get(m) for m in MODEL_COLS}
            if any(t is None or not str(t).strip() for t in texts.values()):
                funnel.reject("DB 1차 필터", "전사누락")
                continue
            n_db += 1
            spk_db.add(key)
            rec = self._record(r, key)
            v = judge_texts(texts, r.get("transcript"), max_cer_thr=float(c["max_cer"]),
                            fillers=fillers, allowed_punct=punct)
            if v.ok and c["require_complete"] and not v.complete:
                v.ok, v.reason = False, "미완결문장"
            if v.ok:
                n_text += 1
                rec.update(role="candidate", ref_text=v.ref_text,
                           text={"max_cer": round(v.max_cer, 4), "complete": v.complete,
                                 "n_syllables": v.n_syllables, "model_texts": texts,
                                 "ensemble": r.get("transcript")})
                rank = (int(v.complete), -round(v.max_cer, 4), -abs(float(r["duration"]) - 8.0),
                        -int(r["segment_id"]))
                heap = cands[key]
                if len(heap) < k_cand:
                    heapq.heappush(heap, (rank, rec))
                elif rank > heap[0][0]:
                    heapq.heapreplace(heap, (rank, rec))
            else:
                funnel.reject("전사 신뢰도", v.reason)
            h = -_h(self.seed, int(r["segment_id"]))
            ah = anchors[key]
            item = (h, int(r["segment_id"]), rec)
            if len(ah) < keep_anchor:
                heapq.heappush(ah, item)
            elif h > ah[0][0]:
                heapq.heapreplace(ah, item)
        funnel.stage("DB 1차 필터(겹침·음악·분리 0, ko, 길이, 3전사 존재)", n_db, len(spk_db))
        funnel.stage("전사 신뢰도(CER·간투사·기호) 통과", n_text, len(cands))
        out: list[dict] = []
        n_out_c = n_out_a = 0
        chosen_all: list[dict] = []
        for key in sorted(cands):
            chosen = [rec for _, rec in sorted(cands[key], key=lambda t: t[0], reverse=True)]
            ids = {x["clip_uid"] for x in chosen}
            anc = self._diverse_anchors([rec for _, _, rec in sorted(anchors[key], reverse=True)
                                         if rec["clip_uid"] not in ids], k_anchor)
            n_out_c += len(chosen)
            n_out_a += len(anc)
            chosen_all += chosen
            out += chosen + [dict(a, role="anchor", ref_text=None, text={}) for a in anc]
        self.meta["context"] = self._attach_context(chosen_all)
        for rec in out:
            rec.pop("_source_url", None)
        funnel.stage(f"오디오 분석 대상(화자당 후보 ≤{k_cand} + 앵커 ≤{k_anchor})", n_out_c, len(cands),
                     note=f"앵커 {n_out_a}개 별도 · 원본 문맥 {self.meta['context']}")
        yield from out

    @staticmethod
    def _diverse_anchors(ordered: list[dict], k: int) -> list[dict]:
        """해시 순서를 유지하되 서로 다른 회차(job_id)를 먼저 고른다(한 회차만 보면 화자ID 혼합을 못 본다)."""
        seen, first, rest = set(), [], []
        for r in ordered:
            j = r["source_ref"]["job_id"]
            (first if j not in seen else rest).append(r)
            seen.add(j)
        return (first + rest)[:k]

    def _record(self, r: dict, key: str) -> dict:
        return {
            "clip_uid": f"{SOURCE}:{r['segment_id']}",
            "source": SOURCE,
            "speaker_key": key,
            "group": f"{SOURCE}:{r['channel_id']}",
            "platform": self._platform.get(int(r["channel_id"]), "unknown"),
            "role": "anchor",
            "audio_path": r["audio_path"],
            "duration": round(float(r["duration"]), 3),
            "ref_text": None,
            "text": {},
            "source_ref": {"channel_id": int(r["channel_id"]), "speaker_id": r["speaker_id"],
                           "segment_id": int(r["segment_id"]), "job_id": int(r["job_id"]),
                           "seg_index": int(r["seg_index"]), "start_time": round(float(r["start_time"]), 3),
                           "end_time": round(float(r["end_time"]), 3)},
            "_source_url": r.get("source_url") or "",
        }
