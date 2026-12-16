"""MinIO tar 후보 공급자 — 크롤 세그먼트 오디오가 MinIO 버킷에 에피소드 tar 로만 있을 때 (LLD §16-7).

흐름:
  ① 후보 선정 = `crawl_db` 공급자 그대로(크롤 DB **SELECT 만** · 같은 1차 필터·전사 판정·화자당 후보/앵커).
     원본 문맥(context)은 끈다 — 원본 에피소드가 로컬에 없다(아래 「문맥」).
  ② (파일럿) 라벨 표본 — tar 상한 안에서 라벨 단위로 고른다(라벨의 클립은 전부 포함).
  ③ `segments.audio_path` → tar 키·tar 안 파일 이름:
       {local_root}dataset/{dir}/{ch}/{job}/{ch}_{job}_{seg:06d}.flac
       → 버킷 `dataset/{dir}/{ch}/{job}.tar` 의 `{job}/{ch}_{job}_{seg:06d}.flac`
     `{dir}` 은 크롤러가 쓴 디렉터리 이름 그대로 옮길 뿐 분석에 쓰지 않는다.
  ④ tar 목록(lsjson)으로 존재·크기 확인 → tar 단위 병렬 받기(copyto, 원격 → 로컬 임시 디렉터리) →
     필요한 파일만 꺼내 run/work/clips/ 에 둔다 → 받은 tar 는 **finally 에서 삭제**(실패해도).
  ⑤ 체크포인트 work/minio_tar/done.jsonl — 끝난 tar 는 다시 받지 않는다. 후보 선정 결과(plan.jsonl)도
     저장해 재개 시 DB 를 다시 읽지 않는다(DB 는 계속 자라므로 같은 표본을 유지한다).

MinIO 는 **읽기만** 한다: `RcloneReader` 가 부를 수 있는 rclone 하위 명령은 `READ_VERBS` 뿐이고, copyto 의
목적지는 로컬 절대경로만 허용한다(원격 목적지 = 버킷 쓰기 → `ReadOnlyViolation`). 자격증명은 rclone 설정
파일에만 있다 — 이 모듈은 그 파일을 읽지도 출력하지도 않는다(경로만 넘긴다).

문맥: crawl_db 는 원본 에피소드에서 앞뒤를 **이웃 세그먼트와의 틈**까지 늘려 읽었다. tar 에는 세그먼트만
있고 틈(어느 세그먼트에도 속하지 않은 소리)은 없다 — 인접 세그먼트를 붙이면 틈이 아니라 다른 발화가 붙는다.
그래서 문맥 없이 세그먼트만 분석한다(한계는 LLD §16-7·계획서에 수치로 남김).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
import threading
import time
import uuid
from collections import Counter, defaultdict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ..config import CONCURRENCY_HARD_MAX, RCLONE_REMOTE_RE, S3_BUCKET_RE, digest
from . import Funnel
from .crawl_db import SOURCE, CrawlDBProvider, connect

READ_VERBS = frozenset({"lsf", "lsjson", "copyto"})   # 이 밖의 rclone 하위 명령은 부를 수 없다
# 하위 명령별로 원격 경로 뒤에 붙일 수 있는 인자(정확히 이 모양만). copyto 는 [원격 원본, 로컬 절대경로] 둘뿐.
VERB_FLAGS = {"lsjson": ("--files-only", "--no-modtime", "--no-mimetype"), "lsf": ("--max-depth", "1"), "copyto": ()}
RCLONE_DIR_NOT_FOUND = 3                               # rclone 종료 코드 3 = Directory not found
DATASET_DIR = "dataset"
FLAC_MAGIC = b"fLaC"
_DIR_RE = re.compile(r"[A-Za-z0-9_-]+")
_KEY_RE = re.compile(r"[A-Za-z0-9_./-]+")
TMP_PATTERNS = ("*.tar", "*.tar.*")                     # 임시 디렉터리에서 지우는 이 모듈의 파일 이름


class ReadOnlyViolation(RuntimeError):
    """MinIO 에 쓰기가 될 수 있는 호출(허용 밖 하위 명령·원격 목적지)."""


class RcloneUnavailable(RuntimeError):
    """rclone 실행 파일을 찾지 못함 — 추측해서 다른 경로를 쓰지 않는다."""


class RcloneError(RuntimeError):
    """rclone 이 0 이 아닌 코드로 끝났거나 시간 초과. code = 종료 코드(시간 초과면 None)."""

    def __init__(self, msg: str, code: int | None = None):
        super().__init__(msg)
        self.code = code


class PlanMismatch(ValueError):
    """저장된 계획의 설정 지문이 지금 설정과 다르다 — 새 run-id 로 돌린다."""


class MinioFetchError(RuntimeError):
    """받기 단계가 끝나지 못함(실패 tar 수 초과·저장 상한 초과). 체크포인트가 남아 재실행하면 이어서 받는다."""


Runner = Callable[[list[str], float], tuple[int, str, str]]


def _default_runner(cmd: list[str], timeout: float) -> tuple[int, str, str]:
    """subprocess 로 rclone 을 부른다(셸 없음). (종료 코드, stdout, stderr)."""
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
    return p.returncode, p.stdout, p.stderr


def _log(msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


class RcloneReader:
    """rclone 읽기 전용 래퍼 — lsjson·lsf·copyto(원격 → 로컬)만."""

    def __init__(self, bin_path: str, config: str | None, remote: str, bucket: str, runner: Runner | None = None):
        if not RCLONE_REMOTE_RE.fullmatch(str(remote)) or not S3_BUCKET_RE.fullmatch(str(bucket)):
            raise ValueError(f"rclone 원격/버킷 이름 형식이 아니다: {remote!r}/{bucket!r}")
        self.bin = bin_path
        self.config = config
        self.remote = remote
        self.bucket = bucket
        self._runner = runner or _default_runner

    def available(self) -> bool:
        """실행 파일이 있는가(PATH 이름 또는 경로). 주입 runner(테스트)면 항상 True."""
        return self._runner is not _default_runner or shutil.which(self.bin) is not None

    def remote_path(self, key: str) -> str:
        """버킷 안 경로 → `remote:bucket/key`. 상대경로·`..`·`:` 는 거부한다."""
        if not key or key.startswith("/") or ".." in key.split("/") or not _KEY_RE.fullmatch(key):
            raise ValueError(f"버킷 경로 형식이 아니다: {key!r}")
        return f"{self.remote}:{self.bucket}/{key}"

    def _check(self, verb: str, args: list[str]) -> None:
        """관문 — 하위 명령·인자 모양을 실행 전에 검사한다(읽기 전용의 유일한 판정 지점).

        허용: `lsjson|lsf <원격>/ <VERB_FLAGS[verb]>` · `copyto <원격 원본> <로컬 절대경로>`.
        원격 = `{remote}:{bucket}/…`. copyto 는 양방향 명령이라 방향(원격 → 로컬)을 여기서 못박는다.
        """
        if verb not in READ_VERBS:
            raise ReadOnlyViolation(f"rclone {verb} 는 허용되지 않는다(읽기 전용: {sorted(READ_VERBS)})")
        n_pos = 2 if verb == "copyto" else 1
        pos, rest = list(args[:n_pos]), tuple(args[n_pos:])
        prefix = f"{self.remote}:{self.bucket}/"
        if len(pos) != n_pos or not pos[0].startswith(prefix) or rest != VERB_FLAGS[verb]:
            raise ReadOnlyViolation(f"rclone {verb} 인자 모양이 아니다: {args!r}")
        if verb == "copyto":
            d = pos[1]
            if not os.path.isabs(d) or ":" in d or d.startswith(prefix):
                raise ReadOnlyViolation(f"copyto 목적지는 로컬 절대경로만: {d!r}")

    def _run(self, verb: str, args: list[str], timeout: float) -> str:
        self._check(verb, args)
        cmd = [self.bin, verb, *args]
        if self.config:
            cmd += ["--config", self.config]
        try:
            rc, out, err = self._runner(cmd, timeout)
        except FileNotFoundError as e:
            raise RcloneUnavailable(f"rclone 실행 파일 없음: {self.bin}") from e
        except subprocess.TimeoutExpired as e:
            raise RcloneError(f"rclone {verb} 시간 초과({timeout:.0f}s)") from e
        if rc != 0:
            raise RcloneError(f"rclone {verb} 종료 코드 {rc}: {(err or '').strip()[-300:]}", rc)
        return out

    def lsjson(self, prefix: str, timeout: float = 120.0) -> dict[str, int]:
        """디렉터리 한 단계의 파일 {이름: 바이트}. 디렉터리가 없으면(rclone 종료 코드 3) 빈 dict."""
        try:
            out = self._run("lsjson", [self.remote_path(prefix.rstrip("/")) + "/", "--files-only",
                                       "--no-modtime", "--no-mimetype"], timeout)
        except RcloneError as e:
            if e.code == RCLONE_DIR_NOT_FOUND:
                return {}
            raise
        return {e["Name"]: int(e["Size"]) for e in json.loads(out or "[]") if not e.get("IsDir")}

    def lsf(self, prefix: str, timeout: float = 120.0) -> list[str]:
        """디렉터리 한 단계의 이름 목록(존재 확인용)."""
        out = self._run("lsf", [self.remote_path(prefix.rstrip("/")) + "/", "--max-depth", "1"], timeout)
        return [ln for ln in out.splitlines() if ln.strip()]

    def copyto(self, key: str, dest: Path, timeout: float) -> None:
        """원격 파일 하나 → 로컬 절대경로. 방향 검사는 관문 `_check` 가 한다(원격·상대 목적지 = ReadOnlyViolation)."""
        self._run("copyto", [self.remote_path(key), str(dest)], timeout)


def tar_location(audio_path: str, local_root: str, channel_id: int, job_id: int) -> tuple[str, str] | None:
    """segments.audio_path → (버킷 안 tar 키, tar 안 파일 이름). 형식이 다르면 None."""
    root = local_root.rstrip("/") + "/"
    if not audio_path or not audio_path.startswith(root):
        return None
    parts = audio_path[len(root):].split("/")
    if len(parts) != 5 or parts[0] != DATASET_DIR:
        return None
    _, d, ch, job, name = parts
    if not _DIR_RE.fullmatch(d) or ch != str(channel_id) or job != str(job_id):
        return None
    if not re.fullmatch(rf"{ch}_{job}_\d{{6}}\.flac", name):
        return None
    return f"{DATASET_DIR}/{d}/{ch}/{job}.tar", f"{job}/{name}"


def _hkey(seed: int, s: str) -> int:
    return int.from_bytes(hashlib.blake2b(f"{seed}:{s}".encode(), digest_size=8).digest(), "big")


def pick_labels(by_label: dict[str, set[str]], max_tars: int, labels: int | None = None, pick: str = "hash",
                seed: int = 0) -> list[str]:
    """파일럿 라벨 표본 — 고른 라벨들이 필요로 하는 tar 합집합이 max_tars 를 넘지 않게.

    - hash: 결정적 해시 순서로 훑으며 넣어도 상한 안이면 넣는다(라벨 무작위 표본에 가깝다 — 라벨당 tar 가
      많아 표본이 작다).
    - few_tars: 매번 새로 필요한 tar 가 가장 적은 라벨을 넣는다(같은 tar 를 나눠 쓰는 라벨을 몰아 담아
      표본이 크다 — 회차가 적은 라벨 쪽으로 치우친다).
    labels 가 있으면 그 수에서 멈춘다. 반환 순서 = 고른 순서.
    """
    order = sorted(by_label, key=lambda k: (_hkey(seed, k), k))
    chosen: list[str] = []
    used: set[str] = set()
    if pick == "hash":
        for k in order:
            if labels is not None and len(chosen) >= labels:
                break
            if len(used | by_label[k]) <= max_tars:
                chosen.append(k)
                used |= by_label[k]
        return chosen
    if pick != "few_tars":
        raise ValueError(f"pick ∈ {{hash, few_tars}}: {pick!r}")
    rank = {k: i for i, k in enumerate(order)}
    remaining = set(order)
    while remaining and (labels is None or len(chosen) < labels):
        k = min(remaining, key=lambda x: (len(by_label[x] - used), rank[x]))
        if len(used | by_label[k]) > max_tars:
            break
        chosen.append(k)
        used |= by_label[k]
        remaining.discard(k)
    return chosen


def known_groups(dirs: list[str]) -> set[str]:
    """이전 run 들이 본 그룹(크롤 = 채널) — work/candidates.jsonl(그 run 이 훑은 전 채널), 없으면 refs.jsonl."""
    out: set[str] = set()
    for d in dirs or []:
        d = Path(d)
        p = d / "work" / "candidates.jsonl"
        p = p if p.exists() else d / "refs.jsonl"
        with open(p, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    out.add(json.loads(line)["group"])
    return out


def read_jsonl_tolerant(path: Path) -> list[dict]:
    """JSONL 읽기 — 중단으로 끊긴 마지막 줄은 버린다(체크포인트용)."""
    if not path.exists():
        return []
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def _jl_write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def _json_write(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    os.replace(tmp, path)


def _dir_bytes(d: Path) -> int:
    return sum(p.stat().st_size for p in d.rglob("*") if p.is_file()) if d.exists() else 0


class ByteBudget:
    """임시 디렉터리 용량 상한 — tar 를 받기 전에 그 크기만큼 예약하고, 지운 뒤 돌려준다."""

    def __init__(self, cap_bytes: int):
        self.cap = int(cap_bytes)
        self.used = 0
        self.peak = 0
        self._cv = threading.Condition()

    def acquire(self, n: int) -> None:
        if n > self.cap:
            raise ValueError(f"tar {n} B 가 임시 상한 {self.cap} B 보다 크다(tmp_max_gb)")
        with self._cv:
            while self.used + n > self.cap:
                self._cv.wait()
            self.used += n
            self.peak = max(self.peak, self.used)

    def release(self, n: int) -> None:
        with self._cv:
            self.used -= n
            self._cv.notify_all()


class MinioTarProvider:
    """crawl_db 후보 선정 + MinIO tar 에서 필요한 세그먼트만 꺼내 오는 공급자.

    cfg 는 설정 전문(provider.crawl_db = 후보 선정 설정, provider.minio_tar = 저장소·받기·파일럿 설정).
    inner_factory·max_segment_id·rclone 은 테스트 주입용 — None 이면 실제 DB·rclone.
    """

    source = SOURCE

    def __init__(self, cfg: dict, run: Path, *, inner_factory: Callable[[dict], CrawlDBProvider] | None = None,
                 max_segment_id: Callable[[], int] | None = None, rclone: RcloneReader | None = None,
                 log: Callable[[str], None] | None = None):
        self.cfg = cfg
        self.c = cfg["provider"]["minio_tar"]
        self.seed = int(cfg["run"]["seed"])
        self.run = Path(run)
        self.work = self.run / "work" / "minio_tar"
        self.store = self.run / "work" / "clips"
        self.rclone = rclone or RcloneReader(self.c["rclone_bin"], self.c["rclone_config"], self.c["remote"],
                                             self.c["bucket"])
        self._inner_factory = inner_factory
        self._max_seg = max_segment_id
        self.log = log or _log
        self.meta: dict = {"storage": "minio_tar", "remote": f"{self.c['remote']}:{self.c['bucket']}",
                           "context": "none(tar 에는 세그먼트만 있다)"}

    # --- DB --------------------------------------------------------------
    def _db_max_segment_id(self) -> int:
        conn = connect(self.cfg["provider"]["crawl_db"]["env_prefix"])
        try:
            with conn.cursor() as cur:
                cur.execute("SELECT MAX(segment_id) FROM segments")
                return int(cur.fetchone()[0])
        finally:
            conn.close()

    def _inner(self) -> CrawlDBProvider:
        cd = dict(self.cfg["provider"]["crawl_db"], raw_root=None)    # 원본 문맥 끔(원본이 로컬에 없다)
        lo = self.c["segment_id_min"]
        if lo is not None:
            hi = int((self._max_seg or self._db_max_segment_id)())
            cd["id_range"] = [int(lo), hi + 1]
            self.meta["segment_id_range"] = [int(lo), hi]
        return (self._inner_factory or (lambda d: CrawlDBProvider(d, seed=self.seed)))(cd)

    # --- 계획(후보 선정 + 표본 + tar 위치) ---------------------------------
    def plan_digest(self) -> str:
        """계획을 바꾸는 설정의 지문 — 저장된 계획과 다르면 재사용하지 않고 거부한다(조용한 혼용 방지)."""
        c = self.c
        return digest({"crawl_db": self.cfg["provider"]["crawl_db"], "seed": self.seed,
                       "segment_id_min": c["segment_id_min"], "local_root": c["local_root"],
                       "pilot": {k: c["pilot"][k] for k in ("labels", "max_tars", "pick", "channels", "known_from")}})

    def plan(self, funnel: Funnel) -> list[dict]:
        """후보 레코드(tar 위치·저장 경로 부착, 파일럿이면 표본만). 저장된 계획이 있으면 그대로 읽는다.

        저장된 계획의 설정 지문이 지금과 다르면 PlanMismatch(ValueError) — 새 run-id 로 돌리라는 뜻이다.
        """
        p_plan, p_meta = self.work / "plan.jsonl", self.work / "plan_meta.json"
        if p_plan.exists() and p_meta.exists():
            saved = json.loads(p_meta.read_text(encoding="utf-8"))
            if saved.get("plan_digest") != self.plan_digest():
                raise PlanMismatch(f"저장된 계획({p_plan})의 설정 지문 {saved.get('plan_digest')} ≠ 지금 "
                                 f"{self.plan_digest()} — 설정을 바꿨으면 새 run-id 로 돌린다")
            funnel.stages += saved["funnel"]["stages"]
            for st, rs in saved["funnel"]["reasons"].items():
                funnel.reasons[st].update(rs)
            self.meta.update(saved["meta"])
            self.log(f"[minio] 저장된 계획 사용 {p_plan} (DB 다시 읽지 않음)")
            return read_jsonl_tolerant(p_plan)
        inner = self._inner()
        recs = list(inner.scan(funnel))
        self.meta["db"] = inner.meta
        self.meta.update({k: inner.meta[k] for k in ("db_query_started_at", "db_query_finished_at") if k in inner.meta})
        ok: list[dict] = []
        for r in recs:
            sr = r["source_ref"]
            loc = tar_location(r["audio_path"], self.c["local_root"], sr["channel_id"], sr["job_id"])
            if loc is None:
                funnel.reject("MinIO tar 위치", "경로형식")
                continue
            key, member = loc
            sr["db_audio_path"] = r["audio_path"]
            sr["tar"], sr["member"] = key, member
            r["audio_path"] = str(self.store / member)
            ok.append(r)
        by_label: dict[str, set[str]] = defaultdict(set)
        for r in ok:
            by_label[r["speaker_key"]].add(r["source_ref"]["tar"])
        known = known_groups(self.c["pilot"]["known_from"]) if self.c["pilot"]["known_from"] else set()
        self.meta["plan_full"] = self._plan_stats(ok, known)
        p = self.c["pilot"]
        if p["max_tars"] is not None:
            label_group = {r["speaker_key"]: r["group"] for r in ok}
            kind = p["channels"]
            pool = {k: v for k, v in by_label.items()
                    if kind == "all" or (label_group[k] in known) == (kind == "known")}
            chosen = set(pick_labels(pool, int(p["max_tars"]), p["labels"], p["pick"], self.seed))
            ok = [r for r in ok if r["speaker_key"] in chosen]
            self.meta["pilot"] = {k: p[k] for k in ("labels", "max_tars", "pick", "channels")}
            funnel.stage(f"파일럿 표본(pick={p['pick']}, 채널 {kind}, 라벨 ≤{p['labels']}, tar ≤{p['max_tars']})",
                         len(ok), len(chosen))
        self.meta["plan"] = self._plan_stats(ok, known)
        _jl_write(p_plan, ok)
        _json_write(p_meta, {"plan_digest": self.plan_digest(), "funnel": funnel.to_dict(), "meta": dict(self.meta)})
        return ok

    @staticmethod
    def _plan_stats(recs: list[dict], known: set[str]) -> dict:
        labels = {r["speaker_key"]: r["group"] for r in recs}
        tars = {r["source_ref"]["tar"] for r in recs}
        role = Counter(r["role"] for r in recs)
        out = {"labels": len(labels), "clips": len(recs), "candidates": role.get("candidate", 0),
               "anchors": role.get("anchor", 0), "tars": len(tars), "channels": len(set(labels.values()))}
        if known:
            out["labels_by_channel_kind"] = dict(Counter("known" if g in known else "new" for g in labels.values()))
        return out

    # --- tar 목록 --------------------------------------------------------
    def listing(self, plan: list[dict]) -> dict[str, dict[str, int]]:
        """계획의 tar 가 들어 있는 디렉터리마다 lsjson 한 번 → {디렉터리: {tar 이름: 바이트}} (저장·재사용)."""
        p = self.work / "listing.json"
        dirs = sorted({r["source_ref"]["tar"].rsplit("/", 1)[0] for r in plan})
        have = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
        for d in dirs:
            if d in have:
                continue
            have[d] = self._retry(lambda d=d: self.rclone.lsjson(d), f"lsjson {d}")
            _json_write(p, have)
        return have

    def _retry(self, fn, what: str):
        n = 1 + int(self.c["retries"])
        for k in range(n):
            try:
                return fn()
            except RcloneError as e:
                if k == n - 1:
                    raise
                self.log(f"[minio] 재시도 {k + 1}/{n - 1} {what}: {e}")
                time.sleep(float(self.c["retry_backoff_sec"]) * 2 ** k)
        raise AssertionError("unreachable")

    # --- 받기 -------------------------------------------------------------
    def _tmp_dir(self) -> Path:
        root = self.c["tmp_dir"] or tempfile.gettempdir()
        d = Path(root) / f"speaker_select_minio_{self.run.name}"
        d.mkdir(parents=True, exist_ok=True)
        return d

    @staticmethod
    def _clean_tmp(d: Path) -> int:
        n = 0
        for pat in TMP_PATTERNS:
            for p in d.glob(pat):
                if p.is_file():
                    p.unlink(missing_ok=True)
                    n += 1
        return n

    def _fetch_one(self, key: str, size: int, recs: list[dict], tmp: Path, budget: ByteBudget) -> dict:
        """tar 하나 받기 → 필요한 파일만 저장소로 → 받은 tar 삭제(finally)."""
        c = self.c
        budget.acquire(size)
        dest = tmp / f"{key.rsplit('/', 1)[1][:-4]}_{uuid.uuid4().hex[:8]}.tar"
        try:
            free = shutil.disk_usage(tmp).free
            if free < size + int(float(c["tmp_min_free_gb"]) * 1e9):
                raise OSError(f"임시 디스크 여유 {free / 1e9:.1f} GB < tar {size / 1e9:.2f} GB + 여유 {c['tmp_min_free_gb']} GB")
            timeout = max(float(c["timeout_sec_min"]), size / (float(c["min_mb_per_sec"]) * 1e6))
            self.rclone.copyto(key, dest, timeout)
            want = {r["source_ref"]["member"]: r for r in recs}
            got, missing, bad = [], [], []
            stored = needed = 0
            with tarfile.open(dest, "r:*") as tf:
                members = {(m.name[2:] if m.name.startswith("./") else m.name): m for m in tf.getmembers()}
                for name in sorted(want):
                    m = members.get(name)
                    if m is None or not m.isfile():
                        missing.append(name)
                        continue
                    data = tf.extractfile(m).read()
                    if not data.startswith(FLAC_MAGIC):
                        bad.append(name)
                        continue
                    out = Path(want[name]["audio_path"])
                    out.parent.mkdir(parents=True, exist_ok=True)
                    part = out.with_name(out.name + ".part")
                    try:
                        part.write_bytes(data)
                        os.replace(part, out)
                    finally:
                        part.unlink(missing_ok=True)
                    got.append(name)
                    stored += len(data)
                    needed += m.size
            return {"tar": key, "status": "ok", "got": len(got), "missing_members": missing, "bad_members": bad,
                    "store_bytes": stored, "needed_bytes": needed, "n_members": len(members)}
        finally:
            for p in tmp.glob(dest.name + "*"):            # 받은 tar 와 rclone 부분 파일(*.partial)
                p.unlink(missing_ok=True)
            budget.release(size)

    def fetch(self, plan: list[dict], listing: dict[str, dict[str, int]]) -> dict:
        """계획의 tar 를 병렬로 받아 필요한 세그먼트를 저장소에 둔다. 반환 = 받기 통계(누적 체크포인트 포함)."""
        c = self.c
        conc = int(c["concurrency"])
        if not 1 <= conc <= CONCURRENCY_HARD_MAX:                 # 설정 검증(config.validate)이 먼저 막는다
            raise ValueError(f"concurrency {conc} ∉ [1, {CONCURRENCY_HARD_MAX}]")
        by_tar: dict[str, list[dict]] = defaultdict(list)
        for r in plan:
            by_tar[r["source_ref"]["tar"]].append(r)
        p_done = self.work / "done.jsonl"
        done = {row["tar"]: row for row in read_jsonl_tolerant(p_done)}
        todo, st = [], Counter()
        for key in sorted(by_tar):
            d, name = key.rsplit("/", 1)
            size = listing.get(d, {}).get(name)
            row = done.get(key)
            if size is None:
                st["missing_tar"] += 1
                if row is None:
                    done[key] = row = {"tar": key, "status": "missing_tar", "wanted": len(by_tar[key])}
                    self._append(p_done, row)
                continue
            if row and row["status"] == "ok":
                lost = [r for r in by_tar[key] if r["source_ref"]["member"] not in row["missing_members"]
                        and r["source_ref"]["member"] not in row["bad_members"] and not Path(r["audio_path"]).is_file()]
                if not lost:
                    st["skipped_done"] += 1
                    continue
            todo.append((key, int(size), by_tar[key]))
        tmp = self._tmp_dir()
        n_stale = self._clean_tmp(tmp)
        budget = ByteBudget(int(float(c["tmp_max_gb"]) * 1e9))
        cap = int(float(c["clip_store_max_gb"]) * 1e9)
        store_bytes = [_dir_bytes(self.store)]
        lock = threading.Lock()
        stop: dict = {}
        active = [0, 0]                                           # 진행 중 받기 수, 관측 최대
        self.log(f"[minio] tar 계획 {len(by_tar)} · 받을 것 {len(todo)} · 끝남 {st['skipped_done']} · "
                 f"목록에 없음 {st['missing_tar']} · 동시 {conc} · 임시 {tmp} (지운 잔여 {n_stale})")

        def work(item):
            key, size, recs = item
            if stop:
                return {"tar": key, "status": "skipped", "error": stop.get("reason")}
            with lock:
                if store_bytes[0] >= cap:
                    stop["reason"] = f"클립 저장소 {store_bytes[0] / 1e9:.2f} GB ≥ clip_store_max_gb {c['clip_store_max_gb']}"
                    return {"tar": key, "status": "skipped", "error": stop["reason"]}
                active[0] += 1
                active[1] = max(active[1], active[0])
            t0 = time.time()
            try:
                res, err = None, None
                for k in range(1 + int(c["retries"])):
                    try:
                        res = self._fetch_one(key, size, recs, tmp, budget)
                        break
                    except (RcloneError, tarfile.TarError, OSError, ValueError) as e:
                        err = f"{type(e).__name__}: {e}"[:300]
                        if isinstance(e, ValueError):        # 크기 상한 초과·경로 형식 = 재시도해도 같다
                            break
                        if k < int(c["retries"]):
                            time.sleep(float(c["retry_backoff_sec"]) * 2 ** k)
                if res is None:
                    res = {"tar": key, "status": "failed", "error": err}
            finally:
                with lock:
                    active[0] -= 1
            res.update(size=size, wanted=len(recs), sec=round(time.time() - t0, 2),
                       at=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
            with lock:
                if res["status"] == "ok":
                    store_bytes[0] += res["store_bytes"]
                    self._append(p_done, res)
            self.log(f"[minio] {res['status']} {key} {size / 1e6:.1f} MB {res['sec']:.1f}s "
                     f"{res.get('got', 0)}/{len(recs)}" + (f" — {res['error']}" if res.get("error") else ""))
            return res

        t_all = time.time()
        try:
            with ThreadPoolExecutor(max_workers=conc) as ex:
                results = list(ex.map(work, todo))
        finally:
            self._clean_tmp(tmp)
            try:
                tmp.rmdir()
            except OSError:
                pass
        wall = time.time() - t_all
        now = [r for r in results if r["status"] == "ok"]
        failed = [r for r in results if r["status"] == "failed"]
        skipped = [r for r in results if r["status"] == "skipped"]
        all_ok = [r for r in read_jsonl_tolerant(p_done) if r["status"] == "ok"]
        b_now = sum(r["size"] for r in now)
        stats = {
            "tars_in_plan": len(by_tar), "tars_fetched_now": len(now), "tars_skipped_done": st["skipped_done"],
            "tars_missing": st["missing_tar"], "tars_failed": len(failed), "tars_skipped_stop": len(skipped),
            "bytes_downloaded_now": b_now, "wall_sec_now": round(wall, 1),
            "mb_per_sec_now": round(b_now / 1e6 / wall, 2) if wall > 0 and b_now else None,
            "bytes_downloaded_total": sum(r["size"] for r in all_ok),
            "tar_sec_sum_total": round(sum(r["sec"] for r in all_ok), 1),
            "needed_bytes_total": sum(r["needed_bytes"] for r in all_ok),
            "store_bytes": _dir_bytes(self.store), "tmp_peak_bytes": budget.peak, "concurrency": conc,
            "max_active_observed": active[1], "stale_tmp_removed": n_stale,
            "failed_examples": [{"tar": r["tar"], "error": r["error"]} for r in failed[:10]],
        }
        _json_write(self.work / "fetch_summary.json", stats)
        if len(failed) > int(c["max_failed_tars"]) or stop:
            raise MinioFetchError(f"받기 미완료 — 실패 {len(failed)}(허용 {c['max_failed_tars']}) · 중단 사유 "
                                  f"{stop.get('reason')} · 다시 실행하면 끝난 tar 는 건너뛴다({p_done})")
        return stats

    @staticmethod
    def _append(path: Path, row: dict) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())

    # --- 공급 --------------------------------------------------------------
    def scan(self, funnel: Funnel):
        """계획 → tar 목록 → 받기 → 저장소에 있는 클립 레코드만 내보낸다(audio_path = 저장소 경로)."""
        if not self.rclone.available():
            raise RcloneUnavailable(f"rclone 실행 파일 없음: {self.c['rclone_bin']} (provider.minio_tar.rclone_bin)")
        plan = self.plan(funnel)
        listing = self.listing(plan)
        self.meta["fetch"] = self.fetch(plan, listing)
        done = {r["tar"]: r for r in read_jsonl_tolerant(self.work / "done.jsonl")}
        out = []
        for r in plan:
            sr = r["source_ref"]
            row = done.get(sr["tar"], {})
            if row.get("status") == "missing_tar":
                funnel.reject("MinIO tar", "tar없음")
            elif sr["member"] in row.get("missing_members", []):
                funnel.reject("MinIO tar", "tar내파일없음")
            elif sr["member"] in row.get("bad_members", []):
                funnel.reject("MinIO tar", "FLAC아님")
            elif Path(r["audio_path"]).is_file():
                out.append(r)
            else:
                funnel.reject("MinIO tar", "받기실패")
        f = self.meta["fetch"]
        funnel.stage("MinIO tar 받기·추출 완료", len(out), len({r["speaker_key"] for r in out}),
                     note=f"tar {f['tars_in_plan']}개(이번 {f['tars_fetched_now']} · 체크포인트 {f['tars_skipped_done']} · "
                          f"없음 {f['tars_missing']}) · 받은 용량 누적 {f['bytes_downloaded_total'] / 1e9:.2f} GB · "
                          f"원본 문맥 없음")
        yield from out
