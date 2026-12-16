"""Qwen3-ASR 앞머리(head-crop) 받아쓰기 기반 누출 판정 — 전수검사(`scripts/qc_eval run --qwen-head`)의 **부가 열** 계산 (순수 판정 함수 + GPU 어댑터).

기존 Whisper 판정·열·임계(`lib.qc_metrics`)는 건드리지 않는다. 이 모듈은 `qc_samples.qwen_*` 열(`lib.qc_repo.QWEN_COLS`)만 채운다 — `leak_flag` 와는 별개 열이고 의미도 섞이지 않는다.
`qc_eval` 이 `--qwen-head` 일 때만 이 모듈을 불러온다(기본 꺼짐이면 import 조차 하지 않는다).

출처(새로 발명하지 않았다 — 그대로 옮김): `src/temp/qwen_screen/qs_lib.py`(앞머리 판정 `crop_lead`·`semi_prefix`·`lead_of`·`drop_last_word`) + `q2_asr.py`(Qwen3-ASR-0.6B-hf 받아쓰기·앞 N초 조각 읽기)
+ `q4_analyze.py`(누출 판정 = `tail_match(lx, ref_text 끝) ≥ 0.75` · 우연 기대치 `leak_chance`). 정의 요지:
  ① 음원 앞 `head_sec`(기본 2.5 s)만 읽어 Qwen3-ASR 로 받아쓴다(목표 문장은 모델에 주지 않는다). 조각이 음원보다 짧아 잘렸으면(`trunc`) 받아쓰기의 마지막 어절을 버린다(잘린 끝 단어).
  ② 목표는 조각이 덮는 앞부분만 본다(semi-global 편집 거리) → 세 정규화(B·C·A) 중 앞부분 CER 가 가장 낮은 것으로 `lib.qc_metrics.edges` 를 돌려 net_lead·앞머리 글자 lx.
  ③ 닻(연속 2음절 일치)을 못 찾으면 `unanchored`, 버리고 나서 한글이 없으면 `empty` — qwen_screen 은 이 둘을 전체 받아쓰기 2차 확인으로 넘겼지만(0.24 %) 여기는 2차 받아쓰기가 없으므로
     **판정 제외(플래그 NULL)** 로 남기고 상태만 적는다. 받아쓰기 자체가 실패하면 `err`(읽기 실패 — Whisper 의 read_error 와 별개).
  ④ `qwen_leak_flag` = status ok ∧ net_lead ≥ 1 ∧ tail_match(lx, 화자 ref_text 음절열) ≥ `THRESHOLDS[판]["leak_sim"]` — Whisper `leak_flag` 와 같은 모양·같은 임계. 앞머리가 없으면 0, 판정 제외이면 NULL.
  ⑤ `qwen_dup` = lx 가 목표 첫 음절(들)과 같다(「그 그래서」 → 「그」) — Qwen 의 첫 음절 이중 읽기 꼴(오탐 후보). 비율을 따로 볼 수 있게 열로 남긴다(플래그에서 빼지는 않는다).
측정기 동일성(`identity()`): name·version·model·dtype·head_sec·max_new_tokens·device·resampler. `batch_size`·`io_workers` 는 PERF_KEYS(속도만). `qc_eval` 이 라운드 design.qwen_head 에 못 박고 다르면 잇기를 거부한다.
torch·transformers 는 `load()` 안에서만 import 한다(이 모듈 import 만으로는 필요 없다). 어댑터는 `lib.qc_asr.AsrAdapter` 계약(AsrResult 에 trunc 가 없다)과 별개라 자기 결과형 `QwenResult` 를 쓴다.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np

from lib.errors import ConfigError
from lib.qc_asr import AsrJob
from lib.qc_metrics import THRESHOLDS, conv, edges, keep_c, leak_chance, syl, tail_match
from lib.qc_whisper_cpu import SR, _resampler

log = logging.getLogger(__name__)

PREFIX_SLACK = 6            # 목표 앞부분 길이 탐색 여유(음절) — qs_lib 와 같다
TEXT_MAX_CHARS = 255        # qc_samples.qwen_head_text VARCHAR(255)
STATUSES = ("ok", "empty", "unanchored", "err")


# ---------------------------------------------------------------- 순수 판정 (qs_lib.py 이식)


def drop_last_word(hyp: str) -> str:
    """마지막 어절(공백 기준)을 버린다. 어절이 하나뿐이면 ''."""
    ws = (hyp or "").split()
    return " ".join(ws[:-1]) if len(ws) > 1 else ""


def lead_of(er: str, eh: str) -> dict[str, Any]:
    """정규화된 목표 음절열 er · 받아쓰기 음절열 eh → net_lead·lx·anchored·dup."""
    ed = edges(er, eh)
    k = len(ed["X"]) - len(ed["Y"])
    lx = ed["X"][:k] if k >= 1 else ""
    dup = bool(lx) and er[:len(lx)] == lx
    return {"net_lead": k, "lx": lx, "anchored": ed["anchored"], "dup": dup}


def semi_prefix(a: str, b: str) -> tuple[int, int]:
    """b(받아쓰기 전부)를 a(목표)의 앞부분에 맞추는 편집 거리 — 목표 꼬리를 버리는 비용은 0(semi-global).
    a 는 (len(b) + PREFIX_SLACK) 까지만 본다. 반환 (최소 비용, 그때 목표 앞부분 길이 i*) — 같은 비용이면 긴 i."""
    a = a[:len(b) + PREFIX_SLACK]
    m = len(b)
    prev = list(range(m + 1))
    best, bi = prev[m], 0
    for i in range(1, len(a) + 1):
        cur = [i] + [0] * m
        ai = a[i - 1]
        for j in range(1, m + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ai != b[j - 1]))
        if cur[m] <= best:
            best, bi = cur[m], i
        prev = cur
    return best, bi


def crop_lead(pron: str | None, text: str, hyp: str, trunc: bool) -> dict[str, Any]:
    """앞 조각 받아쓰기의 앞머리 판정(모듈 설명 ①~③). status ∈ {'ok','empty','unanchored'}.

    목표를 받아쓰기 길이로 그냥 자르면 앞머리가 길 때 정렬이 「전부 치환」 쪽으로 동률이 나 닻을 잃는다 — 그래서 목표 앞부분 길이를 semi_prefix 로 고른 뒤 그 앞부분과 edges 를 돌린다.
    """
    h = drop_last_word(hyp) if trunc else (hyp or "")
    tts_in = pron if pron is not None else text
    hA = syl(h)
    if not hA and not syl(keep_c(h)):
        return {"net_lead": 0, "lx": "", "anchored": False, "dup": False, "cer": None, "use": "", "status": "empty", "hyp_used": h}
    cands = []
    for k, (use, r_full, hh) in enumerate((("B", syl(conv(tts_in)), syl(conv(h))), ("C", keep_c(text), keep_c(h)), ("A", syl(tts_in), hA))):
        cost, i = semi_prefix(r_full, hh)
        cands.append((cost / max(1, i), k, use))
    e, _, use = min(cands)
    if use == "B":
        er, eh = syl(conv(tts_in)), syl(conv(h))
    elif use == "C":
        er, eh = syl(keep_c(text)), syl(keep_c(h))
    else:
        er, eh = syl(tts_in), hA
    _, i = semi_prefix(er, eh)
    out = lead_of(er[:i], eh)
    out.update(cer=round(e, 4), use=use, status="ok" if out["anchored"] else "unanchored", hyp_used=h)
    return out


@dataclass(frozen=True)
class QwenResult:
    """Qwen 앞머리 받아쓰기 한 건. 실패하면 text='' 이고 err 에 사유. trunc = 조각이 음원보다 짧아 잘렸는가(음원이 head_sec 보다 길다)."""

    key: str
    text: str
    trunc: bool | None = None
    clip_sec: float | None = None
    err: str | None = None


def qwen_columns(*, utt_id: int, speaker_id: str, text: str, pron: str | None, res: QwenResult, ref_syl: str,
                 all_refs: Sequence[tuple[str, str]], th_version: int) -> dict[str, Any]:
    """Qwen 앞머리 받아쓰기 한 건 → qc_samples 의 qwen_* 열 dict(`lib.qc_repo.QWEN_COLS` 8개 키 전부). 판정이 아니라 측정이다.

    err → status 'err' 만(나머지 NULL). 판정 제외(empty·unanchored) → 상태·글·잘림만, 수치·플래그는 NULL. ok → net_lead·dup, 앞머리가 있으면 sim·chance·flag(임계 = THRESHOLDS[th_version]['leak_sim']),
    없으면 sim 0·chance 0·flag 0(Whisper 의 leak_sim·leak_chance·leak_flag 와 같은 규칙). Raises: KeyError(알 수 없는 th_version).
    """
    th_leak = THRESHOLDS[th_version]["leak_sim"]
    out: dict[str, Any] = {"qwen_head_text": None, "qwen_head_status": "err", "qwen_trunc": None, "qwen_lead_extra_syl": None, "qwen_leak_sim": None,
                           "qwen_leak_chance": None, "qwen_dup": None, "qwen_leak_flag": None}
    if res.err:
        return out
    out["qwen_head_text"] = res.text[:TEXT_MAX_CHARS]
    out["qwen_trunc"] = None if res.trunc is None else int(res.trunc)
    m = crop_lead(pron, text, res.text, bool(res.trunc))
    out["qwen_head_status"] = m["status"]
    if m["status"] != "ok":
        return out
    lead = m["net_lead"] >= 1
    out["qwen_lead_extra_syl"] = m["net_lead"]
    out["qwen_dup"] = int(bool(m["dup"]))
    sim = tail_match(m["lx"], ref_syl) if lead else 0.0
    out["qwen_leak_sim"] = sim
    out["qwen_leak_chance"] = round(leak_chance(m["lx"], utt_id, speaker_id, all_refs, th_leak), 3) if lead else 0.0
    out["qwen_leak_flag"] = int(lead and sim >= th_leak)
    return out


# ---------------------------------------------------------------- GPU 어댑터 (q2_asr.py 이식)

MODEL_ID = "Qwen/Qwen3-ASR-0.6B-hf"


class QwenHeadAdapter:
    """Qwen3-ASR-0.6B 앞 N초 받아쓰기(bf16 · greedy · language=ko · 왼쪽 패딩). 옵션은 `--qwen-option k=v` 문자열(model·head_sec·max_new_tokens·batch_size·io_workers)."""

    name: ClassVar[str] = "qwen3-asr-head"
    version: ClassVar[str] = "0.6b-hf-head-1"
    PERF_KEYS: ClassVar[frozenset[str]] = frozenset({"batch_size", "io_workers"})   # 속도만 바꾼다(묶음 구성이 bf16 값에 주는 영향은 미확인). 나머지는 측정 의미

    def __init__(self, model: str = MODEL_ID, head_sec: float | str = 2.5, max_new_tokens: int | str = 64, batch_size: int | str = 64,
                 io_workers: int | str = 8) -> None:
        """옵션(문자열 허용)을 형으로. Raises: ConfigError(숫자 아님 · head_sec ≤ 0)."""
        try:
            self.head_sec = float(head_sec)
            self.max_new_tokens = int(max_new_tokens)
            self.batch_size = max(1, int(batch_size))
            self.io_workers = max(1, int(io_workers))
        except (TypeError, ValueError) as e:
            raise ConfigError("--qwen-option", f"숫자 옵션을 읽을 수 없다: {e}") from e
        if self.head_sec <= 0:
            raise ConfigError("--qwen-option", f"head_sec 는 0 보다 커야 한다(받음: {self.head_sec})")
        self.model_id = model
        self._resample: Any = None
        self._torch: Any = None
        self._proc: Any = None
        self._model: Any = None

    def info(self) -> dict[str, Any]:
        """어댑터 설명(재현에 필요한 값). load() 전후로 같다."""
        return {"name": self.name, "version": self.version, "model": self.model_id, "device": "cuda", "dtype": "bfloat16", "head_sec": self.head_sec,
                "max_new_tokens": self.max_new_tokens, "resampler": _resampler()[0], "batch_size": self.batch_size, "io_workers": self.io_workers}

    def identity(self) -> dict[str, Any]:
        """측정기 동일성 — info() 에서 PERF_KEYS 를 뺀 것."""
        return {k: v for k, v in self.info().items() if k not in self.PERF_KEYS}

    def load(self) -> None:
        """torch·transformers import + GPU 확인 + 모델 적재(오프라인 캐시 전제). 프로세스 메모리 상한은 건드리지 않는다(Whisper 어댑터가 이미 정했다). Raises: RuntimeError(CUDA 가 안 보임)."""
        import torch
        from transformers import AutoProcessor, Qwen3ASRForConditionalGeneration

        if not torch.cuda.is_available():
            raise RuntimeError("torch.cuda.is_available() == False — 컨테이너에 GPU 가 안 보인다")
        self._torch = torch
        self._proc = AutoProcessor.from_pretrained(self.model_id)
        self._proc.tokenizer.padding_side = "left"
        self._model = Qwen3ASRForConditionalGeneration.from_pretrained(self.model_id, dtype=torch.bfloat16).to("cuda").eval()
        self._resample = _resampler()[1]
        log.info("Qwen head 적재: %s head_sec=%g batch_size=%d io_workers=%d", self.model_id, self.head_sec, self.batch_size, self.io_workers)

    def _load_clip(self, job: AsrJob) -> tuple[np.ndarray, bool]:
        """음원 앞 head_sec 만 읽어(프레임 단위) 16 kHz 모노 float32 로. 반환 (배열, 잘렸는가 = 음원이 더 길다)."""
        import soundfile as sf

        with sf.SoundFile(str(job.path)) as f:
            sr, total = f.samplerate, f.frames
            n = int(round(self.head_sec * sr))
            y = f.read(frames=n, dtype="float32")
        if y.ndim > 1:
            y = y.mean(axis=1)
        if sr != SR:
            y = self._resample(y, sr)
        return np.asarray(y, dtype=np.float32), total > n

    def _generate(self, auds: list[np.ndarray]) -> list[str]:
        """한 묶음 받아쓰기(목표 문장은 주지 않는다). q2_asr.run_pass 와 같은 호출."""
        torch = self._torch
        inp = self._proc.apply_transcription_request(audio=auds, language="ko", return_tensors="pt", padding=True, padding_side="left").to("cuda", torch.bfloat16)
        with torch.no_grad():
            ids = self._model.generate(**inp, max_new_tokens=self.max_new_tokens, do_sample=False)
        texts = self._proc.batch_decode(ids[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)
        return [t.split("<asr_text>")[-1].strip() for t in texts]

    def transcribe(self, jobs: Sequence[AsrJob]) -> list[QwenResult]:
        """jobs 와 같은 순서·길이. 한 건의 읽기 실패는 QwenResult.err 로(묶음 전체가 버려지지 않는다). 생성 중 예외는 올린다(라운드 failed — 같은 run 을 다시 돌리면 이어간다)."""
        if self._model is None:
            raise RuntimeError("load() 를 먼저 부를 것")
        loaded: list[tuple[np.ndarray, bool] | Exception] = []
        with ThreadPoolExecutor(max_workers=self.io_workers) as ex:
            futs = [ex.submit(self._load_clip, j) for j in jobs]
            for fu in futs:
                try:
                    loaded.append(fu.result())
                except Exception as e:   # noqa: BLE001 — 파일 없음·손상: 이 건만 err
                    loaded.append(e)
        ok = [i for i, r in enumerate(loaded) if not isinstance(r, Exception)]
        texts: dict[int, str] = {}
        for s in range(0, len(ok), self.batch_size):
            part = ok[s:s + self.batch_size]
            for i, t in zip(part, self._generate([loaded[i][0] for i in part]), strict=True):   # type: ignore[index]
                texts[i] = t
        out: list[QwenResult] = []
        for i, j in enumerate(jobs):
            r = loaded[i]
            if isinstance(r, Exception):
                out.append(QwenResult(j.key, "", None, None, f"{type(r).__name__}: {str(r)[:120]}"))
            else:
                out.append(QwenResult(j.key, texts[i], bool(r[1]), round(len(r[0]) / SR, 3), None))
        return out

    def close(self) -> None:
        """모델 참조를 놓고 캐시를 비운다."""
        if self._torch is not None and self._model is not None:
            self._torch.cuda.empty_cache()
        self._model = self._proc = None
