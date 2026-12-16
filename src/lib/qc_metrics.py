'합성음 품질 평가 지표'

from __future__ import annotations

import functools
import math
import random
import re
import unicodedata
from collections.abc import Sequence
from typing import Any

METRICS_VERSION = 1       # 정규화·지표 정의의 판 — 바꾸면 eval_version 도 올린다(다른 판끼리 직접 비교하지 않는다)
THRESHOLD_VERSION = 1
THRESHOLDS: dict[int, dict[str, float]] = {
    1: {
        "bad_cer": 0.2,             # 불량 발화: 주 CER > 0.2 (analyze.py TH_BAD)
        "leak_sim": 0.75,           # 누출: 앞 군더더기가 ref_text 끝과 자모 유사도 ≥ 0.75 (analyze.py TH_LEAK)
        "tail_len_ratio": 0.7,      # 끝 잘림: 받아쓰기 음절 / 목표 음절 < 0.7 …
        "tail_missing_syl": 3,      # … 이고 끝 빠짐 음절 ≥ 3 (제안서 KPI-QE-02 · analyze14 tail_miss3)
        "collapse_tokens": 250,     # 붕괴: Whisper 생성 토큰 ≥ 250 (상한 256) …
        "collapse_cer": 1.0,        # … 또는 CER > 1 …
        "repeat_min": 5,            # … 또는 1~4음절 단위가 5번 이상 잇달아 되풀이(목표에는 없는 것)
        "suspect_leak_min": 3,      # 누출 의심 화자: 누출 ≥ 3 이고 우연 기대치의 3배 초과
        "suspect_leak_ratio": 3.0,
        "suspect_bad_rate": 0.20,   # 불량 화자: 불량 발화율 ≥ 20 % (n ≥ suspect_bad_min)
        "suspect_bad_min": 10,
    },
}
# 임계판 2 — v1 의 모든 키(롤업의 suspect_* 포함)를 그대로 잇고 반복·붕괴·빈 소리 정의만 바꾼다(위 모듈 설명). 값은 사례 근거의 첫 값이다(추정 — 재계산 도구로 분포를 본다).
THRESHOLDS[2] = {
    **THRESHOLDS[1],
    "repeat_min": 5,                # 1~4 토큰 단위가 5번 이상 잇달아(v1 과 같은 횟수 — 단위가 음절이 아니라 토큰)
    "repeat_excess_ratio": 2.0,     # 목표에도 그 단위가 k_t 번 잇달아 있으면 k_h ≥ 2·k_t 일 때만 반복(목표 5번 → 받아쓰기 10번부터)
    "collapse_tok_cer": 0.3,        # 붕괴의 토큰 상한 조건은 CER ≥ 0.3 일 때만
    "empty_max_chars": 2,           # 빈 소리 보강: 받아쓰기 글자(C 정규화 — 한글·숫자·영문) ≤ 2 …
    "empty_len_ratio": 0.1,         # … 이고 길이비(받아쓰기 음절 / 목표 음절) < 0.1
}
REPEAT_UNIT_MAX_CHARS = 16          # qc_samples.repeat_unit VARCHAR(16) — v2 단위(영문 단어·숫자 포함)는 이 길이로 자른다(넘으면 strict 모드 INSERT 가 묶음째 실패)

CHO = "ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ"
JUNG = "ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ"
JONG = " ㄱㄲㄳㄴㄵㄶㄷㄹㄺㄻㄼㄽㄾㄿㅀㅁㅂㅄㅅㅆㅇㅈㅊㅋㅌㅍㅎ"
DIG = "영일이삼사오육칠팔구"
LET = {"a": "에이", "b": "비", "c": "씨", "d": "디", "e": "이", "f": "에프", "g": "지", "h": "에이치", "i": "아이", "j": "제이",
       "k": "케이", "l": "엘", "m": "엠", "n": "엔", "o": "오", "p": "피", "q": "큐", "r": "알", "s": "에스", "t": "티", "u": "유",
       "v": "브이", "w": "더블유", "x": "엑스", "y": "와이", "z": "지"}
RE_HAN = re.compile(r"[^가-힣]")
RE_C = re.compile(r"[^가-힣0-9a-z]")
RE_NUM = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?")
RE_ALNUM = re.compile(r"[0-9A-Za-z]")
RE_REP = re.compile(r"((.{1,4}?)\2{4,})")   # 1~4음절 단위가 5번 이상 연속(aux14·analyze14 와 같은 식)
RE_TOK = re.compile(r"[0-9]+|[a-z]+|[^\W\d_]")   # (v2) 토큰: 숫자 덩어리 · 영문 단어(소문자) · 그 밖의 글자 하나(한글 음절·자모·한자·가나 …). 공백·문장부호는 버린다
TOK_BASE = 0xF0000                          # (v2) 토큰 → 글자 하나(보충 사용자 정의 영역 A)로 바꿔 RE_REP 와 같은 정규식으로 반복을 찾는다


def nfc(s: str | None) -> str:
    """NFC 정규화(None → '')."""
    return unicodedata.normalize("NFC", s or "")


def _g4(n: int) -> str:
    """0..9999 한자어 읽기(일십·일백·일천 의 「일」 생략)."""
    out = ""
    for unit, v in (("천", n // 1000), ("백", n // 100 % 10), ("십", n // 10 % 10)):
        if v:
            out += ("" if v == 1 else DIG[v]) + unit
    if n % 10:
        out += DIG[n % 10]
    return out


def sino(n: int) -> str:
    """정수 → 한자어 읽기. 10000 → 만, 100000000 → 일억."""
    if n == 0:
        return "영"
    out, k = "", 0
    big = ["", "만", "억", "조", "경"]
    while n and k < len(big):
        g = n % 10000
        if g:
            out = ("" if (g == 1 and k == 1) else _g4(g)) + big[k] + out
        n //= 10000
        k += 1
    return out


def read_num(tok: str) -> str:
    """숫자 토큰 → 한글 읽기(소수점은 「점」, 앞 0 이 있는 긴 수는 한 자리씩)."""
    tok = tok.replace(",", "")
    if "." in tok:
        a, b = tok.split(".", 1)
        return read_num(a) + "점" + "".join(DIG[int(c)] for c in b)
    if len(tok) > 1 and tok[0] == "0":          # 010·007 같은 번호 → 한 자리씩(공)
        return "".join("공" if c == "0" else DIG[int(c)] for c in tok)
    if len(tok) > 16:
        return "".join(DIG[int(c)] for c in tok)
    return sino(int(tok))


def conv(s: str | None) -> str:
    """B 정규화: 숫자·%·영문 글자를 한글 읽기로."""
    s = nfc(s)
    s = RE_NUM.sub(lambda m: read_num(m.group(0)), s)
    s = s.replace("%", "퍼센트").replace("％", "퍼센트")
    return re.sub(r"[A-Za-z]", lambda m: LET[m.group(0).lower()], s)


def syl(s: str | None) -> str:
    """한글 음절(가-힣)만 남긴다."""
    return RE_HAN.sub("", nfc(s))


def keep_c(s: str | None) -> str:
    """C 정규화: NFC·소문자, 한글·숫자·영문만(숫자 안 쉼표 제거)."""
    s = nfc(s).lower()
    s = re.sub(r"(?<=\d),(?=\d{3})", "", s)
    return RE_C.sub("", s)


def jamo(s: str) -> list[str]:
    """한글 음절을 자모(초·중·종)로 푼다. 한글이 아닌 글자는 그대로."""
    out: list[str] = []
    for ch in s:
        c = ord(ch) - 0xAC00
        if 0 <= c < 11172:
            out += [CHO[c // 588], JUNG[(c % 588) // 28]] + ([JONG[c % 28]] if c % 28 else [])
        else:
            out.append(ch)
    return out


def lev(a: Sequence[Any], b: Sequence[Any]) -> int:
    """편집 거리(삽입·삭제·치환 1)."""
    if len(a) < len(b):
        a, b = b, a
    d = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        p, d[0] = d[0], i
        ai = a[i - 1]
        for j in range(1, len(b) + 1):
            cur = d[j]
            d[j] = min(cur + 1, d[j - 1] + 1, p + (ai != b[j - 1]))
            p = cur
    return d[len(b)]


def jsim(a: str, b: str) -> float:
    """자모 유사도 = 1 − 편집거리/긴 쪽 자모 수."""
    ja, jb = jamo(a), jamo(b)
    return 1 - lev(ja, jb) / max(1, len(ja), len(jb))


def align(a: str, b: str) -> tuple[list[tuple[str, int | None, int | None]], int]:
    """a=목표, b=hyp 편집 정렬 연산열. M(일치)/S(치환)/D(목표에만)/I(hyp 에만). 반환 (연산열, 편집거리)."""
    n, m = len(a), len(b)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        ai = a[i - 1]
        di, dp = d[i], d[i - 1]
        for j in range(1, m + 1):
            di[j] = min(dp[j] + 1, di[j - 1] + 1, dp[j - 1] + (ai != b[j - 1]))
    ops: list[tuple[str, int | None, int | None]] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i][j] == d[i - 1][j - 1] + (a[i - 1] != b[j - 1]):
            ops.append(("M" if a[i - 1] == b[j - 1] else "S", i - 1, j - 1))
            i -= 1
            j -= 1
        elif i > 0 and d[i][j] == d[i - 1][j] + 1:
            ops.append(("D", i - 1, None))
            i -= 1
        else:
            ops.append(("I", None, j - 1))
            j -= 1
    ops.reverse()
    return ops, d[n][m]


def edges(a: str, b: str) -> dict[str, Any]:
    """앞·뒤 닻(연속 2음절 일치, 목표 3음절 미만이면 1음절) 바깥의 hyp-전용(X/Xt)·목표-전용(Y/Yt) 음절."""
    ops, e = align(a, b)
    need = 2 if len(a) >= 3 else 1
    first = last = None
    for k in range(len(ops)):
        if all(k + t < len(ops) and ops[k + t][0] == "M" for t in range(need)):
            first = k
            break
    for k in range(len(ops) - 1, -1, -1):
        if all(k - t >= 0 and ops[k - t][0] == "M" for t in range(need)):
            last = k
            break
    if first is None:
        return {"X": b, "Y": a, "Xt": "", "Yt": "", "edits": e, "anchored": False}
    assert last is not None   # first 가 있으면 last 도 있다(같은 일치 구간)
    return {"X": b[:ops[first][2]], "Y": a[:ops[first][1]], "Xt": b[ops[last][2] + 1:], "Yt": a[ops[last][1] + 1:],
            "edits": e, "anchored": True}


def tail_match(x: str, r: str) -> float:
    """x(앞 군더더기 음절열)가 r(참조 ref_text 음절열)의 끝부분과 얼마나 닮았나(자모 유사도 최댓값, 소수 3자리)."""
    best = 0.0
    if not x or not r:
        return best
    n = len(x)
    for k in range(max(1, n - 1), n + 3):
        if k > len(r):
            break
        seg = r[-k:]
        for s in range(0, len(seg) - n + 1 if len(seg) >= n else 1):
            v = jsim(x, seg[s:s + n])
            if v > best:
                best = v
    return round(best, 3)


def compare(pron: str | None, text: str, hyp: str) -> dict[str, Any]:
    """발화 하나의 지표 dict. pron 이 None 이면 text 가 TTS 입력이다."""
    tts_in = pron if pron is not None else text
    rA, hA = syl(tts_in), syl(hyp)
    rB, hB = syl(conv(tts_in)), syl(conv(hyp))
    rC, hC = keep_c(text), keep_c(hyp)
    eA, eB, eC = lev(rA, hA), lev(rB, hB), lev(rC, hC)
    cA, cB, cC = eA / max(1, len(rA)), eB / max(1, len(rB)), eC / max(1, len(rC))
    # 주 지표 = min(A, B, C). 우선순위 B → C → A(같으면 앞쪽). A 는 hyp 의 영문 단어(Kubernetes 등)를 글자 이름으로 읽으면 오히려 손해일 때 쓰인다.
    use, ref, hy, e = min((("B", rB, hB, eB), ("C", rC, hC, eC), ("A", rA, hA, eA)),
                          key=lambda t: (t[3] / max(1, len(t[1])), "BCA".index(t[0])))
    jr, jh = jamo(ref), jamo(hy)
    jcer = lev(jr, jh) / max(1, len(jr))
    # 앞뒤 군더더기는 한글 음절열에서 본다(C 를 골랐으면 C 의 한글만)
    er, eh = (rB, hB) if use == "B" else (syl(rC), syl(hC)) if use == "C" else (rA, hA)
    ed = edges(er, eh)
    pure = not RE_ALNUM.search(nfc(text)) and not RE_ALNUM.search(nfc(hyp))
    return {"cer_A": round(cA, 4), "cer_B": round(cB, 4), "cer_C": round(cC, 4), "cer": round(min(cA, cB, cC), 4), "jcer": round(jcer, 4),
            "use": use, "ref_len": len(ref), "hyp_len": len(hy), "edits": e, "ref_len_A": len(rA), "edits_A": eA, "ref_len_B": len(rB),
            "edits_B": eB, "ref_len_C": len(rC), "edits_C": eC, "ref_syl": len(rB), "hyp_syl": len(hB),
            "net_lead": len(ed["X"]) - len(ed["Y"]), "X": ed["X"], "Y": ed["Y"], "net_trail": len(ed["Xt"]) - len(ed["Yt"]),
            "Xt": ed["Xt"], "Yt": ed["Yt"], "anchored": ed["anchored"], "pure": pure, "empty": (len(hA) == 0 and len(hC) == 0)}


# ---------------------------------------------------------------- 누출·반복·신뢰구간


def rep_unit(hyp: str, tts_in: str) -> str:
    """받아쓰기에서 1~4음절 단위가 5회+ 연속 되풀이되는데 **목표 문장에는 그 되풀이가 없으면** 그 단위, 아니면 ''."""
    h, t = syl(hyp), syl(tts_in)
    for m in RE_REP.finditer(h):
        if m.group(1) not in t:
            return m.group(2)
    return ""


def tokens(s: str | None) -> list[str]:
    """(v2) 반복을 세는 토큰열: NFC·소문자, 숫자 안 쉼표 제거 뒤 숫자 덩어리·영문 단어·그 밖의 글자 하나씩(공백·문장부호는 버린다). 「제420조」 → [제, 420, 조]."""
    s = re.sub(r"(?<=\d),(?=\d{3})", "", nfc(s).lower())
    return RE_TOK.findall(s)


def _max_run(s: str, unit: str) -> int:
    """s 안에서 unit(또는 그 회전 — 「오우」·「우오」)이 잇달아 되풀이되는 최대 횟수(없으면 0)."""
    best = 0
    for rot in {unit[i:] + unit[:i] for i in range(len(unit))}:
        for m in re.finditer("(?:" + re.escape(rot) + ")+", s):
            best = max(best, len(m.group(0)) // len(rot))
    return best


@functools.lru_cache(maxsize=8)
def _rep_re(repeat_min: int) -> re.Pattern[str]:
    """1~4 글자 단위가 repeat_min 번 이상 연속(RE_REP 와 같은 꼴 — 횟수만 임계에서)."""
    return re.compile(r"((.{1,4}?)\2{%d,})" % (max(2, int(repeat_min)) - 1), re.S)


def rep_unit_v2(hyp: str, tts_in: str, text: str, th: dict[str, float]) -> str:
    """(v2) 받아쓰기 토큰열에서 1~4 토큰 단위가 th[repeat_min] 번 이상 잇달아 되풀이되는데 목표보다 **의미 있게 많으면** 그 단위(토큰을 이어 붙여 16자로 자름), 아니면 ''.

    목표 쪽 횟수 k_t = 그 단위가 목표에 잇달아 나오는 최대 횟수 — TTS 입력(pron 우선)과 원문 text 의 토큰열, 그리고 둘 다 발음 정규화(B: 숫자·영문을 한글 읽기로)한 음절열에서
    센 것 중 최댓값(받아쓰기가 원문처럼 숫자로 적든 발음처럼 한글로 적든 같은 단위를 찾는다). 반복 = k_h ≥ repeat_excess_ratio · k_t (k_t = 0 이면 횟수만으로 반복).
    """
    table: dict[str, str] = {}

    def enc(toks: list[str]) -> str:
        return "".join(table.setdefault(t, chr(TOK_BASE + len(table))) for t in toks)

    h, t_in, t_txt = enc(tokens(hyp)), enc(tokens(tts_in)), enc(tokens(text))
    inv = {c: t for t, c in table.items()}
    conv_targets = (syl(conv(tts_in)), syl(conv(text)))
    for m in _rep_re(int(th["repeat_min"])).finditer(h):
        unit = m.group(2)
        k_h = len(m.group(1)) // len(unit)
        utoks = [inv[c] for c in unit]
        k_t = max(_max_run(t_in, unit), _max_run(t_txt, unit))
        cu = syl(conv(" ".join(utoks)))
        if cu:
            k_t = max(k_t, *(_max_run(c, cu) for c in conv_targets))
        if k_h >= th["repeat_excess_ratio"] * k_t:
            return "".join(utoks)[:REPEAT_UNIT_MAX_CHARS]
    return ""


def leak_chance(lead_syl: str, utt_id: int, speaker_id: str, all_refs: Sequence[tuple[str, str]], th_leak: float = 0.75) -> float:
    """우연 기대치 — 같은 앞 군더더기를 다른 화자 20명의 ref_text 끝과 비교했을 때 유사도 ≥ th_leak 인 비율.

    all_refs: (speaker_id, ref_text 한글 음절열) 목록 — **speaker_id 순으로 정렬**돼 있어야 재현된다. 다른 화자 21명을 utt_id 를 seed 로 뽑아 자기 자신을 빼고 앞 20명.
    """
    rng = random.Random(utt_id)
    oth = [r for s, r in rng.sample(list(all_refs), 21) if s != speaker_id][:20]
    return sum(tail_match(lead_syl, o) >= th_leak for o in oth) / len(oth)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """이항 비율 k/n 의 Wilson 95 % 구간(하한, 상한 — 소수 4자리). n=0 → (0, 0). 0/1400 → 상한 ≈ 0.0027."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (round((c - h) / d, 4), round((c + h) / d, 4))


def make_all_refs(ref_texts: dict[str, str | None]) -> list[tuple[str, str]]:
    """화자 → ref_text 맵을 (speaker_id, 한글 음절열) 정렬 목록으로(누출 우연 기대치 입력). 21명 미만이면 우연 기대치를 낼 수 없어 ValueError."""
    refs = sorted((sid, syl(t or "")) for sid, t in ref_texts.items())
    if len(refs) < 21:
        raise ValueError(f"누출 우연 기대치는 화자 21명 이상이 필요하다(현재 {len(refs)}명)")
    return refs


def measure(*, utt_id: int, speaker_id: str, text: str, pron: str | None, hyp: str, n_tok: int | None,
            ref_syl: str, all_refs: Sequence[tuple[str, str]], th_version: int = THRESHOLD_VERSION) -> dict[str, Any]:
    """받아쓰기 한 건의 측정값 + 측정 플래그(qc_samples 열 이름 그대로). 판정이 아니라 측정이다 — 임계는 THRESHOLDS[th_version].

    누출: 앞 군더더기(net_lead ≥ 1)의 음절을 화자 ref_text 끝과 비교(leak_sim)하고 우연 기대치(leak_chance)를 함께 낸다.
    끝 빠짐: tail_missing_syl = max(0, len(Yt) − len(Xt)) · tail_flag = (len_ratio < 0.7 이고 빠짐 ≥ 3).
    붕괴: n_tok ≥ 250 · CER > 1 · 목표에 없는 반복. (v2 는 모듈 설명 — 반복·붕괴·빈 소리만 다르다.) Raises: KeyError(알 수 없는 th_version).
    """
    return measure_versions(utt_id=utt_id, speaker_id=speaker_id, text=text, pron=pron, hyp=hyp, n_tok=n_tok, ref_syl=ref_syl,
                            all_refs=all_refs, versions=(th_version,))[th_version]


def measure_versions(*, utt_id: int, speaker_id: str, text: str, pron: str | None, hyp: str, n_tok: int | None,
                     ref_syl: str, all_refs: Sequence[tuple[str, str]], versions: Sequence[int]) -> dict[int, dict[str, Any]]:
    """같은 받아쓰기를 여러 임계판으로 — {판: measure 결과}. CER·정렬·누출 유사도는 한 번만 계산한다(재계산 도구 `scripts/qc_recompute.py` 가 v1·v2 를 함께 낸다).

    판마다 결과는 `measure(th_version=판)` 과 같다. v1 의 정의는 이 함수가 생기기 전과 한 글자도 다르지 않다(시험: 고정 사본 `tests/data/qc_metrics_v1_frozen.py.txt` 와 대조).
    Raises: KeyError(THRESHOLDS 에 없는 판).
    """
    ths = {v: THRESHOLDS[v] for v in versions}
    tin = pron if pron is not None else text
    m = compare(pron, text, hyp)
    lead = m["net_lead"] >= 1
    lx = m["X"][:m["net_lead"]] if lead else ""
    sim = tail_match(lx, ref_syl) if lead else 0.0
    tail_missing = max(0, len(m["Yt"]) - len(m["Xt"]))
    len_ratio = m["hyp_syl"] / m["ref_syl"] if m["ref_syl"] else None
    cer = m["cer"]
    chances: dict[float, float] = {}
    out: dict[int, dict[str, Any]] = {}
    for v, th in ths.items():
        if lead and th["leak_sim"] not in chances:
            chances[th["leak_sim"]] = leak_chance(lx, utt_id, speaker_id, all_refs, th["leak_sim"])
        chance = chances[th["leak_sim"]] if lead else 0.0
        if v >= 2:
            ru = rep_unit_v2(hyp, tin, text, th)
            tok_hit = (n_tok or 0) >= th["collapse_tokens"] and cer >= th["collapse_tok_cer"]
            empty = m["empty"] or (len(keep_c(hyp)) <= th["empty_max_chars"] and len_ratio is not None and len_ratio < th["empty_len_ratio"])
        else:
            ru = rep_unit(hyp, tin)
            tok_hit = (n_tok or 0) >= th["collapse_tokens"]
            empty = m["empty"]
        out[v] = {
            "cer": cer, "cer_a": m["cer_A"], "cer_b": m["cer_B"], "cer_c": m["cer_C"],
            "len_ratio": None if len_ratio is None else round(len_ratio, 3),
            "lead_extra_syl": m["net_lead"], "leak_sim": sim, "leak_chance": round(chance, 3),
            "tail_missing_syl": tail_missing, "n_tok": n_tok, "repeat_unit": ru,
            "bad_flag": int(cer > th["bad_cer"]),
            "leak_flag": int(lead and sim >= th["leak_sim"]),
            "tail_flag": int(len_ratio is not None and len_ratio < th["tail_len_ratio"] and tail_missing >= th["tail_missing_syl"]),
            "repeat_flag": int(bool(ru)),
            "collapse_flag": int(tok_hit or cer > th["collapse_cer"] or bool(ru)),
            "empty_flag": int(empty),
            "lead_syl": lx,
        }
    return out
