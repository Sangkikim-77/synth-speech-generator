"""한국어 수 읽기 — 한자어 수(일이삼)·고유어 수(한 두 세)·소수. 순수 함수."""

from __future__ import annotations

SINO_DIGITS = "영일이삼사오육칠팔구"
_GROUP_UNITS = ("", "만", "억", "조")
NAT_ONES = ("", "한", "두", "세", "네", "다섯", "여섯", "일곱", "여덟", "아홉")
NAT_TENS = ("", "열", "스물", "서른", "마흔", "쉰", "예순", "일흔", "여든", "아흔")
MAX_DIGITS = 16   # 조 단위까지(9999조 …). 그보다 큰 수는 읽지 않고 호출 쪽이 애매로 처리한다


def _four(g: int) -> str:
    """0 < g < 10000 을 한자어로(천·백·십 앞의 일은 생략)."""
    out = []
    for val, unit in ((1000, "천"), (100, "백"), (10, "십")):
        d, g = divmod(g, val)
        if d:
            out.append(("" if d == 1 else SINO_DIGITS[d]) + unit)
    if g:
        out.append(SINO_DIGITS[g])
    return "".join(out)


def sino_int(n: int) -> str:
    """0 이상 정수를 한자어 수로. 10000 은 「만」, 100000000 은 「일억」. Raises: ValueError(음수·너무 큼)."""
    if n < 0 or n >= 10 ** MAX_DIGITS:
        raise ValueError(n)
    if n == 0:
        return "영"
    groups = []
    while n:
        n, g = divmod(n, 10000)
        groups.append(g)
    out = []
    top = max(i for i, g in enumerate(groups) if g)
    for i in range(len(groups) - 1, -1, -1):
        g = groups[i]
        if not g:
            continue
        if g == 1 and i == 1 and i == top:
            out.append("만")           # 10000~19999 의 머리 「만」
        elif g == 1 and i >= 1:
            out.append("일" + _GROUP_UNITS[i])
        else:
            out.append(_four(g) + _GROUP_UNITS[i])
    return "".join(out)


def native_det(n: int) -> str:
    """1~99 를 단위 앞에서 쓰는 고유어 관형형으로(한·두·세·네·…·스무·스물한). Raises: ValueError(범위 밖)."""
    if not 1 <= n <= 99:
        raise ValueError(n)
    if n == 20:
        return "스무"
    return NAT_TENS[n // 10] + NAT_ONES[n % 10]


def read_number(tok: str, kind: str = "sino") -> str | None:
    "숫자 토큰(쉼표·소수점 허용)을 읽는다. kind='native' 이고 1~99 정수면 고유어, 아니면 한자어."
    t = tok.replace(",", "")
    if "." in t:
        ip, fp = t.split(".", 1)
        if len(ip) > MAX_DIGITS:
            return None
        return sino_int(int(ip)) + " 쩜 " + "".join("공" if c == "0" else SINO_DIGITS[int(c)] for c in fp)   # 소수부의 0 은 「공」(3.05 → 삼 쩜 공오), 정수부 0 은 「영」
    if len(t) > MAX_DIGITS:
        return None
    n = int(t)
    if kind == "native" and 1 <= n <= 99:
        return native_det(n)
    return sino_int(n)
