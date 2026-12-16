"""Teams(Power Automate 웹훅) 알림 — 한 줄 요약용 공용 헬퍼(LLD §13-5 v1.44). 표준 라이브러리만 쓴다.

웹훅 주소는 `.env` 의 `TEAMS_WEBHOOK_URL` 에서 읽고 **출력·로그에 남기지 않는다**(예외 문면도 주소를 담을 수 있어 종류·HTTP 코드만 돌려준다).
형식은 `src/temp/notify_teams.py`·`scripts.qc_chain.Chain.notify` 와 같다 — 흐름이 카드 게시(Adaptive Card)든 메시지 게시(text)든 받도록 두 형식을 함께 보낸다.
(`qc_chain` 은 대기 중인 체인 job 이 시작할 때 그 파일을 읽으므로 이 헬퍼로 옮기지 않았다 — 후속.)
"""

from __future__ import annotations

import json
import time
import urllib.request
from collections.abc import Callable, Sequence
from pathlib import Path

URL_KEY = "TEAMS_WEBHOOK_URL"


def webhook_url(env_file: str | Path | None) -> str:
    """env 파일의 `TEAMS_WEBHOOK_URL=` 값(없거나 파일이 없으면 '')."""
    if not env_file:
        return ""
    try:
        text = Path(env_file).read_text(encoding="utf-8")
    except OSError:
        return ""
    for line in text.splitlines():
        if line.startswith(URL_KEY + "="):
            return line.split("=", 1)[1].strip()
    return ""


def payload(title: str, lines: Sequence[str]) -> dict:
    """메시지(text) + Adaptive Card 를 함께 담은 본문."""
    card = {"$schema": "http://adaptivecards.io/schemas/adaptive-card.json", "type": "AdaptiveCard", "version": "1.4",
            "body": [{"type": "TextBlock", "text": title, "weight": "Bolder", "size": "Medium", "wrap": True}]
            + [{"type": "TextBlock", "text": ln, "wrap": True} for ln in lines]}
    return {"type": "message", "text": "**" + title + "**\n\n" + "\n\n".join(lines),
            "attachments": [{"contentType": "application/vnd.microsoft.card.adaptive", "content": card}]}


def send_teams(env_file: str | Path | None, title: str, lines: Sequence[str], tries: int = 3, timeout: float = 30.0,
               sleep: Callable[[float], None] = time.sleep) -> tuple[bool, str]:
    """보낸다. 반환 (보냄, 사유) — 사유는 「HTTP 200」·「TEAMS_WEBHOOK_URL 없음」·예외 종류(+HTTP 코드)뿐이다(주소·예외 문면 없음). 예외를 올리지 않는다."""
    url = webhook_url(env_file)
    if not url:
        return False, f"{URL_KEY} 없음"
    data = json.dumps(payload(title, lines)).encode()
    why = ""
    for attempt in range(max(1, tries)):
        try:
            req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return True, f"HTTP {r.status}"
        except Exception as e:  # noqa: BLE001 — 알림 실패는 호출자를 멈추지 않는다
            why = type(e).__name__ + (f" {e.code}" if isinstance(getattr(e, "code", None), int) else "")
        if attempt < tries - 1:
            sleep(2 * (attempt + 1))
    return False, why
