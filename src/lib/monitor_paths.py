"""모니터링 페이지의 파일 경로 안전장치 (LLD §10 `/audio`).

`/audio/<source>/<rel>` 과 참조 음성 재생은 사용자가 보낸 경로 조각을 파일 경로로 바꾼다. 이때
**정해 둔 폴더(root) 밖**으로 나가는 요청(`..`, 절대경로, 심볼릭 링크, NUL 문자)과 **소리 파일이 아닌 파일**
(`.env` 등)을 모두 막는다. 통과해야 하는 것은 root 안의 소리 파일뿐이다.
"""

from __future__ import annotations

import re
from pathlib import Path

# lib.storage.SPEAKER_ID_RE 와 같은 값 — 모니터 이미지에는 numpy 가 없어 lib.storage 를 import 할 수 없다(테스트가 두 값이 같음을 확인)
SPEAKER_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
AUDIO_EXTS = frozenset({".flac", ".wav", ".mp3", ".ogg", ".m4a"})


class PathDenied(Exception):
    """root 밖이거나 소리 파일이 아니다 → HTTP 403."""


class PathMissing(Exception):
    """안전하지만 파일이 없다 → HTTP 404."""


def resolve_under(root: str | Path, rel: str) -> Path:
    """root 아래의 소리 파일 실경로를 돌려준다.

    Raises: PathDenied(root 밖·NUL·역슬래시·소리 파일 아님), PathMissing(없음).
    """
    if not isinstance(rel, str) or not rel or "\x00" in rel or "\\" in rel:
        raise PathDenied("잘못된 경로")
    base = Path(root).resolve()
    target = (base / rel).resolve()  # rel 이 절대경로면 base 는 버려지고, 심볼릭 링크는 여기서 풀린다
    if not target.is_relative_to(base):  # 'root2' 처럼 이름만 root 로 시작하는 형제 폴더도 막는다
        raise PathDenied("허용된 폴더 밖")
    if target.suffix.lower() not in AUDIO_EXTS:
        raise PathDenied("소리 파일이 아님")
    if not target.is_file():
        raise PathMissing("파일 없음")
    return target


def resolve_in_roots(path: str, roots: list[Path], path_map: dict[str, str] | None = None) -> Path:
    """DB·선별 결과 파일에 적힌 절대경로(`/app/...` 등) → 허용된 roots 중 하나 아래의 소리 파일.

    path_map: {앞부분: 바꿀 앞부분} (예: 컨테이너 경로 `/app/` → 모니터가 보는 경로). roots 가 비면 전부 거부.
    """
    if not isinstance(path, str) or not path or "\x00" in path:
        raise PathDenied("잘못된 경로")
    for src, dst in (path_map or {}).items():
        if path.startswith(src):
            path = dst + path[len(src):]
            break
    p = Path(path)
    if not p.is_absolute():
        raise PathDenied("절대경로가 아님")
    target = p.resolve()
    if not any(target.is_relative_to(Path(r).resolve()) for r in roots):
        raise PathDenied("허용된 폴더 밖")
    if target.suffix.lower() not in AUDIO_EXTS:
        raise PathDenied("소리 파일이 아님")
    if not target.is_file():
        raise PathMissing("파일 없음")
    return target
