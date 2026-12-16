"""seed 유도 (LLD §6-7). R10 은 기록이지 강제 재현이 아니다."""

from __future__ import annotations

import hashlib


def sub_batch_seed(global_seed: int, batch_id: int, sub_idx: int) -> int:
    """int(sha256(f"{global_seed}:{batch_id}:{sub_idx}")[:15], 16) — 63bit 이내, attempt 무관."""
    h = hashlib.sha256(f"{global_seed}:{batch_id}:{sub_idx}".encode()).hexdigest()
    return int(h[:15], 16)
