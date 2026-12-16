"""후보 공급자(provider) — 출처별 후보 클립을 출처 무관 스키마로 내보낸다.

공급자 계약(LLD §16-2):
  class Provider:
      source: str                                   # refs.jsonl.source (예 "crawl_speech")
      def scan(self, funnel: Funnel) -> Iterator[dict]  # 화자별로 묶인 클립 레코드

클립 레코드(출처 무관):
  clip_uid     str   전역 유일 "{source}:{출처 내 ID}"
  source       str
  speaker_key  str   출처 내 화자 유일키 "{source}:{…}" — 화자 단위 묶음 키
  group        str   그룹 상한 단위(크롤 = 채널) "{source}:{…}"
  platform     str   출처 플랫폼(크롤 = channels.platform: radio/podcast/youtube)
  role         "candidate" | "anchor"   (anchor = 화자 중심 추정용, 임베딩만)
  audio_path   str   원본 오디오(읽기 전용)
  duration     float
  ref_text     str | None   (candidate 필수)
  text         dict  텍스트 점수 {max_cer, complete, n_syllables, model_texts}
  source_ref   dict  출처별 식별자(크롤 = channel_id·speaker_id·segment_id …)
"""

from __future__ import annotations

from collections import Counter, defaultdict


class Funnel:
    """단계별 통과 수(행·화자)와 탈락 사유 집계."""

    def __init__(self) -> None:
        self.stages: list[dict] = []
        self.reasons: dict[str, Counter] = defaultdict(Counter)

    def stage(self, name: str, clips: int, speakers: int, note: str = "") -> None:
        self.stages.append({"stage": name, "clips": int(clips), "speakers": int(speakers), "note": note})

    def reject(self, stage: str, reason: str, n: int = 1) -> None:
        self.reasons[stage][reason] += n

    def to_dict(self) -> dict:
        return {"stages": self.stages, "reasons": {k: dict(v.most_common()) for k, v in self.reasons.items()}}


def get_provider(name: str, cfg: dict, run=None):
    """설정 이름 → 공급자. minio_tar 는 run 디렉터리(체크포인트·꺼낸 세그먼트 위치)가 필요하다."""
    if name == "crawl_db":
        from .crawl_db import CrawlDBProvider

        return CrawlDBProvider(cfg["provider"]["crawl_db"], seed=int(cfg["run"]["seed"]))
    if name == "minio_tar":
        if run is None:
            raise ValueError("minio_tar 공급자는 run 디렉터리가 필요하다")
        from .minio_tar import MinioTarProvider

        return MinioTarProvider(cfg, run)
    raise ValueError(f"unknown provider: {name}")
