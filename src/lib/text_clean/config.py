"""정제 파이프라인 상수 — 전부 CLI(`scripts.clean_dpm_text`)로 바꿀 수 있게 한 곳에 둔다."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass


@dataclass(frozen=True)
class CleanConfig:
    """정제 규칙의 조절 상수. 기본값은"""

    # --- 길이 묶기 (규칙 7)
    seed: int = 1                    # 묶음 목표 길이를 뽑는 난수 시드(고정 → 재현 가능)
    syl_per_sec: float = 6.2         # est_sec = pron 음절 수 / syl_per_sec
    min_sec: float = 1.5             # 묶음 최소 길이(초)
    max_sec: float = 30.0            # 묶음 최대 길이(초). 한 문장이 넘으면 쉼표에서 나눈다
    # --- 구조 정리 (규칙 1)
    title_max_chars: int = 40        # 끝맺음 없는 독립 줄이 이 글자 수 이하면 섹션 제목으로 본다
    bracket_max_span: int = 300      # 괄호가 이 길이 안에 안 닫히면 짝 없는 괄호로 본다(괄호 글자만 지움)
    # --- 문장 제외 (규칙 3)
    min_hangul_ratio: float = 0.6    # 한글 / (한글 + 영문자) 가 이보다 낮으면 「영어가 주인」 → 제외
    min_hangul_chars: int = 2        # 문장 안 한글 음절이 이보다 적으면 제외(too_short)
    repeat_char_run: int = 5         # 같은 글자가 이 횟수 이상 연속이면 비정상 반복
    repeat_word_run: int = 3         # 같은 단어가 이 횟수 이상 연속이면 비정상 반복
    repeat_uniq_ratio: float = 0.3   # 단어 8개 이상인데 고유 단어 비율이 이보다 낮으면 반복
    max_sentence_chars: int = 2000   # 이보다 긴 문장은 TN 전에 too_long 으로 제외(표 찌꺼기·붙여 쓴 긴 줄 방어)
    long_digit_run: int = 8          # 쉼표 없는 숫자열이 이 자릿수 이상이면 전화·계좌 등 긴 숫자열
    # --- 기계번역 의심 (규칙 4: 1차는 지표만, 제외하지 않음)
    mt_flag_threshold: int = 3       # 번역투 지표 점수가 이 값 이상이면 「의심」으로 세고 표본에 모은다
    mt_exclude: bool = False         # True 면 의심 문장을 제외한다(사람이 2차로 정한 뒤 켠다)
    # --- 71894~96 (JSON) 본문 선택
    include_rejected: bool = False   # 71895 rejected_answer 포함 여부
    include_think: bool = False      # 71896 assistant 의 <think> 추론 블록 포함 여부
    # --- 출력
    shard_lines: int = 100_000       # part 한 파일의 줄 수
    review_bundles: int = 200        # review_sample 의 묶음 수
    review_per_rule: int = 30        # review_sample 의 규칙별 제외 문장 수
    unk_top: int = 200               # 미등재 영어 상위 단어 수

    def to_dict(self) -> dict:
        """JSON 직렬화용(작업 지문·통계 기록)."""
        return dataclasses.asdict(self)

    def replace(self, **kw) -> CleanConfig:
        """일부 값을 바꾼 복사본."""
        return dataclasses.replace(self, **kw)


# 제외 규칙 이름(통계 키). 문장 단위로 첫 번째로 걸린 규칙 하나에만 계상한다(합이 곧 제외 총수).
R_TITLE = "title"                     # 섹션 제목·메타 줄
R_MASK = "mask"                       # 비식별 가림 표시
R_BRACKET = "bracket_doubtful"        # 괄호를 지우면 문장이 성립하는지 확신할 수 없음(원칙 A: 지우지 않고 문장을 제외)
R_URL = "url_email_phone_number"      # URL·이메일·전화번호·계좌 등 긴 숫자열
R_MARKUP = "markup_code_table_math"   # 마크다운·코드·표·수식 조각
R_FOOTER = "web_footer"               # 조회·댓글·저작권 등 웹 꼬리말
R_REPEAT = "repeat"                   # 같은 글자·단어 비정상 반복
R_CHARS = "char_not_allowed"          # 허용 문자 밖 글자(한자·이모지·기타 기호)
R_LOWKO = "low_korean"                # 한국어 비율 낮음(영어가 주인)
R_NOEND = "no_ending"                 # 문장 끝맺음 없는 조각
R_SHORT = "too_short"                 # 한글이 너무 적음
R_MT = "mt_suspect"                   # 기계번역 의심(옵션으로만 제외)
R_TN_AMBIG = "tn_ambiguous"           # 읽는 법이 여럿인 표기(분수·범위·버전·수식 등)
R_TN_UNK = "tn_unknown_english"       # 사전에 없는 영어 단어
R_TN_BAD = "pron_invalid"             # TN 결과가 한글·공백·기본 문장부호 밖(안전망)
R_TOOLONG = "too_long"                # 30초 넘는 문장을 쉼표로도 못 나눔
R_DUP = "dup"                         # 같은 text 중복(소스 전체)
R_TAIL = "tail_short"                 # 문단 끝 남은 조각이 1.5초 미만이고 붙일 곳 없음
R_JOSA = "josa_start"                 # 조사로 시작하는 조각(앞의 코드·표·수식 줄이 빠져 목적어가 없는 글)

ALL_RULES = (R_TITLE, R_MASK, R_BRACKET, R_URL, R_MARKUP, R_FOOTER, R_REPEAT, R_CHARS, R_LOWKO, R_NOEND, R_SHORT,
             R_MT, R_TN_AMBIG, R_TN_UNK, R_TN_BAD, R_DUP, R_TOOLONG, R_TAIL, R_JOSA)
