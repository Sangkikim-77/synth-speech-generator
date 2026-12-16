"""DPM(독파모) 텍스트 정제 패키지 — 문서 → 문장 → 읽는 말(TN) → 길이 묶음 (scripts.clean_dpm_text 가 쓴다).

순수 함수 모듈(segment·filters·numbers·translit·tn·bundle·jsonstream·config)은 pyarrow 없이 dev 이미지에서 시험된다.
pyarrow 가 필요한 입력 읽기는 arrow_io 한 곳에만 둔다.
"""
