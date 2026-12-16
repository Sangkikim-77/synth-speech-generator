# 화자 선별(R8) 실행·테스트 이미지 — CPU 전용(GPU 불필요·사용 금지).
#   docker build -f docker/speaker_select/Dockerfile -t synth-speaker-select:0.1 .
# 소스는 굽지 않고 런타임 마운트(-v $PWD:/app). 모델 가중치는 빌드 시 받아 sha256 을 검사한다(재현성).
#   - DNSMOS P.835 sig_bak_ovr.onnx  : microsoft/DNS-Challenge @591184a (MIT)
#   - Silero VAD v5.1.2 onnx         : snakers4/silero-vad (MIT)
#   - 성별 분류 ECAPA (VoxCeleb2 파인튜닝, 98.7% vox1) : JaesungHuh/voice-gender-classifier @db12221 (MIT)
# 화자 임베딩(wespeaker ONNX)은 /data/models/hf_cache 를 읽기 전용 마운트해 쓴다(sha256 은 run_meta 에 기록).
FROM python:3.11-slim@sha256:9534e5a8e315485d4061ed659af0fd78a284c015f9b73661b41d6bab25604534

RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
        torch==2.5.1+cpu torchaudio==2.5.1+cpu
COPY docker/speaker_select/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt && rm /tmp/requirements.txt

ADD --checksum=sha256:269fbebdb513aa23cddfbb593542ecc540284a91849ac50516870e1ac78f6edd \
    https://github.com/microsoft/DNS-Challenge/raw/591184a9fcb2cbdec02520fed81a32bbbf9d73ff/DNSMOS/DNSMOS/sig_bak_ovr.onnx \
    /opt/models/dnsmos/sig_bak_ovr.onnx
ADD --checksum=sha256:2623a2953f6ff3d2c1e61740c6cdb7168133479b267dfef114a4a3cc5bdd788f \
    https://github.com/snakers4/silero-vad/raw/v5.1.2/src/silero_vad/data/silero_vad.onnx \
    /opt/models/silero/silero_vad.onnx
ADD --checksum=sha256:2d8e0be1fdf159d60d5087416e6f6277c5e30ce9e33a61c767a9a409e6c503c5 \
    https://huggingface.co/JaesungHuh/voice-gender-classifier/resolve/db1222153bd60337e900be22add7af180452adc0/model.safetensors \
    /opt/models/gender/model.safetensors
RUN chmod -R a+rX /opt/models

ENV PYTHONPATH=/app/src \
    PYTHONDONTWRITEBYTECODE=1 \
    HOME=/tmp \
    OMP_NUM_THREADS=1
WORKDIR /app
CMD ["sh", "-c", "python -m pytest src/tests/test_speaker_select_*.py -q"]
