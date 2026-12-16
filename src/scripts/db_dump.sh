#!/bin/bash
# 생산 DB 일일 덤프 → 공유 저장소. 읽기 전용 계정(.env 의 DB_RO_*)으로 mysqldump 한다(--single-transaction: 쓰기를 막지 않는다).
#
#   bash src/scripts/db_dump.sh [--env .env] [--out-dir /data/synth_speech/_db_dump] [--keep-days 14]
#   make db-dump                                     # 같은 것
# cron 예 (도커와 DB 네트워크가 되는 아무 CPU 서버 — 매일 03:30):
#   30 3 * * * cd <프로젝트> && bash src/scripts/db_dump.sh >> output/db_dump.log 2>&1
#
# 원자성: <이름>.tmp.<pid> 로 쓰고 gzip -t 로 검증한 뒤에만 최종 이름으로 옮긴다 — 도중에 죽어도 불완전한 덤프가 최신처럼 남지 않는다.
# 보존: --keep-days 보다 오래된 synth_speech-*.sql.gz 만 지운다(다른 파일은 건드리지 않는다).
# BLOB(참조 음성)은 --hex-blob 으로 덤프한다(복구 시 바이트 그대로). 바이너리 로그가 없어(log_bin=OFF) 이 덤프가 유일한 복구 수단이다 —
# 복구는 하루치 이내 손실을 감수한다. utterances 가 수억 행으로 커지면 덤프 시간·크기가 급증하므로 그때 물리 백업으로 바꾸는 것을 재검토한다.
# 비밀번호는 argv 가 아니라 환경변수(MYSQL_PWD)로만 도커에 넘긴다. 계정에 SELECT 외 권한이 없어도 되게 --no-tablespaces 를 쓴다.
set -euo pipefail

ENV_FILE=".env"; OUT_DIR="/data/synth_speech/_db_dump"; KEEP_DAYS=14; IMAGE="${MYSQL_IMAGE:-mysql:8.0.45}"
while [ $# -gt 0 ]; do
  case "$1" in
    --env) ENV_FILE="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --keep-days) KEEP_DAYS="$2"; shift 2 ;;
    *) echo "사용법: $0 [--env FILE] [--out-dir DIR] [--keep-days N]" >&2; exit 1 ;;
  esac
done
case "$KEEP_DAYS" in ''|*[!0-9]*) echo "--keep-days 는 0 이상의 정수" >&2; exit 1 ;; esac

get() { grep -m1 "^$1=" "$ENV_FILE" | cut -d= -f2- | sed -e 's/^"//' -e 's/"$//' -e "s/^'//" -e "s/'\$//"; }
[ -r "$ENV_FILE" ] || { echo "env 파일을 읽을 수 없다: $ENV_FILE" >&2; exit 2; }
for k in DB_RO_HOST DB_RO_PORT DB_RO_USER DB_RO_PASSWORD DB_RO_NAME; do
  [ -n "$(get "$k")" ] || { echo "$ENV_FILE 에 $k 가 비어 있다" >&2; exit 2; }
done

mkdir -p "$OUT_DIR"
final="$OUT_DIR/synth_speech-$(date +%F).sql.gz"; tmp="$final.tmp.$$"
trap 'rm -f "$tmp"' EXIT
MYSQL_PWD="$(get DB_RO_PASSWORD)" docker run --rm -e MYSQL_PWD "$IMAGE" mysqldump \
  -h"$(get DB_RO_HOST)" -P"$(get DB_RO_PORT)" -u"$(get DB_RO_USER)" \
  --single-transaction --no-tablespaces --hex-blob --set-gtid-purged=OFF "$(get DB_RO_NAME)" | gzip > "$tmp"
# 검증: gzip 이 온전하고, 압축을 푼 내용이 비어 있지 않으며, 끝이 `-- Dump completed`(mysqldump 가 끝까지 썼다는 표시)여야 한다.
gzip -t "$tmp" 2>/dev/null && [ "$(gzip -dc "$tmp" | wc -c)" -gt 0 ] && [ "$(gzip -dc "$tmp" | tail -n 1 | cut -c1-17)" = "-- Dump completed" ] \
  || { echo "덤프 검증 실패(gzip 손상·내용 없음·'-- Dump completed' 로 끝나지 않음)" >&2; exit 3; }
mv "$tmp" "$final"
find "$OUT_DIR" -maxdepth 1 -name 'synth_speech-*.sql.gz' -mtime +"$KEEP_DAYS" -delete
echo "덤프 완료 $final $(stat -c %s "$final") bytes"
