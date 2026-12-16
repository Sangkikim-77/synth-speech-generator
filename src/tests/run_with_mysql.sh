#!/usr/bin/env bash
# 일회성 MySQL(mysql:8.0, tmpfs) 컨테이너를 띄우고 dev 이미지 안에서 명령을 실행한 뒤 전부 제거한다.
# 크롤 DB·기존 MySQL 인스턴스에는 접속하지 않는다(전용 docker 네트워크 안에서만 보인다).
#   src/tests/run_with_mysql.sh                                  # 기본: pytest + 커버리지
#   src/tests/run_with_mysql.sh python -m scripts.e2e_smoke      # 임의 명령
# 선택: RUN_DOCKER_ARGS — 명령 컨테이너에 덧붙일 docker run 인자(기본 인자 뒤에 붙어 -w 등을 덮는다).
#   예(make verify): RUN_DOCKER_ARGS="-e HOME=/tmp -e PYTHONPATH=<repo>/src -v <hub>:<hub> -w <repo>"
set -euo pipefail
cd "$(dirname "$0")/../.."
DEV_IMAGE="${DEV_IMAGE:-synth-speech-dev:0.3}"     # 0.3 = 0.2 + node 보안 갱신(v24.22.1). 0.2 = 0.1 + node(화면 JS 시험 test_js_smoke 에 필요)
TAG="ssg-t-$$-$(date +%s)"
NET="$TAG-net"; DBC="$TAG-mysql"; PW="t$(date +%s%N | sha1sum | cut -c1-16)"
cleanup() { docker rm -f "$DBC" >/dev/null 2>&1 || true; docker network rm "$NET" >/dev/null 2>&1 || true; }
trap cleanup EXIT
docker network create "$NET" >/dev/null
docker run -d --rm --name "$DBC" --network "$NET" --tmpfs /var/lib/mysql:rw,size=4g \
  -e MYSQL_ROOT_PASSWORD="$PW" mysql:8.0 --innodb-flush-log-at-trx-commit=2 --skip-log-bin >/dev/null
for i in $(seq 1 90); do
  docker exec "$DBC" mysql -uroot -p"$PW" -e "SELECT 1" >/dev/null 2>&1 && break
  sleep 1
  [ "$i" -eq 90 ] && { echo "mysql 기동 실패"; docker logs --tail 50 "$DBC"; exit 3; }
done
[ $# -eq 0 ] && set -- python -m pytest src/tests -q --cov=src --cov-report=term
docker run --rm --network "$NET" --user "$(id -u):$(id -g)" -v "$PWD:/app" -w /app \
  -e DB_TEST_HOST="$DBC" -e DB_TEST_PORT=3306 -e DB_TEST_USER=root -e DB_TEST_PASSWORD="$PW" \
  ${RUN_DOCKER_ARGS:-} "$DEV_IMAGE" "$@"
