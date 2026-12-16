'docker-compose.yml'

from __future__ import annotations

import json
import shutil
import subprocess

import pytest
import yaml

from tests.conftest import PROJECT

COMPOSE = PROJECT / "docker-compose.yml"
APP_SERVICES = ("planner", "tools", "monitor")          # .env 의 비밀을 받으면 안 되는 서비스(DB 서비스 자신은 제외)
SECRETS = {                                               # 가짜 값 — 값 자체가 어디에도 실리면 안 된다
    "DB_PASSWORD": "FAKE-app-pw-1",
    "DB_ROOT_PASSWORD": "FAKE-root-pw-2",
    "DB_TEST_PASSWORD": "FAKE-test-pw-3",
    "DB_RO_PASSWORD": "FAKE-ro-pw-4",
    "TEAMS_WEBHOOK_URL": "https://FAKE-hook.invalid/5",
}
FAKE_ENV = "".join(f"{k}={v}\n" for k, v in SECRETS.items()) + "DB_HOST=fake-host\nDB_PORT=3307\nCONTAINER_UID=1000\nCONTAINER_GID=1000\n"


@pytest.fixture
def compose_dir(tmp_path):
    """docker-compose.yml 사본 + 가짜 .env 만 있는 폴더(실제 .env 는 읽지 않는다)."""
    shutil.copy(COMPOSE, tmp_path / "docker-compose.yml")
    (tmp_path / ".env").write_text(FAKE_ENV, encoding="utf-8")
    return tmp_path


def _resolved_env(service: dict, env_dir) -> dict[str, str]:
    """서비스 컨테이너 환경 = env_file(가짜 .env 로 풀어서) + environment. compose 가 하는 일의 정적 근사."""
    env: dict[str, str] = {}
    ef = service.get("env_file") or []
    for f in [ef] if isinstance(ef, str) else ef:
        for ln in (env_dir / (f if isinstance(f, str) else f["path"])).read_text(encoding="utf-8").splitlines():
            if "=" in ln and not ln.lstrip().startswith("#"):
                k, _, v = ln.partition("=")
                env[k.strip()] = v.strip()
    environment = service.get("environment") or {}
    if isinstance(environment, list):
        environment = dict(e.partition("=")[::2] for e in environment)
    env.update({k: str(v) for k, v in environment.items()})
    return env


def _assert_no_secret(env: dict[str, str], where: str) -> None:
    leaked_keys = sorted(set(env) & set(SECRETS))
    leaked_vals = sorted(k for k, v in env.items() if v in SECRETS.values())
    assert not leaked_keys and not leaked_vals, f"{where}: 비밀 키 {leaked_keys or leaked_vals} 가 컨테이너 환경에 실린다(env_file 금지)"


def test_app_services_get_no_env_file_and_no_secret_static(compose_dir):
    """planner·tools·monitor 에 env_file 이 없고, 풀어 본 환경에 .env 의 비밀 키·값이 없다. (x-app 앵커를 상속하는 서비스도 포함)"""
    doc = yaml.safe_load((compose_dir / "docker-compose.yml").read_text(encoding="utf-8"))
    assert set(APP_SERVICES) <= set(doc["services"])
    for name in APP_SERVICES:
        svc = doc["services"][name]
        assert "env_file" not in svc, f"{name}: env_file 금지 — .env 전체가 docker inspect 에 노출된다"
        _assert_no_secret(_resolved_env(svc, compose_dir), name)
    assert "env_file" not in doc.get("x-app", {})


def test_planner_gets_node_name_from_host_env(compose_dir):
    """planner 컨테이너의 hostname 은 컨테이너 ID 라 모니터에 노드가 ID 로 나온다 — 호스트 이름을 NODE_NAME 으로 받는다(비밀 아님)."""
    doc = yaml.safe_load((compose_dir / "docker-compose.yml").read_text(encoding="utf-8"))
    env = _resolved_env(doc["services"]["planner"], compose_dir)
    assert env["NODE_NAME"] == "${NODE_NAME:-}"          # 호스트 환경에서 보간 — make planner 가 hostname -s 를 채운다
    assert "NODE_NAME=$$(hostname -s)" in (PROJECT / "Makefile").read_text(encoding="utf-8")


def test_resolver_catches_env_file(compose_dir):
    """대조군: env_file 이 있었다면 위 검사가 실제로 잡는다(검사가 무조건 통과하는 것이 아님)."""
    svc = {"env_file": ".env", "environment": {"A": "b"}}
    with pytest.raises(AssertionError, match="DB_ROOT_PASSWORD|비밀"):
        _assert_no_secret(_resolved_env(svc, compose_dir), "control")


@pytest.mark.skipif(shutil.which("docker") is None, reason="도커 CLI 없음(개발 컨테이너) — 호스트에서 실행")
def test_docker_compose_config_has_no_secret_in_app_environment(compose_dir):
    """실제 `docker compose config` 해석 결과에서 앱 서비스 environment 에 비밀 키·값이 없다(가짜 .env, 모든 프로필)."""
    p = subprocess.run(
        ["docker", "compose", "--project-directory", str(compose_dir), "-f", str(compose_dir / "docker-compose.yml"),
         "--profile", "*", "config", "--format", "json"], capture_output=True, text=True, timeout=60)
    if p.returncode != 0 and "compose" in p.stderr and "not a docker command" in p.stderr:
        pytest.skip("docker compose 플러그인 없음")
    assert p.returncode == 0, p.stderr
    services = json.loads(p.stdout)["services"]
    for name in APP_SERVICES:
        _assert_no_secret(services[name].get("environment") or {}, name)
