from __future__ import annotations

import argparse
import subprocess
from datetime import date, timedelta

import httpx

COMPOSE = ["docker", "compose", "-f", "gitlab/docker-compose.yml", "exec", "-T"]
URL = "http://localhost:8929"
INTERNAL = "http://gitlab-local:8929"


def root_token() -> str:
    ruby = (
        "t = User.find_by_username('root').personal_access_tokens.create!("
        "scopes: ['api', 'create_runner', 'write_repository'], name: 'setup', "
        "expires_at: 1.day.from_now); puts t.token"
    )
    out = subprocess.run(
        [*COMPOSE, "gitlab", "gitlab-rails", "runner", ruby],
        check=True,
        capture_output=True,
        text=True,
    )
    return out.stdout.strip().splitlines()[-1]


def main() -> None:
    parser = argparse.ArgumentParser(description="Настроить локальный GitLab под проект")
    parser.add_argument("--project", default="churn-mlops")
    parser.add_argument("--protect", action="store_true", help="защитить main после первого push")
    args = parser.parse_args()

    headers = {"PRIVATE-TOKEN": root_token()}
    api = httpx.Client(base_url=f"{URL}/api/v4", headers=headers, timeout=60)

    def call(method: str, path: str, **kwargs):
        response = api.request(method, path, **kwargs)
        response.raise_for_status()
        return response.json() if response.content else None

    if args.protect:
        branches = f"/projects/root%2F{args.project}/protected_branches"
        api.delete(f"{branches}/main")
        call(
            "POST",
            branches,
            json={"name": "main", "push_access_level": 0, "merge_access_level": 40},
        )
        print("main защищён: изменения только через merge request")
        return

    project = call(
        "POST",
        "/projects",
        json={
            "name": args.project,
            "visibility": "private",
            "only_allow_merge_if_pipeline_succeeds": True,
            "auto_devops_enabled": False,
            "remove_source_branch_after_merge": True,
        },
    )
    pid = project["id"]
    expires = (date.today() + timedelta(days=90)).isoformat()
    bot = call(
        "POST",
        f"/projects/{pid}/access_tokens",
        json={"name": "ci-bot", "scopes": ["api"], "access_level": 20, "expires_at": expires},
    )
    call(
        "POST",
        f"/projects/{pid}/variables",
        json={"key": "GITLAB_BOT_TOKEN", "value": bot["token"], "masked": True},
    )
    runner = call(
        "POST",
        "/user/runners",
        json={"runner_type": "project_type", "project_id": pid, "run_untagged": True},
    )
    subprocess.run(
        [
            *COMPOSE,
            "runner",
            "gitlab-runner",
            "register",
            "--non-interactive",
            f"--url={INTERNAL}",
            f"--clone-url={INTERNAL}",
            f"--token={runner['token']}",
            "--executor=docker",
            "--docker-image=python:3.11",
            "--docker-network-mode=gitlab-local-ci",
            "--docker-volumes=/var/run/docker.sock:/var/run/docker.sock",
            "--docker-volumes=/cache",
            "--docker-pull-policy=if-not-present",
            f"--env=GITLAB_INTERNAL_URL={INTERNAL}",
        ],
        check=True,
    )
    subprocess.run(
        [*COMPOSE, "runner", "sed", "-i", "s/^concurrent.*/concurrent = 2/"]
        + ["/etc/gitlab-runner/config.toml"],
        check=True,
    )
    print(f"проект: {project['web_url']}")


if __name__ == "__main__":
    main()
