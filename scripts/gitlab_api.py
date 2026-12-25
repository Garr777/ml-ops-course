from __future__ import annotations

import os
import sys
from pathlib import Path

import httpx

env = os.environ
BASE = env.get("GITLAB_INTERNAL_URL") or env.get("CI_SERVER_URL", "")
PROJECT = f"{BASE}/api/v4/projects/{env.get('CI_PROJECT_ID')}"


def comment(path: str) -> None:
    token = env.get("GITLAB_BOT_TOKEN")
    if not token:
        print("GITLAB_BOT_TOKEN не задан — комментарий пропущен")
        return
    httpx.post(
        f"{PROJECT}/merge_requests/{env['CI_MERGE_REQUEST_IID']}/notes",
        headers={"PRIVATE-TOKEN": token},
        json={"body": Path(path).read_text(encoding="utf-8")},
    ).raise_for_status()


def release(sbom: str) -> None:
    tag, headers = env["CI_COMMIT_TAG"], {"JOB-TOKEN": env["CI_JOB_TOKEN"]}
    package = f"packages/generic/sbom/{tag.removeprefix('v')}/{Path(sbom).name}"
    data = Path(sbom).read_bytes()
    httpx.put(f"{PROJECT}/{package}", headers=headers, content=data, timeout=60).raise_for_status()
    notes = Path(f"docs/releases/{tag}.md").read_text(encoding="utf-8")
    link = f"{env['CI_API_V4_URL']}/projects/{env['CI_PROJECT_ID']}/{package}"
    httpx.post(
        f"{PROJECT}/releases",
        headers=headers,
        json={
            "tag_name": tag,
            "name": tag,
            "description": notes.replace("<реестр>/<репозиторий>", env["CI_REGISTRY_IMAGE"]),
            "assets": {"links": [{"name": "SBOM (SPDX JSON)", "url": link}]},
        },
    ).raise_for_status()


if __name__ == "__main__":
    {"comment": comment, "release": release}[sys.argv[1]](sys.argv[2])
