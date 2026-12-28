#!/usr/bin/env python3
"""Update the dynamic Contributors section in README.md from GitHub PRs & Issues."""
from __future__ import annotations

import json
import os
import re
import sys
import urllib.request

REPO = os.environ.get("GITHUB_REPOSITORY", "oktin-labs/oktin")
TOKEN = os.environ.get("GITHUB_TOKEN", "")
README_PATH = os.environ.get("README_PATH", "README.md")
MAX_CONTRIBUTORS = 20
COLS_PER_ROW = 7

START_MARKER = "<!-- CONTRIBUTORS:START -->"
END_MARKER = "<!-- CONTRIBUTORS:END -->"


def api_get_all(endpoint: str) -> list[dict]:
    items: list[dict] = []
    page = 1
    while page <= 10:
        url = f"https://api.github.com/{endpoint}&per_page=100&page={page}"
        req = urllib.request.Request(url)
        req.add_header("Accept", "application/vnd.github+json")
        req.add_header("User-Agent", "oktin-contributors-bot")
        if TOKEN:
            req.add_header("Authorization", f"Bearer {TOKEN}")
        with urllib.request.urlopen(req, timeout=20) as resp:
            batch = json.loads(resp.read().decode("utf-8"))
        if not batch:
            break
        items.extend(batch)
        if len(batch) < 100:
            break
        page += 1
    return items


def render_table(ranked: list[tuple[str, int, str, set[str]]]) -> str:
    lines = ["<table>"]
    for i in range(0, len(ranked), COLS_PER_ROW):
        chunk = ranked[i : i + COLS_PER_ROW]
        lines.append("  <tr>")
        for login, _score, avatar_url, roles in chunk:
            role_label = " · ".join(sorted(roles))
            lines.append(
                f'    <td align="center" width="110">'
                f'<a href="https://github.com/{login}">'
                f'<img src="{avatar_url}&s=64" width="64" height="64" alt="@{login}" /><br />'
                f'<sub><b>@{login}</b></sub></a><br />'
                f'<sub>{role_label}</sub></td>'
            )
        lines.append("  </tr>")
    lines.append("</table>")
    return "\n".join(lines)


def main() -> int:
    pulls = api_get_all(f"repos/{REPO}/pulls?state=all")
    issues = api_get_all(f"repos/{REPO}/issues?state=all")

    scores: dict[str, int] = {}
    avatars: dict[str, str] = {}
    roles: dict[str, set[str]] = {}

    def record(user: dict | None, kind: str, weight: int) -> None:
        if not user:
            return
        login = user.get("login") or ""
        if not login or login.endswith("[bot]") or login.lower() == "dependabot":
            return
        scores[login] = scores.get(login, 0) + weight
        if user.get("avatar_url"):
            avatars[login] = user["avatar_url"].split("?")[0] + "?v=4"
        roles.setdefault(login, set()).add(kind)

    for pr in pulls:
        weight = 3 if pr.get("merged_at") else 1
        record(pr.get("user"), "PR", weight)

    for issue in issues:
        if "pull_request" in issue:
            continue
        record(issue.get("user"), "Issue", 1)

    ranked = sorted(
        [(login, sc, avatars[login], roles[login]) for login, sc in scores.items()],
        key=lambda row: (-row[1], row[0].lower()),
    )[:MAX_CONTRIBUTORS]

    if not ranked:
        print("No contributors found; leaving README unchanged.", file=sys.stderr)
        return 0

    block = f"{START_MARKER}\n{render_table(ranked)}\n{END_MARKER}"
    with open(README_PATH, "r", encoding="utf-8") as f:
        content = f.read()

    pattern = re.compile(
        re.escape(START_MARKER) + r".*?" + re.escape(END_MARKER),
        re.DOTALL,
    )
    if not pattern.search(content):
        print(f"Markers {START_MARKER} / {END_MARKER} not found in {README_PATH}.", file=sys.stderr)
        return 1

    updated = pattern.sub(block, content, count=1)
    if updated == content:
        print("README contributors section already up to date.")
        return 0

    with open(README_PATH, "w", encoding="utf-8") as f:
        f.write(updated)
    print(f"Updated {README_PATH} with {len(ranked)} contributors.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
