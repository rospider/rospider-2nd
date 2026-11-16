#!/usr/bin/env python3
"""Fetch the repositories listed in a vcstool .repos file and pin each to its commit.

  python3 tools/fetch_deps.py deps.repos third_party

Standard library only, so it runs on the host. It uses the host git, which means
private repositories go through the user's own git login. Repositories that are
already at the pinned commit are left alone. A checkout with local changes is never
touched, and the script reports it instead.
"""
import os
import subprocess
import sys


def parse_repos(path):
    """Parse the subset of the .repos YAML format that vcstool writes."""
    repos, current, in_repos = {}, None, False
    for raw in open(path, encoding="utf-8"):
        line = raw.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip())
        text = line.strip()
        if indent == 0:
            in_repos = text == "repositories:"
        elif in_repos and indent == 2 and text.endswith(":"):
            current = text[:-1]
            repos[current] = {}
        elif in_repos and indent >= 4 and current and ":" in text:
            key, value = text.split(":", 1)
            repos[current][key.strip()] = value.strip()
    for name, spec in repos.items():
        for key in ("type", "url", "version"):
            if key not in spec:
                sys.exit(f"{path}: {name} has no {key}")
        if spec["type"] != "git":
            sys.exit(f"{path}: {name} type {spec['type']} is not supported")
    return repos


def git(*args, cwd=None, check=True):
    return subprocess.run(["git", *args], cwd=cwd, check=check, text=True,
                          capture_output=True)


def fetch(name, spec, dest):
    path = os.path.join(dest, name)
    if not os.path.isdir(os.path.join(path, ".git")):
        print(f"[clone] {name}")
        r = git("clone", "--quiet", "--no-checkout", spec["url"], path, check=False)
        if r.returncode != 0:
            print(f"[FAIL]  {name}: {r.stderr.strip()}")
            return False
    if git("status", "--porcelain", cwd=path).stdout.strip():
        print(f"[skip]  {name}: has local changes, left as is")
        return False
    head = git("rev-parse", "HEAD", cwd=path, check=False).stdout.strip()
    if head == spec["version"]:
        print(f"[ok]    {name} {head[:7]}")
        return True
    if git("cat-file", "-e", spec["version"] + "^{commit}", cwd=path, check=False).returncode != 0:
        r = git("fetch", "--quiet", "origin", cwd=path, check=False)
        if r.returncode != 0:
            print(f"[FAIL]  {name}: {r.stderr.strip()}")
            return False
    r = git("-c", "advice.detachedHead=false", "checkout", "--quiet", spec["version"],
            cwd=path, check=False)
    if r.returncode != 0:
        print(f"[FAIL]  {name}: {r.stderr.strip()}")
        return False
    print(f"[pin]   {name} {spec['version'][:7]}")
    return True


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    repos = parse_repos(sys.argv[1])
    os.makedirs(sys.argv[2], exist_ok=True)
    results = [fetch(n, s, sys.argv[2]) for n, s in repos.items()]
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
