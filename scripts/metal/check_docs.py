"""Fail if the fork's docs rely on evidence that is not committed.

    python3 scripts/metal/check_docs.py

Checks README.md, AGENTS.md and docs/metal/**/*.md:
- no wording that points at unpublished evidence ("private", "not public", ...);
- every relative link and every backticked repository path exists;
- every commit cited as commit `<hash>` resolves in this repository's history.
Exit status 1 lists each problem as file:line.
"""
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BANNED = re.compile(r"\b(private|non-public|not public|unpublished|not published|internal records?|"
                    r"not in this repository|available on request)\b", re.I)
LINK = re.compile(r"\]\(([^)\s]+)\)")
TICKED = re.compile(r"`([^`\s]+)`")
COMMIT = re.compile(r"\bcommits?\s+`([0-9a-f]{7,40})`", re.I)
PATH_ROOTS = ("records/", "docs/", "scripts/", "src/", "include/", "python/")


def documents():
    yield ROOT / "README.md"
    yield ROOT / "AGENTS.md"
    yield from sorted((ROOT / "docs/metal").rglob("*.md"))


def exists(doc, target):
    target = target.split("#", 1)[0]
    if not target:
        return True
    base = doc.parent if not target.startswith(PATH_ROOTS[1:]) else ROOT
    return (base / target).exists() or (ROOT / target).exists()


def commit_resolves(sha):
    return subprocess.run(["git", "-C", str(ROOT), "cat-file", "-e", f"{sha}^{{commit}}"],
                          capture_output=True).returncode == 0


def main():
    problems = []
    for doc in documents():
        if not doc.exists():
            problems.append(f"{doc.relative_to(ROOT)}: missing")
            continue
        fence = False
        for n, line in enumerate(doc.read_text().splitlines(), 1):
            where = f"{doc.relative_to(ROOT)}:{n}"
            if line.lstrip().startswith("```"):
                fence = not fence
            for m in BANNED.finditer(line):
                problems.append(f"{where}: evidence wording '{m.group(0)}'")
            for target in LINK.findall(line):
                if re.match(r"[a-z]+:", target) or target.startswith("#"):
                    continue
                if not exists(doc, target):
                    problems.append(f"{where}: link target does not exist: {target}")
            if not fence:
                for token in TICKED.findall(line):
                    token = token.rstrip(".,:;")
                    if token.startswith(PATH_ROOTS) and not any(c in token for c in "*<>$…"):
                        if not exists(doc, token):
                            problems.append(f"{where}: cited path does not exist: {token}")
            for sha in COMMIT.findall(line):
                if not commit_resolves(sha):
                    problems.append(f"{where}: commit {sha} is not in this repository's history")
    for p in problems:
        print(p)
    print(f"check_docs: {len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
