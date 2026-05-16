"""PROTECTED_FILES enforcement via git checkout.

If the evolver edits a file outside the EVOLVABLE set (e.g. the eval
script itself, scoring code), this module reverts it. Without this, an
"creative" evolver could trivially make the eval pass by editing the
grader.

Requires the working tree to be a git repo. If it's not, enforcement
silently no-ops (the user can opt out of git altogether by not setting
protected_files).
"""
from __future__ import annotations

import subprocess
from pathlib import Path


def enforce_protected(
    protected_files: set[str],
    cwd: Path,
) -> list[str]:
    """Revert any protected file the evolver touched.

    Args:
        protected_files: Set of file paths (relative to cwd, posix style)
            that must not be modified.
        cwd: Git working tree root.

    Returns:
        List of files that were reverted (empty if none).
    """
    if not protected_files:
        return []
    try:
        diff = subprocess.run(
            ["git", "diff", "--name-only"],
            capture_output=True, text=True, cwd=cwd, timeout=10,
        )
    except (subprocess.SubprocessError, FileNotFoundError):
        return []

    if diff.returncode != 0:
        return []

    changed = diff.stdout.strip().splitlines()
    illegal = [f for f in changed if f in protected_files]
    if illegal:
        subprocess.run(
            ["git", "checkout", "--"] + illegal,
            capture_output=True, cwd=cwd, timeout=10, check=False,
        )
    return illegal
