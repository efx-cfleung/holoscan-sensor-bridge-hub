# SPDX-FileCopyrightText: Copyright (c) 2013-2026 Efinix Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

#!/usr/bin/env python3
"""Regenerate Ti375N1156_HSB (interface + IP). Synth / P&R / program in the Efinity GUI.

Prerequisites:
  source <EFINITY_HOME>/bin/setup.sh
  Close the Efinity GUI before regenerating the project and IP.

An existing project is copied to a uniquely named sibling before generation;
the backup is retained even after success. On failure, including interruption,
the failed project is moved into a uniquely named sibling and the backup is
copied back. Paths are reported for manual recovery if restoration fails.
Project symlinks and hard-linked files are rejected before copying. A lock
directory prevents overlapping full_flow runs, but does not stop other writers.
Keep the project unchanged during the run, including while it is being copied.
"""

from __future__ import annotations

import os
import shutil
import stat
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent / "Ti375N1156_HSB"
PROJECT_XML = PROJECT_DIR / "N1156_HSB.xml"
BUILD_INTERFACE = SCRIPT_DIR / "build_interface.py"
IP_GEN = SCRIPT_DIR / "ip_gen.py"


def require_env() -> None:
    missing = [
        name for name in ("EFINITY_HOME", "EFXPT_HOME", "EFXIPM_HOME") if not os.environ.get(name)
    ]
    if missing:
        raise SystemExit(
            "Missing environment variable(s): "
            + ", ".join(missing)
            + ". Source <EFINITY_HOME>/bin/setup.sh first."
        )


def run(cmd: list[str], *, cwd: Path) -> None:
    print(f"\n==> {' '.join(cmd)}  (cwd={cwd})")
    try:
        subprocess.run(cmd, cwd=cwd, check=True)
    except subprocess.CalledProcessError as exc:
        raise SystemExit(
            f"Command failed with exit code {exc.returncode}: {' '.join(cmd)}"
        ) from None


@contextmanager
def project_lock():
    """Prevent overlapping runs on Linux and Windows."""
    lock_path = PROJECT_DIR.with_name(f".{PROJECT_DIR.name}.full_flow.lock")
    try:
        lock_path.mkdir()
    except FileExistsError:
        raise SystemExit(
            f"Project lock exists: {lock_path}. If no full_flow run is active, remove it."
        ) from None
    try:
        yield
    finally:
        try:
            lock_path.rmdir()
        except OSError as exc:
            print(f"Could not remove project lock {lock_path}: {exc}", file=sys.stderr)


def check_project_tree(root: Path) -> None:
    """Reject links and special files that cannot be safely snapshotted."""

    def check(path: Path) -> bool:
        info = path.lstat()
        if stat.S_ISLNK(info.st_mode):
            raise RuntimeError(f"Symlink in project tree: {path}")
        if stat.S_ISDIR(info.st_mode):
            return True
        if not stat.S_ISREG(info.st_mode):
            raise RuntimeError(f"Unsupported special file in project tree: {path}")
        if info.st_nlink > 1:
            raise RuntimeError(f"Hard-linked file in project tree: {path}")
        return False

    if not check(root):
        raise RuntimeError(f"Project root is not a directory: {root}")

    def raise_walk_error(error: OSError) -> None:
        raise error

    for directory, dirs, files in os.walk(root, followlinks=False, onerror=raise_walk_error):
        for name in dirs + files:
            check(Path(directory) / name)


def snapshot_project() -> Path | None:
    if not os.path.lexists(PROJECT_DIR):
        return None
    check_project_tree(PROJECT_DIR)
    backup = Path(tempfile.mkdtemp(prefix=f"{PROJECT_DIR.name}.backup-", dir=PROJECT_DIR.parent))
    try:
        # Preserve links rather than following them if one appears during copying.
        shutil.copytree(PROJECT_DIR, backup, dirs_exist_ok=True, symlinks=True)
        check_project_tree(backup)
    except BaseException:
        print(f"Snapshot failed; generation not started. Partial backup: {backup}", file=sys.stderr)
        raise
    print(f"Project backup: {backup}", flush=True)
    return backup


def restore_project(backup: Path | None) -> None:
    failed_output = None
    try:
        if os.path.lexists(PROJECT_DIR):
            failed_dir = Path(
                tempfile.mkdtemp(prefix=f"{PROJECT_DIR.name}.failed-", dir=PROJECT_DIR.parent)
            )
            failed_output = failed_dir / PROJECT_DIR.name
            print(f"Saving failed output to: {failed_output}", file=sys.stderr, flush=True)
            PROJECT_DIR.rename(failed_output)
        if backup is not None:
            check_project_tree(backup)
            shutil.copytree(backup, PROJECT_DIR, symlinks=True)
            print(f"Restored project from: {backup}", file=sys.stderr, flush=True)
    except BaseException as exc:
        print(
            f"Project recovery failed: {exc}\n"
            f"Project path (possibly partial): {PROJECT_DIR}\n"
            f"Backup: {backup if backup is not None else 'none (project did not exist)'}\n"
            f"Failed output destination: {failed_output if failed_output is not None else 'none'}",
            file=sys.stderr,
            flush=True,
        )
        raise


def main() -> None:
    require_env()
    with project_lock():
        backup = snapshot_project()
        try:
            run([sys.executable, str(BUILD_INTERFACE)], cwd=SCRIPT_DIR)
            run([sys.executable, str(IP_GEN)], cwd=SCRIPT_DIR)
            if not PROJECT_XML.is_file():
                raise SystemExit(f"Expected project file missing after build: {PROJECT_XML}")
            print(f"\nDone. Open {PROJECT_XML} in Efinity for synth / P&R / program.")
        except BaseException:
            try:
                restore_project(backup)
            except BaseException:
                # Recovery already reported all paths; preserve the original failure.
                pass
            raise


if __name__ == "__main__":
    main()
