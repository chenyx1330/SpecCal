from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Iterable, Optional

from ..errors import PipelineExecutionError
from .io import ensure_dir


def _render_command(cmd: Iterable[str]) -> str:
    return subprocess.list2cmdline(list(cmd))


def run_command(
    cmd: list[str],
    cwd: Path,
    log_path: Path,
    env: Optional[dict[str, str]] = None,
) -> subprocess.CompletedProcess[str]:
    ensure_dir(log_path.parent)
    completed = subprocess.run(
        cmd,
        cwd=str(cwd),
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )

    log_lines = [
        f"$ {_render_command(cmd)}",
        f"[cwd] {cwd}",
        f"[returncode] {completed.returncode}",
        "",
        "=== STDOUT ===",
        completed.stdout or "",
        "",
        "=== STDERR ===",
        completed.stderr or "",
        "",
    ]
    log_path.write_text("\n".join(log_lines), encoding="utf-8")

    if completed.returncode != 0:
        raise PipelineExecutionError(
            f"Command failed ({completed.returncode}): {_render_command(cmd)}\n"
            f"See log: {log_path}"
        )
    return completed
