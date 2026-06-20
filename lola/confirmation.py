"""User confirmation helpers for safety-sensitive actions."""

from __future__ import annotations

import subprocess
from collections.abc import Sequence


def native_macos_confirmation(prompt: str) -> bool:
    """Ask for confirmation using a blocking native macOS dialog."""

    script = (
        "display dialog "
        f"{_applescript_string(prompt)} "
        'buttons {"Cancel", "Send"} '
        'default button "Send" '
        'cancel button "Cancel" '
        'with title "Lola" '
        "with icon caution"
    )
    result = _run(["osascript", "-e", script])
    return result.returncode == 0 and "button returned:Send" in result.stdout


def _run(argv: Sequence[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        list(argv),
        capture_output=True,
        check=False,
        text=True,
    )


def _applescript_string(value: str) -> str:
    escaped = (
        value.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\r\n", "\n")
        .replace("\r", "\n")
        .replace("\n", "\\n")
    )
    return f'"{escaped}"'
