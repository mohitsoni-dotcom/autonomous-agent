"""
File system tools for reading, writing, listing, and managing workspace files.
All operations are scoped to the agent's workspace directory.
"""

import os
import json
import csv
import io
from pathlib import Path
from langchain_core.tools import tool
from config.settings import settings


def _workspace_path(filename: str) -> Path:
    """Resolve a filename relative to the workspace, preventing path traversal."""
    workspace = Path(settings.WORKSPACE_DIR).resolve()
    workspace.mkdir(parents=True, exist_ok=True)
    target = (workspace / filename).resolve()
    if not str(target).startswith(str(workspace)):
        raise ValueError(f"Path traversal detected: {filename}")
    return target


@tool
def read_file(filename: str) -> str:
    """
    Read the contents of a file from the workspace.

    Args:
        filename: Name or relative path of the file within the workspace.

    Returns:
        File contents as a string, or an error message.
    """
    try:
        path = _workspace_path(filename)
        if not path.exists():
            return f"[ERROR] File not found: {filename}"
        return path.read_text(encoding="utf-8")
    except Exception as e:
        return f"[ERROR] Could not read file: {e}"


@tool
def write_file(filename: str, content: str) -> str:
    """
    Write content to a file in the workspace (creates or overwrites).

    Args:
        filename: Name or relative path of the file within the workspace.
        content: Text content to write.

    Returns:
        Success message or error.
    """
    try:
        path = _workspace_path(filename)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Truncate extremely large content to avoid context overflow
        if len(content) > 8000:
            content = content[:8000] + "\n...[truncated for context limit]"
        path.write_text(content, encoding="utf-8")
        return f"[OK] Written {len(content)} characters to {filename}"
    except Exception as e:
        return f"[ERROR] Could not write file: {e}"


@tool
def append_file(filename: str, content: str) -> str:
    """
    Append content to an existing file (or create it if it doesn't exist).

    Args:
        filename: Name or relative path of the file within the workspace.
        content: Text content to append.

    Returns:
        Success message or error.
    """
    try:
        path = _workspace_path(filename)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(content)
        return f"[OK] Appended {len(content)} characters to {filename}"
    except Exception as e:
        return f"[ERROR] Could not append to file: {e}"


@tool
def list_files(subdirectory: str = "") -> str:
    """
    List files and directories in the workspace (or a subdirectory).

    Args:
        subdirectory: Optional subdirectory within the workspace to list.

    Returns:
        Formatted directory listing.
    """
    try:
        if subdirectory:
            path = _workspace_path(subdirectory)
        else:
            path = Path(settings.WORKSPACE_DIR).resolve()
            path.mkdir(parents=True, exist_ok=True)

        if not path.exists():
            return f"[ERROR] Directory not found: {subdirectory}"

        entries = []
        for item in sorted(path.iterdir()):
            kind = "DIR " if item.is_dir() else "FILE"
            size = f"({item.stat().st_size:,} bytes)" if item.is_file() else ""
            entries.append(f"  {kind}  {item.name}  {size}")

        return "\n".join(entries) if entries else "(empty directory)"
    except Exception as e:
        return f"[ERROR] Could not list directory: {e}"


@tool
def delete_file(filename: str) -> str:
    """
    Delete a file from the workspace.

    Args:
        filename: Name or relative path of the file to delete.

    Returns:
        Success message or error.
    """
    try:
        path = _workspace_path(filename)
        if not path.exists():
            return f"[ERROR] File not found: {filename}"
        path.unlink()
        return f"[OK] Deleted {filename}"
    except Exception as e:
        return f"[ERROR] Could not delete file: {e}"
