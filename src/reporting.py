"""Standardized terminal completion banners and output-file reporting."""

from pathlib import Path
from typing import Iterable, Optional, Sequence


def _format_size(num_bytes: int) -> str:
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes / (1024 * 1024):.2f} MB"


def print_completion_report(
    task_name: str,
    saved_files: Sequence[Path],
    notes: Optional[Iterable[str]] = None,
) -> None:
    """Print a clear completion status banner listing every generated output and its location."""
    print("\n" + "=" * 76)
    print(f"[SUCCESS] {task_name} — COMPLETED SUCCESSFULLY")
    print("=" * 76)

    if saved_files:
        unique_dirs = sorted({p.resolve().parent for p in saved_files})
        if len(unique_dirs) == 1:
            print(f"Output directory: {unique_dirs[0]}")
        else:
            print("Output directories:")
            for d in unique_dirs:
                print(f"  - {d}")

        print(f"\nGenerated outputs ({len(saved_files)} file(s)):")
        for path in saved_files:
            resolved = path.resolve()
            size_str = _format_size(resolved.stat().st_size) if resolved.exists() else "missing"
            print(f"  - {resolved}  ({size_str})")
    else:
        print("No output files were written.")

    if notes:
        print("\nNotes:")
        for line in notes:
            print(f"  * {line}")

    print("=" * 76 + "\n")
