#!/usr/bin/env python3
"""
restore_answers.py
==================
Restore all `answers/` directories from their .tar.gz archives.

Usage
-----
    # Preview what would be restored (no changes made)
    python restore_answers.py --dry-run

    # Restore all archives
    python restore_answers.py

    # Restore and delete archives after extraction
    python restore_answers.py --delete-archives
"""

import argparse
import sys
import tarfile
from pathlib import Path


def find_archives(root: Path):
    return sorted(root.rglob("answers_archive.tar.gz"))


def restore(root: Path, delete_archives: bool, dry_run: bool):
    archives = find_archives(root)
    if not archives:
        print("No answers_archive.tar.gz files found.")
        return

    for archive_path in archives:
        parent = archive_path.parent
        answers_dir = parent / "answers"
        rel = archive_path.relative_to(root)

        if answers_dir.exists() and any(answers_dir.rglob("*.jsonl")):
            print(f"[SKIP]    {rel}  (answers/ already has JSONL files)")
            continue

        print(f"[RESTORE] {rel}", end="", flush=True)

        if dry_run:
            print(f"\n          → would extract to {answers_dir}")
            continue

        with tarfile.open(archive_path, "r:gz") as tar:
            tar.extractall(path=parent)

        n = sum(1 for _ in answers_dir.rglob("*.jsonl"))
        print(f"  →  {answers_dir.relative_to(root)}  ({n} JSONL files)")

        if delete_archives:
            archive_path.unlink()
            print(f"          Deleted archive: {rel}")

    print("\nDone." if not dry_run else "\n[DRY-RUN] complete.")


def main():
    parser = argparse.ArgumentParser(description="Restore answers/ directories from .tar.gz archives")
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).parent / "rag_technique",
        help="Root directory to search for archives (default: rag_technique/ next to this script)"
    )
    parser.add_argument(
        "--delete-archives",
        action="store_true",
        help="Delete archive files after successful extraction"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would be done without making any changes"
    )
    args = parser.parse_args()

    if not args.root.exists():
        print(f"Error: root directory not found: {args.root}", file=sys.stderr)
        sys.exit(1)

    if args.dry_run:
        print(f"[DRY-RUN] Scanning: {args.root}\n")
    else:
        print(f"Scanning: {args.root}\n")

    restore(args.root, args.delete_archives, args.dry_run)


if __name__ == "__main__":
    main()
