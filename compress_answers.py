#!/usr/bin/env python3
"""
compress_answers.py
===================
Compress all `answers/` directories found under rag_technique/ into
individual .tar.gz archives, then delete the originals.

Usage
-----
    # Preview what would be compressed (no changes made)
    python compress_answers.py --dry-run

    # Compress and delete originals
    python compress_answers.py

    # Compress only, keep originals
    python compress_answers.py --keep-originals

The archive for each model's answers/ directory is placed as a sibling file:
    <model_dir>/answers/  →  <model_dir>/answers_archive.tar.gz
"""

import argparse
import sys
import tarfile
import shutil
from pathlib import Path


def human_size(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


def find_answers_dirs(root: Path):
    return sorted(p for p in root.rglob("answers") if p.is_dir())


def compress(root: Path, keep_originals: bool, dry_run: bool):
    dirs = find_answers_dirs(root)
    if not dirs:
        print("No answers/ directories found.")
        return

    total_orig, total_arch = 0, 0

    for answers_dir in dirs:
        archive_path = answers_dir.parent / "answers_archive.tar.gz"
        rel = answers_dir.relative_to(root)

        if archive_path.exists():
            print(f"[SKIP]     {rel}  (archive already exists)")
            continue

        files = list(answers_dir.rglob("*"))
        orig_size = sum(f.stat().st_size for f in files if f.is_file())

        if orig_size == 0:
            print(f"[SKIP]     {rel}  (empty)")
            continue

        print(f"[COMPRESS] {rel}  ({human_size(orig_size)})", end="", flush=True)

        if dry_run:
            print(f"\n           → would write {archive_path.name}")
            continue

        with tarfile.open(archive_path, "w:gz") as tar:
            tar.add(answers_dir, arcname="answers")

        arch_size = archive_path.stat().st_size
        ratio = arch_size / orig_size * 100 if orig_size else 0
        print(f"  →  {human_size(arch_size)} ({ratio:.0f}%, saved {human_size(orig_size - arch_size)})")

        if not keep_originals:
            shutil.rmtree(answers_dir)
            print(f"           Deleted original: {rel}")

        total_orig += orig_size
        total_arch += arch_size

    if not dry_run:
        saved = total_orig - total_arch
        print(f"\nTotal compressed: {human_size(total_orig)}  →  {human_size(total_arch)}  (saved {human_size(saved)})")


def main():
    parser = argparse.ArgumentParser(description="Compress answers/ directories in rag_technique/")
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).parent / "rag_technique",
        help="Root directory to search for answers/ dirs (default: rag_technique/ next to this script)"
    )
    parser.add_argument(
        "--keep-originals",
        action="store_true",
        help="Keep original answers/ directories after compression (default: delete them)"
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

    compress(args.root, args.keep_originals, args.dry_run)


if __name__ == "__main__":
    main()
