"""
manage_answers.py
=================
Utility script to COMPRESS or RESTORE the `answers/` directories under rag_technique/.

Background
----------
The `answers/` directories contain experimental output files (JSONL format) that total
~2.4 GB. Many files in `llms_ans/` include a large `prompt` field that is reproducible
from the dataset and config, and `top_k` retrieval files are also large. Before pushing
to GitHub (or packaging for upload), these can be compressed into a single archive per
sub-directory and then deleted. The archive can be restored at any time.

Usage
-----
  # Compress all answers directories (keeps originals by default):
  python manage_answers.py compress

  # Compress and DELETE originals after successful compression:
  python manage_answers.py compress --delete-originals

  # Restore from archives:
  python manage_answers.py restore

  # Show which dirs are compressed / uncompressed:
  python manage_answers.py status

  # Strip only the `prompt` field from ans_* files (lightweight option):
  python manage_answers.py strip-prompts

  # Restore prompt field from backup created by strip-prompts:
  python manage_answers.py restore-prompts

Options
-------
  --root            Base directory to scan (default: directory containing this script)
  --delete-originals  (compress only) Delete original files after compression
  --dry-run         Show what would happen without making changes
  --verbose / -v    Print each file processed
"""

import argparse
import json
import os
import glob
import shutil
import tarfile
from pathlib import Path

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

ARCHIVE_NAME = "_answers_archive.tar.gz"
PROMPT_BACKUP_SUFFIX = ".prompt_backup.jsonl"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def find_answers_dirs(root: Path):
    """Return all `answers/` directories under root."""
    return sorted([p for p in root.rglob("answers") if p.is_dir()])


def human_size(n_bytes: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n_bytes < 1024:
            return f"{n_bytes:.1f} {unit}"
        n_bytes /= 1024
    return f"{n_bytes:.1f} TB"


# ---------------------------------------------------------------------------
# Status
# ---------------------------------------------------------------------------

def cmd_status(root: Path, **_):
    """Show compression status for every answers/ directory."""
    dirs = find_answers_dirs(root)
    if not dirs:
        print("No answers/ directories found under", root)
        return

    print(f"{'Directory':<65} {'Status':<15} {'Size'}")
    print("-" * 100)
    for d in dirs:
        archive = d.parent / ARCHIVE_NAME
        jsonl_files = list(d.rglob("*.jsonl"))
        size = sum(f.stat().st_size for f in jsonl_files) if jsonl_files else 0
        rel = str(d.relative_to(root))

        if archive.exists() and not jsonl_files:
            arc_size = archive.stat().st_size
            print(f"{rel:<65} {'COMPRESSED':<15} {human_size(arc_size)} (archive)")
        elif archive.exists() and jsonl_files:
            print(f"{rel:<65} {'BOTH':<15} {human_size(size)} (originals + archive)")
        else:
            print(f"{rel:<65} {'UNCOMPRESSED':<15} {human_size(size)}")


# ---------------------------------------------------------------------------
# Compress
# ---------------------------------------------------------------------------

def cmd_compress(root: Path, delete_originals: bool = False,
                 dry_run: bool = False, verbose: bool = False, **_):
    """Compress each answers/ directory into a sibling tar.gz archive."""
    dirs = find_answers_dirs(root)
    if not dirs:
        print("No answers/ directories found.")
        return

    total_saved = 0
    for answers_dir in dirs:
        jsonl_files = list(answers_dir.rglob("*.jsonl"))
        if not jsonl_files:
            print(f"[SKIP]     {answers_dir.relative_to(root)} – no JSONL files")
            continue

        archive_path = answers_dir.parent / ARCHIVE_NAME
        orig_size = sum(f.stat().st_size for f in jsonl_files)
        rel = str(answers_dir.relative_to(root))

        if archive_path.exists():
            print(f"[SKIP]     {rel} – archive already exists")
            continue

        print(f"[COMPRESS] {rel}  ({human_size(orig_size)})", end="", flush=True)
        if not dry_run:
            with tarfile.open(archive_path, "w:gz") as tar:
                tar.add(answers_dir, arcname="answers")
            arc_size = archive_path.stat().st_size
            saved = orig_size - arc_size
            total_saved += saved
            ratio = arc_size / orig_size * 100 if orig_size else 0
            print(f" → {human_size(arc_size)} ({ratio:.0f}%, saved {human_size(saved)})")

            if delete_originals:
                shutil.rmtree(answers_dir)
                if verbose:
                    print(f"           Deleted original answers/ directory")
        else:
            print(f"\n           [DRY-RUN] would create {archive_path.name}")

    if not dry_run:
        print(f"\nDone. Total space saved: {human_size(total_saved)}")


# ---------------------------------------------------------------------------
# Restore
# ---------------------------------------------------------------------------

def cmd_restore(root: Path, dry_run: bool = False, verbose: bool = False, **_):
    """Restore answers/ directories from their sibling tar.gz archives."""
    archives = sorted(root.rglob(ARCHIVE_NAME))
    if not archives:
        print("No archives found. Nothing to restore.")
        return

    for archive_path in archives:
        parent = archive_path.parent
        answers_dir = parent / "answers"
        rel = str(archive_path.relative_to(root))

        if answers_dir.exists():
            existing = list(answers_dir.rglob("*.jsonl"))
            if existing:
                print(f"[SKIP]    {rel} – answers/ already has {len(existing)} JSONL files")
                continue

        print(f"[RESTORE] {rel}")
        if not dry_run:
            with tarfile.open(archive_path, "r:gz") as tar:
                tar.extractall(path=parent)
            print(f"          → extracted to {answers_dir}")
        else:
            print(f"          [DRY-RUN] would extract to {answers_dir}")


# ---------------------------------------------------------------------------
# Strip prompts (lightweight alternative)
# ---------------------------------------------------------------------------

def cmd_strip_prompts(root: Path, dry_run: bool = False, verbose: bool = False, **_):
    """
    Remove the `prompt` field from all ans_*.jsonl files to save space.

    A backup file (*.prompt_backup.jsonl) is created alongside each file,
    storing only task_id + prompt so the field can be restored later via
    the `restore-prompts` command.

    Files NOT affected: corrected_*, pass@1_*, top_*.jsonl
    """
    pattern = str(root / "**" / "llms_ans" / "ans_*.jsonl")
    files = sorted(glob.glob(pattern, recursive=True))

    if not files:
        print("No ans_*.jsonl files found under llms_ans/ directories.")
        return

    total_saved = 0
    stripped_count = 0
    skipped = 0

    for fpath in files:
        backup_path = fpath + PROMPT_BACKUP_SUFFIX
        if os.path.exists(backup_path):
            skipped += 1
            if verbose:
                print(f"[SKIP]  {fpath} – backup exists")
            continue

        orig_size = os.path.getsize(fpath)

        with open(fpath, "r", encoding="utf-8") as f:
            rows = [json.loads(ln) for ln in f if ln.strip()]

        has_prompt = any("prompt" in r for r in rows)
        if not has_prompt:
            skipped += 1
            if verbose:
                print(f"[SKIP]  {fpath} – no prompt field")
            continue

        if verbose:
            print(f"[STRIP] {fpath}")

        if not dry_run:
            # Write backup (task_id + prompt only)
            with open(backup_path, "w", encoding="utf-8") as bf:
                for r in rows:
                    if "prompt" in r:
                        entry = {
                            "task_id": r.get("task_id", r.get("id", "")),
                            "prompt": r["prompt"]
                        }
                        bf.write(json.dumps(entry, ensure_ascii=False) + "\n")

            # Overwrite original without prompt field
            with open(fpath, "w", encoding="utf-8") as f:
                for r in rows:
                    r.pop("prompt", None)
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")

            new_size = os.path.getsize(fpath)
            saved = orig_size - new_size
            total_saved += saved
            stripped_count += 1
        else:
            print(f"[DRY-RUN] would strip prompt from {os.path.basename(fpath)}")

    if not dry_run:
        print(f"\nDone. Stripped: {stripped_count} files, "
              f"Skipped: {skipped}, Total saved: {human_size(total_saved)}")
    else:
        print(f"\n[DRY-RUN] would process {len(files)} files "
              f"(already skipped: {skipped}).")


# ---------------------------------------------------------------------------
# Restore prompts
# ---------------------------------------------------------------------------

def cmd_restore_prompts(root: Path, dry_run: bool = False, verbose: bool = False, **_):
    """Restore the `prompt` field from backup files created by strip-prompts."""
    pattern = str(root / "**" / "llms_ans" / ("ans_*" + PROMPT_BACKUP_SUFFIX))
    backups = sorted(glob.glob(pattern, recursive=True))

    if not backups:
        print("No prompt backup files found. Run 'strip-prompts' first.")
        return

    restored = 0
    for backup_path in backups:
        orig_path = backup_path.replace(PROMPT_BACKUP_SUFFIX, "")
        if not os.path.exists(orig_path):
            print(f"[WARN] Original not found: {orig_path}")
            continue

        if verbose:
            print(f"[RESTORE] {orig_path}")

        if not dry_run:
            # Load prompt map keyed by task_id
            prompt_map = {}
            with open(backup_path, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        entry = json.loads(line)
                        prompt_map[str(entry["task_id"])] = entry["prompt"]

            # Re-insert prompts
            rows = []
            with open(orig_path, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        rows.append(json.loads(line))

            with open(orig_path, "w", encoding="utf-8") as f:
                for r in rows:
                    tid = str(r.get("task_id", r.get("id", "")))
                    if tid in prompt_map:
                        r["prompt"] = prompt_map[tid]
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")

            os.remove(backup_path)
            restored += 1
        else:
            print(f"[DRY-RUN] would restore prompts into {os.path.basename(orig_path)}")

    if not dry_run:
        print(f"\nDone. Restored prompts in {restored} files.")
    else:
        print(f"\n[DRY-RUN] would restore {len(backups)} files.")


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Manage (compress/restore) answers/ directories in rag_technique/",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    parser.add_argument(
        "command",
        choices=["compress", "restore", "status", "strip-prompts", "restore-prompts"],
        help="Action to perform"
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).parent,
        help="Root directory to scan (default: directory containing this script)"
    )
    parser.add_argument(
        "--delete-originals",
        action="store_true",
        help="(compress only) Delete original files after successful archive creation"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would be done without making any changes"
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Print each file as it is processed"
    )

    args = parser.parse_args()
    kwargs = vars(args)
    command = kwargs.pop("command")

    dispatch = {
        "compress":        cmd_compress,
        "restore":         cmd_restore,
        "status":          cmd_status,
        "strip-prompts":   cmd_strip_prompts,
        "restore-prompts": cmd_restore_prompts,
    }
    dispatch[command](**kwargs)


if __name__ == "__main__":
    main()
