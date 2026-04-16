import json
import os
import shutil
from pathlib import Path
from tqdm import tqdm

# Set this to the root directory you want to scan, or leave as "." to use current directory
TARGET_DIRECTORY = "."

# Define the key name to find and replace
OLD_KEY = "problem_id"
NEW_KEY = "task_id"

# ==============================================================================
# ID normalization: replace specified old key name with new key name
# ==============================================================================

def standardize_keys_in_file(file_path: Path) -> bool:
    """
    Process a single jsonl file, replacing the specified old key with the new key.
    Uses a safe temp-file write-and-replace strategy.
    """
    file_was_modified = False
    temp_file_path = file_path.with_suffix(f"{file_path.suffix}.tmp")

    try:
        with open(file_path, 'r', encoding='utf-8') as f_in, \
             open(temp_file_path, 'w', encoding='utf-8') as f_out:

            for line in f_in:
                try:
                    data = json.loads(line)

                    if OLD_KEY in data and NEW_KEY not in data:
                        data[NEW_KEY] = data.pop(OLD_KEY)
                        file_was_modified = True

                    f_out.write(json.dumps(data, ensure_ascii=False) + '\n')

                except (json.JSONDecodeError, TypeError):
                    f_out.write(line)

        if file_was_modified:
            shutil.move(temp_file_path, file_path)
        else:
            os.remove(temp_file_path)

        return file_was_modified

    except Exception as e:
        print(f"\nError processing file {file_path}: {e}")
        if os.path.exists(temp_file_path):
            os.remove(temp_file_path)
        return False

def main():
    """Main function to scan and process all jsonl files."""
    root_path = Path(TARGET_DIRECTORY)
    if not root_path.is_dir():
        print(f"Error: Directory '{TARGET_DIRECTORY}' does not exist or is not a directory.")
        return

    print(f"Scanning directory: {root_path}")

    all_jsonl_files = list(root_path.rglob('*.jsonl'))

    if not all_jsonl_files:
        print("No .jsonl files found.")
        return

    print(f"Found {len(all_jsonl_files)} .jsonl files, starting processing...")

    modified_count = 0
    for file in tqdm(all_jsonl_files, desc="Standardizing JSONL files"):
        if standardize_keys_in_file(file):
            modified_count += 1

    print("\n--- All tasks complete! ---")
    print(f"Total files scanned: {len(all_jsonl_files)}")
    print(f"Files modified: {modified_count}")

if __name__ == "__main__":
    main()
