import json
from pathlib import Path


def write_jsonl(path: Path, rows: list[dict]) -> None:
    """Write dictionaries to a JSON Lines file.

    Creates the parent directory if it does not exist. Each dictionary is
    serialized as one UTF-8 JSON line, preserving non-ASCII characters.
    Existing file contents are overwritten.

    Args:
        path: Destination file path.
        rows: Dictionaries to serialize, one per line.

    Returns:
        None
    """

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    """Read a JSON Lines file into a list of dictionaries.

    Each line is parsed as a separate JSON value. The file is opened as UTF-8.

    Args:
        path: Path to the JSON Lines file.

    Returns:
        The parsed records, one dictionary per line.

    Raises:
        FileNotFoundError: If the file does not exist.
        json.JSONDecodeError: If a line contains invalid JSON.
    """

    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]
