import hashlib
from pathlib import Path


def load_skills(root: Path) -> list[dict]:
    """Load Markdown skill files beneath a directory.

    Recursively finds ``.md`` files in sorted path order and returns each
    file's stem as its skill ID, a truncated SHA-256 hash of its contents,
    and the contents themselves.

    Args:
        root: Directory to search for Markdown files.

    Returns:
        A list of dictionaries with ``skill_id``, ``sha256``, and ``text``
        keys. Returns an empty list if no Markdown files are found.
    """

    skills = []
    for path in sorted(root.glob("**/*.md")):
        text = path.read_text(encoding="utf-8")
        skills.append(
            {
                "skill_id": path.stem,
                "sha256": hashlib.sha256(text.encode()).hexdigest()[:16],
                "text": text,
            }
        )
    return skills
