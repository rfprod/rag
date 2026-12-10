import hashlib
import urllib.request
import src.dataset_forge.configuration as config


def _sha256_bytes(data: bytes) -> str:
    """Return the SHA-256 hash of byte data as a hexadecimal string.

    Args:
        data: Bytes to hash.

    Returns:
        The full SHA-256 digest encoded as lowercase hexadecimal characters.
    """

    return hashlib.sha256(data).hexdigest()


def fetch_skills() -> None:
    """Fetch configured skill files and save verified copies locally.

    Creates the skills directory if needed. Skips downloading a skill when
    its existing file matches the configured SHA-256 digest. Downloads other
    skills from their configured URLs, verifies their digests, and replaces
    the destination file via a temporary file.

    Raises:
        RuntimeError: If a downloaded file's SHA-256 digest does not match
            the value configured in ``params.yaml``.
        urllib.error.URLError: If a download fails.
    """

    config.SKILLS_DIR.mkdir(parents=True, exist_ok=True)
    for name, spec in config.PARAMS["skills"].items():
        target = config.SKILLS_DIR / f"{name}.md"
        if target.exists() and _sha256_bytes(target.read_bytes()) == spec["sha256"]:
            continue

        with urllib.request.urlopen(spec["url"], timeout=30) as resp:
            data = resp.read()

        digest = _sha256_bytes(data)
        if digest != spec["sha256"]:
            raise RuntimeError(
                f"{name}: sha256 mismatch (got {digest}). Check the URL, "
                "or update params.yaml if the change is intentional."
            )

        tmp = target.with_suffix(".md.tmp")
        tmp.write_bytes(data)
        tmp.replace(target)


if __name__ == "__main__":
    fetch_skills()
