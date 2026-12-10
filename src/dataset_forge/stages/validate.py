from collections import Counter
import hashlib, json, re
from pathlib import Path

import src.dataset_forge.configuration as config
import src.dataset_forge.fs_util as fs_util

import logging

log = logging.getLogger("validate")

LOG_EVERY = 500
"""
How often to report progress at INFO level.
"""


def _normalise(text: str) -> str:
    """Lowercase text and collapse whitespace to single spaces.

    Leading and trailing whitespace is removed.

    Args:
        text: String to normalize.

    Returns:
        The normalized string.
    """

    return re.sub(r"\s+", " ", text.lower()).strip()


def validate() -> None:
    """Validate raw answers and write clean data and rejection reports.

    Removes ``<think>...</think>`` sections from each answer, then rejects
    rows whose cleaned answer is outside the configured character limits or
    whose normalized prompt has already been seen. Duplicate detection is
    global across skills. Writes passing rows to ``config.CLEAN``, rejected
    rows with a ``reason`` field to ``config.REJECTIONS``, and summary counts
    to ``config.VALIDATION``.

    Logs progress, rejection counts, and a warning if no rows pass validation.
    """

    validation = config.PARAMS["validation"]
    min_chars = validation["min_response_chars"]
    max_chars = validation["max_response_chars"]
    report, kept, rejected, seen = Counter(), [], [], set()

    log.info(
        "Validating %s (answer length %d-%d chars)", config.RAW, min_chars, max_chars
    )

    total = 0
    for row in fs_util.read_jsonl(config.RAW):
        total += 1
        msgs = row["messages"]
        answer = re.sub(
            r"<think>.*?</think>", "", msgs[-1]["content"], flags=re.S
        ).strip()

        if not min_chars <= len(answer) <= max_chars:
            report["length"] += 1
            rejected.append({**row, "reason": "length"})
            log.debug(
                "Row %d rejected: length %d outside %d-%d",
                total,
                len(answer),
                min_chars,
                max_chars,
            )
            continue

        key = hashlib.sha256(_normalise(msgs[0]["content"]).encode()).hexdigest()
        if key in seen:
            report["duplicate_prompt"] += 1
            rejected.append({**row, "reason": "duplicate_prompt"})
            log.debug(
                "Row %d rejected: duplicate prompt for skill %s",
                total,
                row.get("skill_id", "?"),
            )
            continue

        seen.add(key)
        msgs[-1]["content"] = answer
        kept.append(row)

        if total % LOG_EVERY == 0:
            log.info(
                "Processed %d rows: %d kept, %d rejected",
                total,
                len(kept),
                len(rejected),
            )

    log.info(
        "Processed %d rows: %d kept, %d rejected",
        total,
        len(kept),
        len(rejected),
    )
    if not kept:
        log.warning("No rows passed validation; check the input and validation limits")

    config.CLEAN.parent.mkdir(parents=True, exist_ok=True)
    fs_util.write_jsonl(config.CLEAN, kept)
    log.info("Wrote %d clean rows to %s", len(kept), config.CLEAN)

    config.REJECTIONS.parent.mkdir(parents=True, exist_ok=True)
    fs_util.write_jsonl(config.REJECTIONS, rejected)
    log.info("Wrote %d rejections to %s", len(rejected), config.REJECTIONS)

    Path(config.VALIDATION).write_text(
        json.dumps({"kept": len(kept), "rejected": dict(report)}, indent=2)
    )
    log.info("Rejections by reason: %s", dict(report) or "none")


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    validate()
