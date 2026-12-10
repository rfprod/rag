import json
from pathlib import Path

import src.dataset_forge.skills_util as skills_util
import src.dataset_forge.teacher as teacher

import src.dataset_forge.configuration as config
import src.dataset_forge.fs_util as fs_util

import logging

log = logging.getLogger("generate")

ANSWER_SYSTEM = """Follow this skill specification exactly.
<skill>
{skill}
</skill>"""


def _read_partial(path: Path) -> list[dict]:
    """Read valid JSON Lines records, stopping at the first invalid line.

    Returns an empty list if the file does not exist. If a line cannot be
    decoded as JSON, it and all subsequent lines are ignored.

    Args:
        path: Path to the JSON Lines file.

    Returns:
        The records parsed before the first invalid line.
    """

    rows = []
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            break
    return rows


def generate() -> None:
    """Generate answers for seeds and write the results to the raw dataset.

    Loads skills and seeds, then skips seeds that already have a matching
    answer in the partial output file. New answers are appended to that file
    and flushed as they are generated, so completed work can be reused if the
    process is interrupted. Before writing the final output, filters out
    partial records that no longer match the current seeds, then removes the
    partial file.

    Uses the teacher model and generation settings configured in
    ``config.PARAMS``. Logs progress and the number of stale records dropped.

    Raises:
        KeyError: If required skill, seed, or configuration fields are missing.
        Exception: If loading files, generating an answer, or writing output
            fails.
    """

    skills = {
        skill["skill_id"]: skill
        for skill in skills_util.load_skills(Path(config.PARAMS["skills_dir"]))
    }
    seeds = fs_util.read_jsonl(config.SEEDS)
    valid = {(seed["skill_id"], seed["skill_sha"], seed["prompt"]) for seed in seeds}

    partial = config.RAW.with_suffix(".jsonl.partial")
    config.RAW.parent.mkdir(parents=True, exist_ok=True)
    done = {
        (row["skill_id"], row["skill_sha"], row["messages"][0]["content"])
        for row in _read_partial(partial)
    }

    pending = sum(
        1
        for seed in seeds
        if (seed["skill_id"], seed["skill_sha"], seed["prompt"]) not in done
    )
    log.info(
        "%d seeds total, %d already answered, %d to generate",
        len(seeds),
        len(seeds) - pending,
        pending,
    )

    with partial.open("a", encoding="utf-8") as partial_file:
        for i, seed in enumerate(seeds, 1):
            key = (seed["skill_id"], seed["skill_sha"], seed["prompt"])
            if key in done:
                log.debug("[%d/%d] already answered, skipping", i, len(seeds))
                continue
            skill = skills[seed["skill_id"]]
            answer = teacher.chat(
                config.PARAMS["teacher"]["model"],
                [
                    {
                        "role": "system",
                        "content": ANSWER_SYSTEM.format(skill=skill["text"]),
                    },
                    {"role": "user", "content": seed["prompt"]},
                ],
                temperature=config.PARAMS["teacher"]["temperature"],
                top_p=config.PARAMS["teacher"]["top_p"],
                seed=config.PARAMS["seed"],
            )
            row = {
                "skill_id": seed["skill_id"],
                "skill_sha": seed["skill_sha"],
                "messages": [
                    {"role": "user", "content": seed["prompt"]},
                    {"role": "assistant", "content": answer},
                ],
            }
            partial_file.write(json.dumps(row, ensure_ascii=False) + "\n")
            partial_file.flush()
            log.info("[%d/%d] %s: answered", i, len(seeds), seed["skill_id"])

    rows = _read_partial(partial)
    final = [
        row
        for row in rows
        if (row["skill_id"], row["skill_sha"], row["messages"][0]["content"]) in valid
    ]
    dropped = len(rows) - len(final)
    log.info(
        "Writing %d answers to %s (%d stale dropped)", len(final), config.RAW, dropped
    )

    fs_util.write_jsonl(config.RAW, final)
    partial.unlink()


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    generate()
