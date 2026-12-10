import json

from pathlib import Path

import src.dataset_forge.skills_util as skills_util
import src.dataset_forge.teacher as teacher

import src.dataset_forge.configuration as config
import src.dataset_forge.fs_util as fs_util

import logging

log = logging.getLogger("seeds")

SEEDS_PER_SKILL = 100

MAX_ROUNDS = 20
"""
Guards against endless top-up loops when the teacher keeps repeating itself.
"""


SEED_PROMPT = """You are creating training prompts for a small language model.
Skill specification:
<skill>
{skill}
</skill>
Write {n} diverse user requests this skill should handle. Vary difficulty,
phrasing, and length, and include some edge cases.
{existing}Return only a JSON object with a single key prompts whose value is an array of exactly {n} strings."""


def _existing_block(existing: list[str]) -> str:
    """Format existing requests as a prompt block to avoid duplication.

    Args:
        existing: Requests to include in the block.

    Returns:
        An empty string if ``existing`` is empty; otherwise, a formatted
        instruction followed by the requests as indented JSON.
    """

    if not existing:
        return ""
    return (
        "Do not repeat or closely paraphrase these existing requests:\n"
        f"{json.dumps(existing, ensure_ascii=False, indent=2)}\n"
    )


def _parse_prompts(raw: str, expected: int) -> list[str]:
    """Parse prompts from the teacher's JSON output.

    Requires a JSON object with a ``prompts`` list containing only strings.
    If the list contains more than the requested number, returns only the
    first ``expected`` prompts.

    Args:
        raw: Raw JSON text from the teacher.
        expected: Minimum number of prompts required and maximum number
            returned.

    Returns:
        The first ``expected`` prompts from the parsed output.

    Raises:
        json.JSONDecodeError: If ``raw`` is not valid JSON.
        ValueError: If the output has an unexpected structure or contains
            fewer than ``expected`` prompts.
    """

    data = json.loads(raw)
    prompts = data.get("prompts") if isinstance(data, dict) else None
    if not isinstance(prompts, list) or not all(isinstance(p, str) for p in prompts):
        raise ValueError(f"Unexpected teacher output: {raw[:200]!r}")
    if len(prompts) < expected:
        raise ValueError(f"Expected {expected} prompts, got {len(prompts)}")
    return prompts[:expected]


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


def _group_prompts(rows: list[dict]) -> dict[tuple[str, str], list[str]]:
    """Group prompts by skill ID and skill hash, preserving their order.

    Merges prompts from rows with the same ``(skill_id, skill_sha)`` key and
    excludes duplicates within each group.

    Args:
        rows: Records containing ``skill_id``, ``skill_sha``, and ``prompts``
            fields.

    Returns:
        A mapping from each ``(skill_id, skill_sha)`` pair to its unique
        prompts in encounter order.
    """

    grouped: dict[tuple[str, str], list[str]] = {}
    for row in rows:
        prompts = grouped.setdefault((row["skill_id"], row["skill_sha"]), [])
        for prompt in row["prompts"]:
            if prompt not in prompts:
                prompts.append(prompt)
    return grouped


def seeds() -> None:
    """Generate and save seed prompts for the loaded skills.

    Loads existing partial results so generation can resume, then requests
    additional prompts from the teacher until each skill has
    ``SEEDS_PER_SKILL`` unique prompts or the maximum number of rounds is
    reached. Newly generated prompts are appended to the partial file and
    flushed as progress is made. On success, writes the final seed records
    and removes the partial file.

    Raises:
        RuntimeError: If a skill still has too few unique prompts after
            ``MAX_ROUNDS`` rounds.
        ValueError: If the teacher output cannot be parsed or contains too
            few prompts.
    """

    n = config.PARAMS["generation"]["prompts_per_skill"]
    skills = skills_util.load_skills(Path(config.PARAMS["skills_dir"]))

    partial = config.SEEDS.with_suffix(".jsonl.partial")
    config.SEEDS.parent.mkdir(parents=True, exist_ok=True)
    grouped = _group_prompts(_read_partial(partial))

    log.info("Loaded %d skills, target %d prompts each", len(skills), SEEDS_PER_SKILL)
    recovered = sum(len(v) for v in grouped.values())
    if recovered:
        log.info("Resuming: %d prompts recovered from the partial file", recovered)

    with partial.open("a", encoding="utf-8") as partial_file:
        for skill in skills:
            key = (skill["skill_id"], skill["sha256"])
            prompts = grouped.setdefault(key, [])

            rounds = 0
            log.info(
                "[%s] %d/%d prompts present",
                skill["skill_id"],
                len(prompts),
                SEEDS_PER_SKILL,
            )
            while len(prompts) < SEEDS_PER_SKILL:
                if rounds >= MAX_ROUNDS:
                    raise RuntimeError(
                        f"Skill {key[0]!r} still has {len(prompts)}/{SEEDS_PER_SKILL} "
                        f"unique prompts after {MAX_ROUNDS} rounds; progress is kept in the partial file."
                    )
                rounds += 1

                request_n = min(n, SEEDS_PER_SKILL - len(prompts))
                raw = teacher.chat(
                    config.PARAMS["teacher"]["model"],
                    [
                        {
                            "role": "user",
                            "content": SEED_PROMPT.format(
                                skill=skill["text"],
                                n=request_n,
                                existing=_existing_block(prompts),
                            ),
                        }
                    ],
                    temperature=config.PARAMS["teacher"]["temperature"],
                    top_p=config.PARAMS["teacher"]["top_p"],
                    seed=config.PARAMS["seed"],
                    fmt="json",
                )

                added = []
                for prompt in _parse_prompts(raw, request_n):
                    if prompt not in prompts:
                        prompts.append(prompt)
                        added.append(prompt)

                log.debug(
                    "[%s] round %d: requested %d, got %d new, %d duplicates dropped",
                    skill["skill_id"],
                    rounds,
                    request_n,
                    len(added),
                    request_n - len(added),
                )

                if added:
                    row = {
                        "skill_id": skill["skill_id"],
                        "skill_sha": skill["sha256"],
                        "prompts": added,
                    }
                    partial_file.write(json.dumps(row, ensure_ascii=False) + "\n")
                    partial_file.flush()

    final = []
    for skill in skills:
        key = (skill["skill_id"], skill["sha256"])
        for prompt in grouped[key][:SEEDS_PER_SKILL]:
            final.append(
                {
                    "skill_id": skill["skill_id"],
                    "skill_sha": skill["sha256"],
                    "prompt": prompt,
                }
            )
    fs_util.write_jsonl(config.SEEDS, final)
    log.info(
        "Wrote %d seeds across %d skills to %s", len(final), len(skills), config.SEEDS
    )
    partial.unlink()


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    seeds()
