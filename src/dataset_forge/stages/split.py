from collections import defaultdict
import random

import src.dataset_forge.configuration as config
import src.dataset_forge.fs_util as fs_util

import logging

log = logging.getLogger("split")


def split() -> None:
    """Split cleaned rows into per-skill train, evaluation, and test sets.

    Shuffles each skill's rows using the configured seed, then assigns rows
    according to the configured test and validation fractions. At least one
    row is assigned to each of those splits per skill. Writes JSONL files
    under ``config.FINAL`` containing only each row's ``messages`` field;
    the evaluation split is written as ``eval.jsonl``.

    Logs split counts and warns when a skill has too few rows to leave any
    for training.
    """

    rng = random.Random(config.PARAMS["seed"])
    test_frac = config.PARAMS["split"]["test"]
    val_frac = config.PARAMS["split"]["val"]

    by_skill = defaultdict(list)
    for row in fs_util.read_jsonl(config.CLEAN):
        by_skill[row["skill_id"]].append(row)

    total = sum(len(rows) for rows in by_skill.values())
    log.info(
        "Splitting %d rows across %d skills (test %.0f%%, val %.0f%%, train the rest)",
        total,
        len(by_skill),
        test_frac * 100,
        val_frac * 100,
    )

    splits = {"train": [], "eval": [], "test": []}
    for skill_id, rows in by_skill.items():  # stratified: every skill in every split
        rng.shuffle(rows)
        n_test = max(1, int(len(rows) * test_frac))
        n_val = max(1, int(len(rows) * val_frac))
        n_train = len(rows) - n_test - n_val

        if n_train < 1:
            log.warning(
                "[%s] only %d rows; train split gets %d after test=%d and val=%d",
                skill_id,
                len(rows),
                n_train,
                n_test,
                n_val,
            )

        splits["test"] += rows[:n_test]
        splits["eval"] += rows[n_test : n_test + n_val]
        splits["train"] += rows[n_test + n_val :]

        log.debug(
            "[%s] %d rows -> train %d, val %d, test %d",
            skill_id,
            len(rows),
            max(n_train, 0),
            n_val,
            n_test,
        )

    for name, rows in splits.items():  # training files contain only the messages
        path = config.FINAL / f"{name}.jsonl"
        fs_util.write_jsonl(path, [{"messages": r["messages"]} for r in rows])
        log.info("Wrote %d rows to %s", len(rows), path)

    log.info(
        "Split sizes: train %d, val %d, test %d",
        len(splits["train"]),
        len(splits["eval"]),
        len(splits["test"]),
    )


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    split()
