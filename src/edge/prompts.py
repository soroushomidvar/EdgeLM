"""Centralized prompt text for every task and the few-shot scaffolding.

Every task's instruction header and the shared few-shot frame are defined here,
so all prompt wording can be reviewed in one place.

Two groups:

* **Per-task instruction headers** — the ``Task: ...`` line(s) prepended to
  every prompt for a given wrangling task (``*_INSTR``; each task class sets its
  own ``INSTR``).
* **Few-shot scaffolding** — the frame shared by every task: the solved-examples
  header, the "now solve" lead-in, and the demo renderers (a plain solved demo,
  and the model's own mistake shown wrong->right), plus the choices line used by
  the tasks that expose a closed label set.
"""

# ---------------------------------------------------------------------------
# Per-task instruction headers
# ---------------------------------------------------------------------------
ERROR_DETECTION_INSTR = (
    "Task: decide whether the TARGET cell value is a data error (typo, "
    "format violation, or value inconsistent with the rest of its column "
    "and row). Answer in JSON: {\"error\": \"yes\"} or {\"error\": \"no\"}.\n")

DATA_IMPUTATION_INSTR = (
    "Task: impute the missing value (marked <MISSING>) using the "
    "labelled reference rows. Answer in JSON: {\"value\": \"<answer>\"}.\n")

ENTITY_MATCHING_INSTR = (
    "Task: decide whether the two records refer to the same real-world "
    "entity. Answer in JSON: {\"label\": \"match\"} or {\"label\": \"non-match\"}.\n")

SCHEMA_MATCHING_INSTR = (
    "Task: decide whether Column A and Column B refer to the same "
    "attribute (would map to each other in schema matching). Answer in "
    "JSON: {\"label\": \"match\"} or {\"label\": \"non-match\"}.\n")

ANOMALY_DETECTION_INSTR = (
    "Task: decide whether the data record is a normal record or an anomaly "
    "(an outlier inconsistent with typical records). Answer in JSON: "
    "{\"label\": \"normal\"} or {\"label\": \"anomaly\"}.\n")

# ---------------------------------------------------------------------------
# Few-shot scaffolding (shared by every task)
# ---------------------------------------------------------------------------
SOLVED_HEADER = "Solved examples:"       # precedes the demonstration block
SOLVE_PREFIX = "Now solve:\n"            # precedes the query content
CHOICES_PREFIX = "The value must be one of: "   # + ", ".join(choices)


def answer_line(content, gold_json):
    """A solved demonstration: the case followed by its gold answer.

    ``gold_json`` is the already-serialized gold object, so each task controls its
    own JSON serialization (e.g. ``ensure_ascii``)."""
    return f"{content}\nAnswer: {gold_json}"


def mistake_line(content, wrong_json, gold_json):
    """The model's own mistake shown wrong->right:
    the case, the tempting wrong answer, then the correct answer."""
    return (f"{content}"
            f"\nA tempting but WRONG answer: {wrong_json}"
            f"\nAnswer: {gold_json}")
