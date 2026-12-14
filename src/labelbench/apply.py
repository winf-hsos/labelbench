"""Turning a reviewed proposal workbook into a new label list.

`apply` reads the sheet `proposals` of a review.xlsx written by `propose`,
checks every decision and writes the old label list plus every accepted
proposal into a new CSV file. It never overwrites a file, and it stops on the
first inconsistent workbook rather than writing half a label list, because the
label list is the measuring instrument of every later run.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from labelbench.io import read_table, table_columns, write_csv

DECISIONS = ("accept", "reject", "merge:<label>")


class ApplyError(ValueError):
    """The workbook or the label list does not allow a consistent new label list."""


@dataclass
class ApplyResult:
    path: Path
    accepted: list[str] = field(default_factory=list)
    merged: dict[str, str] = field(default_factory=dict)
    rejected: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def apply_review(review: str | Path, labels: str | Path, out: str | Path,
                 label_column: str = "label") -> ApplyResult:
    out = Path(out)
    if out.exists():
        raise ApplyError(f"{out} exists already; apply never overwrites a file.")
    if out.suffix.lower() != ".csv":
        raise ApplyError(f"{out}: the new label list is written as CSV, so use a .csv name.")

    columns = table_columns(labels)
    if label_column not in columns:
        raise ApplyError(f"{labels} has no column {label_column!r}.")
    old = read_table(labels)
    existing = {row[label_column] for row in old}

    review_spec = f"{review}#proposals"
    review_columns = table_columns(review_spec)
    for needed in ("proposal", "label", "description", "decision"):
        if needed not in review_columns:
            raise ApplyError(f"The sheet 'proposals' of {review} has no column {needed!r}.")
    levels = [c for c in review_columns if c in columns and c not in (label_column, "description",
                                                                       "label", "proposal")]
    rows = read_table(review_spec)

    errors: list[str] = []
    result = ApplyResult(path=out)
    new_rows: list[dict[str, str]] = []
    for row in rows:
        pid = row["proposal"].strip() or "(no id)"
        label = row["label"].strip()
        decision = row["decision"].strip()
        lowered = decision.lower()
        if not decision:
            errors.append(f"{pid}: no decision yet.")
        elif lowered == "accept":
            if not label:
                errors.append(f"{pid}: accepted, but the label is empty.")
            elif label in existing:
                errors.append(f"{pid}: the label {label!r} is already in the label list.")
            elif label in result.accepted:
                errors.append(f"{pid}: the label {label!r} is accepted twice.")
            else:
                result.accepted.append(label)
                new = dict.fromkeys(columns, "")
                new[label_column] = label
                if "description" in columns:
                    new["description"] = row["description"].strip()
                for lv in levels:
                    new[lv] = row[lv].strip()
                new_rows.append(new)
        elif lowered.startswith("merge:"):
            target = decision.split(":", 1)[1].strip()
            if target not in existing:
                errors.append(f"{pid}: merge target {target!r} is not in the label list.")
            else:
                result.merged[pid] = target
        elif lowered == "reject":
            result.rejected.append(pid)
        else:
            errors.append(f"{pid}: unknown decision {decision!r}; "
                          f"use one of {', '.join(DECISIONS)}.")
    if errors:
        raise ApplyError(f"{len(errors)} problem(s) in {review}, nothing was written:\n  "
                         + "\n  ".join(errors))

    for lv in levels:
        known = {row[lv] for row in old}
        for new in new_rows:
            if new[lv] and new[lv] not in known:
                result.warnings.append(f"{new[label_column]}: level {lv!r} has the value "
                                       f"{new[lv]!r}, which the old list does not use.")
            elif not new[lv]:
                result.warnings.append(f"{new[label_column]}: level {lv!r} is empty.")
    out.parent.mkdir(parents=True, exist_ok=True)
    write_csv(out, [*old, *new_rows], columns)
    return result
