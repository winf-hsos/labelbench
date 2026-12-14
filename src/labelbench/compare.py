"""Comparing two runs or predict directories item by item.

Two runs with gold labels are compared on accuracy, items that became correct
or wrong, and the McNemar test. As soon as one side is a predict directory
there is no gold standard to score against, and the comparison shows only
label transitions: which items moved from which label in A to which label in
B. Transitions are computed in both cases, because they are what matters when
the label list itself changed between A and B.
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

from labelbench.io import read_csv, read_json, read_yaml, sha256_file, write_json, write_text_atomic
from labelbench.metrics import mcnemar_exact
from labelbench.report import render_compare_report
from labelbench.runner import load_predictions, normalise
from labelbench.task import INVALID, TaskError, load_task


def compare(run_a: str | Path, run_b: str | Path, out_dir: str | Path | None = None) -> Path:
    a, b = load_dir(Path(run_a)), load_dir(Path(run_b))
    has_gold = a["has_gold"] and b["has_gold"]
    warnings = []
    if a["has_gold"] != b["has_gold"]:
        warnings.append("Only one of the two directories has gold labels, so only label "
                        "transitions are compared.")
    if sha256_file(a["dir"] / "labels.csv") != sha256_file(b["dir"] / "labels.csv"):
        warnings.append("The two runs used different label schemas (labels.csv differs).")
    ids_a, ids_b = list(a["items"]), set(b["items"])
    common = [i for i in ids_a if i in ids_b]
    if len(common) != len(ids_a) or len(common) != len(ids_b):
        warnings.append(f"The runs cover different items; only the {len(common)} items in both "
                        "are compared.")
    if has_gold:
        changed_gold = [i for i in common if a["items"][i]["gold"] != b["items"][i]["gold"]]
        if changed_gold:
            warnings.append(f"{len(changed_gold)} items have different gold labels in the two "
                            f"runs, e.g. {changed_gold[:5]}; each run is scored against its "
                            "own gold.")

    levels = ["label", *[lv for lv in a["levels"] if lv in b["levels"]]]
    summary = _accuracy_summary(a, b, common, levels) if has_gold else {}
    transitions = {level: _transitions(a, b, common, level) for level in levels}

    # An item whose prediction moved to a label that only exists in B, while its gold
    # label is an old one, may have been labelled before the better label existed.
    new_labels = set(transitions["label"]["new_labels"])
    outdated = []
    if has_gold:
        outdated = [i for i in common if b["items"][i]["pred"] in new_labels
                    and b["items"][i]["gold"] not in new_labels]

    items = []
    for i in common:
        ia, ib = a["items"][i], b["items"][i]
        row = ib["row"]
        items.append({
            "id": i,
            "features": {f: row.get(f, "") for f in b["features"]},
            "show": {c: row.get(c, "") for c in b["show"]},
            "gold": ib["gold"],
            "outdated": i in outdated,
            "a": {"pred": ia["pred"], "raw_label": ia["raw_label"], "raw": ia["raw"],
                  "levels": ia["levels"]},
            "b": {"pred": ib["pred"], "raw_label": ib["raw_label"], "raw": ib["raw"],
                  "levels": ib["levels"]},
        })

    parent = Path(out_dir) if out_dir else Path(run_a).parent
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out = parent / f"{stamp}_compare"
    n = 2
    while out.exists():
        out = parent / f"{stamp}_compare_{n}"
        n += 1
    out.mkdir(parents=True)

    doc = {
        "created": datetime.now().astimezone().isoformat(timespec="seconds"),
        "run_a": str(a["dir"].resolve()),
        "run_b": str(b["dir"].resolve()),
        "has_gold": has_gold,
        "warnings": warnings,
        "levels": summary,
        "transitions": transitions,
        "gold_outdated": outdated,
    }
    write_json(out / "comparison.json", doc)
    data = {
        "kind": "compare",
        "language": b["spec"].get("language", "en"),
        "title": f"{a['dir'].name}  vs.  {b['dir'].name}",
        "task": {"name": b["name"], "features": b["features"], "show": b["show"],
                 "levels": levels[1:]},
        "runs": {
            "a": {"name": a["dir"].name, "config": a["config_name"], "metrics": a["metrics"]},
            "b": {"name": b["dir"].name, "config": b["config_name"], "metrics": b["metrics"]},
        },
        "comparison": doc,
        "items": items,
    }
    write_text_atomic(out / "report.html", render_compare_report(data))
    return out


def _accuracy_summary(a: dict[str, Any], b: dict[str, Any], common: list[str],
                      levels: list[str]) -> dict[str, Any]:
    summary = {}
    for level in levels:
        ca = [a["items"][i]["levels"][level]["correct"] for i in common]
        cb = [b["items"][i]["levels"][level]["correct"] for i in common]
        fixed = sum(1 for x, y in zip(ca, cb, strict=True) if not x and y)
        broken = sum(1 for x, y in zip(ca, cb, strict=True) if x and not y)
        n = len(common)
        summary[level] = {
            "n": n,
            "accuracy_a": sum(ca) / n if n else None,
            "accuracy_b": sum(cb) / n if n else None,
            "fixed": fixed,
            "broken": broken,
            "both_right": sum(1 for x, y in zip(ca, cb, strict=True) if x and y),
            "both_wrong": sum(1 for x, y in zip(ca, cb, strict=True) if not x and not y),
            "mcnemar_p": mcnemar_exact(fixed, broken),
            "macro_f1_a": a["metrics"]["levels"].get(level, {}).get("macro_f1"),
            "macro_f1_b": b["metrics"]["levels"].get(level, {}).get("macro_f1"),
        }
    return summary


def _transitions(a: dict[str, Any], b: dict[str, Any], common: list[str],
                 level: str) -> dict[str, Any]:
    """Pairs 'value in A -> value in B' for the items whose prediction changed on a level."""
    pairs: Counter[tuple[str, str]] = Counter()
    for i in common:
        pa = a["items"][i]["levels"][level]["pred"]
        pb = b["items"][i]["levels"][level]["pred"]
        if pa != pb:
            pairs[(pa, pb)] += 1
    new_values = sorted(_values(b, level) - _values(a, level))
    new_set = set(new_values)
    changed = sum(pairs.values())
    return {
        "changed": changed,
        "unchanged": len(common) - changed,
        "new_labels": new_values,
        "pairs": [{"a": pa, "b": pb, "n": n, "new": pb in new_set}
                  for (pa, pb), n in sorted(pairs.items(), key=lambda kv: (-kv[1], kv[0]))],
    }


def _values(side: dict[str, Any], level: str) -> set[str]:
    """Labels of a side's label list, or the values they map to on a coarser level."""
    if level == "label":
        return {row["label"] for row in side["labels"]}
    return {row[level] for row in side["labels"]}


def load_dir(path: Path) -> dict[str, Any]:
    """Load a run or predict directory: settings, label list and one entry per item."""
    if (path / "gold.csv").is_file():
        return _load_run(path)
    if (path / "items.csv").is_file() and (path / "task.yaml").is_file():
        return _load_predict(path)
    if (path / "predictions.csv").is_file():
        raise TaskError(f"{path} has predictions but no copy of the label list and the items; "
                        "predict directories written by labelbench before 0.4 cannot be "
                        "compared, so run predict again.")
    raise TaskError(f"{path} is neither a run directory nor a predict directory.")


def _load_run(run_dir: Path) -> dict[str, Any]:
    task = load_task(run_dir, strict=False)
    rows = task.rows
    preds = load_predictions(run_dir, [r[task.id_col] for r in rows])
    level_maps = {lv: task.level_map(lv) for lv in task.levels}
    items = {}
    for r, p in zip(rows, preds, strict=True):
        gold = r[task.label_col]
        pred = normalise(p["label"], task.label_set)
        levels = {"label": {"gold": gold, "pred": pred, "correct": gold == pred}}
        for lv, mapping in level_maps.items():
            col = task.level_gold.get(lv)
            g = r[col] if col else mapping.get(gold, INVALID)
            pv = mapping.get(pred, INVALID)
            levels[lv] = {"gold": g, "pred": pv, "correct": g == pv}
        items[r[task.id_col]] = {
            "row": r, "gold": gold, "pred": pred, "raw_label": p["label"], "raw": p["raw"],
            "probability": _probability(p), "levels": levels,
        }
    return {
        "dir": run_dir,
        "has_gold": True,
        "spec": task.spec,
        "name": task.name,
        "features": task.features,
        "show": task.show,
        "levels": task.levels,
        "labels": task.labels,
        "items": items,
        "weight": task.weight_col,
        "metrics": read_json(run_dir / "metrics.json"),
        "config_name": _config_name(run_dir),
    }


def _load_predict(pred_dir: Path) -> dict[str, Any]:
    spec = read_yaml(pred_dir / "task.yaml")
    labels = read_csv(pred_dir / "labels.csv")
    rows = read_csv(pred_dir / "items.csv")
    id_col = str(spec["id"])
    levels = list(spec.get("levels") or [])
    label_set = {row["label"] for row in labels}
    level_maps = {lv: {row["label"]: row[lv] for row in labels} for lv in levels}
    preds = load_predictions(pred_dir, [r[id_col] for r in rows])
    items = {}
    for r, p in zip(rows, preds, strict=True):
        pred = normalise(p["label"], label_set)
        item_levels = {"label": {"gold": None, "pred": pred, "correct": None}}
        for lv, mapping in level_maps.items():
            item_levels[lv] = {"gold": None, "pred": mapping.get(pred, INVALID), "correct": None}
        items[r[id_col]] = {
            "row": r, "gold": None, "pred": pred, "raw_label": p["label"], "raw": p["raw"],
            "probability": _probability(p), "levels": item_levels,
        }
    return {
        "dir": pred_dir,
        "has_gold": False,
        "spec": spec,
        "name": str(spec["name"]),
        "features": list(spec["features"]),
        "show": list(spec.get("show") or []),
        "levels": levels,
        "labels": labels,
        "items": items,
        "weight": None,
        "metrics": None,
        "config_name": _config_name(pred_dir),
    }


def _probability(prediction: dict[str, str]) -> float | None:
    value = prediction.get("probability")
    return float(value) if value else None


def _config_name(directory: Path) -> str:
    provenance = read_json(directory / "provenance.json")
    return Path(provenance["classifier"]["config"]).name
