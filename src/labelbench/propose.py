"""Proposing new labels for items that fit none of the existing ones.

`propose` reads a run or predict directory, collects the residual items (those
predicted with a "no fitting label" label, with a low probability or with an
invalid answer) and lets an LLM group them, so that every group could become
one new label. People review the proposals in review.xlsx, and `apply` turns
the accepted ones into a new label list. Nothing here changes a label list.

The residual items are sent in chunks in a fixed order. Each request sees the
existing labels, the proposals made so far and the project's rule for when two
items belong to the same label, and puts every item of the chunk into a group:
an earlier proposal, a new proposal or an existing label the item fits after
all. A final request merges near-duplicate proposals, which removes most of
the order dependence that chunking introduces. Requests are cached like those
of the LLM classifier, so a repeated call with the same inputs costs nothing.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from contextlib import suppress
from datetime import datetime
from pathlib import Path
from typing import Any

from labelbench import __version__
from labelbench.cache import JsonCache
from labelbench.compare import load_dir
from labelbench.io import read_yaml, sha256_file, write_csv, write_json, write_yaml
from labelbench.providers import make_provider
from labelbench.task import INVALID

DEFAULTS = {"min_group_size": 5, "chunk_size": 150, "examples": 5,
            "cache_dir": ".labelbench-cache", "options": {}}
KNOWN_KEYS = {"residual", "provider", "model", "prompt", "options", "min_group_size",
              "chunk_size", "examples", "cache_dir"}

DEFAULT_RULES = """\
Two items belong to the same label if a person who knows the existing labels
would file them together. Use the existing labels as the guide for how broad a
label should be: a new label should be about as specific as its neighbours."""

SYSTEM_GROUP = """\
You help to extend a list of labels that is used to classify items. A
classifier found no fitting label for the items you will be given. Your task
is to group them so that each group could become one new label, and to
propose that label.

When items belong to the same label:
{rules}

Existing labels, one per line:
{labels}
{levels}
How to answer:
- Put every item into exactly one group, and list it by its id.
- If items clearly fit one of the existing labels after all, put them in a
  group whose existing_label is that label, spelled exactly as listed, and
  leave proposal, label and description empty.
- If items belong to one of the proposals made so far, set proposal to that
  proposal's id and leave label and description empty.
- Otherwise leave proposal and existing_label empty, and give a new label in
  the style of the existing labels and a description in the style of their
  descriptions, so that a classifier can tell it apart from its neighbours.
- A group may contain a single item. Small groups are dropped later, so do not
  force an item into a group where it does not belong."""

SYSTEM_CONSOLIDATE = """\
You help to extend a list of labels that is used to classify items. Proposals
for new labels were collected in several steps, so some of them may mean the
same thing or may duplicate an existing label. Your task is to merge such
proposals.

When items belong to the same label:
{rules}

Existing labels, one per line:
{labels}
{levels}
How to answer:
- Return groups of proposal ids; every proposal id appears in exactly one
  group, and a proposal that has no duplicate forms a group of its own.
- For every group give the label and description the merged proposal should
  have, in the style of the existing labels.
- If a group means the same as an existing label, set existing_label to that
  label, spelled exactly as listed; otherwise leave existing_label empty."""


class ProposeError(RuntimeError):
    """The proposal step could not be completed."""


def propose(source: str | Path, config_path: str | Path,
            out_dir: str | Path = "proposals") -> Path:
    config = _read_config(Path(config_path))
    src = load_dir(Path(source))
    label_set = {row["label"] for row in src["labels"]}
    residual = select_residual(src, config["residual"], label_set)
    if not residual:
        raise ProposeError("No residual items: every prediction is a regular label "
                           "with enough probability.")

    rules = (Path(config["prompt"]).read_text(encoding="utf-8").strip()
             if config.get("prompt") else DEFAULT_RULES)
    grouper = _Grouper(src, config, rules)
    proposals, fits, unassigned = grouper.run(residual)

    kept = [p for p in proposals if len(p["items"]) >= config["min_group_size"]]
    dropped = [p for p in proposals if len(p["items"]) < config["min_group_size"]]
    kept.sort(key=lambda p: (-len(p["items"]), p["label"]))
    width = max(2, len(str(len(kept))))
    for n, p in enumerate(kept, 1):
        p["proposal"] = f"p{n:0{width}d}"
        p["nearest_label"] = _nearest_label(p["items"], src, config["residual"])
        p["weight"] = _weight(p["items"], src)

    out = _new_dir(Path(out_dir), src["name"])
    write_yaml(out / "config.yaml", config)
    member = {i: p["proposal"] for p in kept for i in p["items"]}
    _write_residual(out / "residual.csv", residual, src, member, fits)
    write_json(out / "proposals.json", {
        "proposals": [_public(p) for p in kept],
        "dropped": [{"label": p["label"], "description": p["description"],
                     "items": p["items"]} for p in dropped],
        "fits_existing": fits,
        "unassigned": unassigned,
    })
    write_review(out / "review.xlsx", kept, residual, src, member, fits, config["examples"])
    write_json(out / "provenance.json", {
        "labelbench_version": __version__,
        "created": datetime.now().astimezone().isoformat(timespec="seconds"),
        "source": {
            "path": str(Path(source).resolve()),
            "sha256": {name: sha256_file(Path(source) / name)
                       for name in ("labels.csv", "predictions.csv")},
        },
        "config": {"path": str(Path(config_path).resolve()),
                   "sha256": sha256_file(config_path)},
        "prompt": ({"path": str(Path(config["prompt"]).resolve()),
                    "sha256": sha256_file(config["prompt"])} if config.get("prompt") else None),
        "provider": config["provider"],
        "model": config["model"],
        "counts": {
            "residual": len(residual),
            "by_reason": dict(Counter(r["reason"] for r in residual)),
            "proposals": len(kept),
            "in_proposals": sum(len(p["items"]) for p in kept),
            "in_dropped_groups": sum(len(p["items"]) for p in dropped),
            "fit_existing_labels": len(fits),
            "unassigned": len(unassigned),
        },
        "requests": grouper.requests,
        "usage": grouper.usage,
    })
    return out


def select_residual(src: dict[str, Any], spec: dict[str, Any] | None,
                    label_set: set[str]) -> list[dict[str, Any]]:
    """The items to group, in the order of the source, each with the reason it is residual."""
    spec = spec or {}
    labels = list(spec.get("labels") or [])
    below = spec.get("below_probability")
    invalid = bool(spec.get("invalid", False))
    if not labels and below is None and not invalid:
        raise ProposeError("The residual set is empty by definition; set residual.labels, "
                           "residual.below_probability or residual.invalid in the config.")
    unknown = [lb for lb in labels if lb not in label_set]
    if unknown:
        raise ProposeError(f"residual.labels {unknown} are not in the label list.")
    if below is not None and all(it["probability"] is None for it in src["items"].values()):
        raise ProposeError("residual.below_probability is set, but the source has no "
                           "probabilities; classify with 'probability: true'.")
    out = []
    for item_id, it in src["items"].items():
        reason = None
        if it["pred"] in labels:
            reason = "label"
        elif invalid and it["pred"] == INVALID:
            reason = "invalid"
        elif (below is not None and it["probability"] is not None
              and it["pred"] != INVALID and it["probability"] < float(below)):
            reason = "probability"
        if reason:
            out.append({"id": item_id, "reason": reason})
    return out


class _Grouper:
    def __init__(self, src: dict[str, Any], config: dict[str, Any], rules: str) -> None:
        self.src = src
        self.config = config
        self.label_set = {row["label"] for row in src["labels"]}
        self.levels = src["levels"]
        self.provider = make_provider(config["provider"], config["model"], config["options"])
        self.cache = JsonCache(config["cache_dir"])
        labels_text = "\n".join(_label_line(row) for row in src["labels"])
        levels_text = ""
        if self.levels:
            lines = [f"- {lv}: " + ", ".join(sorted({row[lv] for row in src["labels"]}))
                     for lv in self.levels]
            levels_text = ("\nEvery label also has a value on these levels; give each new label "
                           "one of the values already used:\n" + "\n".join(lines) + "\n")
        fill = {"rules": rules, "labels": labels_text, "levels": levels_text}
        self.system_group = SYSTEM_GROUP.format(**fill)
        self.system_consolidate = SYSTEM_CONSOLIDATE.format(**fill)
        self.requests = 0
        self.usage: dict[str, int] = {}
        self.counter = 0

    def run(self, residual: list[dict[str, Any]]
            ) -> tuple[list[dict[str, Any]], dict[str, str], list[str]]:
        proposals: dict[str, dict[str, Any]] = {}
        fits: dict[str, str] = {}
        unassigned: list[str] = []
        ids = [r["id"] for r in residual]
        size = int(self.config["chunk_size"])
        for start in range(0, len(ids), size):
            chunk = ids[start:start + size]
            answer = self._ask(self.system_group, self._group_prompt(proposals, chunk),
                               self._group_schema())
            unassigned += self._apply_groups(answer.get("groups", []), chunk, proposals, fits)
            print(f"  {min(start + size, len(ids))}/{len(ids)} residual items grouped, "
                  f"{len(proposals)} proposals so far", file=sys.stderr)
        if len(proposals) > 1:
            answer = self._ask(self.system_consolidate, self._consolidate_prompt(proposals),
                               self._consolidate_schema())
            proposals = self._merge(answer.get("groups", []), proposals, fits)
            print(f"  consolidated into {len(proposals)} proposals", file=sys.stderr)
        return list(proposals.values()), fits, unassigned

    # --- prompts -----------------------------------------------------------

    def _item_line(self, item_id: str) -> str:
        row = self.src["items"][item_id]["row"]
        parts = []
        for f in self.src["features"]:
            value = " ".join(str(row.get(f, "")).split())
            if value:
                parts.append(f"{f}: {value}" if len(self.src["features"]) > 1 else value)
        return f"- [{item_id}] " + "; ".join(parts)

    def _proposal_line(self, pid: str, p: dict[str, Any], examples: int = 0) -> str:
        levels = ", ".join(f"{lv}={p['levels'].get(lv, '')}" for lv in self.levels)
        line = f"- {pid}: {p['label']} - {p['description']}"
        if levels:
            line += f" ({levels})"
        line += f" [{len(p['items'])} items]"
        if examples:
            shown = [self._item_line(i)[2:] for i in p["items"][:examples]]
            line += "\n" + "\n".join(f"    e.g. {s}" for s in shown)
        return line

    def _group_prompt(self, proposals: dict[str, dict[str, Any]], chunk: list[str]) -> str:
        so_far = "\n".join(self._proposal_line(pid, p) for pid, p in proposals.items())
        items = "\n".join(self._item_line(i) for i in chunk)
        return (f"Proposals made so far:\n{so_far or '(none yet)'}\n\n"
                f"Items to group, with their id in brackets:\n{items}")

    def _consolidate_prompt(self, proposals: dict[str, dict[str, Any]]) -> str:
        lines = "\n".join(self._proposal_line(pid, p, examples=3) for pid, p in proposals.items())
        return f"Proposals with up to three example items each:\n{lines}"

    def _levels_schema(self) -> dict[str, Any]:
        return {"type": "object",
                "properties": {lv: {"type": "string"} for lv in self.levels},
                "required": list(self.levels), "additionalProperties": False}

    def _group_schema(self) -> dict[str, Any]:
        group: dict[str, Any] = {
            "proposal": {"type": "string", "description": "Id of an earlier proposal, or empty."},
            "existing_label": {"type": "string",
                               "description": "An existing label the items fit, or empty."},
            "label": {"type": "string", "description": "New label, or empty."},
            "description": {"type": "string", "description": "Description of the new label."},
        }
        if self.levels:
            group["levels"] = self._levels_schema()
        group["items"] = {"type": "array", "items": {"type": "string"},
                          "description": "Ids of the items in this group."}
        return _object({"groups": {"type": "array", "items": _object(group)}})

    def _consolidate_schema(self) -> dict[str, Any]:
        group: dict[str, Any] = {
            "proposals": {"type": "array", "items": {"type": "string"},
                          "description": "Ids of the proposals merged into this group."},
            "existing_label": {"type": "string",
                               "description": "An existing label the group duplicates, or empty."},
            "label": {"type": "string"},
            "description": {"type": "string"},
        }
        if self.levels:
            group["levels"] = self._levels_schema()
        return _object({"groups": {"type": "array", "items": _object(group)}})

    # --- requests ----------------------------------------------------------

    def _ask(self, system: str, user: str, schema: dict[str, Any]) -> dict[str, Any]:
        key = JsonCache.key(purpose="propose", provider=self.config["provider"],
                            model=self.config["model"], options=self.config["options"],
                            system=system, user=user, schema=schema)
        cached = self.cache.get(key)
        if cached is None:
            try:
                completion = self.provider.complete(system, user, schema)
            except Exception as exc:  # grouping cannot continue without the answer
                provider = self.config["provider"]
                raise ProposeError(f"The request to {provider} failed: {exc}") from exc
            cached = dict(completion)
            self.cache.put(key, cached)
        self.requests += 1
        for k, v in (cached.get("usage") or {}).items():
            if isinstance(v, int):
                self.usage[k] = self.usage.get(k, 0) + v
        try:
            answer = json.loads(cached["text"])
        except (json.JSONDecodeError, KeyError, TypeError) as exc:
            text = str(cached.get("text"))[:200]
            raise ProposeError(f"The model's answer is not valid JSON: {text!r}") from exc
        if not isinstance(answer, dict):
            raise ProposeError("The model's answer is not a JSON object.")
        return answer

    # --- validating answers ------------------------------------------------

    def _apply_groups(self, groups: list[Any], chunk: list[str],
                      proposals: dict[str, dict[str, Any]], fits: dict[str, str]) -> list[str]:
        """Merge one chunk's answer into the proposals; returns the ids the answer left out."""
        in_chunk, seen = set(chunk), set()
        by_label = {p["label"].casefold(): pid for pid, p in proposals.items()}
        for g in groups if isinstance(groups, list) else []:
            if not isinstance(g, dict):
                continue
            ids = [str(i) for i in g.get("items") or []
                   if str(i) in in_chunk and str(i) not in seen]
            if not ids:
                continue
            seen.update(ids)
            existing = str(g.get("existing_label") or "").strip()
            pid = str(g.get("proposal") or "").strip()
            label = str(g.get("label") or "").strip()
            if existing in self.label_set:
                fits.update(dict.fromkeys(ids, existing))
            elif pid in proposals:
                proposals[pid]["items"] += ids
            elif label in self.label_set:
                fits.update(dict.fromkeys(ids, label))
            elif label.casefold() in by_label:
                proposals[by_label[label.casefold()]]["items"] += ids
            elif label or existing:
                # an unknown existing_label is treated as the name of a new proposal
                self.counter += 1
                new_id = f"g{self.counter}"
                proposals[new_id] = {"label": label or existing,
                                     "description": str(g.get("description") or "").strip(),
                                     "levels": self._levels(g), "items": ids}
                by_label[(label or existing).casefold()] = new_id
            else:
                seen.difference_update(ids)
        return [i for i in chunk if i not in seen]

    def _merge(self, groups: list[Any], proposals: dict[str, dict[str, Any]],
               fits: dict[str, str]) -> dict[str, dict[str, Any]]:
        merged: dict[str, dict[str, Any]] = {}
        used: set[str] = set()
        for g in groups if isinstance(groups, list) else []:
            if not isinstance(g, dict):
                continue
            members = [str(p) for p in g.get("proposals") or []
                       if str(p) in proposals and str(p) not in used]
            if not members:
                continue
            used.update(members)
            items = [i for pid in members for i in proposals[pid]["items"]]
            existing = str(g.get("existing_label") or "").strip()
            label = str(g.get("label") or "").strip() or proposals[members[0]]["label"]
            if existing in self.label_set or label in self.label_set:
                fits.update(dict.fromkeys(items, existing if existing in self.label_set else label))
                continue
            levels = self._levels(g) if self.levels else {}
            if any(not v for v in levels.values()):
                levels = proposals[members[0]]["levels"]
            merged[members[0]] = {
                "label": label,
                "description": (str(g.get("description") or "").strip()
                                or proposals[members[0]]["description"]),
                "levels": levels,
                "items": items,
                "merged_from": ([proposals[pid]["label"] for pid in members]
                                if len(members) > 1 else []),
            }
        for pid, p in proposals.items():
            if pid not in used:
                merged[pid] = p
        # merging can give two groups the same label; join them as well
        by_label: dict[str, str] = {}
        for pid in list(merged):
            key = merged[pid]["label"].casefold()
            if key in by_label:
                merged[by_label[key]]["items"] += merged.pop(pid)["items"]
            else:
                by_label[key] = pid
        return merged

    def _levels(self, group: dict[str, Any]) -> dict[str, str]:
        values = group.get("levels") if isinstance(group.get("levels"), dict) else {}
        return {lv: str(values.get(lv) or "").strip() for lv in self.levels}


def _object(properties: dict[str, Any]) -> dict[str, Any]:
    return {"type": "object", "properties": properties, "required": list(properties),
            "additionalProperties": False}


def _label_line(row: dict[str, str]) -> str:
    description = (row.get("description") or "").strip()
    return f"- {row['label']}: {description}" if description else f"- {row['label']}"


def _nearest_label(ids: list[str], src: dict[str, Any], spec: dict[str, Any]) -> str:
    """The existing label most of these items were predicted with, ignoring 'no fit' answers."""
    skip = {INVALID, *(spec.get("labels") or [])}
    counts = Counter(src["items"][i]["pred"] for i in ids if src["items"][i]["pred"] not in skip)
    if not counts:
        return ""
    best = max(counts.values())
    return sorted(lb for lb, n in counts.items() if n == best)[0]


def _weight(ids: list[str], src: dict[str, Any]) -> float | None:
    col = src.get("weight")
    if not col:
        return None
    total = 0.0
    for i in ids:
        with suppress(ValueError):
            total += float(src["items"][i]["row"].get(col) or 0)
    return total


def _public(p: dict[str, Any]) -> dict[str, Any]:
    return {k: p[k] for k in ("proposal", "label", "description", "levels", "nearest_label",
                              "weight", "items")} | ({"merged_from": p["merged_from"]}
                                                     if p.get("merged_from") else {})


def _read_config(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ProposeError(f"{path} not found.")
    raw = read_yaml(path)
    unknown = sorted(set(raw) - KNOWN_KEYS)
    if unknown:
        raise ProposeError(f"Unknown keys in {path}: {unknown}; known are {sorted(KNOWN_KEYS)}.")
    missing = [k for k in ("residual", "provider", "model") if k not in raw]
    if missing:
        raise ProposeError(f"{path} is missing: {', '.join(missing)}.")
    config = {**DEFAULTS, **raw}
    if config.get("prompt") and not Path(config["prompt"]).is_file():
        raise ProposeError(f"Prompt file {config['prompt']} not found.")
    for key in ("min_group_size", "chunk_size", "examples"):
        if not isinstance(config[key], int) or config[key] < 1:
            raise ProposeError(f"{key} must be a positive whole number.")
    return config


def _new_dir(parent: Path, name: str) -> Path:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    parent.mkdir(parents=True, exist_ok=True)
    out = parent / f"{stamp}_{name}"
    n = 2
    while out.exists():
        out = parent / f"{stamp}_{name}_{n}"
        n += 1
    out.mkdir()
    return out


def _residual_rows(residual: list[dict[str, Any]], src: dict[str, Any],
                   member: dict[str, str], fits: dict[str, str]) -> list[dict[str, Any]]:
    rows = []
    for r in residual:
        it = src["items"][r["id"]]
        row = {"id": r["id"]}
        row.update({c: it["row"].get(c, "") for c in [*src["features"], *src["show"]]})
        row.update({
            "label": it["pred"],
            "probability": "" if it["probability"] is None else f"{it['probability']:.6g}",
            "reason": r["reason"],
            "proposal": member.get(r["id"], ""),
            "fits_label": fits.get(r["id"], ""),
        })
        rows.append(row)
    return rows


def _write_residual(path: Path, residual: list[dict[str, Any]], src: dict[str, Any],
                    member: dict[str, str], fits: dict[str, str]) -> None:
    columns = ["id", *dict.fromkeys([*src["features"], *src["show"]]),
               "label", "probability", "reason", "proposal", "fits_label"]
    write_csv(path, _residual_rows(residual, src, member, fits), columns)


def write_review(path: Path, kept: list[dict[str, Any]], residual: list[dict[str, Any]],
                 src: dict[str, Any], member: dict[str, str], fits: dict[str, str],
                 examples: int) -> None:
    """The workbook reviewers fill in: one sheet of proposals, one of all residual items."""
    import openpyxl
    from openpyxl.styles import Alignment, Font
    from openpyxl.worksheet.datavalidation import DataValidation

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "proposals"
    levels = src["levels"]
    header = ["proposal", "label", "description", *levels, "size",
              *(["weight"] if src.get("weight") else []), "nearest_label", "examples",
              "decision", "note"]
    ws.append(header)
    for p in kept:
        shown = []
        for i in p["items"][:examples]:
            row = src["items"][i]["row"]
            shown.append(" | ".join(" ".join(str(row.get(f, "")).split())
                                    for f in src["features"] if str(row.get(f, "")).strip()))
        ws.append([p["proposal"], p["label"], p["description"],
                   *[p["levels"].get(lv, "") for lv in levels], len(p["items"]),
                   *([p["weight"]] if src.get("weight") else []), p["nearest_label"],
                   "\n".join(shown), "", ""])
    widths = {"proposal": 10, "label": 30, "description": 60, "examples": 70,
              "nearest_label": 28, "decision": 22, "note": 40}
    _format_sheet(ws, header, widths, wrap={"description", "examples", "note"},
                  font=Font, alignment=Alignment)
    if kept:
        col = openpyxl.utils.get_column_letter(header.index("decision") + 1)
        dv = DataValidation(type="list", formula1='"accept,reject,merge:"', allow_blank=True,
                            showErrorMessage=False)
        dv.add(f"{col}2:{col}{len(kept) + 1}")
        ws.add_data_validation(dv)

    items = wb.create_sheet("items")
    rows = _residual_rows(residual, src, member, fits)
    item_header = ["proposal", "id", *dict.fromkeys([*src["features"], *src["show"]]),
                   "label", "probability", "reason", "fits_label"]
    items.append(item_header)
    for row in sorted(rows, key=lambda r: (r["proposal"] or "~", r["id"])):
        values = []
        for c in item_header:
            v = row.get(c, "")
            values.append(float(v) if c == "probability" and v != "" else v)
        items.append(values)
    _format_sheet(items, item_header, {c: 40 for c in src["features"]} | {"label": 28},
                  wrap=set(src["features"]), font=Font, alignment=Alignment)

    help_ws = wb.create_sheet("help")
    for line in [
        "How to review the proposals",
        "",
        "Fill in the column 'decision' on the sheet 'proposals' for every row:",
        "accept: add the proposal as a new label; you may edit label, description "
        "and the level columns first.",
        "merge:<label>: the proposal is not a label of its own; its items belong "
        "to the existing <label>.",
        "reject: do not add the proposal.",
        "",
        "The sheet 'items' lists every residual item with the proposal it was grouped "
        "into; filter by 'proposal' to see all members of a group.",
        "Items with a value in 'fits_label' fit an existing label after all; items "
        "without a proposal stayed without a group.",
        "Do not change the column 'proposal'. 'labelbench apply' reads only the sheet 'proposals'.",
    ]:
        help_ws.append([line])
    help_ws["A1"].font = Font(bold=True)
    help_ws.column_dimensions["A"].width = 120
    wb.save(path)


def _format_sheet(ws: Any, header: list[str], widths: dict[str, int], wrap: set[str],
                  font: Any, alignment: Any) -> None:
    from openpyxl.utils import get_column_letter

    for n, name in enumerate(header, 1):
        letter = get_column_letter(n)
        ws.cell(row=1, column=n).font = font(bold=True)
        ws.column_dimensions[letter].width = widths.get(name, 14)
        if name in wrap:
            for cell in ws[letter][1:]:
                cell.alignment = alignment(wrap_text=True, vertical="top")
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions
