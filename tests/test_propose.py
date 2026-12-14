"""propose and apply on a toy task, with a scripted LLM instead of a real provider."""

from __future__ import annotations

import textwrap
from pathlib import Path

import openpyxl
import pytest

from labelbench.apply import ApplyError, apply_review
from labelbench.io import read_csv, read_json
from labelbench.propose import ProposeError, propose
from labelbench.runner import run

LABELS = """\
label,description,diet
pasta,Pasta with a sauce,meat
fish,Fried fish,fish
no_standard_dish,None of the standard dishes fits,none
"""

GOLD = """\
id,name
1,Spaghetti Bolognese
2,Chicken curry with rice
3,Pizza Margherita
4,Fish and chips
5,Vegetable curry
6,Pizza Salami
7,Lamb curry
8,Noodles al pomodoro
9,Pizza Funghi
10,Red curry
11,Pizza Hawaii
12,Paneer curry
13,Mystery dish
"""

CLASSIFIER = '''\
from labelbench import Prediction


class Keywords:
    def predict(self, items):
        out = []
        for item in items:
            name = item["name"].lower()
            label = "pasta" if "spaghetti" in name else "fish" if "fish" in name else "no_standard_dish"
            out.append(Prediction(label=label))
        return out
'''

# Groups by keyword. Pizza items in later chunks ignore the earlier "pizza" proposal
# and open "pizza_oven", so the consolidation step has something to merge.
FAKE_LLM = '''\
import json
import re

CALLS = []


def complete(system, user, schema, model, **options):
    CALLS.append(user)
    group = schema["properties"]["groups"]["items"]["properties"]
    if "proposals" in group:
        found = re.findall(r"^- (g\\\\d+): (\\\\S+) -", user, re.M)
        by_prefix = {}
        for pid, label in found:
            by_prefix.setdefault(label.split("_")[0], []).append(pid)
        groups = [{"proposals": ids, "existing_label": "", "label": prefix,
                   "description": f"Dishes of the kind {prefix}", "levels": {"diet": ""}}
                  for prefix, ids in by_prefix.items()]
        return {"text": json.dumps({"groups": groups}), "usage": {"input_tokens": 10}}
    proposals = dict((label, pid) for pid, label in
                     re.findall(r"^- (g\\\\d+): (\\\\S+) -", user, re.M))
    first_chunk = "(none yet)" in user
    groups = {}
    for item_id, text in re.findall(r"^- \\\\[(\\\\w+)\\\\] (.*)$", user, re.M):
        text = text.lower()
        if "noodles" in text:
            key = ("", "pasta", "")
        elif "curry" in text:
            key = (proposals.get("curry", ""), "", "curry")
        elif "pizza" in text:
            if first_chunk:
                key = ("", "", "pizza")
            else:
                key = (proposals.get("pizza_oven", ""), "", "pizza_oven")
        else:
            key = ("", "", "mystery")
        groups.setdefault(key, []).append(item_id)
    out = []
    for (pid, existing, label), ids in groups.items():
        diet = "vegetarian" if label.startswith("pizza") else "meat"
        out.append({"proposal": pid, "existing_label": existing,
                    "label": "" if pid or existing else label,
                    "description": "" if pid or existing else f"Dishes of the kind {label}",
                    "levels": {"diet": diet}, "items": ids})
    return {"text": json.dumps({"groups": out}), "usage": {"input_tokens": 100, "output_tokens": 20}}
'''

TASK_YAML = """\
    name: dishes
    type: single
    id: id
    features: [name]
    label: label
    labels: labels.csv
    levels: [diet]
"""

CONFIG = """\
residual:
  labels: [no_standard_dish]
provider: fake_llm:complete
model: scripted
min_group_size: 3
chunk_size: 4
"""


@pytest.fixture
def source(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    task = tmp_path / "task"
    task.mkdir()
    (task / "task.yaml").write_text(textwrap.dedent(TASK_YAML), encoding="utf-8")
    (task / "labels.csv").write_text(LABELS, encoding="utf-8", newline="")
    gold = "id,name,label\n" + "".join(
        f"{line},{'pasta' if 'Spaghetti' in line else 'fish' if 'Fish' in line else 'no_standard_dish'}\n"
        for line in GOLD.splitlines()[1:])
    (task / "gold.csv").write_text(gold, encoding="utf-8", newline="")
    (tmp_path / "dish_clf.py").write_text(CLASSIFIER, encoding="utf-8")
    (tmp_path / "keywords.yaml").write_text("classifier: dish_clf:Keywords\n", encoding="utf-8")
    (tmp_path / "fake_llm.py").write_text(FAKE_LLM.replace("\\\\", "\\"), encoding="utf-8")
    (tmp_path / "propose.yaml").write_text(CONFIG, encoding="utf-8")
    return run(task, tmp_path / "keywords.yaml")


def test_propose_groups_residual_items(source, tmp_path):
    out = propose(source, tmp_path / "propose.yaml", tmp_path / "proposals")
    doc = read_json(out / "proposals.json")
    labels = {p["label"]: p for p in doc["proposals"]}
    assert list(labels) == ["curry", "pizza"]
    assert labels["curry"]["proposal"] == "p01"
    assert sorted(labels["curry"]["items"], key=int) == ["2", "5", "7", "10", "12"]
    assert sorted(labels["pizza"]["items"], key=int) == ["3", "6", "9", "11"]
    assert labels["pizza"]["merged_from"] == ["pizza", "pizza_oven"]
    assert labels["curry"]["levels"] == {"diet": "meat"}
    assert doc["fits_existing"] == {"8": "pasta"}
    assert doc["dropped"][0]["items"] == ["13"]

    residual = {r["id"]: r for r in read_csv(out / "residual.csv")}
    assert len(residual) == 11
    assert residual["2"]["proposal"] == "p01"
    assert residual["2"]["reason"] == "label"
    assert residual["8"]["fits_label"] == "pasta"
    assert residual["13"]["proposal"] == ""

    prov = read_json(out / "provenance.json")
    assert prov["counts"]["proposals"] == 2
    assert prov["requests"] == 4
    assert prov["usage"]["input_tokens"] == 310

    wb = openpyxl.load_workbook(out / "review.xlsx")
    assert wb.sheetnames == ["proposals", "items", "help"]
    header = [c.value for c in wb["proposals"][1]]
    assert header == ["proposal", "label", "description", "diet", "size", "nearest_label",
                      "examples", "decision", "note"]
    assert wb["proposals"].max_row == 3
    assert wb["items"].max_row == 12


def test_propose_uses_the_cache(source, tmp_path):
    import fake_llm

    propose(source, tmp_path / "propose.yaml", tmp_path / "proposals")
    before = len(fake_llm.CALLS)
    propose(source, tmp_path / "propose.yaml", tmp_path / "proposals")
    assert len(fake_llm.CALLS) == before


def test_propose_needs_probabilities_for_a_threshold(source, tmp_path):
    (tmp_path / "p.yaml").write_text(
        "residual: {below_probability: 0.5}\nprovider: fake_llm:complete\nmodel: x\n",
        encoding="utf-8")
    with pytest.raises(ProposeError, match="no probabilities"):
        propose(source, tmp_path / "p.yaml")


def _decide(review: Path, decisions: dict[str, str], edits: dict | None = None) -> None:
    wb = openpyxl.load_workbook(review)
    ws = wb["proposals"]
    header = [c.value for c in ws[1]]
    for row in ws.iter_rows(min_row=2):
        pid = row[0].value
        row[header.index("decision")].value = decisions.get(pid, "")
        for column, value in (edits or {}).get(pid, {}).items():
            row[header.index(column)].value = value
    wb.save(review)


def test_apply_writes_a_new_label_list(source, tmp_path):
    out = propose(source, tmp_path / "propose.yaml", tmp_path / "proposals")
    review = out / "review.xlsx"
    _decide(review, {"p01": "accept", "p02": "accept"},
            {"p01": {"label": "curry_with_rice", "description": "Curry with rice"}})
    result = apply_review(review, tmp_path / "task" / "labels.csv", tmp_path / "labels-v2.csv")
    rows = read_csv(tmp_path / "labels-v2.csv")
    assert [r["label"] for r in rows] == ["pasta", "fish", "no_standard_dish",
                                          "curry_with_rice", "pizza"]
    assert rows[3] == {"label": "curry_with_rice", "description": "Curry with rice", "diet": "meat"}
    assert any("vegetarian" in w for w in result.warnings)
    with pytest.raises(ApplyError, match="never overwrites"):
        apply_review(review, tmp_path / "task" / "labels.csv", tmp_path / "labels-v2.csv")


def test_apply_rejects_inconsistent_decisions(source, tmp_path):
    out = propose(source, tmp_path / "propose.yaml", tmp_path / "proposals")
    review = out / "review.xlsx"
    _decide(review, {"p01": "merge:nonsense"}, {"p02": {"label": "pasta"}})
    _decide(review, {"p01": "merge:nonsense", "p02": "accept"}, {"p02": {"label": "pasta"}})
    with pytest.raises(ApplyError) as err:
        apply_review(review, tmp_path / "task" / "labels.csv", tmp_path / "v2.csv")
    assert "merge target 'nonsense'" in str(err.value)
    assert "already in the label list" in str(err.value)
    assert not (tmp_path / "v2.csv").exists()
    _decide(review, {"p01": "merge:pasta"})
    with pytest.raises(ApplyError, match="no decision yet"):
        apply_review(review, tmp_path / "task" / "labels.csv", tmp_path / "v2.csv")
    _decide(review, {"p01": "merge:pasta", "p02": "reject"})
    result = apply_review(review, tmp_path / "task" / "labels.csv", tmp_path / "v2.csv")
    assert result.merged == {"p01": "pasta"} and result.rejected == ["p02"]
    assert len(read_csv(tmp_path / "v2.csv")) == 3
