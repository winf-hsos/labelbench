# File formats

These formats are the contract between tasks, classifiers and the evaluator.
The evaluator and the report read only these files, so any classifier that
writes a valid `predictions.csv` can be evaluated, whatever language it is
written in.

Task tables (gold standard, label list, unlabelled items) can be CSV files
or sheets of Excel workbooks; the extension decides, and `file.xlsx#Sheet`
selects a sheet (the first sheet otherwise). In a sheet the first row holds
the column names, unnamed columns and empty rows are ignored, and all values
are read as text: whole numbers without decimals, dates as ISO dates, empty
cells as empty text, formulas as their last calculated value. Files that
labelbench writes (predictions, run copies of the task) are always CSV, with
one exception: the review workbook of `propose`, which people edit
and `apply` reads back.

All CSV files are UTF-8, comma-separated and quoted according to RFC 4180.
Text fields may contain commas, quotes and line breaks, so they must always be
read with a real CSV parser (Python's `csv` module, pandas, `readr`) and never
with line-based tools such as `wc -l`, `cut` or `awk`.

Fields that hold structured values (label lists, metadata) contain JSON.

## Task directory

A task is a directory with three files. Tasks live in the project that uses
labelbench, not in this repository.

```
my-task/
  task.yaml
  labels.csv
  gold.csv
```

### task.yaml

```yaml
name: standard-dish            # used in run directory names
description: Map canteen meals to one of ~200 standard dishes.
type: single                   # single | multi

id: unit_id                    # column in gold.csv, unique
features: [name, category, notes]   # columns passed to the classifier
label: label                   # column holding the gold label
labels: labels.csv             # label schema, see below; or file.xlsx#Sheet
labels_column: label           # optional: column of the label list with the labels
levels: [group, diet]          # optional: coarser levels, columns in labels.csv

level_gold: {diet: diet_item}  # optional: per-item gold value for a level

gold: gold.csv                 # optional, default gold.csv; or file.xlsx#Sheet
weight: n_entries              # optional: frequency weight per row
split: split                   # optional: column with dev / test
show: [comment]                # optional: shown in the report, never given to classifiers
language: de                   # optional: report language, en (default) or de
```

Only `name`, `type`, `id`, `features`, `label` and `labels` are required.
`type: multi` and an `annotators` key for several independent labels per item
are planned but not implemented yet.

### labels.csv

One row per allowed label. The `label` column holds the identifier that
appears in `gold.csv` and `predictions.csv`. Every column named in `levels`
maps the label to a coarser one, so a hierarchy is just additional columns.

```csv
label,description,group,diet
spaghetti_bolognese,"Spaghetti with minced meat sauce",pasta_meat,meat
penne_arrabbiata,"Penne in spicy tomato sauce",pasta_veg,vegan
no_standard_dish,"Not assignable to any standard dish",none,unknown
```

`description` is optional but recommended: it is shown in the report and an
LLM classifier can use it to build its prompt, so the label schema stays the
single source of truth.

### gold.csv

One row per item. It contains the `id` column, all feature columns, the label
column and every optional column named in `task.yaml`.

For the planned `type: multi` the label column will hold a JSON array, e.g.
`["gluten","milk"]`, where an empty array `[]` means "no label applies".

## Items passed to a classifier

The runner hands each classifier a list of items, each a mapping with the
`id` and the feature columns as strings. Gold labels, weights and splits are
never passed to the classifier.

For classifiers in other languages the runner will write the same data as
`items.csv` (columns `id` plus features) and expect `predictions.csv` back;
this adapter is planned.

## predictions.csv

| column       | required | content |
|--------------|----------|---------|
| `id`         | yes      | item id from `gold.csv` |
| `label`      | yes      | predicted label; JSON array for `type: multi`; empty if the classifier gave no valid answer |
| `probability`| no       | probability between 0 and 1 that `label` is correct; filled only if the config sets `probability: true` |
| `candidates` | no       | JSON array of labels in ranked order, for top-k metrics |
| `raw`        | no       | raw classifier output, e.g. the LLM response including its reasoning |
| `meta`       | no       | JSON object, e.g. `{"input_tokens": 812, "latency_ms": 940}` |

A prediction that is not part of the label schema is not dropped: it counts
as the reserved class `__invalid__`, so a classifier cannot look better by
answering nonsense on hard cases.

Every item of the evaluated split must appear exactly once.

## Run directory

Each run writes a new directory and never touches an existing one.

```
runs/20261006-143012_standard-dish_llm-v3/
  task.yaml          # copy of the task, pointing to the two copies below
  labels.csv         # copy of the label schema
  gold.csv           # the evaluated gold rows only
  checks.json        # findings of the consistency checks on the full task
  config.yaml        # the classifier configuration as used
  provenance.json    # checksums of task files, config and prompt files; split, runtime
  predictions.csv
  metrics.json
  report.html        # self-contained, no server needed
```

Because the directory contains everything the evaluation needs,
`labelbench report` and `labelbench compare` read nothing else.

### checks.json

A list of findings, each with `severity` (`error`, `warning`, `info`), `code`,
`message`, `count` and up to 25 `examples`. The codes are listed in the
README.

Evaluations of the `test` split are additionally appended to
`runs/test_access.log`, so it can be shown afterwards how often the held-out
data was looked at.

## Predict directory

`predict` writes a new directory as well, which is self-contained like a run
directory, so `compare` (and later `propose`) can work on it without the
original files:

```
out/predict_standard-dish_llm-v3/
  task.yaml          # the task's settings, pointing to the copies below
  labels.csv         # the label list used
  items.csv          # the classified items: id, feature and show columns
  config.yaml
  provenance.json    # as for runs, plus path and checksum of the items file
  predictions.csv
```

`task.yaml` keeps name, features, levels and language of the task but drops
the keys that refer to the gold standard (`gold`, `split`, `weight`,
`level_gold`) and names `items.csv` under `items`. `items.csv` contains only
those `show` columns that the items file has, and `show` in `task.yaml` is
reduced accordingly. Predict directories written before version 0.4 lack the
three copies and cannot be compared.

## Proposal directory

`labelbench propose` reads a run or predict directory and writes a new
directory that is never changed afterwards. The design is described under
"Growing the label list" in `docs/design.md`, the configuration in the
README.

```
proposals/20261210-101500_standard-dish/
  config.yaml        # the propose configuration as used
  provenance.json    # source directory and its checksums, model, counts
  residual.csv       # residual items
  proposals.json     # validated groups as returned by the model
  review.xlsx        # workbook for the reviewers
```

### residual.csv

The `id` column, the feature and `show` columns, `label` (the current
prediction), `probability` (if the source has probabilities), `reason`
(`label`, `probability` or `invalid`, saying why the item is residual),
`proposal` (the proposal the item was grouped into, empty if its group was
too small or the model left it out) and `fits_label` (an existing label the
model found the item to fit after all).

### proposals.json

`proposals` lists the kept proposals with `proposal`, `label`,
`description`, `levels`, `nearest_label`, `weight`, `items` (their ids) and,
for proposals merged in the final step, `merged_from`. `dropped` lists the
groups below `min_group_size`, `fits_existing` maps item ids to the existing
label they fit, and `unassigned` lists the ids the model left out.

### review.xlsx

The sheet `proposals` has one row per proposal. The reviewers fill in
`decision` and may edit `label`, `description` and the level columns.

| column | content |
|---|---|
| `proposal` | fixed id of the proposal, e.g. `p07`; do not edit |
| `label` | proposed label identifier, editable |
| `description` | proposed description in the style of `labels.csv`, editable |
| one column per level | proposed value from the values already used, editable |
| `size` | number of residual items in the group |
| `weight` | sum of the task's `weight` column over these items, if the task has one |
| `nearest_label` | the existing label most of these items were predicted with |
| `examples` | up to five example items, one per line |
| `decision` | `accept`, `merge:<existing label>` or `reject`; empty means not yet decided |
| `note` | free text for the reviewers, ignored by `apply` |

The sheet `items` lists every residual item with its `proposal` and
`fits_label`, so reviewers can look at all members of a group by filtering,
and the sheet `help` explains the decisions.

`labelbench apply` reads only the sheet `proposals`. It stops if a decision
is empty or unknown, if an accepted label already exists or occurs twice, or
if a merge target is not in the label list, and it writes the old label list
plus every accepted proposal into a new file in the format of `labels.csv`.
