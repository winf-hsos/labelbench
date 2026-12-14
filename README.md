# LabelBench

LabelBench evaluates classifiers against a gold standard and shows every
result in a self-contained HTML report that domain experts can browse row by
row. The classifier is interchangeable, so a hand-written rule set and an LLM
are run, evaluated and compared in exactly the same way, which makes it
possible to see within minutes whether a change to a classifier helped and
on which items it did not.

> **Status: version 0.5.** Projects, tasks and classifiers are created from
> templates, and a built-in LLM classifier works with OpenAI, Anthropic,
> OpenAI-compatible servers and any provider you connect yourself, and
> `compare` shows which items moved from which label to which, also between
> two label lists and without gold labels. `propose` and `apply` grow a label
> list in reviewed rounds. Planned are tasks with several labels per item
> (`type: multi`), agreement between several annotators and an adapter for
> classifiers in other languages.
> [docs/design.md](docs/design.md) contains the architecture.

## Contents

- [How it works](#how-it-works)
- [Installation](#installation)
- [Quickstart](#quickstart)
- [The project folders](#the-project-folders)
- [Creating your own task](#creating-your-own-task)
- [Checking a task](#checking-a-task)
- [Classifiers from templates](#classifiers-from-templates)
- [The LLM classifier](#the-llm-classifier)
- [Probabilities](#probabilities)
- [The Decisions API classifier](#the-decisions-api-classifier)
- [Writing a classifier](#writing-a-classifier)
- [Commands](#commands)
- [The report](#the-report)
- [Working with dev and test](#working-with-dev-and-test)
- [Hierarchical labels](#hierarchical-labels)
- [Growing the label list](#growing-the-label-list)
- [All settings in task.yaml](#all-settings-in-taskyaml)
- [Reference](#reference)

## How it works

```
 task                     classifier                  run
 ─────────────            ─────────────────           ─────────────────────
 gold.csv      ──items──▶ rules, LLM, ...  ──────────▶ predictions.csv
 labels.csv               (from a config file)        metrics.json
 task.yaml                                            report.html
       └──────────────── gold labels ────────────────▶ (evaluation)
```

A **task** contains the items to classify together with their correct labels
and the list of allowed labels. A **classifier** sees only the features of
each item, never the correct label, and returns a prediction. A **run** stores
the predictions, compares them with the gold labels and writes metrics and a
report into a new directory that is never overwritten afterwards.

## Installation

LabelBench requires Python 3.12 or newer. Create a folder for your project
with its own virtual environment and install LabelBench from GitHub:

```bash
python -m venv .venv
```

```bash
.venv/Scripts/python -m pip install "labelbench[all] @ https://github.com/winf-hsos/labelbench/archive/refs/heads/main.zip"
```

This needs no Git. With Git installed, `"labelbench[all] @ git+https://github.com/winf-hsos/labelbench"`
works as well and can pin a specific commit.

On Linux and macOS the interpreter is `.venv/bin/python`. The extra `[all]`
installs the clients for OpenAI and Anthropic; use `[openai]` or
`[anthropic]` for only one of them, or no extra for rule-based classifiers
only. Installing makes the `labelbench` command available inside the
environment; activate it, or call `.venv/Scripts/labelbench` directly.

## Quickstart

**1. Create a project** with an example task, a rule-based classifier and,
optionally, an LLM classifier:

```bash
labelbench init my-project --llm openai
```

The example task routes 20 customer support messages to one of six topics.
Its files show the format of every file LabelBench needs, so the quickest way
to learn the format is to look at them.

**2. Check the task and run the rule-based classifier:**

```bash
cd my-project
```

```bash
labelbench check --task tasks/example
```

```bash
labelbench run --task tasks/example --clf configs/keywords-v1.yaml
```

LabelBench classifies all `dev` items, prints the main metrics and writes a
new run directory such as `runs/20261009-101500_example_keywords-v1/`. Open
the `report.html` inside it in any browser.

**3. Run the LLM classifier.** It needs an API key in the environment
variable named in its config, here `OPENAI_API_KEY`:

```bash
labelbench run --task tasks/example --clf configs/llm-v1.yaml
```

**4. Compare the two runs** item by item:

```bash
labelbench compare runs/<rules-run> runs/<llm-run>
```

The comparison lists the items that became correct, those that became wrong,
and whether the difference is larger than chance would explain.

## The project folders

```
my-project/
├── tasks/              one folder per task          ─┐
│   └── example/        task.yaml, labels.csv,         │ what is classified
│                       gold.csv                      ─┘
├── classifiers/        your Python code              ─┐
├── prompts/            prompt templates               │ how it is classified
├── configs/            one file per variant          ─┘
├── runs/               written by labelbench           the results
└── .labelbench-cache/  cached LLM answers              never edited
```

A run always combines **one task** with **one config**. The config names the
classifier, which is either your code in `classifiers/` or the built-in LLM
classifier with its prompts in `prompts/`. LabelBench writes each run into a
new folder in `runs/`, together with copies of everything it was based on.

Never change a prompt or config that was used in a run. Copy it to a new
version (`llm-v2.yaml`, `llm-v2-system.md`) and change the copy, so that every
run stays reproducible and two versions can be compared with `compare`. Run
all commands from the project folder, because classifiers and prompts are
found relative to it.

## Creating your own task

```bash
labelbench new task tickets
```

This creates `tasks/tickets/` with three files:

| File | Content |
|---|---|
| `task.yaml` | names the columns for id, features and label; every optional setting is listed as a comment |
| `labels.csv` | one row per allowed label in column `label`, optionally a `description` and coarser levels |
| `gold.csv` | one row per item with id, feature columns and the correct label |

All CSV files are UTF-8 and comma-separated. Text fields may contain commas,
quotes and line breaks as long as they are quoted correctly, which every
spreadsheet program and CSV library does automatically. The full reference of
`task.yaml` is at the [end of this README](#all-settings-in-taskyaml).

### Excel workbooks instead of CSV

Gold standards are often maintained by domain experts in Excel. LabelBench
reads `.xlsx` files directly; the file extension in `task.yaml` decides the
format, and `file.xlsx#Sheet` selects a sheet. Gold standard and label list
can therefore be two sheets of one workbook:

```yaml
gold: dishes.xlsx#Dishes
labels: dishes.xlsx#Standard dishes
labels_column: Standard dish       # the label list's column with the labels
```

`labelbench new task tickets --format xlsx` creates such a workbook with the
sheets `gold` and `labels`. The first row of a sheet holds the column names;
columns without a name and empty rows are ignored. Cell values are read as
text: whole numbers without decimals (`32839`, not `32839.0`), dates as
`2026-10-09`, empty cells as empty text. Formulas are read with the value
Excel last calculated, so a workbook should be saved in Excel before a run.
Run directories always hold CSV copies of the task, whatever the source
format.

## Checking a task

Gold standards that were built by hand almost always contain inconsistencies,
and some of them distort every evaluation without being visible in the
numbers. `labelbench check` looks for them before any classifier runs:

```bash
labelbench check --task tasks/tickets
```

Each finding has one of three severities. **Errors** make an evaluation
unreliable, and `labelbench run` refuses to start until they are fixed.
**Warnings** allow an evaluation but may distort it; they also appear in the
"Data checks" tab of every report. **Notes** are for information only.

| Check | Severity | What it finds |
|---|---|---|
| `unknown_gold_label` | error | gold labels missing from `labels.csv`, with the closest existing labels as suggestion and a hint when only surrounding whitespace differs |
| `duplicate_id`, `duplicate_label` | error | ids or labels that occur more than once |
| `empty_gold_label`, `empty_label` | error | items without gold label, rows in `labels.csv` without label |
| `bad_weight` | error | weights that are not non-negative numbers |
| `similar_labels` | warning | nearly identical labels, e.g. "Lupinen Bolognese" and "Lupinen-Bolognese", which penalise a classifier for picking the "wrong" twin |
| `conflicting_duplicates` | warning | items with identical features but different gold labels, which no classifier can all get right |
| `level_gold_mismatch` | warning | items whose own value on a level (see `level_gold`) differs from the value of their gold label |
| `label_whitespace`, `unknown_split`, `empty_level_value`, `unknown_level_value` | warning | formal problems in labels, splits and levels |
| `unused_labels` | note | labels that never occur in the gold standard, so their quality cannot be measured |
| `singleton_classes` | note | labels with a single gold example |
| `repeated_items`, `empty_features` | note | repeated inputs and items without any feature text |

`--all` lists up to 25 cases per finding instead of five.

## Classifiers from templates

`labelbench templates` lists what is available. A new classifier is created
with `labelbench new classifier NAME --template ...`; with `--task`, the
template is pre-filled with that task's labels and feature columns.

**Rule-based**: a Python class that assigns the first label whose keywords
occur in the text, with the keywords in the config. Extend the class with any
rules you need. This command creates `classifiers/rules.py` and
`configs/rules-v1.yaml`:

```bash
labelbench new classifier rules --template rules --task tasks/tickets
```

**LLM**: the built-in LLM classifier with a provider of your choice. This
command creates `configs/claude-v1.yaml`, `prompts/claude-v1-system.md` and
`prompts/claude-v1-item.md`:

```bash
labelbench new classifier claude --provider anthropic --task tasks/tickets
```

`--provider` implies `--template llm`. `--model` sets the model; without it the template uses the provider's default
shown by `labelbench templates`.

## The LLM classifier

The built-in classifier `llm` sends one request per item, restricts the
answer to the labels in `labels.csv` and caches every answer. Its config
looks like this:

```yaml
classifier: llm
params:
  provider: anthropic                       # see the table below
  model: claude-opus-5-5                    # any model name of the provider
  system_prompt: prompts/claude-v1-system.md
  prompt: prompts/claude-v1-item.md
  label_line: "- {label}: {description}"    # how one label appears in {{labels}}
  reasoning: true                           # ask for a short justification
  max_workers: 8                            # parallel requests
  options:                                  # passed to the provider
    effort: low
```

| Provider | For | Important options |
|---|---|---|
| `openai` | OpenAI models via the Responses API | `api_key_env` (default `OPENAI_API_KEY`), `reasoning_effort`, `max_output_tokens` |
| `anthropic` | Claude models via the Messages API | `effort`, `max_tokens`, `fallbacks`, `api_key_env` (by default the SDK finds `ANTHROPIC_API_KEY` itself) |
| `openai-compatible` | any server with an OpenAI-style API, e.g. a local model server | `base_url` (required), `api_key_env`, `json_schema: false` if the server lacks structured output |
| `module:function` | any other provider, through your own function | everything under `options` is passed to the function |

`--provider custom` creates such a function in `classifiers/` with
instructions. It receives the rendered prompts, the JSON schema and the model
name, and returns the model's answer as JSON text.

**Prompts** are two templates. The system prompt holds everything that is the
same for every item, typically the instructions and the label list, and the
item prompt holds the item's features. Providers can cache the system part,
which makes long label lists affordable. Placeholders use double braces:
`{{labels}}` inserts the label list, rendered line by line with `label_line`,
and `{{column}}` inserts a feature column of the item. LabelBench refuses to
run if a prompt uses a placeholder that is neither.

**Answers** are JSON with a `label` and, unless `reasoning: false`, a short
`reasoning`. Where the provider supports it, the JSON schema restricts `label`
to the labels in `labels.csv`, so the model cannot invent one. The report shows
the reasoning next to each item, and the metadata records tokens, latency and
the model that actually answered.

**Caching**: every answer is stored in `.labelbench-cache/` under a hash of
provider, model, options and both rendered prompts. Repeating a run costs
nothing, and after a prompt change only the affected requests are sent again.
API keys are only ever read from environment variables, never from configs.

With `fallbacks: default`, Anthropic re-runs a request that a model's safety
classifier declined on a fallback model. The model that answered is recorded
per item, so such cases remain visible in the report.

## Probabilities

Many classifiers know how sure they are. If the config sets
`probability: true`, LabelBench asks the classifier for the probability that
each predicted label is correct, stores it in `predictions.csv` and evaluates
it in the report:

```yaml
classifier: decision
probability: true
params: {...}
```

A classifier that cannot deliver probabilities makes the run stop with an
error, so a missing probability never goes unnoticed. Your own classifiers
deliver them by implementing `enable_probability()`, which LabelBench calls
when the config asks for probabilities, and by setting `Prediction.probability`
to a number between 0 and 1.

The report then shows the probability of every item, filters and sorts the
items by it (least certain first is the natural order for checking by hand)
and adds a section to the overview:

- **Discrimination (AUC):** how well the probability separates correct from
  wrong predictions, from 0.5 (chance) to 1 (perfect). This decides how
  useful the probability is for picking items to check by hand.
- **Reliability:** per probability range, the mean stated probability against
  the share actually correct, summarised as calibration error (ECE) and Brier
  score. A cautious classifier that states 60 % but is right 85 % of the time
  has a poor ECE but can still discriminate well.
- **Accept only confident predictions:** for thresholds from 50 % to 99 %,
  how many predictions would be accepted automatically and how many of them
  are correct.

The two built-in classifiers produce probabilities differently. `decision`
reports the probability the Decisions API computes. `llm` asks the model for
its own estimate in the JSON answer, which is self-reported rather than
measured; the report says so.

## The Decisions API classifier

The built-in classifier `decision` uses OpenAI's
[Decisions API](https://developers.openai.com/api/docs/guides/decisions),
which answers a choice question with a probability for every option. It
needs no output tokens and no JSON schema, and it always knows its
probabilities.

```yaml
classifier: decision
probability: true
params:
  model: gpt-6-luna                      # the only model the API supports so far
  instructions: prompts/decision-question.md   # the question, e.g. "Which topic fits best?"
  prompt: prompts/item.md                # the item, with {{column}} placeholders
  choice_description: "{description}"    # optional, fields of labels.csv
  top_k: 5                               # candidates kept for top-k metrics and the report
  max_workers: 16
```

A choice question accepts at most 255 options. With more labels, LabelBench
splits them into several questions of the same request, each with an extra
option "none of these" (`none_description` sets its text), and combines the
answers: a label from one part is likely if its part chooses it and every
other part answers "none of these". Requests are cached like those of the
LLM classifier.

## Writing a classifier

A classifier is a Python class with a `predict` method. It receives a list of
items, each a dictionary with the `id` and the feature columns as strings,
and returns one `Prediction` per item in the same order. The class created by
the `rules` template is a good starting point; in short:

```python
from labelbench import Prediction


class KeywordClassifier:
    def __init__(self, keywords: dict[str, list[str]], fallback: str | None = None):
        self.keywords = keywords
        self.fallback = fallback

    def predict(self, items: list[dict]) -> list[Prediction]:
        predictions = []
        for item in items:
            text = " ".join(v for k, v in item.items() if k != "id").lower()
            hits = [label for label, words in self.keywords.items()
                    if any(w in text for w in words)]
            predictions.append(Prediction(label=hits[0] if hits else self.fallback))
        return predictions
```

The config names the class as `module:Class` and passes everything under
`params` to the constructor, so one class can be evaluated with different
parameters without touching the code:

```yaml
classifier: classifiers.rules:KeywordClassifier
params:
  fallback: null
  keywords:
    refund_request: [refund, money back]
```

`Prediction` has four fields, of which only `label` is required:

| Field | Content |
|---|---|
| `label` | the predicted label, a list of labels for `type: multi`, or `None` if the classifier has no answer |
| `probability` | probability between 0 and 1 that `label` is correct; reported only with `probability: true` |
| `candidates` | further labels in ranked order, used for top-k metrics |
| `raw` | the raw output, e.g. an LLM response including its reasoning, shown in the report |
| `meta` | a dictionary with anything else worth keeping, such as tokens or runtime |

A label that is not listed in `labels.csv` is counted as the class
`__invalid__` instead of being ignored, so a classifier cannot look better by
answering nonsense on hard cases. If your classifier uses its own label names,
translate them with a `label_map` in the config instead of changing the
classifier:

```yaml
classifier: classifiers.rules:KeywordClassifier
label_map: {veggie: vegetarian}
params: {...}
```

If the class has a method `prepare(task)`, LabelBench calls it once before
`predict`. The argument tells the classifier the task's name, its feature
columns, its levels and the full content of `labels.csv` as `task.labels`,
but never the gold labels.

For large jobs, the config may set `batch_size`; LabelBench then calls
`predict` with chunks of that size and reports progress after each one. For
expensive calls of your own, `labelbench.JsonCache` offers the same cache the
LLM classifier uses. If a parameter of the config is the path of an existing
file, such as a prompt template, LabelBench records its checksum in
`provenance.json`, so every run documents exactly which files it used.

## Commands

| Command | Purpose |
|---|---|
| `labelbench init [DIR] [--llm PROVIDER] [--model M]` | create a project with an example task, a rule-based and optionally an LLM classifier |
| `labelbench new task NAME [--format xlsx]` | create an empty task in `tasks/NAME`, as CSV files or as one Excel workbook |
| `labelbench new classifier NAME --template rules [--task T]` | create a rule-based classifier, pre-filled from task T |
| `labelbench new classifier NAME --provider P [--model M] [--task T]` | create an LLM classifier for provider P (implies `--template llm`) |
| `labelbench templates` | list classifier templates, LLM providers and their default models |
| `labelbench check --task T` | check task T for consistency problems |
| `labelbench run --task T --clf C` | classify the `dev` items of task T (all items if it has no splits) with classifier C and evaluate |
| `labelbench run ... --split test` | evaluate on the held-out `test` items (logged) |
| `labelbench compare A B` | compare two runs or predict directories item by item and write a comparison report |
| `labelbench report RUN` | recompute `metrics.json` and `report.html` of an existing run |
| `labelbench predict --task T --items F --clf C --out DIR` | classify unlabelled items in F with the label list of task T, e.g. a full dataset |
| `labelbench propose DIR --config P [--out proposals]` | propose new labels for the items of a run or predict directory that fit none, see [Growing the label list](#growing-the-label-list) |
| `labelbench apply REVIEW --labels L --out NEW` | turn a reviewed `review.xlsx` into a new label list `NEW` next to `L` |

Each run directory is self-contained, so `report` and `compare` work even
if the original task files have changed since:

| File | Content |
|---|---|
| `predictions.csv` | one row per item with the predicted label, its probability, candidates, raw output and metadata |
| `metrics.json` | all metrics in machine-readable form |
| `report.html` | the report, a single file that needs no server |
| `task.yaml`, `labels.csv`, `gold.csv` | copies of the task, with `gold.csv` reduced to the evaluated items |
| `checks.json` | the findings of `labelbench check` on the full task at the time of the run |
| `config.yaml` | the classifier configuration exactly as used |
| `provenance.json` | checksums of task files, classifier config and prompt files, plus date, split and runtime |

A predict directory is self-contained in the same way. Besides
`predictions.csv`, `config.yaml` and `provenance.json` it holds copies of the
task settings (`task.yaml`), the label list (`labels.csv`) and the classified
items (`items.csv`, with the id, the feature columns and those `show` columns
the items file has), so `compare` can work on it without the original files.

## The report

`report.html` is meant for readers without a background in statistics, so
each number carries a short explanation of what it means.

- **Overview** shows accuracy and further metrics with confidence intervals,
  together with which gold standard, label list and classifier were used.
- **Classes** lists precision, recall and the number of examples per label,
  and the label pairs that were confused most often.
- **Items** shows every item, not only the errors, with its features, the
  correct label, the predicted label and the raw classifier output. It can be
  filtered by correct or wrong, by label, by free text and, with probabilities,
  by probability and sorted least certain first. The current view, that is
  every item passing the filters in the current order, can be exported as CSV
  or Excel file, including items not yet shown below "show more".
- **Data checks** lists the findings of `labelbench check`, so readers see
  which problems of the gold standard may affect the numbers.
- **Run details** shows the classifier configuration and the provenance of
  the run.
- **Comparison** reports, created by `compare`, show the accuracy of both
  runs per level and list the items that changed between them. A table of
  label transitions counts the items per pair "label in A → label in B",
  marks labels that exist only in B's label list as new, and leads to the
  items of each pair. If one side is a predict directory, there are no gold
  labels to score against, and the report shows only these transitions. If
  both sides have gold labels and an item moved to a new label while its gold
  label is an old one, it is flagged as "gold possibly outdated", because the
  gold label may have been chosen before the better label existed. The
  current view of changed items can be exported as CSV or Excel file.

Reviewers often notice that the gold label itself is wrong. Such rows can be
marked as "gold label doubtful" in the item details; the status filter "gold
label doubtful" shows them, and exporting that view passes them on, so the
gold standard can be corrected afterwards. The marks are stored in the
reviewer's browser only, which is why the export matters. The Excel file has a
frozen header, a filter on every column, wrapped texts and probabilities as
numbers in percent format; the report writes it itself, without any library or
network access.

The language of the report is set with `language` in `task.yaml`; English
and German are available.

The report follows the light or dark setting of the viewer's system.
Appending `?theme=dark` or `?theme=light` to its address overrides that, for
example when the report is embedded in a dark presentation.

## Working with dev and test

If you improve a classifier many times against the same items, it ends up
fitted to exactly those items, and its measured quality is too optimistic.
LabelBench therefore distinguishes two parts of the gold standard, marked in
the `split` column:

- `dev` items are used while developing, and `labelbench run` evaluates them
  by default.
- `test` items are only evaluated with `--split test`, ideally once for the
  final result. Each such evaluation is logged in `runs/test_access.log`.

Without a `split` column, all items are evaluated.

## Hierarchical labels

With many labels, a mistake between two similar labels matters less than one
between unrelated labels. Additional columns in `labels.csv` assign each
label to a coarser group, and LabelBench evaluates every level separately:

```csv
label,description,group,diet
spaghetti_bolognese,"Spaghetti with minced meat sauce",pasta,meat
penne_arrabbiata,"Penne in spicy tomato sauce",pasta,vegan
fish_and_chips,"Breaded fish with fries",fish_dish,fish
```

```yaml
# task.yaml
levels: [group, diet]
```

The report then shows, for example, that a classifier picks the exact dish in
72 % of the cases but the right dietary category in 95 %.

By default, the gold value of an item on a level is derived from its gold
label. If annotators assigned the coarser value separately for each item, for
instance because a dish was vegetarian although its standard dish is vegan,
name that column in `level_gold`. Evaluation on that level then uses the
item's own value, and `labelbench check` lists every item where the two
disagree:

```yaml
levels: [diet]
level_gold: {diet: diet_of_item}   # column in gold.csv
```

## Growing the label list

A label list built from one dataset does not always fit the next one, for
example when dishes standardised on one canteen's menu miss dishes another
canteen serves. LabelBench helps to extend the list in rounds, in which the
tool proposes and people decide:

1. Add a label for "no fitting label" to `labels.csv`, such as
   `no_standard_dish`, and classify the whole corpus with `predict` (or
   evaluate with `run`). With `probability: true`, uncertain predictions can
   also count as not fitting.
2. `labelbench propose` collects the residual items and lets an LLM group
   them into proposals for new labels.
3. Reviewers fill in `review.xlsx` and decide for every proposal.
4. `labelbench apply` writes the old list plus the accepted proposals into a
   new file.
5. Classify the whole corpus again with the new list and run `compare` on the
   two predict directories to see which items moved to which label.

The configuration of `propose` names the residual items and the model:

```yaml
residual:
  labels: [no_standard_dish]     # predictions that mean "no fitting label"
  below_probability: 0.4         # optional: also predictions below this probability
  invalid: true                  # optional: also invalid answers
provider: openai                 # any provider of the LLM classifier
model: gpt-6-luna
options: {}                      # optional provider options, as for the LLM classifier
prompt: prompts/propose.md       # optional: when two items belong to the same label
min_group_size: 5                # smaller groups are dropped
chunk_size: 150                  # residual items per request
examples: 5                      # example items per proposal in review.xlsx
```

The prompt file states in plain words when two items belong to the same
label, for canteen meals for example that main component and preparation
count while side dishes and sauces do not. Without it, a general rule asks
for new labels about as specific as the existing ones. The residual items are
sent in chunks of `chunk_size`; every request sees the existing labels with
their descriptions and the proposals made so far, and a final request merges
proposals that mean the same thing. Items that fit an existing label after
all are reported rather than proposed again. Requests are cached, so running
`propose` again with the same inputs costs nothing.

```bash
labelbench propose out/<predict-dir> --config propose.yaml
```

The result is a new directory under `proposals/` with `review.xlsx`, the
residual items in `residual.csv` and the raw groups in `proposals.json`. The
sheet `proposals` of the workbook has one row per proposal with label,
description, a value per level, size, the label most of its items were
predicted with and some examples. Reviewers enter one decision per row:

| decision | meaning |
|---|---|
| `accept` | add the proposal as a new label; label, description and levels may be edited first |
| `merge:<label>` | no new label; the items belong to the existing `<label>` |
| `reject` | no new label |

```bash
labelbench apply proposals/<dir>/review.xlsx --labels tasks/x/labels.csv --out tasks/x/labels-v2.csv
```

`apply` stops without writing anything if a decision is missing or unknown,
if an accepted label already exists or is accepted twice, or if a merge
target is not in the list, and it warns about level values the old list does
not use. It never overwrites a file, so every version of the label list stays
available, and a task points to the new version by changing `labels:` in
`task.yaml`. Merged and rejected proposals add no label; their items should
land on an existing label in the next round, which may need clearer
descriptions.

## All settings in task.yaml

| Key | Required | Meaning |
|---|---|---|
| `name` | yes | name of the task, used in run directory names |
| `type` | yes | `single`; `multi` is planned |
| `id`, `label` | yes | columns with the item id and the gold label |
| `features` | yes | columns the classifier may see; the first is shown as the item's title in the report |
| `labels` | yes | label list relative to the task directory: a CSV file or `file.xlsx#Sheet` |
| `labels_column` | no | column of the label list that holds the labels, default `label` |
| `gold` | no | gold standard: a CSV file or `file.xlsx#Sheet`, default `gold.csv` |
| `description` | no | one or two sentences shown at the top of every report |
| `levels` | no | columns of `labels.csv` that hold coarser levels |
| `level_gold` | no | per-item gold values for levels, `{level: column}` |
| `split` | no | column with `dev` or `test` |
| `weight` | no | column with a non-negative weight per item, e.g. how often a meal occurs in the full dataset |
| `show` | no | further columns of `gold.csv` that the report displays but the classifier never sees |
| `language` | no | language of the report, `en` (default) or `de` |

Comparing several annotators with each other (`annotators`) is planned.

## Reference

- [docs/formats.md](docs/formats.md) specifies every file format exactly.
- [docs/design.md](docs/design.md) explains the architecture and design
  decisions.

## Development

To work on LabelBench itself, clone the repository and install it editable
with all providers and the development tools into a virtual environment in
the repository root, which `.gitignore` excludes:

```bash
python -m venv .venv
```

```bash
.venv/Scripts/python -m pip install -e ".[all,dev]"
```

The tests run from the repository root with `.venv/Scripts/python -m pytest`
and use test doubles instead of real provider calls, so they need no API key.

## License

LabelBench is released under the [MIT License](LICENSE).
