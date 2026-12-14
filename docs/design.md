# Design

labelbench evaluates classifiers against a gold standard. The classifier is
interchangeable: a rule-based script and an LLM are run, evaluated and
compared in exactly the same way. The goal is to see within minutes whether a
change to a classifier made things better or worse, and why.

The first application is the classification of German university canteen
meals (dietary category, mapping to ~200 standard dishes), but nothing in the
tool is specific to that domain.

## Three separate parts

**Task** — gold standard plus label schema, described in `docs/formats.md`.
The label schema is data, not code, so new tasks need no code changes.

**Classifier** — anything that turns items into predictions. In Python it
implements

```python
@dataclass
class Prediction:
    label: str | list[str] | None      # None = no valid answer
    candidates: list[str] | None = None
    raw: str = ""
    meta: dict = field(default_factory=dict)

class Classifier(Protocol):
    def predict(self, items: list[dict]) -> list[Prediction]: ...
```

The interface works on batches so an LLM classifier can parallelise. Which
classifier runs with which parameters is defined in a config file, so a
changed prompt is a new file rather than a code change:

```yaml
classifier: llm                        # built-in short name, or
# classifier: mypkg.rules:PaperRules   # any importable class
label_map: {}                          # classifier output -> task labels
params:                                # passed unchanged to the constructor
  model: claude-sonnet-5
  prompt: prompts/standard-dish-v3.md
  temperature: 0
```

Keys at the top level belong to labelbench, everything under `params`
belongs to the classifier, so the two can never collide. Custom classifiers
are referenced by import path and resolved relative to the working
directory, so project-specific code (such as a published rule set) stays in
the project that uses labelbench.

The LLM prompt is a template with placeholders in double braces:
`{{labels}}` expands to the label list with descriptions from `labels.csv`,
and `{{<feature>}}` inserts a feature column. Double braces are used because
prompts often contain JSON examples with single braces.

**Run** — an immutable directory with predictions, metrics, provenance and
the HTML report. The evaluator is a pure function of `gold.csv`,
`labels.csv` and `predictions.csv`.

## Command line

```
labelbench run     --task path/to/task --clf configs/llm-v3.yaml   # dev by default
labelbench run     --task path/to/task --clf configs/llm-v3.yaml --split test
labelbench compare runs/<run_a> runs/<run_b>
labelbench report  runs/<run>          # rebuild report.html from files
labelbench check   --task path/to/task
labelbench predict --task path/to/task --items all.csv --clf configs/llm-v3.yaml --out out/
```

`predict` classifies unlabelled items and writes `predictions.csv` plus
provenance and copies of the task settings, the label list and the items. It
is the production path and uses the same classifier code and config as `run`.

`compare` is the main tool for iteration. Besides metric differences it lists
the items that became correct and those that became wrong, and runs a
McNemar test on the paired results. It warns if the two runs used different
gold standards or label schemas, and it always counts the label transitions
between them, which also works for predict directories without gold labels.

## Metrics

Computed for the label itself and for every level in `levels`:

- accuracy, optionally frequency-weighted via `weight`
- macro-F1 over the classes present in the gold standard, reported with
  their number
- precision, recall, F1 and support per class
- Cohen's kappa
- top-k accuracy when classifiers return `candidates`
- share of `__invalid__` predictions
- inter-annotator agreement when `annotators` is set, as a reference line
- bootstrap confidence intervals for all headline numbers

With ~200 labels and a gold standard of a few hundred items, most classes
have very few examples. Per-class numbers are therefore always shown with
their support, and a full confusion matrix is only drawn for small label
sets. Large label sets get a ranked list of the most frequent confusion
pairs instead.

## HTML report

One self-contained file per run with the data embedded as JSON. It needs no
server, can be sent by e-mail and published via GitHub Pages. The audience
includes domain experts without a statistics background, so every metric
carries a one-sentence explanation.

1. **Overview** — headline numbers with confidence intervals per level, and
   which gold standard, label schema and configuration were used.
2. **Classes** — sortable, filterable table per label, plus confusion pairs
   that expand to their examples.
3. **Items** — every row, not only the errors, filterable by correct/wrong,
   gold label, predicted label and free text. Each row shows the features,
   the raw classifier output and the candidate list.
4. **Comparison** — only in reports produced by `compare`: items that
   changed from wrong to correct and vice versa.

Reviewers can flag rows as "gold label doubtful" and export the flagged rows
as CSV, because reviewing errors regularly uncovers errors in the gold
standard itself.

## Principles

- **Runs are immutable.** A run never overwrites an existing directory, and
  every number in a paper can be traced back to one run.
- **`predictions.csv` is the contract.** Evaluator and report never call a
  classifier, which is what makes classifiers in R or other languages
  possible later.
- **Iterate on `dev`, report on `test`.** Evaluating `test` requires an
  explicit flag and is logged.
- **Same code path for evaluation and production.** The bulk classification
  of the full dataset uses the same classifier and config that was
  evaluated, only without gold labels.
- **LLM responses are cached** by model, prompt, parameters and input, so a
  re-run only sends what actually changed.

## Consistency checks

Hand-made gold standards contain inconsistencies that distort evaluations
without showing up in the numbers, such as gold labels that are missing from
the label list, near-duplicate labels or identical inputs with different gold
labels. Loading a task therefore separates two kinds of problems.
Structural ones (a missing file, key or column) raise at once, because nothing
else can be checked without them. Content problems are collected by
`labelbench.checks` as findings with a severity, so `labelbench check` can
show all of them together. Errors block `run`, while warnings are stored in
`checks.json` and shown in every report, so readers of a result see which data
problems may affect it.

## Growing the label list

A label list built from one dataset does not always fit the next one: dishes
standardised on one canteen's menu miss dishes that another canteen serves.
LabelBench should therefore help a project extend its label list, without
giving up the rule that the label schema is data a person maintains. The
tool proposes new labels, people decide, and every decision ends up as a new
version of `labels.csv`. Self-contained predict directories and label
transitions in `compare` exist since version 0.4, `propose` and `apply` since
version 0.5.

### Detecting items without a fitting label

There are two signals, and both already exist:

- an explicit label for "no fitting label" in `labels.csv`, such as
  `no_standard_dish`, which classifiers can choose like any other label (the
  `decision` classifier's internal "none of these" option only serves to split
  long label lists and never becomes a prediction, so the explicit label is
  needed there too);
- a low probability of the predicted label, which points to items that were
  pushed into the nearest label although none fits.

How reliably a classifier detects missing labels is measured the usual way: a
sample of new items is annotated with an existing label or the "no fitting
label" label, and the report shows recall and precision of that class and,
with probabilities, which threshold catches the hidden cases.

### Rounds instead of item by item

Adding a label as soon as one item does not fit would make the result depend
on the order of the items and would fill the list with near-duplicates and
single cases. Labels therefore grow in rounds, each of which is reproducible
from files:

1. `predict` classifies the whole corpus with label list *n*.
2. `propose` collects the residual items, groups them and proposes a new
   label for every group above a minimum size.
3. People review the proposals in a workbook and accept, merge or reject
   each one.
4. `apply` turns the reviewed workbook into label list *n+1*, a new file
   next to the old one.
5. `predict` classifies the whole corpus again with list *n+1*, because a new
   label may fit items better that were assigned earlier.
6. `compare` shows which items moved from which label to which.

The project stops when the residual set is small or no group reaches the
minimum size. Projects that keep one list for several datasets classify all
of them in every round.

### `labelbench propose`

```
labelbench propose <run-or-predict-dir> --config propose.yaml [--out proposals/]
```

The input is a run or predict directory, so proposals always refer to one
fixed set of predictions. The configuration says which items form the
residual set and how they are grouped:

```yaml
residual:
  labels: [no_standard_dish]     # predictions that mean "no fitting label"
  below_probability: 0.4         # optional: also uncertain predictions
  invalid: true                  # optional: also __invalid__ predictions
provider: openai                 # any provider of the built-in LLM classifier
model: gpt-6-luna
prompt: prompts/propose.md       # instructions: what makes a separate label
min_group_size: 5
chunk_size: 150                  # residual items per request
```

Grouping uses the built-in providers rather than embeddings, so no new
provider method is needed and the model can apply the project's rule for
when two items belong to the same label, which the prompt states in plain
words (for canteen meals, for example, main component and preparation count
while side dishes do not). The residual items are sent in chunks in a fixed
order; each request receives the existing labels with their descriptions and
the proposals made so far, and puts every item into an earlier proposal, a new
proposal or, if the item fits after all, an existing label, which is reported
instead of proposed again. A final request consolidates the proposals and merges
near-duplicates, which removes most of the order dependence that chunking
introduces. Requests are cached like those of the classifiers, and the
answers are validated: every item id must exist and belong to at most one
group, a proposed name that equals an existing label counts as a fit to that
label, and a name used by an earlier proposal joins that proposal. Groups below
`min_group_size` are dropped, and their items stay residual.

The nearest existing label of a proposal is computed without a further
request, as the label most of its items were predicted with, and the model
suggests a value for every level in `levels` from the values the list
already uses, so new labels slot into the existing hierarchy and results stay
comparable on the coarser levels.

The output is a new, immutable directory:

```
proposals/20261210-101500_standard-dish/
  config.yaml        # the propose configuration as used
  provenance.json    # source directory, checksums, model, number of residual items
  residual.csv       # the residual items with their current prediction and probability
  proposals.json     # the raw, validated groups
  review.xlsx        # the workbook people fill in, see docs/formats.md
```

### `labelbench apply`

```
labelbench apply proposals/<dir>/review.xlsx --labels tasks/x/labels.csv --out tasks/x/labels-v2.csv
```

`apply` reads the reviewed workbook and writes the old label list plus every
accepted proposal, with the name and description as edited by the reviewers,
into a new file. It never overwrites an existing file. It stops with an
error for missing or unknown decisions, for names that already exist and
for merge targets that are not in the list, and it lists level values that
the old list did not use, since they usually mean a typo. Merged and rejected
proposals add no label; their items are expected to land on an existing label
in the next round, which the prompt or the descriptions may need to make
clearer.

### Label transitions in `compare` (implemented in 0.4)

`compare` already accepted two runs with different label lists and warned
about it. For growing label lists it got two additions:

- **Predict directories as input.** The corpus has no gold labels, so a
  comparison of two predict directories shows only transitions and no
  accuracy. For that, `predict` copies the task settings, `labels.csv` and
  the items into its directory, so it is self-contained like a run directory.
- **A transition table.** One row per pair "label in A → label in B" with the
  number of items, sorted by that number and expandable to the items, with
  labels that are new in B marked. The view of changed items has a filter
  for items whose prediction changed and its own CSV and Excel export, which
  yields the list to review.

When both inputs are runs with gold, items whose prediction moved to a label
that is new in B while their gold label is still the old one are flagged as
"gold possibly outdated". LabelBench does not change gold labels; the project
decides whether to update them, and the flagged list is where it starts.

## Status

Version 0.5.0 implements task loading with checks, from CSV files or an Excel
workbook, the runner, metrics with levels, per-item level gold, weights, top-k
and bootstrap intervals, `compare` with the McNemar test and label transitions, also between predict
directories, `propose` and `apply` for growing a label list, the HTML report in
English and German with CSV and Excel export of the current item view,
`predict`, the built-in LLM classifier with providers for OpenAI, Anthropic,
OpenAI-compatible servers and custom functions, and project, task and
classifier templates (`init`, `new`, `templates`). Probabilities per
prediction (`probability: true` in the config, `enable_probability()` on the
classifier) add discrimination, reliability and coverage to the report, and
the built-in classifier `decision` for OpenAI's Decisions API splits label
lists longer than 255 options into several questions. Still open:

1. `type: multi` for several labels per item.
2. Agreement between several annotators as a reference line.
3. The adapter for classifiers in other languages via `items.csv` /
   `predictions.csv`.

## Templates and providers

`labelbench init` and `labelbench new` copy files from `templates/` inside
the package and fill in a few placeholders (`@@name@@`), never overwriting an
existing file. Templates contain no domain knowledge beyond the neutral
example task; with `--task`, labels and feature columns of an existing task
pre-fill them.

The built-in LLM classifier keeps provider differences in
`labelbench/providers/`, one module per API, each with a single `complete`
method that returns the model's JSON text. Prompt rendering, the JSON schema
that restricts the answer to the label list, caching, parallelism and parsing
are shared, so every provider is evaluated under identical conditions. API
keys are read from environment variables only.
