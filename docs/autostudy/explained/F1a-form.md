# F1a: study form

## What it does, in plain words

A study prompt says, in free English, what a study wants: which dataset, which classes, which features, which model and how to evaluate. The **study form** holds the same information in a fixed structure that a program can check. The LLM planner (F2) or a person fills it in, and the compiler (F3) turns it into Nkululeko INI files. The form sits between the two, which is why the LLM never writes INI text itself.

This feature only checks that a form is **complete and well-formed**. For example, a field must not be missing, a number must really be a number, and a value must come from the allowed list. It does not yet check that a feature name exists in Nkululeko (F4) or that a column exists in the dataset (F1b).

## Files

- `nkululeko/autostudy/__init__.py`: makes `autostudy` a Python package. It contains only a docstring.
- `nkululeko/autostudy/form.py`: the form classes, `load_form`, `save_form` and `FormError`.
- `examples/autostudy/dementianet_form.yaml`: a form filled in by hand for DementiaNet. The tests use it.
- `tests/autostudy/test_form.py`: 50 tests.
- `pyproject.toml`, `setup.py`: a new optional install extra, `autostudy` (`pydantic`, `jsonschema`, `pyyaml`).
- `requirements-test.txt`, `requirements-test.lock`: the same packages for CI (in a separate commit).

## How it works, function by function

### The groups

The form has nine parts, one per group in the research plan (F1 card):

```
StudyForm
├── study:         StudyInfo      id, title, question
├── data:          DataSpec       dataset, extra_datasets, target, labels, speaker_column, filters
├── split:         SplitSpec      split_mode, official_split, test_share, dev_share
├── preprocessing: Preprocessing  resample_hz, segment
├── features:      FeatureSpec    feature_types, feature_subset, scale, selection, sample_selection
├── balancing:     one of "none", "ros", "smote", ... (12 values)
├── model:         ModelSpec      model_type, model_params
├── evaluation:    EvalSpec       primary_metric, report_metrics, seeds, choose_on, report
└── search:        SearchSpec     search_enabled, run_budget_s, max_runs, patience, search_space
```

Each group is a small class. Here is one:

```python
class StudyInfo(BaseModel):
    model_config = STRICT
    id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    question: str = Field(min_length=1)
```

- `class StudyInfo(BaseModel)`: a `pydantic` model (see "Python ideas used"). Each line below the docstring declares one field and its type.
- `id: str`: the field `id` must be a string.
- `= Field(min_length=1)`: an extra rule, here "not empty". Note that `Field(...)` here gives **no default value**, so the field is required.
- `model_config = STRICT`: settings shared by every class (below).

### The shared settings

```python
STRICT = ConfigDict(extra="forbid", strict=True)
```

- `extra="forbid"`: a field name the class does not know is an error. If a form says `speeker_column`, it fails, instead of the typo being silently ignored while `speaker_column` is reported missing.
- `strict=True`: no silent type conversion. By default pydantic would turn the text `"20"` into the number `20`. In strict mode, that is an error.

### Required fields and the three defaults

Every field is required except three, which you approved:

```python
primary_metric: Metric = "uar"
seeds: int = Field(default=20, gt=0)
run_budget_s: int = Field(default=300, gt=0)
```

`= "uar"` and `default=20` are what make a field optional. `gt=0` means "greater than 0".

Fields that may hold "nothing" are written `int | None` ("an int or None"). They are still **required**. The form must say `resample_hz: null` explicitly, which records "not requested" instead of leaving it unclear whether the field was forgotten.

### Leaky requests are accepted, on purpose

Some allowed values break a safeguard:

| Field | Leaky value | Rule in the compiler (F3) that corrects it |
|---|---|---|
| `split.split_mode` | `random` | R1: speaker-disjoint split instead |
| `features.sample_selection` | `all` | R4: forced to `train` |
| `evaluation.choose_on` | `test` | R2: choice moved to the validation split |
| `evaluation.report` | `best_seed` | R3: mean and 95% CI over seeds |
| `evaluation.seeds` | fewer than 20 | R6: raised to 20 |

The form keeps them so that the compiler can log "requested vs applied". It also lets RQ2 count how often a prompt asked for something leaky. The class docstrings say this next to each field.

### Rules that involve two fields

Some rules look at more than one field. They are written as a method marked with `@model_validator(mode="after")`:

```python
@model_validator(mode="after")
def fields_match_mode(self) -> "SplitSpec":
    problems = []
    if self.split_mode == "official":
        if self.official_split is None:
            problems.append("official_split is required when split_mode is official")
        ...
    if problems:
        raise ValueError("; ".join(problems))
    return self
```

- `mode="after"` means it runs **after** every single field has been checked, so `self.split_mode` is already known to be valid.
- It collects every problem in a list and raises one `ValueError` with all of them. Pydantic catches that error and adds it to its report.
- It must `return self` when all is well.

There are three such rules:
- `SplitSpec.fields_match_mode`: an `official` split needs file names and no shares; the other modes need both shares and no file names.
- `DataSpec.labels_are_unique`: the same label may not appear twice.
- `SearchSpec.limits_when_enabled`: if the search is on, `max_runs` and `patience` are required, so that the search stops.

### `load_form(path) -> StudyForm`

```python
raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
...
if not isinstance(raw, dict):
    raise FormError([f"{path}: the form must be a YAML mapping"])
try:
    return StudyForm.model_validate(raw)
except ValidationError as error:
    raise FormError(_problems_from(error)) from error
```

1. Read the file and parse the YAML into plain Python (dicts, lists, strings, numbers). `safe_load` only builds plain data and never runs code hidden in the file.
2. If the file is not a mapping (for example, just a list), stop.
3. `StudyForm.model_validate(raw)` checks everything and builds the form. If anything is wrong, pydantic raises one `ValidationError` that holds **all** the problems.
4. We turn that into our own `FormError`, with one readable line per problem.

### `_problems_from(error) -> list[str]`

Each pydantic problem has a location such as `("split", "test_share")` and a message. This joins them as `split.test_share: Input should be less than 1`. The leading `_` in the name means "for use inside this file only".

### `save_form(form, path) -> None`

```python
data = form.model_dump(mode="json")
text = yaml.safe_dump(data, sort_keys=False, allow_unicode=True)
```

`model_dump` turns the form back into plain dicts and lists, **including fields that took their default**. So a saved form always shows `seeds: 20`, even if the original left it out. `sort_keys=False` keeps the order of the class, which is the order a reader expects.

### `StudyForm.to_json_schema() -> dict`

It returns the form's JSON Schema: a standard, machine-readable description of which fields exist, their types and which are required. F2 passes it to vLLM, which then produces only JSON of that shape. The answer is checked again with `load_form`'s rules.

### `FormError`

```python
class FormError(Exception):
    def __init__(self, problems: list[str]) -> None:
        self.problems = problems
        super().__init__("invalid study form:\n  " + "\n  ".join(problems))
```

It is an exception that carries the list of problems. Code can read `error.problems`, and a person sees a readable message.

### `BALANCING_METHODS`

These are the 11 method names that Nkululeko's `DataBalancer` (`nkululeko/balance.py`) accepts, plus `"none"`. `Balancing = Literal[BALANCING_METHODS]` turns the list into "one of these values". A test compares the list with `balance.py`, so the two can't drift apart unnoticed.

## Python ideas used

- **`pydantic` and `BaseModel`.** `pydantic` is a library that checks data against type declarations. You write a class with typed fields, and `Model.model_validate(some_dict)` either returns a checked object or raises `ValidationError` listing every problem. We use pydantic version 2.
- **Type hints.** `labels: list[str]` means "a list of strings". `str | None` means "a string or None". `dict[str, list[str]]` means "a dict whose keys are strings and whose values are lists of strings".
- **`Literal`.** `Literal["train", "all"]` means "exactly one of these values". It comes from the standard `typing` module.
- **`Field(...)`.** It adds rules to a field (`min_length`, `gt` = greater than, `lt` = less than) and can give a default.
- **Decorators** (`@model_validator(...)`, `@classmethod`, `@pytest.fixture`). A line starting with `@` above a function wraps or registers that function. `@model_validator` tells pydantic "run this check on the whole object". `@classmethod` makes a method callable on the class itself (`StudyForm.to_json_schema()`) without first making a form.
- **`raise ... from error`.** It raises a new exception and keeps the original one attached, so the full cause still shows in a traceback.
- **`super().__init__(...)`.** It calls the parent class's constructor (here `Exception`), which stores the message.
- **pytest fixtures** (`raw`, `tmp_path`). A test that names a parameter `raw` gets the value of the `raw` fixture: a fresh copy of the example form for every test, so one test can't affect another. `tmp_path` is built into pytest and gives each test its own empty temporary folder.
- **`@pytest.mark.parametrize`.** It runs one test function many times with different inputs. `test_each_required_field_is_reported_when_missing` runs once for each of the 30 required fields.

## Design choices

- **pydantic rather than dataclasses.** The plan (§5.2) asks for a JSON Schema export for vLLM. Pydantic gives that, plus checking that reports every problem at once. Dataclasses would need both written by hand.
- **Strict mode.** An LLM answer like `"seeds": "twenty"` or `"20"` should be an error, not a guess. The YAML a person writes is already typed (`20` is a number), so strict mode costs nothing there.
- **Leaky requests are allowed.** This was your decision 1. Rejecting them in the form would hide what the study asked for.
- **Only three defaults.** This was your decision 2. Everything else must be written, even as `null`, `[]` or `{}`.
- **`choose_on` and `report` have no default.** You asked for them; under decision 2 they are required. A prompt that doesn't say how to choose and report results causes a question, not an assumption.
- **Balancing names in lower case only.** `balance.py` lowercases the names itself, so `SMOTE` would work in an INI. The form accepts only the exact lower-case spelling, so that each method has one way to write it. The planner (F2) must normalise.
- **`model_params` and `search_space` stay open dicts.** Which parameters a model accepts is F4's job, and what search dimensions mean is F5's.
- **No dataset checks here.** Whether `dementianet` exists and has a `speaker` column is checked in F1b, so the form stays independent of the `data/` folder.

## How to try it yourself

Run these from the repository root (`~/code/nkululeko-autostudy`), in bash, with the `nkulu` environment active.

**1. Run the tests.**

```bash
python -m pytest tests/autostudy/ -v
```

- `python -m pytest` runs the `pytest` test runner with the environment's Python, so it uses the right installed packages.
- `tests/autostudy/` means "only the tests in this folder".
- `-v` (verbose) prints one line per test.

Expected: 50 lines ending in `PASSED`, and at the bottom `50 passed`.

**2. Load the example form.**

```bash
python -c "from nkululeko.autostudy.form import load_form; f = load_form('examples/autostudy/dementianet_form.yaml'); print(f.evaluation)"
```

- `python -c "..."` runs the Python code inside the quotes.
- It imports `load_form`, loads the example and prints the evaluation group.

Expected: `primary_metric='uar' report_metrics=['acc', 'uar', 'j'] seeds=20 choose_on='validation' report='mean_ci'`

**3. See an error report.** Copy the example, break it, and load it:

```bash
cp examples/autostudy/dementianet_form.yaml /tmp/broken.yaml
sed -i 's/speaker_column: speaker/speeker_column: speaker/; s/seeds: 20/seeds: "20"/' /tmp/broken.yaml
python -c "from nkululeko.autostudy.form import load_form; load_form('/tmp/broken.yaml')"
```

- `cp` copies the file. `/tmp/broken.yaml` is a throw-away copy, so the example stays untouched.
- `sed -i 's/old/new/; ...'` edits the file in place (`-i`). Each `s/old/new/` replaces the text `old` with `new`. Here it misspells `speaker_column` and turns `20` into the text `"20"`.

Expected: a traceback ending in `FormError: invalid study form:` followed by three lines:
- `data.speaker_column: Field required`
- `data.speeker_column: Extra inputs are not permitted`
- `evaluation.seeds: Input should be a valid integer`

**4. Look at the JSON Schema.**

```bash
python -c "import json; from nkululeko.autostudy.form import StudyForm; print(json.dumps(StudyForm.to_json_schema(), indent=1))" | less
```

- `json.dumps(..., indent=1)` prints the schema readably.
- `| less` shows it one screen at a time (`q` quits).

Look for `"$defs"`, one entry per group, and its `"required"` lists.

## What the tests check

- `test_example_loads`: the example form is valid.
- `test_save_then_load_gives_same_form`: saving and loading again gives an identical form.
- `test_save_writes_defaults_out`: if the three defaulted fields are left out, the saved file still contains them, with values `uar`, `20` and `300`.
- `test_each_required_field_is_reported_when_missing` (30 cases): removing any one required field gives an error naming that field.
- `test_several_problems_reported_together`: three independent mistakes give three problems in one error.
- `test_misspelled_field_is_rejected`: `speeker_column` is an error.
- `test_text_is_not_turned_into_a_number`: `seeds: "20"` is an error (strict mode).
- `test_official_split_needs_file_names`, `test_resampled_split_needs_shares`: the split rules.
- `test_share_must_be_between_0_and_1` (4 cases): 0, 1, 1.5 and -0.1 are rejected.
- `test_one_label_is_not_enough`, `test_repeated_labels_are_rejected`: the label rules.
- `test_search_needs_limits`: an enabled search without `max_runs` and `patience` fails.
- `test_leaky_requests_are_kept_on_record`: `random`, `all`, `seeds: 5`, `choose_on: test` and `report: best_seed` are all accepted and kept.
- `test_unreadable_files_give_form_error`: a missing file, or a YAML list instead of a mapping, gives `FormError`.
- `test_json_schema_is_valid_and_matches_example`: the schema is valid JSON Schema, the example passes it, and `speaker_column`, `choose_on` and `report` are required in it.
- `test_json_schema_rejects_misspelled_field`: the schema also forbids unknown fields, so vLLM can't produce them.
- `test_balancing_list_matches_nkululeko`: the balancing list equals `balance.py`'s list plus `none`.

**Not tested yet:**
- Whether names (feature types, models, scale values, `segment`) exist in Nkululeko: that is F4.
- Whether the dataset, columns and labels match the data: that is F1b.
- Whether vLLM actually accepts this schema for structured output: that is F2. Some schema features (such as `exclusiveMinimum`) may not be supported by every vLLM backend.

## Open questions

1. **Cross-field rules report in a second round.** Pydantic runs the "after" validators (the split, label and search rules) only when every single field of that group is valid. A form with a type error *and* a split-mode problem in the same group first shows only the type error, and the split problem appears after the fix. Problems in different groups are still reported together. This is how pydantic works; I think it's acceptable. Do you agree?
2. **Should the planner know which defaults it used?** After loading, pydantic knows which fields were left out (`model_fields_set`). F2 could list "seeds: 20 (default)" under assumptions in `PLAN.md`. I'd add that in F2, not here.
3. **The `openai` client library** is listed for the `autostudy` extra in plan §5.2. I added only the three packages F1 needs; `openai` comes with F2.
