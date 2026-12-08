"""The study form: a fixed, typed description of one study.

The form sits between the language side and the rule side. The LLM planner
(F2) or a person fills it in, and the compiler (F3) turns it into INI files.
This file only checks that the form is complete and well-formed. It does not
check names against Nkululeko (that is F4) or against the dataset (that is
the registry, F1b).

The form may hold requests that break a safeguard, such as a random split or
choosing settings on the test set. The compiler corrects those every time and
logs what was asked next to what was applied. Rejecting them here would lose
the record of what the study asked for.

Only three fields have defaults (``evaluation.primary_metric``,
``evaluation.seeds`` and ``search.run_budget_s``); every other field is
required. ``save_form`` writes every field out, so no default stays hidden.
"""

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

# The values Nkululeko's DataBalancer accepts (nkululeko/balance.py), plus
# "none". A test keeps this list in step with balance.py.
BALANCING_METHODS = (
    "none",
    "ros",
    "smote",
    "adasyn",
    "borderlinesmote",
    "svmsmote",
    "clustercentroids",
    "randomundersampler",
    "editednearestneighbours",
    "tomeklinks",
    "smoteenn",
    "smotetomek",
)

Metric = Literal["acc", "uar", "j", "f1", "auc", "mcc"]
Balancing = Literal[BALANCING_METHODS]

# Every model below shares these settings:
# - extra="forbid": a misspelled field name is an error, never ignored.
# - strict=True: no silent type changes, e.g. the text "20" is not a number.
STRICT = ConfigDict(extra="forbid", strict=True)


class FormError(Exception):
    """A form could not be read or is invalid. Lists every problem found."""

    def __init__(self, problems: list[str]) -> None:
        self.problems = problems
        super().__init__("invalid study form:\n  " + "\n  ".join(problems))


class StudyInfo(BaseModel):
    """Free-text description of the study, used in the report."""

    model_config = STRICT
    id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    question: str = Field(min_length=1)


class DataSpec(BaseModel):
    """Which data to use and which columns hold the label and the speaker."""

    model_config = STRICT
    dataset: str = Field(min_length=1)
    extra_datasets: list[str]
    target: str = Field(min_length=1)
    labels: list[str] = Field(min_length=2)
    # Required with no default: the speaker-disjoint checks (S1) need it.
    speaker_column: str = Field(min_length=1)
    # Column name -> values to keep, e.g. {"task": ["picture"]}.
    filters: dict[str, list[str]]

    @model_validator(mode="after")
    def labels_are_unique(self) -> "DataSpec":
        """Reject a label list that names the same class twice."""
        if len(set(self.labels)) != len(self.labels):
            raise ValueError("labels must not repeat")
        return self


class OfficialSplit(BaseModel):
    """CSV file names of a dataset's official train, dev and test parts."""

    model_config = STRICT
    train: str = Field(min_length=1)
    dev: str = Field(min_length=1)
    test: str = Field(min_length=1)


class SplitSpec(BaseModel):
    """How to split the data.

    "random" ignores speakers. It is accepted so that the request is on
    record; the compiler replaces it with a speaker-disjoint split (rule R1).
    """

    model_config = STRICT
    split_mode: Literal["official", "speaker_resample", "random"]
    official_split: OfficialSplit | None
    test_share: float | None = Field(gt=0, lt=1)
    dev_share: float | None = Field(gt=0, lt=1)

    @model_validator(mode="after")
    def fields_match_mode(self) -> "SplitSpec":
        """An official split needs file names; a resampled split needs shares."""
        problems = []
        if self.split_mode == "official":
            if self.official_split is None:
                problems.append(
                    "official_split is required when split_mode is official"
                )
            if self.test_share is not None or self.dev_share is not None:
                problems.append(
                    "test_share and dev_share must be null when split_mode is official"
                )
        else:
            if self.official_split is not None:
                problems.append(
                    f"official_split must be null when split_mode is {self.split_mode}"
                )
            if self.test_share is None or self.dev_share is None:
                problems.append(
                    f"test_share and dev_share are required when split_mode is {self.split_mode}"
                )
        if problems:
            raise ValueError("; ".join(problems))
        return self


class Preprocessing(BaseModel):
    """Audio preprocessing. null means "not requested"."""

    model_config = STRICT
    resample_hz: int | None = Field(gt=0)
    segment: str | None


class Selection(BaseModel):
    """Top-k feature selection, done inside the training data (F10)."""

    model_config = STRICT
    method: str = Field(min_length=1)
    k: int = Field(gt=0)


class FeatureSpec(BaseModel):
    """Which features to extract and how to scale and select them.

    sample_selection "all" ranks features on all data, which leaks the test
    set. It is accepted so that the request is on record; the compiler forces
    "train" (rule R4).
    """

    model_config = STRICT
    feature_types: list[str] = Field(min_length=1)
    feature_subset: list[str] | None
    scale: str | None
    selection: Selection | None
    sample_selection: Literal["train", "all"]


class ModelSpec(BaseModel):
    """The classifier and its parameters. F4 checks names and values."""

    model_config = STRICT
    model_type: str = Field(min_length=1)
    model_params: dict[str, str | int | float | bool]


class EvalSpec(BaseModel):
    """Metrics, seeds and how the study chooses and reports results.

    choose_on "test" and report "best_seed" are leaky requests. They are
    accepted so that they are on record; the compiler moves the choice to
    the validation split (rule R2) and reports mean and CI (rule R3). The
    same goes for fewer than 20 seeds (rule R6).
    """

    model_config = STRICT
    primary_metric: Metric = "uar"
    report_metrics: list[Metric] = Field(min_length=1)
    seeds: int = Field(default=20, gt=0)
    choose_on: Literal["validation", "test"]
    report: Literal["mean_ci", "best_seed"]


class SearchSpec(BaseModel):
    """Settings for the self-adjusting loop (F5). Never written to an INI."""

    model_config = STRICT
    search_enabled: bool
    run_budget_s: int = Field(default=300, gt=0)
    max_runs: int | None = Field(gt=0)
    patience: int | None = Field(gt=0)
    # Dimension name -> allowed values. F5 gives the names their meaning.
    search_space: dict[str, list[str | int | float | bool]]

    @model_validator(mode="after")
    def limits_when_enabled(self) -> "SearchSpec":
        """A search needs a run limit and a patience, so that it stops."""
        if self.search_enabled and (self.max_runs is None or self.patience is None):
            raise ValueError(
                "max_runs and patience are required when search_enabled is true"
            )
        return self


class StudyForm(BaseModel):
    """The whole study form: one field per group."""

    model_config = STRICT
    study: StudyInfo
    data: DataSpec
    split: SplitSpec
    preprocessing: Preprocessing
    features: FeatureSpec
    balancing: Balancing
    model: ModelSpec
    evaluation: EvalSpec
    search: SearchSpec

    @classmethod
    def to_json_schema(cls) -> dict:
        """Return the form's JSON Schema, for LLM structured output (F2)."""
        return cls.model_json_schema()


def _problems_from(error: ValidationError) -> list[str]:
    """Turn a pydantic error into lines like 'split.test_share: <message>'."""
    problems = []
    for item in error.errors():
        path = ".".join(str(part) for part in item["loc"])
        problems.append(f"{path or '(form)'}: {item['msg']}")
    return problems


def load_form(path: Path) -> StudyForm:
    """Read a YAML form and validate it.

    Raises FormError listing every problem, each with its field path.
    """
    try:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as error:
        raise FormError([f"cannot read {path}: {error}"]) from error
    if not isinstance(raw, dict):
        raise FormError([f"{path}: the form must be a YAML mapping"])
    try:
        return StudyForm.model_validate(raw)
    except ValidationError as error:
        raise FormError(_problems_from(error)) from error


def save_form(form: StudyForm, path: Path) -> None:
    """Write a form as YAML with every field written out, defaults included."""
    data = form.model_dump(mode="json")
    text = yaml.safe_dump(data, sort_keys=False, allow_unicode=True)
    Path(path).write_text(text, encoding="utf-8")
