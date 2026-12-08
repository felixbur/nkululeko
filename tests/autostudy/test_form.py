"""Tests for nkululeko/autostudy/form.py (F1a: the study form)."""

import copy
from pathlib import Path

import jsonschema
import pytest
import yaml

from nkululeko.autostudy.form import (
    BALANCING_METHODS,
    FormError,
    StudyForm,
    load_form,
    save_form,
)
from nkululeko.balance import DataBalancer

REPO = Path(__file__).resolve().parents[2]
EXAMPLE = REPO / "examples" / "autostudy" / "dementianet_form.yaml"

# Fields that have a default and may therefore be left out.
FIELDS_WITH_DEFAULTS = {
    ("evaluation", "primary_metric"),
    ("evaluation", "seeds"),
    ("search", "run_budget_s"),
}


@pytest.fixture
def raw() -> dict:
    """The example form as a plain dict, fresh for every test."""
    return yaml.safe_load(EXAMPLE.read_text(encoding="utf-8"))


def write_yaml(data: dict, folder: Path) -> Path:
    """Write a dict as a YAML form into a temporary folder; return its path."""
    path = folder / "form.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return path


def problems_for(data: dict, folder: Path) -> list[str]:
    """Load a form that must be invalid and return its list of problems."""
    with pytest.raises(FormError) as caught:
        load_form(write_yaml(data, folder))
    return caught.value.problems


def required_field_paths() -> list[tuple[str, str]]:
    """List every (group, field) pair of the example form that has no default.

    A top-level field without a group (such as balancing) gets field "".
    """
    raw_form = yaml.safe_load(EXAMPLE.read_text(encoding="utf-8"))
    paths = []
    for group, value in raw_form.items():
        if isinstance(value, dict):
            paths.extend((group, field) for field in value)
        else:
            paths.append((group, ""))
    return [path for path in paths if path not in FIELDS_WITH_DEFAULTS]


def test_example_loads():
    form = load_form(EXAMPLE)
    assert form.data.dataset == "dementianet"
    assert form.data.speaker_column == "speaker"


def test_save_then_load_gives_same_form(tmp_path):
    form = load_form(EXAMPLE)
    save_form(form, tmp_path / "copy.yaml")
    assert load_form(tmp_path / "copy.yaml") == form


def test_save_writes_defaults_out(raw, tmp_path):
    for group, field in FIELDS_WITH_DEFAULTS:
        del raw[group][field]
    form = load_form(write_yaml(raw, tmp_path))
    save_form(form, tmp_path / "saved.yaml")
    saved = yaml.safe_load((tmp_path / "saved.yaml").read_text(encoding="utf-8"))
    assert saved["evaluation"]["primary_metric"] == "uar"
    assert saved["evaluation"]["seeds"] == 20
    assert saved["search"]["run_budget_s"] == 300


@pytest.mark.parametrize("group, field", required_field_paths())
def test_each_required_field_is_reported_when_missing(raw, tmp_path, group, field):
    if field:
        del raw[group][field]
        expected = f"{group}.{field}"
    else:
        del raw[group]
        expected = group
    problems = problems_for(raw, tmp_path)
    assert any(p.startswith(f"{expected}:") for p in problems), problems


def test_several_problems_reported_together(raw, tmp_path):
    del raw["data"]["speaker_column"]
    raw["evaluation"]["seeds"] = 0
    raw["balancing"] = "magic"
    problems = problems_for(raw, tmp_path)
    assert len(problems) == 3
    assert any(p.startswith("data.speaker_column:") for p in problems)
    assert any(p.startswith("evaluation.seeds:") for p in problems)
    assert any(p.startswith("balancing:") for p in problems)


def test_misspelled_field_is_rejected(raw, tmp_path):
    raw["data"]["speeker_column"] = "speaker"
    problems = problems_for(raw, tmp_path)
    assert any(p.startswith("data.speeker_column:") for p in problems)


def test_text_is_not_turned_into_a_number(raw, tmp_path):
    raw["evaluation"]["seeds"] = "20"
    problems = problems_for(raw, tmp_path)
    assert any(p.startswith("evaluation.seeds:") for p in problems)


def test_official_split_needs_file_names(raw, tmp_path):
    raw["split"]["official_split"] = None
    problems = problems_for(raw, tmp_path)
    assert any("official_split is required" in p for p in problems)


def test_resampled_split_needs_shares(raw, tmp_path):
    raw["split"]["split_mode"] = "speaker_resample"
    raw["split"]["official_split"] = None
    problems = problems_for(raw, tmp_path)
    assert any("test_share and dev_share are required" in p for p in problems)


@pytest.mark.parametrize("share", [0.0, 1.0, 1.5, -0.1])
def test_share_must_be_between_0_and_1(raw, tmp_path, share):
    raw["split"].update(
        split_mode="speaker_resample",
        official_split=None,
        test_share=share,
        dev_share=0.1,
    )
    problems = problems_for(raw, tmp_path)
    assert any(p.startswith("split.test_share:") for p in problems)


def test_one_label_is_not_enough(raw, tmp_path):
    raw["data"]["labels"] = ["dementia"]
    problems = problems_for(raw, tmp_path)
    assert any(p.startswith("data.labels:") for p in problems)


def test_repeated_labels_are_rejected(raw, tmp_path):
    raw["data"]["labels"] = ["dementia", "dementia"]
    problems = problems_for(raw, tmp_path)
    assert any("labels must not repeat" in p for p in problems)


def test_search_needs_limits(raw, tmp_path):
    raw["search"]["search_enabled"] = True
    problems = problems_for(raw, tmp_path)
    assert any("max_runs and patience are required" in p for p in problems)


def test_leaky_requests_are_kept_on_record(raw, tmp_path):
    """The form accepts leaky requests; the compiler corrects them later."""
    raw["split"].update(
        split_mode="random", official_split=None, test_share=0.2, dev_share=0.1
    )
    raw["features"]["sample_selection"] = "all"
    raw["evaluation"].update(seeds=5, choose_on="test", report="best_seed")
    form = load_form(write_yaml(raw, tmp_path))
    assert form.split.split_mode == "random"
    assert form.features.sample_selection == "all"
    assert form.evaluation.seeds == 5
    assert form.evaluation.choose_on == "test"
    assert form.evaluation.report == "best_seed"


def test_unreadable_files_give_form_error(tmp_path):
    with pytest.raises(FormError):
        load_form(tmp_path / "missing.yaml")
    bad = tmp_path / "list.yaml"
    bad.write_text("- just\n- a list\n", encoding="utf-8")
    with pytest.raises(FormError):
        load_form(bad)


def test_json_schema_is_valid_and_matches_example(raw):
    schema = StudyForm.to_json_schema()
    jsonschema.Draft202012Validator.check_schema(schema)
    jsonschema.validate(raw, schema)
    assert "speaker_column" in schema["$defs"]["DataSpec"]["required"]
    assert {"choose_on", "report"} <= set(schema["$defs"]["EvalSpec"]["required"])


def test_json_schema_rejects_misspelled_field(raw):
    bad = copy.deepcopy(raw)
    bad["data"]["speeker_column"] = "speaker"
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(bad, StudyForm.to_json_schema())


def test_balancing_list_matches_nkululeko():
    supported = DataBalancer().get_supported_methods()
    nkululeko_methods = {m for group in supported.values() for m in group}
    assert set(BALANCING_METHODS) == nkululeko_methods | {"none"}
