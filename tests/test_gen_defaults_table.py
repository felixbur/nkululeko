"""Tests for scripts/gen_defaults_table.py — the config_val() defaults scanner."""

import ast
import importlib.util
import json
import pathlib

import pytest

SCRIPT_PATH = (
    pathlib.Path(__file__).resolve().parent.parent / "scripts" / "gen_defaults_table.py"
)


def _load_module():
    spec = importlib.util.spec_from_file_location("gen_defaults_table", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def gdt():
    return _load_module()


def _rows_from_source(gdt, source):
    tree = ast.parse(source)
    visitor = gdt.ConfigValVisitor("fake.py")
    visitor.visit(tree)
    return visitor.rows


class TestConfigValVisitor:
    def test_extracts_literal_section_key_default(self, gdt):
        rows = _rows_from_source(
            gdt, "self.util.config_val('MODEL', 'n_jobs', '8')\n"
        )
        assert len(rows) == 1
        row = rows[0]
        assert row["method"] == "config_val"
        assert row["namespace"] == "'MODEL'"
        assert row["key"] == "'n_jobs'"
        assert row["default"] == "'8'"
        assert row["default_is_literal"] is True

    def test_non_literal_default_rendered_as_source(self, gdt):
        rows = _rows_from_source(
            gdt, "self.util.config_val('MODEL', 'device', cuda)\n"
        )
        assert len(rows) == 1
        assert rows[0]["default"] == "cuda"
        assert rows[0]["default_is_literal"] is False

    def test_non_literal_section_and_key_rendered_as_placeholders(self, gdt):
        rows = _rows_from_source(
            gdt, "self.util.config_val(section_name, key_name, '8')\n"
        )
        assert len(rows) == 1
        row = rows[0]
        assert row["namespace"] == "<section_name>"
        assert row["key"] == "<key_name>"
        assert row["default"] == "'8'"
        assert row["default_is_literal"] is True

    def test_config_val_data_maps_to_data_namespace(self, gdt):
        rows = _rows_from_source(
            gdt, "self.util.config_val_data(self.name, 'target_tables', False)\n"
        )
        assert len(rows) == 1
        assert rows[0]["namespace"] == "DATA.<self.name>"
        assert rows[0]["key"] == "'target_tables'"

    def test_config_val_data_with_literal_dataset_name(self, gdt):
        rows = _rows_from_source(
            gdt, "util.config_val_data('emodb', 'type', 'audformat')\n"
        )
        assert len(rows) == 1
        assert rows[0]["namespace"] == "DATA.'emodb'"

    def test_ignores_unrelated_calls(self, gdt):
        rows = _rows_from_source(gdt, "self.util.debug('hello')\nprint('x')\n")
        assert rows == []

    def test_ignores_calls_with_too_few_args(self, gdt):
        rows = _rows_from_source(gdt, "self.util.config_val('MODEL', 'n_jobs')\n")
        assert rows == []

    def test_ignores_keyword_argument_calls(self, gdt):
        rows = _rows_from_source(
            gdt, "self.util.config_val(section='MODEL', key='n_jobs', default='8')\n"
        )
        assert rows == []


class TestFindInconsistencies:
    def test_flags_differing_defaults_for_same_namespace_key(self, gdt):
        rows = [
            {"namespace": "'MODEL'", "key": "'device'", "default": "'cpu'"},
            {"namespace": "'MODEL'", "key": "'device'", "default": "cuda"},
        ]
        grouped = gdt.group_by_namespace_key(rows)
        inconsistent = gdt.find_inconsistencies(grouped)
        assert ("'MODEL'", "'device'") in inconsistent

    def test_does_not_flag_matching_defaults(self, gdt):
        rows = [
            {"namespace": "'MODEL'", "key": "'n_jobs'", "default": "'8'"},
            {"namespace": "'MODEL'", "key": "'n_jobs'", "default": "'8'"},
        ]
        grouped = gdt.group_by_namespace_key(rows)
        inconsistent = gdt.find_inconsistencies(grouped)
        assert inconsistent == {}


class TestRenderDocument:
    def test_includes_title_and_table(self, gdt):
        rows = [
            {
                "namespace": "'MODEL'",
                "key": "'n_jobs'",
                "default": "'8'",
                "file": "nkululeko/models/model.py",
                "line": 39,
            }
        ]
        doc = gdt.render_document(rows)
        assert doc.startswith("# Config Defaults Reference")
        assert "| Namespace | Key | Default | Source |" in doc
        assert "n_jobs" in doc

    def test_links_back_to_ini_file(self, gdt):
        doc = gdt.render_document([])
        assert "ini_file.md" in doc

    def test_deterministic_for_equal_but_distinct_input(self, gdt):
        """Two content-equal (but distinct-object) row lists must render identically.

        Guards against hidden nondeterminism (e.g. dict/set iteration order)
        that could make --check flap between otherwise-identical CI runs.
        """

        def make_rows():
            return [
                {
                    "namespace": "'MODEL'",
                    "key": "'n_jobs'",
                    "default": "'8'",
                    "file": "nkululeko/models/model.py",
                    "line": 39,
                }
            ]

        first = gdt.render_document(make_rows())
        second = gdt.render_document(make_rows())
        assert first == second


class TestScanRealCodebase:
    """Smoke tests against the actual nkululeko/ source tree."""

    def test_only_scans_git_tracked_files(self, gdt):
        files = gdt.tracked_python_files()
        assert len(files) > 100
        assert all(f.startswith("nkululeko/") and f.endswith(".py") for f in files)

    def test_scan_finds_known_call_sites(self, gdt):
        rows = gdt.scan()
        assert len(rows) > 100
        namespace_keys = {(r["namespace"], r["key"]) for r in rows}
        assert ("'MODEL'", "'n_jobs'") in namespace_keys
        assert ("'MODEL'", "'C_val'") in namespace_keys

    def test_render_markdown_produces_a_table(self, gdt):
        rows = gdt.scan()
        table_md = gdt.render_markdown(rows)
        assert "| Namespace | Key | Default | Source |" in table_md
        assert "n_jobs" in table_md

    def test_generated_reference_file_matches_current_code(self, gdt):
        """Guards against committing a stale docs/source/config_defaults_reference.md."""
        rows = gdt.scan()
        expected = gdt.render_document(rows)
        assert gdt.OUTPUT_DOC.exists(), (
            "docs/source/config_defaults_reference.md is missing; run "
            "python scripts/gen_defaults_table.py --write"
        )
        actual = gdt.OUTPUT_DOC.read_text()
        assert actual == expected, (
            "docs/source/config_defaults_reference.md is stale; run "
            "python scripts/gen_defaults_table.py --write"
        )


def _access_rows(gdt, source):
    """Run the ConfigAccessVisitor on a code snippet; return (section, key, kind) rows."""
    visitor = gdt.ConfigAccessVisitor("fake.py")
    visitor.visit(ast.parse(source))
    return [(r["section"], r["key"], r["kind"]) for r in visitor.rows]


class TestConfigAccessVisitor:
    """The key-inventory scanner finds keys read in any of five ways."""

    def test_config_val_methods_give_kinds(self, gdt):
        source = (
            "util.config_val('MODEL', 'C_val', '1')\n"
            "util.config_val_bool('EXP', 'save', False)\n"
            "util.config_val_list('FEATS', 'type', [])\n"
        )
        assert _access_rows(gdt, source) == [
            ("MODEL", "c_val", "any"),  # lower-cased, as ConfigParser does
            ("EXP", "save", "bool"),
            ("FEATS", "type", "list"),
        ]

    def test_config_val_with_two_args_is_still_a_key(self, gdt):
        # The Markdown scanner needs a default; the inventory only needs the key.
        assert _access_rows(gdt, "util.config_val('MODEL', 'n_jobs')\n") == [
            ("MODEL", "n_jobs", "any")
        ]

    def test_direct_subscript(self, gdt):
        rows = _access_rows(gdt, "name = self.config['EXP']['name']\n")
        assert rows == [("EXP", "name", "any")]

    def test_section_get(self, gdt):
        rows = _access_rows(gdt, "config['EXP'].get('lodo', 'False')\n")
        assert rows == [("EXP", "lodo", "any")]

    def test_in_section(self, gdt):
        rows = _access_rows(gdt, "if 'root' not in config['EXP']: pass\n")
        assert rows == [("EXP", "root", "any")]

    def test_configparser_methods(self, gdt):
        source = (
            "config.has_option('MODEL', 'type')\n" "config.getboolean('EXP', 'save')\n"
        )
        assert _access_rows(gdt, source) == [
            ("MODEL", "type", "any"),
            ("EXP", "save", "bool"),
        ]

    def test_plain_dict_get_is_not_a_section(self, gdt):
        # optim_config.get("model", "mlp") reads a dict, not section "model".
        assert _access_rows(gdt, "optim_config.get('model', 'mlp')\n") == []

    def test_unrelated_subscripts_are_ignored(self, gdt):
        assert _access_rows(gdt, "x = table['a']['b']\n") == []

    def test_fstring_key_becomes_pattern(self, gdt):
        rows = _access_rows(gdt, "util.config_val('FEATS', f'{ft}.model', None)\n")
        assert rows == [("FEATS", "*.model", "any")]

    def test_unknown_section_or_key_is_none(self, gdt):
        source = (
            "util.config_val(section, 'no_reuse', False)\n"
            "util.config_val('MODEL', param, None)\n"
            "util.config_val('MODEL', f'{x}', None)\n"
        )
        assert _access_rows(gdt, source) == [
            (None, "no_reuse", "any"),
            ("MODEL", None, "any"),
            ("MODEL", None, "any"),
        ]

    def test_config_val_data_is_a_dataset_key(self, gdt):
        visitor = gdt.ConfigAccessVisitor("fake.py")
        visitor.visit(
            ast.parse("util.config_val_data(self.name, 'audio_path', './')\n")
        )
        row = visitor.rows[0]
        assert (row["section"], row["key"], row["dataset"]) == (
            "DATA",
            "audio_path",
            True,
        )


class TestBuildInventory:
    def _row(self, section, key, kind="any", dataset=False):
        return {
            "section": section,
            "key": key,
            "kind": kind,
            "dataset": dataset,
            "where": "f.py: x",
        }

    def test_sorts_rows_into_keys_patterns_dataset_keys_and_unresolved(self, gdt):
        rows = [
            self._row("EXP", "name"),
            self._row("FEATS", "*.model"),
            self._row("DATA", "split_strategy", dataset=True),
            self._row("DATA", "", dataset=True),  # DATA.<db> itself: not a key
            self._row(None, "no_reuse"),
        ]
        inventory = gdt.build_inventory(rows)
        assert inventory["sections"]["EXP"]["keys"] == {"name": "any"}
        assert inventory["sections"]["FEATS"]["patterns"] == ["*.model"]
        assert inventory["dataset_keys"] == {"split_strategy": "any"}
        assert inventory["unresolved"] == ["f.py: x"]

    def test_disagreeing_kinds_fall_back_to_any(self, gdt):
        rows = [self._row("EXP", "save", "bool"), self._row("EXP", "save", "any")]
        assert gdt.build_inventory(rows)["sections"]["EXP"]["keys"] == {"save": "any"}

    def test_agreeing_kinds_are_kept(self, gdt):
        rows = [self._row("EXP", "save", "bool"), self._row("EXP", "save", "bool")]
        assert gdt.build_inventory(rows)["sections"]["EXP"]["keys"] == {"save": "bool"}

    def test_open_sections_are_listed_with_reasons(self, gdt):
        inventory = gdt.build_inventory([])
        assert set(inventory["open_sections"]) == {"FLAGS", "OPTIM"}
        assert all(reason for reason in inventory["open_sections"].values())

    def test_render_is_deterministic_json(self, gdt):
        rows = [self._row("EXP", "name"), self._row("EXP", "root")]
        first = gdt.render_inventory(gdt.build_inventory(rows))
        second = gdt.render_inventory(gdt.build_inventory(list(reversed(rows))))
        assert first == second
        assert json.loads(first)["sections"]["EXP"]["keys"] == {
            "name": "any",
            "root": "any",
        }


@pytest.fixture(scope="module")
def inventory(gdt):
    """The key inventory of the real nkululeko/ source tree."""
    return gdt.build_inventory(gdt.scan_access())


class TestRealKeyInventory:
    """Smoke tests against the actual nkululeko/ source tree."""

    def test_contains_keys_only_read_directly(self, inventory):
        sections = inventory["sections"]
        assert "name" in sections["EXP"]["keys"]
        assert "root" in sections["EXP"]["keys"]
        assert "databases" in sections["DATA"]["keys"]
        assert "features" in sections["FEATS"]["keys"]

    def test_contains_config_val_keys(self, inventory):
        assert "c_val" in inventory["sections"]["MODEL"]["keys"]
        assert inventory["sections"]["EXP"]["keys"]["save"] in ("bool", "any")

    def test_contains_dataset_keys(self, inventory):
        assert "split_strategy" in inventory["dataset_keys"]
        assert "absolute_path" in inventory["dataset_keys"]

    def test_generated_key_inventory_matches_current_code(self, gdt, inventory):
        """Guards against committing a stale nkululeko/config_keys.json."""
        assert gdt.OUTPUT_KEYS.exists(), (
            "nkululeko/config_keys.json is missing; run "
            "python scripts/gen_defaults_table.py --write"
        )
        assert gdt.OUTPUT_KEYS.read_text() == gdt.render_inventory(inventory), (
            "nkululeko/config_keys.json is stale; run "
            "python scripts/gen_defaults_table.py --write"
        )
