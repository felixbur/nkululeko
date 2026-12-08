#!/usr/bin/env python3
"""Generate docs/source/config_defaults_reference.md from config_val*() call sites.

Prototype for GitHub issue #47 ("Hard-coded default values scattered across
model and feature files"). Rather than moving ~450 inline defaults into a
central nkululeko/defaults.py (a large, invasive refactor with real risk of
introducing typos/behavior drift), this script treats the existing
config_val(section, key, default) call sites as the source of truth and
statically extracts them via the ast module into a reference table, written
wholesale to its own file: docs/source/config_defaults_reference.md.

That file is kept separate from the hand-written, user-facing ini_file.md
on purpose: this table's audience is contributors auditing defaults, not
end users writing a config, and its raw call-site dumps (including internal
per-dataset keys like DATA.<self.name>) would be noise in that document.
ini_file.md links to it instead.

As a side effect, cross-referencing every call site by (section, key) also
surfaces keys where different call sites disagree on the default value.
Some of those are genuine bugs (e.g. one file hardcoding 'cpu' where every
other file defaults to a runtime GPU-detecting variable); others are
legitimate, context-dependent choices (e.g. an SVM and an SVR reasonably
using different default C values). Treat the "inconsistent defaults"
section as a list of candidates worth a human look, not a bug list.

Only git-tracked files under nkululeko/ are scanned, via `git ls-files`,
so untracked scratch/WIP files never pollute the generated reference.

The same scan also writes a machine-readable key inventory,
nkululeko/config_keys.json: every INI key Nkululeko reads, by section, with
the kind of value it expects. Besides config_val*() calls it also finds keys
read directly from the config object (config["S"]["k"],
config["S"].get("k"), "k" in config["S"], config.has_option("S", "k")),
because several core keys (EXP.name, DATA.databases, FEATS.features) are
only read that way. Tools can use it to catch misspelled keys.

Usage:
    python scripts/gen_defaults_table.py             # print the doc to stdout
    python scripts/gen_defaults_table.py --write      # (re)write the reference file and key inventory
    python scripts/gen_defaults_table.py --check      # exit 1 if either file is stale (for CI)
"""

import argparse
import ast
import json
import pathlib
import subprocess
import sys
from collections import defaultdict

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
OUTPUT_DOC = REPO_ROOT / "docs" / "source" / "config_defaults_reference.md"
OUTPUT_KEYS = REPO_ROOT / "nkululeko" / "config_keys.json"

# method name -> name of its first (namespace) positional param.
# config_val_data's first param is a dataset name, not an [EXP]-style
# section, but it always resolves to a DATA.<dataset>.<key> config entry.
CONFIG_VAL_METHODS = {
    "config_val": "section",
    "config_val_bool": "section",
    "config_val_list": "section",
    "config_val_data": "dataset",
}


def _render(node):
    """Render an AST node as (text, is_literal).

    Literal nodes (strings, numbers, booleans, None, lists...) are rendered
    via repr() of their evaluated value. Anything else (a variable, an
    expression, a nested config_val() call) is rendered as its source text
    and flagged as non-literal, since we can't resolve it without running
    the program.
    """
    try:
        return repr(ast.literal_eval(node)), True
    except (ValueError, TypeError):
        return ast.unparse(node), False


class ConfigValVisitor(ast.NodeVisitor):
    def __init__(self, relpath):
        self.relpath = relpath
        self.rows = []

    def visit_Call(self, node):
        self.generic_visit(node)
        func = node.func
        if not isinstance(func, ast.Attribute) or func.attr not in CONFIG_VAL_METHODS:
            return
        method = func.attr
        # All call sites in the codebase currently pass (namespace, key,
        # default) positionally; skip anything that doesn't match so a
        # future refactor to keyword args fails loud (missing row) rather
        # than silently mis-attributing arguments.
        if len(node.args) < 3 or node.keywords:
            return

        namespace_node, key_node, default_node = node.args[:3]
        namespace_text, namespace_is_literal = _render(namespace_node)
        key_text, key_is_literal = _render(key_node)
        default_text, default_is_literal = _render(default_node)

        if method == "config_val_data":
            dataset_label = namespace_text if namespace_is_literal else f"<{namespace_text}>"
            namespace = f"DATA.{dataset_label}"
        else:
            namespace = namespace_text if namespace_is_literal else f"<{namespace_text}>"
        key = key_text if key_is_literal else f"<{key_text}>"

        self.rows.append(
            {
                "method": method,
                "namespace": namespace,
                "key": key,
                "default": default_text,
                "default_is_literal": default_is_literal,
                "file": self.relpath,
                "line": node.lineno,
            }
        )


def tracked_python_files():
    """Return sorted repo-relative paths of git-tracked *.py files under nkululeko/."""
    result = subprocess.run(
        ["git", "ls-files", "--", "nkululeko/*.py"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return sorted(line for line in result.stdout.splitlines() if line)


def scan():
    rows = []
    for relpath in tracked_python_files():
        path = REPO_ROOT / relpath
        try:
            tree = ast.parse(path.read_text(), filename=relpath)
        except SyntaxError as e:
            print(f"warning: could not parse {relpath}: {e}", file=sys.stderr)
            continue
        visitor = ConfigValVisitor(relpath)
        visitor.visit(tree)
        rows.extend(visitor.rows)
    return rows


# --- Key inventory -----------------------------------------------------------

# Sections whose keys are free-form: any key is valid there.
OPEN_SECTIONS = {
    "FLAGS": "flags.py runs one experiment per combination of the listed values; "
    "every key in the section is a parameter name",
    "OPTIM": "optimizationrunner.py treats every key in the section as a "
    "hyperparameter to search",
}

# Keys the scanner cannot find (read through a name built at run time) but
# that are valid. Each entry needs a reason. Format: (section, key): reason.
EXTRA_KEYS = {}

# The kind of value each config_val*() method expects.
KIND_BY_METHOD = {
    "config_val": "any",
    "config_val_bool": "bool",
    "config_val_list": "list",
    "config_val_data": "any",
}

# ConfigParser methods called as config.<method>(section, key).
CONFIGPARSER_METHODS = {
    "get": "any",
    "has_option": "any",
    "getboolean": "bool",
    "getint": "any",
    "getfloat": "any",
}


def _literal_text(node):
    """Return the text of a string constant, or None for anything else."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def _key_pattern(node):
    """Return a key name or pattern for a key node, or None if unknown.

    A plain string gives the key itself. An f-string gives a pattern with
    "*" for each part filled in at run time: f"{ft}.model" gives "*.model".
    Keys are lower-cased, as ConfigParser does when it reads an INI file.
    An f-string that is only a run-time part ("*") says nothing, so it gives
    None.
    """
    text = _literal_text(node)
    if text is not None:
        return text.lower()
    if isinstance(node, ast.JoinedStr):
        parts = []
        for value in node.values:
            constant = _literal_text(value)
            parts.append(constant if constant is not None else "*")
        pattern = "".join(parts).lower()
        return None if pattern.strip("*") == "" else pattern
    return None


def _is_config(node):
    """True if an expression looks like the config object, e.g. self.util.config."""
    return "config" in ast.unparse(node).lower()


class ConfigAccessVisitor(ast.NodeVisitor):
    """Find every place where an INI key is read, in any of five ways.

    Each row records the section (None if unknown), the key or key pattern
    (None if unknown), the expected kind of value, whether it is a per-dataset
    key (DATA.<db>.<key>) and where it was found.
    """

    def __init__(self, relpath):
        self.relpath = relpath
        self.rows = []

    def _add(self, node, section, key, kind, dataset=False):
        self.rows.append(
            {
                "section": section,
                "key": key,
                "kind": kind,
                "dataset": dataset,
                "where": f"{self.relpath}: {ast.unparse(node)}",
            }
        )

    def visit_Call(self, node):
        self.generic_visit(node)
        func = node.func
        if not isinstance(func, ast.Attribute):
            return
        args = node.args
        # 1. util.config_val*(section, key, ...)
        if func.attr in KIND_BY_METHOD and len(args) >= 2:
            dataset = func.attr == "config_val_data"
            section = "DATA" if dataset else _literal_text(args[0])
            self._add(
                node, section, _key_pattern(args[1]), KIND_BY_METHOD[func.attr], dataset
            )
        # 2. config["S"].get("k", ...)
        elif (
            func.attr == "get"
            and isinstance(func.value, ast.Subscript)
            and _is_config(func.value.value)
            and args
        ):
            section = _literal_text(func.value.slice)
            self._add(node, section, _key_pattern(args[0]), "any")
        # 3. config.get("S", "k"), config.has_option("S", "k"), ...
        # Only upper-case section names count, so that a plain dict such as
        # optim_config.get("model", "mlp") is not mistaken for a section.
        elif (
            func.attr in CONFIGPARSER_METHODS
            and _is_config(func.value)
            and len(args) >= 2
        ):
            section = _literal_text(args[0])
            if section is not None and section.isupper():
                self._add(
                    node,
                    section,
                    _key_pattern(args[1]),
                    CONFIGPARSER_METHODS[func.attr],
                )

    def visit_Subscript(self, node):
        # 4. config["S"]["k"] (read or write)
        self.generic_visit(node)
        inner = node.value
        if isinstance(inner, ast.Subscript) and _is_config(inner.value):
            section = _literal_text(inner.slice)
            if section is not None:
                self._add(node, section, _key_pattern(node.slice), "any")

    def visit_Compare(self, node):
        # 5. "k" in config["S"]
        self.generic_visit(node)
        if len(node.ops) != 1 or not isinstance(node.ops[0], (ast.In, ast.NotIn)):
            return
        target = node.comparators[0]
        if isinstance(target, ast.Subscript) and _is_config(target.value):
            section = _literal_text(target.slice)
            if section is not None:
                self._add(node, section, _key_pattern(node.left), "any")


def scan_access():
    """Return the ConfigAccessVisitor rows for every tracked nkululeko/ file."""
    rows = []
    for relpath in tracked_python_files():
        path = REPO_ROOT / relpath
        try:
            tree = ast.parse(path.read_text(), filename=relpath)
        except SyntaxError:
            continue  # scan() already warns about unparsable files
        visitor = ConfigAccessVisitor(relpath)
        visitor.visit(tree)
        rows.extend(visitor.rows)
    return rows


def _merge_kind(kinds):
    """One kind for a key read in several places: agree, or fall back to 'any'."""
    return kinds.pop() if len(kinds) == 1 else "any"


def build_inventory(access_rows):
    """Turn access rows into the key inventory (a plain, JSON-ready dict)."""
    keys = defaultdict(lambda: defaultdict(set))  # section -> key -> kinds
    patterns = defaultdict(set)  # section -> key patterns
    dataset_keys = defaultdict(set)  # key or pattern -> kinds
    unresolved = set()
    for row in access_rows:
        section, key = row["section"], row["key"]
        if row["dataset"]:
            if key is None:
                unresolved.add(row["where"])
            elif key != "":  # key "" reads DATA.<db> itself: the dataset's path
                dataset_keys[key].add(row["kind"])
        elif section is None or key is None:
            unresolved.add(row["where"])
        elif "*" in key:
            patterns[section].add(key)
        else:
            keys[section][key].add(row["kind"])
    for (section, key), _reason in EXTRA_KEYS.items():
        keys[section][key.lower()].add("any")

    sections = {}
    for section in sorted(set(keys) | set(patterns)):
        sections[section] = {
            "keys": {
                k: _merge_kind(kinds) for k, kinds in sorted(keys[section].items())
            },
            "patterns": sorted(patterns[section]),
        }
    return {
        "sections": sections,
        "dataset_keys": {
            k: _merge_kind(kinds) for k, kinds in sorted(dataset_keys.items())
        },
        "open_sections": dict(sorted(OPEN_SECTIONS.items())),
        "extra_keys": {
            f"{s}.{k}": reason for (s, k), reason in sorted(EXTRA_KEYS.items())
        },
        "unresolved": sorted(unresolved),
    }


def render_inventory(inventory):
    """Render the key inventory as JSON text (stable order, ends with a newline)."""
    header = {
        "_comment": "Auto-generated by scripts/gen_defaults_table.py. Do not edit "
        "by hand - run `python scripts/gen_defaults_table.py --write` to refresh."
    }
    return json.dumps({**header, **inventory}, indent=2, sort_keys=True) + "\n"


def group_by_namespace_key(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["namespace"], row["key"])].append(row)
    return grouped


def find_inconsistencies(grouped):
    """(namespace, key) pairs whose call sites disagree on the default value."""
    inconsistent = {}
    for ns_key, entries in grouped.items():
        defaults = {e["default"] for e in entries}
        if len(defaults) > 1:
            inconsistent[ns_key] = entries
    return inconsistent


def render_markdown(rows):
    """Render the inconsistency list and the full defaults table (body only)."""
    grouped = group_by_namespace_key(rows)
    inconsistent = find_inconsistencies(grouped)

    lines = []

    if inconsistent:
        lines.append(
            f"**⚠ {len(inconsistent)} key(s) have inconsistent defaults across call sites:**"
        )
        lines.append("")
        for (namespace, key), entries in sorted(inconsistent.items()):
            detail = ", ".join(f"`{e['default']}` ({e['file']}:{e['line']})" for e in entries)
            lines.append(f"* `{namespace}.{key}`: {detail}")
        lines.append("")

    lines.append("| Namespace | Key | Default | Source |")
    lines.append("|---|---|---|---|")
    for namespace, key in sorted(grouped.keys()):
        entries = grouped[(namespace, key)]
        default_vals = sorted({e["default"] for e in entries})
        default_cell = " / ".join(f"`{d}`" for d in default_vals)
        sources = ", ".join(f"{e['file']}:{e['line']}" for e in entries[:3])
        if len(entries) > 3:
            sources += f", +{len(entries) - 3} more"
        lines.append(f"| {namespace} | {key} | {default_cell} | {sources} |")

    return "\n".join(lines) + "\n"


def render_document(rows):
    """Render the complete standalone reference document."""
    header = (
        "# Config Defaults Reference\n\n"
        f"_Auto-generated by `scripts/gen_defaults_table.py` from {len(rows)} "
        f"`config_val*()` call sites across `nkululeko/`. Do not edit by hand - "
        f"run `python scripts/gen_defaults_table.py --write` to refresh._\n\n"
        "This is a contributor-facing cross-check, not user documentation - see "
        "[ini_file.md](ini_file.md) for the hand-written configuration guide. "
        '"Inconsistent defaults" below are candidates worth a human look, not '
        "necessarily bugs: some reflect genuinely different, context-appropriate "
        "choices (e.g. an SVM and an SVR using different default C values).\n\n"
    )
    return header + render_markdown(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write",
        action="store_true",
        help="(re)write docs/source/config_defaults_reference.md and nkululeko/config_keys.json",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="exit 1 if either generated file is out of date (for CI)",
    )
    args = parser.parse_args()

    rows = scan()
    document = render_document(rows)
    keys_json = render_inventory(build_inventory(scan_access()))
    outputs = [(OUTPUT_DOC, document), (OUTPUT_KEYS, keys_json)]

    if args.check:
        stale = [p for p, text in outputs if not p.exists() or p.read_text() != text]
        for path in stale:
            print(
                f"{path.relative_to(REPO_ROOT)} is stale; run "
                "`python scripts/gen_defaults_table.py --write`",
                file=sys.stderr,
            )
        if stale:
            sys.exit(1)
        for path, _text in outputs:
            print(f"{path.relative_to(REPO_ROOT)} is up to date.")
        return

    if args.write:
        for path, text in outputs:
            path.write_text(text)
            print(f"Updated {path}")
    else:
        print(document)


if __name__ == "__main__":
    main()
