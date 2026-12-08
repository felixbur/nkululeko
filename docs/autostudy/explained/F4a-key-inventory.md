# F4a: config key inventory

## What it does, in plain words

Nkululeko is configured with INI files. If you misspell a key (`scael = standard` instead of `scale = standard`), nothing complains: Nkululeko asks for `scale`, doesn't find it, and quietly uses the default. To catch such mistakes, a tool first needs a list of **every key Nkululeko reads**.

F4a builds that list. It extends the existing script `scripts/gen_defaults_table.py`, which already scans Nkululeko's source code for `config_val(...)` calls. Now the script also finds keys read in four other ways, and writes the result to `nkululeko/config_keys.json`. The validator (F4b) reads that file. This branch starts from upstream `main` and contains no autostudy code, so it can later become the first half of upstream PR-A.

## Files

- `scripts/gen_defaults_table.py`: the new scanner `ConfigAccessVisitor`, and `build_inventory` and `render_inventory`; `--write` and `--check` now cover both generated files.
- `nkululeko/config_keys.json`: the generated inventory (429 lines). Never edit it by hand.
- `tests/test_gen_defaults_table.py`: 20 new tests (37 in the file now).
- `.github/workflows/config_defaults_reference.yml`: the CI check also runs when the JSON changes, and shows its diff when it is stale.
- `pyproject.toml`, `setup.py`: ship the JSON with the package (`package_data`).
- `.gitignore`: `!nkululeko/config_keys.json`, because upstream ignores every `*.json` file.

The Markdown table `docs/source/config_defaults_reference.md` is **unchanged**: same scanner, same output.

## How it works, function by function

### Why `config_val` calls are not enough

Nkululeko reads its config in five ways:

| How | Example in the code |
|---|---|
| `config_val*(...)` | `self.util.config_val("FEATS", "scale", False)` |
| `config["S"]["k"]` | `self.config["EXP"]["name"]` (`experiment.py:49`) |
| `config["S"].get("k", default)` | `config["EXP"].get("lodo", "False")` (`multidb.py`) |
| `"k" in config["S"]` | `if "root" not in config["EXP"]` (`predict.py`) |
| `config.has_option("S", "k")` and friends | |

The old script only saw the first. Seventeen keys are read only in the other ways, including the most basic ones: `EXP.name`, `EXP.root`, `DATA.databases` and `FEATS.features`. A list without them would flag every INI file.

### How the scanner reads code without running it

The script uses Python's `ast` module ("abstract syntax tree"). `ast.parse(text)` turns source code into a tree of objects, one per piece of syntax. For `config["EXP"]["name"]`, the tree is roughly:

```
Subscript(                      <- ...["name"]
  value=Subscript(              <- config["EXP"]
    value=Name("config"),
    slice=Constant("EXP")),
  slice=Constant("name"))
```

A "visitor" class walks this tree. For each kind of node (a call, a subscript, a comparison), Python calls a method named `visit_<Kind>`. So `visit_Subscript` sees every `[...]`, and so on.

### `ConfigAccessVisitor`

```python
def visit_Subscript(self, node):
    # 4. config["S"]["k"] (read or write)
    self.generic_visit(node)
    inner = node.value
    if isinstance(inner, ast.Subscript) and _is_config(inner.value):
        section = _literal_text(inner.slice)
        if section is not None:
            self._add(node, section, _key_pattern(node.slice), "any")
```

- `self.generic_visit(node)` first visits everything inside this node, so nested expressions are found too.
- `inner = node.value` is the part before the last `[...]`. If that is itself a `[...]` on something called `config`, then this is `config["S"]["k"]`.
- `_is_config(node)` is True if the expression's text contains "config" (`self.util.config`, `glob_conf.config`, …).
- `_literal_text` returns the text of a plain string, or None if the section is a variable.

`visit_Call` handles `config_val*()`, `config["S"].get("k")`, and `config.has_option("S", "k")` / `getboolean` / `get`. One rule needs explaining:

```python
section = _literal_text(args[0])
if section is not None and section.isupper():
```

`optim_config.get("model", "mlp")` also looks like `config.get(section, key)`, but `optim_config` is a plain dict and "model" is not a section. Real section names are upper case (`EXP`, `MODEL`), so only those count.

`visit_Compare` handles `"k" in config["S"]` and `"k" not in config["S"]`.

Each find becomes a row: section, key, kind of value, whether it's a per-dataset key, and where it was found.

### `_key_pattern(node)`

```python
if isinstance(node, ast.JoinedStr):
    parts = []
    for value in node.values:
        constant = _literal_text(value)
        parts.append(constant if constant is not None else "*")
    pattern = "".join(parts).lower()
    return None if pattern.strip("*") == "" else pattern
```

- A plain string key gives itself, in **lower case**. Python's `ConfigParser` lower-cases key names when it reads an INI file, so `C_val` in the code and `c_val` in the file are the same key.
- An f-string (`ast.JoinedStr`) is a mix of fixed text and `{...}` parts filled in at run time. Each `{...}` becomes `*`, so `f"{ft}.model"` becomes the pattern `*.model`. The validator will match keys against it with `fnmatch` (shell-style patterns).
- An f-string with no fixed text (`f"{x}"`) says nothing about the key, so it gives None.

### Kinds of value

```python
KIND_BY_METHOD = {
    "config_val": "any",
    "config_val_bool": "bool",
    "config_val_list": "list",
    "config_val_data": "any",
}
```

`config_val_bool` treats only `true`, `1` and `yes` as True; anything else, including the typo `Ture`, quietly becomes False. Recording `bool` lets the validator insist on a real boolean. If a key is read as `bool` in one place and as plain text in another, `_merge_kind` falls back to `any`, so the validator never rejects a value that some part of Nkululeko accepts.

### `build_inventory(access_rows) -> dict`

It sorts the rows into five parts:

| Part | What goes there | Example |
|---|---|---|
| `sections` → `keys` | known section + known key, with its kind | `EXP.name: any`, `EXP.save: bool` |
| `sections` → `patterns` | known section + f-string key | `FEATS: ["*.model"]` |
| `dataset_keys` | keys read with `config_val_data` (written `DATA.<db>.<key>` in an INI) | `split_strategy`, `audio_path` |
| `open_sections` | sections where any key is valid, with the reason | `FLAGS`, `OPTIM` |
| `unresolved` | reads whose section or key is only known at run time | `nkululeko/models/model.py: self.context.config['MODEL'][param]` |

It also adds `EXTRA_KEYS`: an allowlist for valid keys the scanner can't find. It is empty, because no shipped INI needed it (see below).

### `render_inventory(inventory) -> str`

It writes the dict as JSON with `sort_keys=True` and a fixed indent, so the same code always gives exactly the same text. Without that, `--check` in CI could fail at random.

### `main()`

`--write` writes both files. `--check` compares both with what the code would produce, names each stale file, and exits with code 1 if either is stale. CI runs this.

## Python ideas used

- **`ast` and `NodeVisitor`.** `ast.parse` turns code into a tree; a `NodeVisitor` subclass calls `visit_<Kind>(node)` for every node of that kind. `ast.unparse(node)` turns a node back into source text.
- **`isinstance(x, ast.Subscript)`.** It checks which kind of syntax a node is.
- **`defaultdict(lambda: defaultdict(set))`.** A dict that creates missing entries on first use. Here `keys["EXP"]["name"].add("any")` works even if neither `"EXP"` nor `"name"` was seen before. `lambda: ...` is a tiny function with no name.
- **Sets** for the kinds of a key: adding the same kind twice keeps one copy.
- **`json.dumps(..., sort_keys=True, indent=2)`.** It writes JSON with keys in a fixed order.
- **pytest fixtures with `scope="module"`.** The real inventory is built once for the whole test file instead of once per test, because scanning all of Nkululeko takes a few seconds.

## Design choices

- **JSON, not YAML.** CI runs this script with a bare Python, with nothing installed. `json` is in the standard library and `yaml` is not. (We agreed on YAML in the design; I switched for this reason.)
- **No line numbers in the JSON.** The Markdown table lists `file:line` for each read, so it goes stale whenever a line moves. The JSON lists only what matters to a validator, so it changes only when keys change. The `unresolved` entries name the file and the expression, not the line.
- **Writes count as reads.** `config["AUGMENT"]["sample_selection"] = "train"` is also recorded. Code sets a key because some other code reads it.
- **Patterns instead of guesses.** `f"{ft}.model"` becomes `*.model` rather than being dropped or expanded into guessed names.
- **Unresolved reads are listed, not resolved.** We agreed on this (decision 4). An allowlist entry with a reason handles any valid key a shipped INI uses that the scanner misses.
- **The Markdown output is untouched.** The new scanner runs beside the old one, so the reference table and its tests are unaffected.

## How to try it yourself

Run these from the repository root, in bash, with the `nkulu` environment active, on branch `feat/F4a-key-inventory`.

**1. Run the script's tests.**

```bash
python -m pytest tests/test_gen_defaults_table.py -v
```

- `tests/test_gen_defaults_table.py` holds the old tests (17) and the new ones (20).
- `-v` prints one line per test.

Expected: `37 passed`. The new tests are in the classes `TestConfigAccessVisitor`, `TestBuildInventory` and `TestRealKeyInventory`.

**2. Check that both generated files are up to date.**

```bash
python scripts/gen_defaults_table.py --check
```

- `--check` regenerates both files in memory and compares them with the files on disk, without writing anything.

Expected:
```
docs/source/config_defaults_reference.md is up to date.
nkululeko/config_keys.json is up to date.
```

**3. Look up a few keys.**

```bash
python -c "
import json
inv = json.load(open('nkululeko/config_keys.json'))
print(inv['sections']['EXP']['keys']['name'])
print(inv['sections']['FEATS']['patterns'])
print(inv['dataset_keys']['split_strategy'])
print('scael' in inv['sections']['FEATS']['keys'])
"
```

- `json.load` reads the file into Python dicts and lists.
- Each line looks up one part of the inventory.

Expected:
```
any
['*.model']
any
False
```

The last line shows how a typo gets caught: `scael` is not a key of `FEATS`.

## What the tests check

**`TestConfigAccessVisitor`** (small code snippets):
- `config_val`, `config_val_bool` and `config_val_list` give kinds `any`, `bool` and `list`, and key names are lower-cased.
- `config_val` with only two arguments still counts as a key.
- `config["EXP"]["name"]`, `config["EXP"].get("lodo")`, `"root" not in config["EXP"]`, `config.has_option(...)` and `config.getboolean(...)` are each found.
- `optim_config.get("model", "mlp")` (a plain dict) and `table["a"]["b"]` (not a config) are ignored.
- `f"{ft}.model"` becomes `*.model`.
- An unknown section or key becomes None.
- `config_val_data` gives a per-dataset key.

**`TestBuildInventory`:**
- Rows land in `keys`, `patterns`, `dataset_keys` and `unresolved`.
- The `DATA.<db>` path itself (key `""`) is not a key.
- Disagreeing kinds fall back to `any`; agreeing kinds are kept.
- `FLAGS` and `OPTIM` are open sections, each with a reason.
- The JSON output doesn't depend on the order of the rows.

**`TestRealKeyInventory`** (the real Nkululeko code):
- It contains the directly read keys `EXP.name`, `EXP.root`, `DATA.databases` and `FEATS.features`.
- It contains `config_val` keys (`MODEL.c_val`) and the dataset keys `split_strategy` and `absolute_path`.
- The committed `config_keys.json` matches the current code.

**Not tested here:**
- Using the inventory to check an INI: that's F4b.
- Whether the scanner misses a key some code reads in a sixth way. The check of all 265 shipped experiment INIs (below) is the evidence that it doesn't, for every key those files use.

## The check against all shipped INI files

Before committing, I checked every INI file in the repository against the inventory. There are 267 files. Two of them, `examples/data_roots.ini` and `tests/data_roots.ini`, are "data roots" files read by `util.py`, not experiment configs, so I left them out.

**Result: no key was wrongly flagged, so `EXTRA_KEYS` stays empty.** Every flagged key is one that Nkululeko really doesn't read. I checked each one by searching the source, and for removed keys the git history. The main ones:

| Key in the INI | Files | Why Nkululeko ignores it |
|---|---|---|
| `PLOT.best_model` | 51 | Reading it was removed in commit `ed623a98` (Aug 2025). `docs/source/ini_file.md` still documents it. |
| `RESAMPLE.sample_selection` | 24 | Nkululeko reads `EXP.sample_selection` |
| `EXPL.sample_selection` | 15 | same; this includes `data/dementianet/exp.ini` (see below) |
| `PLOT.sample_selection`, `SEGMENT.sample_selection` | 6, 1 | same |
| `DATA.<db>.testsplit` | 5 | no longer read (`test_size` is) |
| `MODEL.adm.ssl_feat_dim`, `MODEL.adm.phase_feat_dim` | 3 each | ADM works out these sizes from the features |
| `MODEL.c` | 2 | the key is `C_val` |
| `FEATS.scaler` | 2 | the key is `scale` |
| `DATA.audio_path`, `DATA.colnames` | 2 each | exist only per dataset (`DATA.<db>.audio_path`) |
| `DATA.<db>.files_table` | 2 | the key is `files_tables` |
| `DATA.test`, `DATA.test.absolute_path` (`data/ravdess/exp.ini`) | 2 | `test` is not in `databases`, so it's never loaded |
| `SEGMENT.segment_target`, `SEGMENT.target` | 2, 1 | the key is `SEGMENT.result` |
| `MODEL.gamma` | 1 | SVM `gamma` is hard-coded (the planned PR-C) |
| `FEATS.class_weight`, `MODEL.scale` | 1 each | wrong section (`MODEL.class_weight`, `FEATS.scale`) |
| `EXP.random_seed`, `EXP.no_reuse` | 1 each | wrong section (`MODEL.random_seed`, `DATA`/`FEATS.no_reuse`) |
| `DATA.stratify`, `DATA.min_duration_of_samples`, `DATA.testdb`, `DATA.<db>.root_folders`, `EXPL.bin_reals` | 1 each | not read (closest real keys: `DATA.balance`, `DATA.<db>.min_duration_of_sample`, `DATA.tests`, `DATA.root_folders`, `EXPL.<att>.bin_reals`) |

This list is useful evidence for PR-A: about 135 key uses in shipped files are silently ignored today.

## Open questions

1. **`data/dementianet/exp.ini` sets `[EXPL] sample_selection = all`**, which Nkululeko ignores. Feature ranking falls back to `EXP.sample_selection`, whose default in `feats_analyser.py` is also `all`. So the result is the same here, but the author's setting has no effect. This matters for S6: our compiler must write `EXP.sample_selection`, not `EXPL.sample_selection`.
2. **Should the ignored keys go upstream?** Fixing the 51 `PLOT.best_model` lines and the outdated line in `ini_file.md` would be a separate small upstream PR. I'd log it in the backlog for now.
3. **`black`:** upstream's `scripts/gen_defaults_table.py` and its test file are not `black`-formatted. I formatted only the new code and left upstream's lines alone, so an upstream PR shows only real changes.
