# CLAUDE.md: autostudy on Nkululeko

This is abou's fork of Nkululeko (upstream: github.com/felixbur/nkululeko). On branch `autostudy` we build a new module, `nkululeko/autostudy/`. It turns a plain-language description of a speech pathology study into a Nkululeko experiment, runs it, improves it, and reports the result with a 95% confidence interval. The work is for an Interspeech 2027 paper (deadline 9 February 2027).

Full plan: `docs/autostudy/RESEARCH_PLAN.md`. This file gives the rules every coding session must follow.

## 1. How we work together (most important)

abou must understand and confirm **every** piece of code before it is merged. Never skip these steps.

1. **One feature at a time.** Work on one item from the build list (Section 5) per branch, named `feat/<id>-<short-name>` (e.g. `feat/F1-form`) and started from `autostudy`. Keep each change small, about 100 to 300 lines of new code. If a feature is bigger, split it and say so.
2. **Design before code.** Before writing any code, tell abou in plain English:
   - what you will build and why;
   - which files you will create or change;
   - every function or class: its name, inputs, outputs and what it does;
   - which tests will prove that it works.

   Then **wait for abou to say go**. If abou changes the design, follow the change.
3. **Write simple code.** Plain, readable Python. Type hints and a docstring on every function and class. Short functions. Names that say what things are. Comments where the *why* is not obvious. No clever one-liners, metaprogramming or unnecessary abstraction. Prefer the standard library and packages Nkululeko already uses.
4. **Test it.** Add tests under `tests/autostudy/`, run them, and show abou the command and the result. Never weaken or skip a test to make it pass.
5. **Explain it in writing.** For every feature, write `docs/autostudy/explained/<id>-<name>.md` using the template in Section 7. Quote the important lines of code and explain them. Assume abou knows basic Python but not every library or advanced feature. Explain every Python concept the code uses that a beginner might not know (for example decorators, `pydantic` models, `dataclass`, `Protocol`, generators, context managers).
6. **Let abou check it.** Give abou the commands to run the tests and a small example themselves. Explain each command part by part: what the program is, what each flag does, and what output to expect. Never give a bare list of commands to copy. Answer questions until abou confirms.
7. **Merge only after abou's OK.** Open a pull request from the feature branch into `autostudy` (not into upstream) with a summary and a link to the explanation file. abou merges. Never merge, push to `autostudy` or force-push without abou's explicit OK.

When abou asks "why?", answer with the reason, not with a repeat of the code. When you are unsure about a fact (a library API, a paper detail, a dataset field), say so and check it; do not guess.

## 2. Project rules that the code must respect

These are research decisions. Do not change them, and do not add options that switch them off.

- **No paid LLMs.** The tool uses only open-weights models running locally through a vLLM server (OpenAI-compatible API). No Anthropic, OpenAI or other paid API calls in the code. The `openai` Python package may be used only as a client for the local vLLM server.
- **The LLM only reads language.** It (a) fills the study form from the prompt and writes `PLAN.md`, and (b) proposes one change per loop step from a fixed list. It never writes INI text that is run, never writes code, never sees audio and never sees test scores.
- **Validity is enforced by rules, always.** The compiler adds the safeguards S1 to S8 every time (Section 4). The shipped tool has **no switch** that turns them off. The unguarded comparison used in the paper lives in the separate evaluation repository, never in this module.
- **The test set is locked.** INI files written for the search phase must not contain the path of the test file at all. The test set is used once, at the end, and every use is counted in the manifest.
- **No silent defaults.** If a required form field is missing, stop and ask. If a request cannot be mapped to an existing Nkululeko option, list it as unsupported; never drop it silently.
- **Do not change Nkululeko's behaviour for existing users.** New code goes in `nkululeko/autostudy/`. Changes to Nkululeko's core are allowed only as small, separately useful fixes (the planned upstream PRs, Section 6) and only after abou agrees.
- **No PDF parsing.** Papers are not read by the tool. A person writes the study prompt.
- **Every feature must be new.** Before building something, check that Nkululeko does not already do it (search the code and docs). If it partly exists, reuse it.

## 3. Repository facts

- **Base:** branch `autostudy` started from upstream `main` at commit `dd9a014` (version 1.14.13). Merge upstream `main` regularly during development. When paper experiments start (about mid-January 2027), tag the branch `paper-freeze`; after that, no upstream merges.
- **Environment:** the A100 server, conda environment `nkulu` (Python 3.12), Nkululeko installed with `pip install -e .`. abou's login shell is csh, so work in bash.
- **Running an experiment:** `python -m nkululeko.nkululeko --config <file.ini>`.
- **Tests:** `pytest tests/autostudy/` while working; `pytest tests/` before a pull request. CI also runs `pytest --cov=nkululeko --cov-branch tests/`.
- **Formatting:** upstream CI runs `black` and `isort`. Run both on changed files before committing.
- **Config defaults table:** if you add a `config_val()` call anywhere in `nkululeko/`, run `python scripts/gen_defaults_table.py --write`, or the CI check fails.
- **Upstream conventions** (from `.claude/nkululeko/SKILL.md`): tests for new functions, docstrings, PEP 8, utilities in `nkululeko/utils/`.
- **Useful existing pieces:** dataset recipes in `data/*/` (each has `descr.yml`); author INIs for the dementia paper in `data/dementianet/exp.ini`, `data/dementiabank/exp.ini` and `examples/exp_dementianet_praat_xgb.ini`; `EXP.save_test` writes test predictions to disk; `docs/source/config_defaults_reference.md` lists every config key.

## 4. Safeguards (always on)

| ID | Safeguard |
|---|---|
| S1 | Train, validation and test are speaker-disjoint; checked by an assertion after every split, including official splits |
| S2 | Any cross-validation folds are grouped by speaker |
| S3 | Test lock: search INIs never reference the test file; released once; access counter in the manifest |
| S4 | Final results over 20 seeds; mean, SD and 95% CI; never the best seed |
| S5 | Shuffled-label null runs with a permutation p-value |
| S6 | Feature ranking and selection on training data only (`EXP.sample_selection = train`) |
| S7 | UAR and Youden's J next to accuracy; majority-class baseline; warning if predictions collapse to one class |
| S8 | Number of test speakers and CI width in every report; "under-powered" flag |

## 5. Build order

Module layout and interfaces are in Section 5 of the research plan. Build in this order, one branch each:

1. **F1** study form (`form.py`) and dataset registry (`registry.py`)
2. **F4** INI key and value validator (`validate.py`)
3. **S1/S4** speaker-disjoint splits and seeds (`splits.py`)
4. **F3** rule-based compiler with refusal rules R1 to R9 (`compiler.py`, `rules.py`)
5. **F6** runner with 300-second timeout (`runner.py`), **F8** manifest (`manifest.py`), **S3** test lock
6. **F11** metrics and statistics, **S5** null runs (`stats.py`)
7. **F2** LLM planner (`planner.py`, `llm/`)
8. **F5** self-adjusting loop and proposers (`loop.py`, `proposer.py`, `space.py`)
9. **F7** report (`report.py`) and CLI (`cli.py`)
10. **F9** recipes (MODMA, EATD fix), **F10** in-fold top-k selection

Tests that use an LLM must use recorded responses (`llm/replay.py`), never a live server, so they run anywhere.

## 6. Upstream pull requests

Small fixes go to `felixbur/nkululeko` as separate pull requests, each on its own branch started from **upstream `main`** (not from `autostudy`), so they never contain this file or the autostudy module. Planned: PR-A config-key check, PR-B speaker-grouped CV, PR-C SVM `gamma` bug, PR-D EATD/MODMA recipes, PR-E in-fold feature selection, PR-F extra metrics. The full module (PR-G) goes upstream only after the paper is submitted and after discussing it with the maintainers. Never open an upstream pull request without abou's explicit OK.

## 7. Template for `docs/autostudy/explained/<id>-<name>.md`

```markdown
# <ID>: <name>

## What it does, in plain words
2 to 5 sentences. Which problem it solves and where it sits in the pipeline.

## Files
- `path/file.py`: one line per file.

## How it works, function by function
For each class and function: what goes in, what comes out, and the steps.
Quote the important lines and explain them line by line.

## Python ideas used
Short explanations of any library or language feature a beginner may not know.

## Design choices
What we chose, what the alternatives were, and why.

## How to try it yourself
Each command, with every part explained and the output to expect.

## What the tests check
Each test in one sentence. Also say what is NOT tested yet.

## Open questions
Anything abou should decide or check.
```

## 8. Writing style for explanations

Plain English, full sentences, short paragraphs. Define a term the first time it appears. Prefer a small concrete example to an abstract description. No unexplained jargon.
