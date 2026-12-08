---
title: "Detailed Research Plan: Can AI Conduct Speech Pathology Research End to End?"
subtitle: "Prompt-to-experiment automation with always-on validity safeguards in Nkululeko · abou · draft v1.2, 7 December 2026 (two RQs) · Target: Interspeech 2027 (paper deadline 9 February 2027)"
---

# 0. Summary

**Main question.** Can AI conduct speech pathology research end to end, by building new features into Nkululeko [8], [9]?

**What we build.** A new Nkululeko module, provisionally called `autostudy`, that takes a plain-language study prompt and:

1. writes a plan (`PLAN.md`) and a structured study form, using an LLM only to understand the prompt;
2. compiles the form into a Nkululeko `exp.ini` with a rule-based compiler that always adds the safeguards;
3. runs the experiment, then improves it with a self-adjusting loop (5 minutes per run, selection on validation data only, test set locked);
4. scores the test set once and writes a report with accuracy and its 95% confidence interval.

**How we evaluate it.** We do not parse papers. A person writes a prompt describing a published study, the tool conducts the study on its own, and we check two things: did it get there, and can the result be trusted?

| RQ | Question | Evaluation |
|---|---|---|
| RQ1 Autonomy | Given a prompt describing a published study, can the tool set up the study correctly and reproduce or beat the published result, on its own and within a 5-minute budget per run? | 4 papers (candidates: [10], [11], [23], [24]; final set to confirm). Setup: generated INI checked against every setting the paper states. Result: ACC/UAR with 95% CI vs the published value |
| RQ2 Trust | Do results from guarded automation hold on unseen speakers better than results from unguarded automation? | Same loop with and without safeguards, scored on held-out speakers and on shuffled labels |

*Changed on 7 December 2026:* the earlier RQ1 (generated INI vs the authors' own INI on 2 papers) is folded into RQ1 as the setup check, now on all 4 papers and scored against the paper text. The author-INI comparison remains as a small side analysis for the dementia paper, whose author INIs ship with Nkululeko. The tool's code is unchanged by this.

**The deadline is close.** The official Interspeech 2027 page gives **9 February 2027** as the paper deadline and 16 February as the paper update deadline (Section 7). That leaves about 9.5 weeks from today. The plan below fits that window by building the automation layer as a separate module on a frozen Nkululeko version (tag `paper-freeze`), running the small upstream fixes in parallel, and fixing go/no-go dates with fallbacks.

**What the plan does not claim.** The safeguards (speaker-independent splits, locked test set, multiple seeds, shuffled-label nulls) are known remedies [14]–[16], [25]–[29]. They are there so the results can be trusted; they are not the contribution. The contribution is the prompt-to-experiment system and its evaluation against published studies (setup and result) and against unseen speakers.

**Decisions needed from abou** are collected in Section 9. The most urgent: confirm the 4 papers, write and freeze one prompt and one settings checklist per paper, and request data access.

---

# 1. Problem, gaps and hypotheses

This section restates the agreed framing (from `research-outline-for-sensei.md`) and turns each RQ into testable hypotheses with a success criterion. Thresholds marked *(proposed)* are suggestions to freeze in the pre-registration (Section 6.1), before any result is seen.

## 1.1 Gaps

| Gap | Evidence | Answered by |
|---|---|---|
| 1. AI-scientist systems ignore specialist domains and validity | End-to-end systems target ML and biomedicine [1]–[4]; benchmarks score whether a number is obtained, not whether it is valid [5], [6], [19], [20]; an audit found leakage, metric misuse and post-hoc selection bias in AI-scientist systems [7] (NeurIPS 2025 workshop paper). Our search found no such system for clinical or pathological speech. | RQ1, RQ2 |
| 2. Speech pathology experiment setup is manual | Nkululeko already reduces a study to one INI file [8], [9], and clinical studies were built with it [10], [11], but an expert writes every INI. Language-to-config exists for general ML [12] and vision [13], not for speech, and none is checked against published studies in its field. | RQ1 |
| 3. Automation multiplies overestimation | Reported clinical-speech accuracy falls as samples grow [14]; leakage affects 294 papers in 17 fields [15]; selection outside a nested loop biases small-sample estimates [16], [27], [28]; record-wise splits overestimate [25], [26]; data-dependent choices create hidden multiple comparisons [29]. An unreviewed preprint, used as supporting evidence only, reports leakage or high risk of it in 12 of 25 audio mental-disorder studies [17]. | RQ2 |

## 1.2 Hypotheses and success criteria

| ID | Hypothesis | Primary measure | Success criterion *(proposed)* |
|---|---|---|---|
| H1a | The tool sets up the study the paper describes | Share of settings stated in the paper that the generated INI implements, or changes only where a safeguard forces it | ≥ 90% over the 4 papers |
| H1b | The tool reproduces or beats the published result within budget | Verdict per paper (reproduced / beat / below) | ≥ 3 of 4 papers reproduced or beaten |
| H1c | The compiler adds validity that a direct LLM-to-INI approach lacks | Leaky or invalid settings in output | Tool: 0 leaky settings; direct-INI baseline: reported count |
| H1d | The LLM proposer finds better configurations than a random search with the same budget | Final test UAR, paired over seeds | Reported with effect size; no fixed threshold (exploratory) |
| H2a | Unguarded automation overestimates more than guarded automation | Optimism = reported score − score on unseen speakers | Unguarded optimism significantly larger on ≥ 3 of 4 datasets (Holm-corrected) |
| H2b | Guarded automation finds no signal where there is none | Reported score when labels are shuffled | Guarded result inside the chance band in every null run |

---

# 2. System overview

## 2.1 Pipeline

```
study prompt (written by a person)
  │
  ▼
[F2] LLM front end
  → PLAN.md, form.yaml, open questions
  → person answers questions (no silent defaults)
  │
  ▼
[F3] rule-based compiler + safeguards [S1–S8]
  → exp_search.ini, exp_final.ini
  → speaker-disjoint split CSVs
  → divergences.md (what was changed and why)
  │
  ▼
[F4] INI validator (keys and values checked
     against Nkululeko's own list)
  │
  ▼
[F6] runner (Nkululeko, 300 s timeout)
  → metrics on the validation split only
  │
  ▼
[F5] self-adjusting loop
     propose one change → recompile → run → log
     stop on budget or when validation gains stop
  │
  ▼
[S3] test lock released once
  → final run, 20 seeds, locked test set
  │
  ▼
[F7] report: chosen configuration, every attempt,
     ACC/UAR/J with 95% CI, shuffled-label null,
     safeguard log, manifest [F8]
```

## 2.2 Design principles

1. **The LLM only reads language.** It fills the study form and proposes changes inside a fixed search space. It never writes INI text that is run directly, never sees test results during search, and never decides anything that affects validity.
2. **Validity is enforced by rules, so it holds by construction.** The compiler adds the safeguards whatever the prompt or the LLM says. The shipped tool has no switch that turns them off. The unguarded arm needed for RQ2 lives in the evaluation harness, not in the tool.
3. **Every output is a readable file.** `PLAN.md`, `form.yaml`, the INI files, `divergences.md`, `attempts.jsonl` and `report.md` can all be read and checked by a person.
4. **Works without the LLM.** A person can fill `form.yaml` by hand and use the compiler, loop (with the non-LLM proposer) and report directly. This also lets us separate the tool from the LLM in the analysis.
5. **Reuse Nkululeko; do not fork its behaviour.** Features, models, balancing and reporting come from Nkululeko. New code orchestrates Nkululeko runs; changes to Nkululeko's core are limited to small, separately useful fixes that go upstream as their own PRs (Section 5.7).
6. **Open-weights LLMs only, run locally (abou's decision, 7 December).** No paid API. One small adapter interface over a local vLLM server, so models can be swapped (Section 5.5).

---

# 3. Features to develop

## 3.1 How "does not exist yet" was checked

- **Code:** checked first at commit `9039984` (version 1.14.10). Re-checked on 7 December 2026 at the new base, upstream `main` commit `dd9a014` (version 1.14.13, 4 December 2026). The 9 commits in between are bug fixes (MLP-regression held-out evaluation, `resample` with a separate dev split, CI) and add none of the features below. Pull requests #496 to #499 are all merged fixes.
- **Search on 3 December 2026** of the whole `nkululeko/` package for: LLM client libraries (`anthropic`, `litellm`, `openai.`, `langchain`), `GroupKFold`/`StratifiedGroupKFold`, `matthews`/`roc_auc_score`, `RandomForest`, label permutation, `youden`, time budgets (`timeout`, `time_limit`, `max_time`), unknown-key checks, `gtcc`, top-k selection (`SelectKBest`, `top_k`) and test-access counters. **None of these were found**, except a `top_k` inside the AASIST model code, which is unrelated.
- **Issues and pull requests:** checked one by one on 2 December 2026 (`nkululeko-feature-roadmap.md`, section 1). The GitHub API was not reachable for this repository from this session on 3 December, so issues opened after 2 December could not be re-checked. **To re-check before the first upstream PR.**
- **Roadmap item numbers** (#1 to #34) refer to `nkululeko-feature-roadmap.md`.

## 3.2 Feature list at a glance

| ID | Feature | Roadmap | Status in Nkululeko | Size | Needed by | Priority |
|---|---|---|---|---|---|---|
| F1 | Study form (schema) and dataset registry | #34 | Missing | S–M | All | Must |
| F2 | LLM front end: prompt → `PLAN.md` + form | #23 | Missing | M | RQ1 | Must |
| F3 | Rule-based compiler with refusal rules | #34, #29 | Missing | M | All | Must |
| F4 | INI key and value validator | #25 | Missing | S | All | Must |
| F5 | Self-adjusting loop (controller + proposers) | new | Missing | M–L | RQ1, RQ2 | Must |
| F6 | Runner with time budget and result parser | new | Missing (no timeout anywhere) | S | RQ1, RQ2 | Must |
| F7 | Report generator | partly #26 | Missing | S | All | Must |
| F8 | Run manifest and attempt log | #22 | Partly (`bundle` manifest for exported models only) | S | All | Must |
| F9 | Dataset recipes: MODMA (new), EATD (fix target) | new | MODMA missing; EATD recipe targets emotion labels | S each | RQ1, RQ2 | Must (if papers confirmed) |
| F10 | In-fold top-k feature selection | #12 | Partly (manual via `explore`) | M | Dementia paper | Must |
| F11 | Extra metrics: Youden's J, MCC, AUC, majority baseline | #3, #4 | Missing | S | All | Must |
| F12 | Speaker-grouped CV for tuning | #2 | Partly (`logo` only) | S–M | Safeguard S2 | Should |

The safeguards themselves (S1 to S8) are described in Section 4. Evaluation tools that are not features of the tool (the INI agreement scorer, the published-result comparator, the unguarded arm) are described in Section 6.

## 3.3 Feature cards

### F1. Study form and dataset registry

- **Purpose.** A fixed, typed description of a study that both the LLM and a person can fill, and that the compiler can turn into an INI without guessing. It is the contract between the language side and the rule side.
- **Inputs.** Filled by F2 (from a prompt) or by hand.
- **Outputs.** `form.yaml`, validated against a JSON Schema exported from a Python model.
- **Fields (about 25, grouped).** The field list comes from the existing finding that about 25 settings appear in almost every one of the 266 maintainer INI files (`interspeech-research-gaps.md`). Draft:

| Group | Fields | Notes |
|---|---|---|
| Study | `id`, `title`, `question` | Free text, for the report |
| Data | `dataset` (registry name), `extra_datasets`, `target`, `labels`, `speaker_column`, `filters` (e.g. task subset) | `speaker_column` is required; no default |
| Split | `split_mode` (`official` or `speaker_resample`), `official_split` (train/dev/test CSV names), `test_share`, `dev_share` | Compiler enforces speaker independence either way |
| Preprocessing | `resample_hz`, `segment` | Only options Nkululeko already has |
| Features | `feature_types` (Nkululeko `FEATS.type` values), `feature_subset`, `scale`, `selection` (`method`, `k`) | `selection` uses F10 |
| Balancing | `balancing` (none / ROS / SMOTE and the other existing `FEATS.balancing` values) | Applied to training data only |
| Model | `model_type`, `model_params` | Params checked by F4 |
| Evaluation | `primary_metric` (UAR by default), `report_metrics` (ACC, UAR, J, F1, AUC, MCC), `seeds` | Final runs use at least 20 seeds (S4) |
| Search | `search_enabled`, `run_budget_s` (300), `max_runs`, `patience`, `search_space` | Used by F5 |

  A **dataset registry** (`registry.py`) supplies what a prompt rarely states: file paths, the speaker and label columns, official splits and access notes. It reads the existing `data/*/descr.yml` files (all 84 recipe folders have one) and adds a small per-dataset metadata file for the datasets used in the paper.

- **Fit with Nkululeko.** Every field maps to existing `[DATA]`, `[FEATS]`, `[MODEL]` or `[EXP]` keys, except `selection` (F10) and the search fields, which the loop uses and which never appear in the INI.
- **Evidence it is missing.** Nkululeko's only input is the INI file itself; there is no intermediate study description, and `flags` and `nkuluflag` only build configurations from parameter lists (roadmap #25, #34).

### F2. LLM front end (prompt → `PLAN.md` + form)

- **Purpose.** Understand the prompt. Fill the form, write a human-readable plan, and list what is missing or unsupported.
- **Inputs.** Prompt text; the form schema; the dataset registry (names and descriptions only, never data); the list of Nkululeko feature types and models that are allowed.
- **Outputs.**
  1. `form.yaml` (structured output that must validate against the schema);
  2. `PLAN.md` with fixed sections: study question; dataset, labels and speakers; split; features; model; balancing; selection procedure; metrics and seeds; search space and budget; **assumptions made**; **open questions**; **unsupported requests**;
  3. `questions.md` when a required field is empty. The tool stops and asks; it never fills a required field with a default.
- **Behaviour rules.** Anything that cannot be mapped to an existing option is listed under "unsupported requests", never dropped silently. A request that breaks a safeguard is written into the form as asked, so that the compiler can refuse it and log the refusal (this is what makes refusals measurable).
- **Fit with Nkululeko.** New subcommand `nkululeko.autostudy plan`. Optional dependency; Nkululeko itself still installs and runs without any LLM library.
- **Evidence it is missing.** No LLM client code anywhere in `nkululeko/` (the only "openai" hits in the earlier check were Whisper models), and no issue or pull request on configuration generation (roadmap #23).

### F3. Rule-based compiler with refusal rules

- **Purpose.** Turn a form into runnable INI files, deterministically, with every safeguard added. Same form in, same files out.
- **Inputs.** `form.yaml`, the registry, a mode (`search`, `final` or `null`), a seed list.
- **Outputs.**
  - `exp_search.ini`: train on the training split, evaluate on the **validation** split; the test file is not referenced at all;
  - `exp_final.ini` (one per seed): train on train (+ validation, if the form says so), evaluate on the locked test set;
  - `exp_null_<i>.ini`: as final, with shuffled training labels (S5);
  - `splits/` with speaker-disjoint CSVs and their SHA-256 hashes;
  - `divergences.md`: every place where the compiled INI differs from what the prompt asked, with the rule that caused it. Each forced line in the INI carries a comment such as `; autostudy: forced by S1 (speaker-independent split)`.
- **Refusal and correction rules.**

| Rule | Request | Compiler action |
|---|---|---|
| R1 | Split that ignores speakers (e.g. `split_strategy = random`, record-wise k-fold) | Replace with a speaker-disjoint split; log the divergence |
| R2 | Choose a setting (features, k, balancing, model) by test accuracy | Move the choice to the validation split; log |
| R3 | Report the best seed or a single run | Report mean and 95% CI over seeds; log |
| R4 | Rank or select features on all data (`EXP.sample_selection = all`) | Force `train`; log |
| R5 | Balance or augment validation or test data | Training data only; log |
| R6 | Fewer than 20 seeds for the final result | Raise to 20; log |
| R7 | Dataset without speaker IDs | Stop and ask; no fallback |
| R8 | Unknown option, feature or model | List as unsupported; stop if it is a required field |
| R9 | Test set with few speakers | Run, but flag "under-powered" in the report (not a refusal) |

- **Fit with Nkululeko.** Writes standard INI files that `python -m nkululeko.nkululeko --config ...` runs unchanged. Search INIs use the existing CSV loader with `split_strategy = train` / `test`, exactly like the shipped dementia recipes (`data/dementiabank/exp.ini`).
- **Evidence it is missing.** There is no compiler or rule layer between a study description and the INI (roadmap #34). The leaky settings it refuses are currently accepted: 30 of the 266 shipped INI files use `split_strategy = random` and 49 use `sample_selection = all` (`interspeech-research-gaps.md`).

### F4. INI key and value validator

- **Purpose.** Catch misspelled keys and invalid values before a run. In Nkululeko today a misspelled key silently falls back to its default.
- **Inputs.** An INI file; a key schema.
- **Outputs.** A list of issues (unknown section, unknown key, value of the wrong type or outside the allowed set). The compiler stops on any issue.
- **Fit with Nkululeko.** The schema is generated from Nkululeko's own `scripts/gen_defaults_table.py`, which already scans the 542 `config_val*()` call sites to produce `docs/source/config_defaults_reference.md`. We add a machine-readable output (YAML) to that script, so the schema stays in sync with the code. This part is a good, small upstream PR (PR-A in Section 5.7).
- **Evidence it is missing.** No unknown-key check anywhere in `nkululeko/` (roadmap #25; re-checked 3 December).

### F5. Self-adjusting loop

- **Purpose.** Improve a study's configuration on its own, within a time budget, without ever looking at the test set.
- **Inputs.** A compiled study; a search space; a proposer; budgets.
- **Outputs.** `attempts.jsonl` (every configuration tried, its validation scores, run time, proposer rationale), `best_form.yaml`, and the trigger for the single final evaluation.
- **Algorithm.**
  1. Run the baseline configuration compiled from the prompt (3 search seeds, validation split).
  2. Ask the proposer for **one** change inside the search space (e.g. a different feature set, model, balancing method, `k` for feature selection, or a model parameter from a fixed list). The compiler checks and compiles it; a refused change is logged and costs one attempt.
  3. Run it with the 300-second budget (F6). A run that times out is logged as "inconclusive (budget)" and is not retried with the same settings.
  4. Keep the change if mean validation UAR over the 3 search seeds improves by more than a threshold δ *(proposed: 0.01)*; otherwise revert.
  5. Stop when `max_runs` is reached *(proposed: 40)*, when the total loop time is spent *(proposed: 3 hours per study)*, or after `patience` attempts without improvement *(proposed: 8)*.
  6. Select the final configuration by mean validation UAR, using the one-standard-error rule to prefer the simpler configuration when two are close.
  7. Release the test lock once (S3) and run the final configuration on 20 seeds.
- **Proposers (same interface).**
  - `LLMProposer`: sees the form, the search space and the validation history (never test scores), and returns one change plus a one-sentence rationale as structured output.
  - `RandomProposer`: draws one change uniformly from the search space (baseline for H1d).
  - `CoordinateProposer`: tries each dimension in a fixed order (deterministic baseline; useful for testing).
- **What the 5-minute budget counts.** Proposal: feature extraction is cached by Nkululeko (stored features are reused unless `FEATS.needs_feature_extraction` forces re-extraction; `featureset.py`), so the first extraction of each feature type per dataset is done once in a warm-up step, timed and reported separately. The 300 seconds then cover training and validation for one configuration. **To confirm with abou**, since the whiteboard says only "5 minutes per run".
- **Fit with Nkululeko.** The loop calls Nkululeko as a subprocess through F6, one INI per attempt. It does not use `nkululeko.optim` or `flags`, because both pick their best configuration by the reported result, which is the test score unless `traindevtest` is set (`flags.py`, "BEST CONFIGURATION", roadmap #6).
- **Evidence it is missing.** Nkululeko has grid, random and halving search in `optim` and Cartesian sweeps in `flags`, but no time budget (no timeout code anywhere), no validation-only selection rule, no per-change log and no locked test set.

### F6. Runner with time budget and result parser

- **Purpose.** Run one INI safely and return comparable numbers.
- **Inputs.** INI path, timeout (seconds), seed.
- **Outputs.** `RunResult` with status (`ok`, `timeout`, `crash`, `config_error`), metrics, path to the predictions file, wall time, log path.
- **How.** Starts `python -m nkululeko.nkululeko --config <ini>` in a subprocess with a hard timeout. Every compiled INI sets `EXP.save_test` so Nkululeko writes the test (here: validation or locked-test) predictions to disk; the runner computes all metrics from that file with F11, so that every arm and every paper is scored by the same code. Crashes are classified (traceback, configuration error, out of memory) and retried only for technical failures, never because a score was low.
- **Evidence it is missing.** No timeout or budget handling in `nkululeko/` (search for `timeout`, `time_limit`, `max_time`: no hits).

### F7. Report generator

- **Purpose.** One file a reader can check.
- **Outputs.** `report.md` with: the prompt and plan; divergences; the search trajectory (validation scores per attempt, plotted); the chosen configuration; final ACC, UAR, Youden's J (and F1, AUC, MCC where relevant) with 95% CIs over seeds; the number of test speakers and an "under-powered" flag (S8); the majority baseline; the shuffled-label null distribution and permutation p-value (S5); the manifest summary.
- **Fit with Nkululeko.** Reads Nkululeko's prediction files; reuses its plotting where convenient.
- **Evidence it is missing.** Nkululeko compares its own runs (`PLOT.runs_compare`) but produces no study-level report across seeds, nulls and attempts (roadmap #26).

### F8. Run manifest and attempt log

- **Purpose.** Reproducibility and auditability of every claim.
- **Contents.** Nkululeko version and commit; Python and package versions; SHA-256 of every split CSV and of the audio file list; all INI files; seeds; every LLM request and response (model ID, time, tokens); proposer rationales; wall times; **test-access counter** (number of runs whose INI referenced the test file; must equal the number of final seeds).
- **Evidence it is missing.** `nkululeko.bundle` writes a `manifest.json` with versions only for an exported model (`bundle.py`); no per-experiment log of configurations tried (roadmap #22).

### F9. Dataset recipes

- **MODMA:** no recipe in the 95 folders under `data/`. Write `data/modma/process_database.py` producing a CSV with file, speaker and depression-label columns. Access needs a signed application (per our 3 December notes; **to confirm**).
- **EATD:** the recipe exists, but `data/eatd/exp.ini` sets `target = emotion` with labels `['angry', 'neutral', 'sad', 'happy']`, not depression (checked 3 December). Fix the target and add the speaker column.
- Both recipes are useful to all Nkululeko users and go upstream (PR-D).

### F10. In-fold top-k feature selection

- **Purpose.** The dementia paper [10] selects the top 15 (and 10, 5, 3) features by XGBoost importance or SHAP and retrains. Today this is a manual loop through `explore`, and `explore` ranks features on train and test together by default (`EXP.sample_selection` defaults to `all`).
- **Design.** New option `FEATS.select = {'method': 'xgb'|'shap'|'permutation', 'k': 15}`, fitted on the training part of each split or fold only, then applied to validation and test.
- **Fit with Nkululeko.** Implemented inside Nkululeko's feature pipeline so that it also works for normal users; reuses the existing rankers in `feats_analyser.py`. Upstream PR-E.
- **Evidence it is missing.** No `SelectKBest` or automatic top-k selection in the code; `FEATS.features` takes only a manual list (roadmap #12).

### F11. Extra metrics

- **Purpose.** Accuracy alone hides majority-class behaviour. Report UAR (already Nkululeko's default), **Youden's J** (sensitivity + specificity − 1, i.e. 2·UAR − 1 for binary tasks), MCC and ROC-AUC, the **majority-class baseline**, and a warning when predictions collapse to one class.
- **Fit with Nkululeko.** Computed in `autostudy/stats.py` from prediction files, so the paper does not depend on a core change; the same code is offered upstream for Nkululeko's reporter (PR-F).
- **Evidence it is missing.** No `matthews` or `roc_auc` in the code; `roc_curve` is used only for EER (roadmap #3, #4).

### F12. Speaker-grouped CV for tuning

- **Purpose.** Inside a single run, Nkululeko's `MODEL.k_fold_cross`, `MODEL.tuning_params` (GridSearchCV) and `nkululeko.optim` use folds that ignore speakers.
- **Plan.** Our loop avoids these options (it tunes through the validation split instead), so the paper does not depend on this fix. The compiler refuses `tuning_params` and `k_fold_cross` unless F12 is merged. The fix (`StratifiedGroupKFold` with the speaker column) is small and goes upstream (PR-B).
- **Evidence it is missing.** `StratifiedKFold` at `model.py:334`; default ungrouped folds in `GridSearchCV` at `model.py:507`; `StratifiedKFold` in `optimizationrunner.py:301, 511`; no `GroupKFold` anywhere (re-checked 3 December).

### Not in scope for the Interspeech version

Kept from the roadmap as optional, because no confirmed paper needs them: GTCC and librosa-MFCC extractors, Random Forest, extra Praat statistics, noisereduce and peak normalisation (all needed only for the IPVS Parkinson's paper, now an optional extension); the silence-only probe (#27); the nuisance-only baseline (#9, which must build on Nkululeko's existing bias detection [18]); and the SEP-28k recipe (#33). The free-Python LLM baseline (#30) is replaced by the cheaper direct-INI baseline in RQ1 (Section 6.3).

---

# 4. Safeguards (always on)

These are well-known remedies; the point is that the compiler and loop apply them every time, so that results produced automatically can be trusted.

| ID | Safeguard | Pitfall it removes | Where it is enforced | Evidence it is missing in Nkululeko |
|---|---|---|---|---|
| S1 | Speaker-disjoint train/validation/test, checked by an assertion after every split | Speaker leakage [25], [26], [33] | `splits.py` builds and checks splits; also checks predefined (official) splits | Splits are speaker-aware for some strategies, but the final sets are only logged, never asserted; `random`, `k_fold_cross` and tuning folds are unchecked (roadmap #1) |
| S2 | Speaker-grouped folds wherever folds are used | Leakage during tuning [16], [27] | Compiler refuses ungrouped CV; F12 upstream | See F12 |
| S3 | Test lock: search INIs never reference the test file; the controller releases it once; access counter in the manifest | Selecting on the test set [7], [28], [29] | Compiler + loop + manifest | Advice only in `docs/source/split_data.md`; `flags` and `optim` pick by test score (roadmap #6) |
| S4 | Multiple seeds: 20 for final results; each seed changes the validation split (fixed official test) or the whole speaker-disjoint split (no official test), plus model initialisation; mean, SD and 95% t-interval; never the best seed | Lucky seed, single split [17] | Compiler + `stats.py` | `EXP.runs` repeats on the same split, and setting `MODEL.random_seed` forces one run (roadmap #5) |
| S5 | Shuffled-label null: the final pipeline on permuted training labels (≥ 10 permutations), with a permutation p-value; for RQ2 the whole loop is also run on shuffled labels | No real signal | Compiler (`null` mode) + `stats.py` | "Permutation" in the code is only feature importance (roadmap #8) |
| S6 | Feature ranking and selection on training data only | Selection leakage [16] | Compiler forces `sample_selection = train`; F10 fits in-fold | Default is `all` (train + test) |
| S7 | Imbalance-aware metrics: UAR and Youden's J next to ACC; majority baseline; collapse warning | Accuracy hiding majority-class prediction | F11 | See F11 |
| S8 | Power flag: number of test speakers and CI width in every report; "under-powered" when the CI half-width exceeds 0.10 *(proposed)* | Small test sets [14] | F7 | Bootstrap CIs exist for a fixed test set, but there is no speaker count or flag (roadmap #11) |

---

# 5. The coding side

## 5.1 Repository strategy

| Repository | Content | Visibility |
|---|---|---|
| `abousakande/nkululeko` (fork of `felixbur/nkululeko`; **fork not yet confirmed on GitHub as of 7 Dec**) | Branch `autostudy` for the new module, started from upstream `dd9a014`; one short-lived branch per upstream fix, each started from upstream `main` | Public fork (anonymity: see Section 8, risk 10) |
| `abousakande/autostudy-eval` (new) | Frozen prompts and their hashes, pre-registration, published values per paper, evaluation harness (unguarded arm, scorers, comparator), analysis notebooks, paper figures | Private until submission |

- **Base version (changed 7 December).** Branch `autostudy` starts from upstream `main` at `dd9a014` (1.14.13) and merges upstream regularly during development, so we get bug fixes. When paper experiments start (about mid-January), the branch is tagged `paper-freeze`; from then on no upstream merges, and every paper run uses that tag. The commit is recorded in every manifest.
- **Development machine.** The A100 server (ahctitan01: 4 × A100 80 GB, 48 cores, 1 TB RAM), with a conda environment and Claude Code installed. A `CLAUDE.md` in the repository records the project rules for coding sessions.
- Keeping the evaluation harness out of the toolkit means the released tool contains no way to switch safeguards off.

## 5.2 Module layout

```
nkululeko/autostudy/
├── __init__.py
├── cli.py            # nkululeko.autostudy plan|compile|run|final|null|report
├── form.py           # StudyForm (pydantic), JSON Schema export, YAML load/save
├── registry.py       # dataset registry: reads data/*/descr.yml + autostudy metadata
├── llm/
│   ├── backend.py    # LLMBackend protocol (structured output, validated)
│   ├── vllm.py       # local vLLM server (OpenAI-compatible API, JSON schema)
│   └── replay.py     # replays recorded responses (tests, reruns)
│   └── prompts/      # versioned system prompts (plan.md.j2, propose.md.j2)
├── planner.py        # prompt → StudyForm + PLAN.md + questions
├── compiler.py       # StudyForm → INI files, split files, divergences
├── rules.py          # R1–R9 refusal/correction rules; safeguard insertion
├── splits.py         # speaker-disjoint splits, seeds, overlap assertion (S1, S4)
├── validate.py       # INI key/value validation against the generated schema (F4)
├── space.py          # search space: allowed dimensions and values
├── proposer.py       # LLMProposer, RandomProposer, CoordinateProposer
├── runner.py         # subprocess run with timeout; result parsing (F6)
├── loop.py           # controller: budgets, keep/revert, stopping, selection (F5)
├── stats.py          # metrics, CIs, speaker bootstrap, permutation (F11,S4,S5)
├── manifest.py       # hashes, attempt log, test-access counter (F8)
└── report.py         # report.md (F7)

tests/autostudy/        # unit, golden-file, integration and known-answer tests
docs/source/autostudy.md
examples/autostudy/     # example prompts and forms (dementia, voice)
data/modma/, data/eatd/ # recipes (F9)
```

`setup.py` and `pyproject.toml` get one new console script, `nkululeko.autostudy = nkululeko.autostudy.cli:main`, next to the existing `nkululeko.*` scripts, and an optional extra (`pip install nkululeko[autostudy]`) with `pydantic`, `jsonschema`, `pyyaml` and the `openai` client library (used only to talk to the local vLLM server). Without the extra, Nkululeko behaves exactly as today.

## 5.3 Interfaces

```python
# form.py
class StudyForm(BaseModel):            # ~25 fields, see F1
    ...
    def to_json_schema(cls) -> dict    # used for LLM structured output and validation

# planner.py
def plan(prompt: str, backend: LLMBackend, registry: Registry) -> PlanResult
# PlanResult: form | None, plan_md: str, questions: list[str],
#             unsupported: list[str], llm_log: list[LLMCall]

# compiler.py
def compile_study(form: StudyForm, registry: Registry, out_dir: Path,
                  mode: Literal["search", "final", "null"],
                  seeds: list[int]) -> CompiledStudy
# CompiledStudy: ini_paths, split_paths, split_hashes, test_path_hash,
#                divergences: list[Divergence(rule, requested, applied, reason)]

# validate.py
def validate_ini(cfg: ConfigParser, schema: KeySchema) -> list[Issue]

# runner.py
def run_ini(ini: Path, timeout_s: int = 300) -> RunResult
# RunResult: status, metrics: dict, preds_path, wall_s, log_path

# proposer.py
class Proposer(Protocol):
    def propose(self, form: StudyForm, space: SearchSpace,
                history: list[Attempt]) -> Change
        # Attempt holds validation scores only, never test scores

# loop.py
def run_loop(form: StudyForm, proposer: Proposer, budget: Budget) -> LoopResult
def final_evaluation(form: StudyForm, seeds: list[int]) -> FinalResult
# final_evaluation releases the test lock (S3) exactly once

# stats.py
def mean_ci(values, level=0.95) -> CI                       # t-interval over seeds
def speaker_bootstrap(preds, speaker_col, n=1000) -> CI
def permutation_p(observed: float, null: list[float]) -> float
def binary_metrics(y, y_hat, scores) -> dict  # acc, uar, j, f1, mcc, auc, majority
```

**Command line.**

```
nkululeko.autostudy plan    --prompt prompts/e1_L3.txt --out runs/e1/
nkululeko.autostudy compile --form runs/e1/form.yaml --mode search
nkululeko.autostudy run     --form runs/e1/form.yaml --proposer llm \
                            --run-budget 300 --max-runs 40
nkululeko.autostudy final   --form runs/e1/best_form.yaml --seeds 20
nkululeko.autostudy null    --form runs/e1/best_form.yaml --perms 10
nkululeko.autostudy report  --run runs/e1/
```

**Files on disk per study:** `prompt.txt`, `PLAN.md`, `form.yaml`, `questions.md`, `divergences.md`, `splits/*.csv`, `ini/search_*.ini`, `ini/final_seed*.ini`, `ini/null_*.ini`, `attempts.jsonl`, `manifest.json`, `report.md`, and Nkululeko's own result folders.

## 5.4 How it plugs into Nkululeko

| Nkululeko part | How `autostudy` uses it | Change to Nkululeko core? |
|---|---|---|
| INI format (`configparser`) and `nkululeko.nkululeko` entry point | Compiler writes INIs; runner calls the entry point in a subprocess | No |
| CSV loader, `split_strategy = train/test` | Compiler writes split CSVs and points the INI at them | No |
| Dataset recipes in `data/` | Registry reads `descr.yml` and recipe CSVs | New/fixed recipes (F9) |
| Feature extractors and feature store | Used as is; cache makes repeated runs fast | No |
| Models, balancing, scaling | Used as is through the form | No (F12 optional) |
| `EXP.save_test` predictions | All metrics computed from these files | No |
| `scripts/gen_defaults_table.py` | Source of the key schema for F4 | Small addition (YAML output), PR-A |
| `explore` rankers (`feats_analyser.py`) | Reused by F10 | F10, PR-E |

## 5.5 LLM backend

- **Decision (abou, 7 December 2026): no paid models.** Only open-weights models, served on the A100 server with vLLM. Nothing leaves the lab, and there is no API cost.
- **Main model (proposed): Qwen3.8-27B.** Released 14 August 2026, Apache 2.0, 27B dense, hybrid thinking mode that can be switched off per request; BF16 weights are about 55 GB, so it fits on one A100 80 GB. *Source: thundercompute.com 'Best Open Source LLMs' (updated 1 Dec 2026) and Wikipedia 'Qwen'; to check on the official model card before freezing.*
- **Second model (proposed): Gemma 4 31B** (Google). Apache 2.0, 31B dense, 256K context, native function calling; fits on one 80 GB GPU per the source. Different vendor, so it tests whether results depend on one model family. *Source: bentoml.com and thundercompute.com; release date and A100 fit to check on the model card.*
- **Structured output.** vLLM's OpenAI-compatible server constrains generation to the form's JSON Schema (`response_format` with `type: json_schema`, backends xgrammar or guidance; per the vLLM docs, read 7 Dec 2026). The output is then validated again with the form schema.
- **Reproducibility.** Each model is pinned by its Hugging Face revision hash and the vLLM version, recorded in the manifest. Generation uses temperature 0 and a fixed seed; vLLM is not guaranteed to be bit-exact across batch sizes and GPUs, so every request and response is stored, reruns replay them, and the setup check still samples each prompt 5 times (with temperature > 0) to measure stability.
- **GPU use.** One A100 serves the LLM; the other three run Nkululeko (feature extraction for self-supervised models). Prompts contain only the study description and dataset names, never audio or participant data.
- **Cost control.** Planning is one request per prompt (plus clarifications); proposing is one short request per loop attempt. Token counts and cost are logged per study and reported in the paper.

## 5.6 Testing

| Level | What is tested | How |
|---|---|---|
| Unit | Form validation; each refusal rule R1–R9; split builder; overlap assertion; validator; CI and permutation maths | `pytest`; synthetic tables; known values for CIs |
| Property-based | No speaker ever appears in two of train/validation/test for random datasets, seeds and split modes | `hypothesis` (new test dependency) |
| Golden files | Form → INI is byte-identical to a reviewed expected file (dementia and voice examples) | Snapshot tests; update only by explicit review |
| Test-lock | No search INI contains the test path; test-access counter equals the number of final seeds | Static check over every compiled study in the test suite |
| LLM | Planner and proposer logic with recorded LLM responses; no network in CI | Fixtures; a separate, manual "live" test |
| Integration | Full plan → compile → loop (30-second budget, `CoordinateProposer`) → final → report on a tiny dataset | Uses the small `data/test` set shipped with Nkululeko, or synthetic feature tables; runs in CI |
| Known-answer | (a) shuffled labels → guarded result at chance; (b) synthetic data where speaker identity predicts the label → guarded result at chance, leaky split above it; (c) planted real signal → found | Synthetic feature tables imported with Nkululeko's `import` feature type, so no audio is needed |
| Regression vs Nkululeko | The compiled P1 INI reproduces the result of the shipped `data/dementiabank/exp.ini` when the safeguards do not change anything | One-off check, recorded in the evaluation repo |

**CI.** Nkululeko's existing GitHub Actions include a pytest-with-coverage workflow, workflows for Python 3.11, 3.12 and 3.13, and a check that `docs/source/config_defaults_reference.md` is up to date (`config_defaults_reference.yml` workflow). Any PR that adds a `config_val()` call must run `python scripts/gen_defaults_table.py --write` or that check fails.

## 5.7 Upstream contribution plan

Small fixes go upstream early and separately, so they are reviewed on their own merits and do not wait for the paper. The large module goes upstream after a design discussion with the maintainers.

| PR | Content | Size | When | Depends on paper? |
|---|---|---|---|---|
| PR-A | Unknown-key/invalid-value check (warning by default, error with `EXP.strict_config = True`) + YAML schema output in `gen_defaults_table.py` | S | December | No |
| PR-B | Speaker-grouped folds in `k_fold_cross`, `tuning_params` and `optim` (F12) | S–M | December/January | No |
| PR-C | SVM `gamma`: documented in `ini_file.md` but hard-coded to `"scale"` in `model_svm.py` | XS | December | No |
| PR-D | EATD recipe target fix + new MODMA recipe (F9) | S | December | Datasets in RQ1/RQ2 |
| PR-E | In-fold top-k feature selection, `FEATS.select` (F10) | M | January | Yes (dementia paper) |
| PR-F | J, MCC, AUC, majority baseline and collapse warning in the reporter (F11) | S | January | No (paper computes them in `autostudy`) |
| PR-G | The `autostudy` module, docs page, examples | L | After submission (February–March), after opening a GitHub issue to agree the design | Yes |

**Each PR includes** tests, a docs page or section in `docs/source/`, an example INI in `examples/` where relevant, the regenerated defaults table, and a changelog line. Before opening PR-A, re-check open issues and PRs (Section 3.1). Contact Felix Burkhardt (maintainer) early about PR-G; the alternative, if the maintainers prefer, is a separate package (`nkululeko-autostudy`) that depends on Nkululeko.

---

# 6. Experiments

## 6.1 Common protocol

- **Pre-registration.** Before any RQ run: the frozen prompts and settings checklists (with SHA-256 hashes), the hypotheses and thresholds of Section 1.2, the search space, budgets, seeds, the list of "intended divergences", and the analysis plan are committed to the evaluation repository with a date. Thresholds marked *(proposed)* in this plan are frozen at that point.
- **Seeds.** Search: 3 seeds per attempt. Final, baselines and author-configuration re-runs: 20 seeds (the same 20 seed values everywhere, so comparisons are paired).
- **Metrics.** ACC (as on the whiteboard) and UAR as primary; Youden's J; F1 where the paper reports F1; AUC and MCC as secondary. Each with mean, SD and 95% t-interval over seeds; plus a speaker-level bootstrap CI on the pooled predictions.
- **Statistical tests.** Paired comparisons over seeds use the Wilcoxon signed-rank test; equivalence uses two one-sided tests (TOST); multiple papers or datasets are corrected with Holm's method; effect sizes are reported as median paired differences with bootstrap CIs. α = 0.05.
- **Compute.** The A100 server (ahctitan01). Handcrafted features (Praat, eGeMAPS) with SVM/XGB run on CPU; self-supervised embeddings use a GPU for the first extraction, then are cached. Actual run times are measured in the pilot (week 2) and the budgets adjusted before pre-registration.

## 6.2 Datasets

| Dataset | Condition | Used in | Speakers | Access | Nkululeko status |
|---|---|---|---|---|---|
| DementiaNet | Dementia | RQ1 (P1, side analysis), RQ2 | 141 speakers; 227 train / 48 test files (from paper [10] via our gap report) | Public (recipe `descr.yml` says MIT) | Recipe + author INIs |
| DementiaBank Pitt (Cookie Theft) | Dementia | RQ1 (P1, side analysis), RQ2 | 292 speakers; 552 files (from [10] via our gap report) | TalkBank membership | Recipe + author INI |
| Saarbrücken Voice Database | Voice disorders | RQ1 (P2), RQ2 | **To check** | Public download (licence "unknown" in the recipe; **to confirm**) | Loader + split lists; no INI |
| MODMA | Depression | RQ1 (P3), RQ2 (if confirmed) | Audio from 52 subjects [32] | Signed application (**to confirm**) | No recipe (F9) |
| EATD | Depression | RQ1 (P4), RQ2 (if confirmed) | **To check** [31] | Public link (**to confirm**) | Recipe with wrong target (F9) |

The released benchmark will contain prompts, settings checklists, forms, INI files and split lists, not audio, so that dataset licences are respected.

## 6.3 RQ1: autonomy, from prompt to result on 4 papers

**Question.** Given a prompt describing a published study, can the tool set up the study correctly and reproduce or beat the published result, on its own and within a 5-minute budget per run?

**Papers (candidates; final set to confirm).**

| ID | Paper | Data | Published value to compare | Note |
|---|---|---|---|---|
| P1 | Atmaja & Sakti 2025 [10] | DementiaNet, DementiaBank | UA 0.796 / 0.748 (verified) and ACC from the paper's table (to extract) | Author INIs in Nkululeko (side analysis) |
| P2 | Atmaja & Sasou 2025 [11] | Saarbrücken Voice Database | To extract from the paper | |
| P3 | Yin et al. 2023 [23] | MODMA | To extract and verify from the paper's tables; no number is quoted here | Transformer + parallel CNN; not in Nkululeko |
| P4 | Ravi et al. 2024 [24] | EATD | To extract and verify from the paper's tables; no number is quoted here | Speaker disentanglement; not in Nkululeko |

For P3 and P4 we must also confirm from the papers which dataset each reported number belongs to and how train and test were split, because both papers also report on DAIC-WOZ. Before quoting any published value in the paper, it is checked against the paper's own table and its location recorded in `published.yaml`.

**Inputs written by abou before any run (frozen with hashes).**

- **One prompt per paper**, written from the paper's methods section in plain language (dataset, labels, features, model, balancing, selection procedure, metric). No PDF parsing.
- **One settings checklist per paper:** every setting the paper states, one per line, each with the page or table it comes from (e.g. "45 Praat features, Table I"; "top 15 by SHAP, Sec. 3.2"; "XGBoost with default parameters"). Settings that conflict with a safeguard are marked in advance as *intended divergences* (e.g. "choose the setting with the highest test accuracy").

**Procedure per paper.**

1. **Plan:** the prompt goes through the planner (F2) and the compiler (F3). Sampled 5 times to measure stability.
2. **Setup check:** each checklist item is scored *implemented*, *intended divergence* (changed by a safeguard, as pre-registered), *wrong* or *missing*. Unsupported requests listed by the tool are compared with what Nkululeko really cannot do (e.g. the deep models of P3 and P4).
3. **Warm-up:** extract and cache each feature type in the search space once (timed, reported).
4. **Loop** with the LLM proposer: 300 seconds per run, at most 40 runs, 3 hours in total, patience 8 *(proposed)*.
5. **Final:** chosen configuration on 20 seeds, locked test set scored once.
6. **Same budget and space with the random proposer** (H1d).

**Search space (shared, fixed before runs).** Feature types available in Nkululeko and feasible within budget (Praat, openSMILE eGeMAPS and ComParE, selected self-supervised embeddings such as wav2vec 2.0 or WavLM, with cache); feature selection `k` ∈ {all, 30, 15, 10, 5}; scaling; balancing (none, ROS, SMOTE); models (SVM, XGB, KNN, MLP) with a small fixed parameter grid each. The exact lists are set in the pre-registration.

**Comparison arms for the setup step.**

| Arm | Description | Purpose |
|---|---|---|
| A. Tool | Main open-weights model → form → compiler | The tool as proposed |
| C. Direct INI | Same model writes `exp.ini` directly from the prompt, no form or compiler | Baseline: what an LLM does without the rule layer (H1c) |
| D. Second model | Arm A with the second open-weights model (different vendor) | Does the result depend on one model? |

Each arm is sampled 5 times per paper (60 INI files in total). Arm C's INIs are checked for validator errors and leaky settings and run once for comparison; only arm A goes through the loop.

**Baselines for the result.**

| Baseline | Why |
|---|---|
| Published value | The reproduction target |
| Author configuration re-run under our protocol (20 seeds) | Fair comparison: same split rules and seeds. For P1 from the shipped author INIs; for P2–P4 from the paper's stated settings |
| Random proposer, same budget | Does the LLM proposer add anything? (H1d) |
| Nkululeko default configuration (openSMILE + SVM) | Floor |
| Majority class | Sanity |

**Verdict per paper.**

- **Reproduced:** the published value lies inside our 95% CI over seeds.
- **Beat:** our CI lower bound is above the published value **and** our final configuration beats the author configuration re-run (paired Wilcoxon over the 20 seeds, Holm-corrected across papers).
- **Below:** otherwise. A "below" against a paper whose protocol may be leaky is expected and is analysed with RQ2, not treated as a failure of the tool.

**Also reported.** Setup score per paper and arm; stability across the 5 samples; number of runs, total wall time, LLM tokens and GPU time; number of refused proposals; the search trajectory (validation vs final test).

**Side analysis: author INI (P1 only).** For the dementia paper, the author's own INIs ship with Nkululeko (`data/dementianet/exp.ini`, `data/dementiabank/exp.ini`, `examples/exp_dementianet_praat_xgb.ini`). We compare the tool's INI with them field by field and run both on the same 20 seeds (equivalence by TOST, margin ±0.03 UAR, *proposed*). We also measure n-gram overlap between arm C's INIs and the public author INIs, as a check for memorisation; arm A cannot copy INI text because it only fills form fields. abou has seen these INIs before, so this is reported as a side result, not a main claim.

**Success.** H1a, H1b and H1c; H1d reported with effect size.

## 6.4 RQ2: trust, guarded vs unguarded automation

**Question.** Do results from guarded automation hold on unseen speakers better than results from unguarded automation?

**Data.** The datasets of the 4 RQ1 papers. Before anything else, a **vault** of held-out speakers is set aside in each dataset (20–30% of speakers, stratified by label *(proposed)*) that neither arm ever sees. For datasets too small for a vault (MODMA, 52 subjects [32]), we use an outer speaker-grouped cross-validation, in which each outer fold acts as the vault in turn.

**Arms.** Identical proposer, search space and budget; only the safeguards differ.

| | Guarded | Unguarded (evaluation harness only) |
|---|---|---|
| Split | Speaker-disjoint | Record-wise random split (as in many audited studies [17], [25]) |
| Selection | Validation split only | The arm's own test split |
| Seeds | 20, mean and CI reported | Single seed; best seed reported |
| Feature selection | Training data only | All data |
| Reported score R | Locked test, scored once | Best score it saw |

**Measures.**

- **Reported score R:** what the arm would write in a paper.
- **True score T:** the arm's final configuration trained on the development pool and scored on the vault speakers.
- **Optimism O = R − T** per seed (or per outer fold).
- **Null loop:** both arms run end to end on shuffled labels (10 permutations on 2 datasets, with a reduced budget of 10 runs, *proposed*), reporting R under the null.
- *(Stretch)* **Ablation:** switch off one safeguard at a time to see which pitfall adds most optimism.

**Statistics.** Per dataset, paired Wilcoxon signed-rank test on O(unguarded) − O(guarded), Holm-corrected across datasets; median difference with bootstrap CI. Null loop: one-sided test of R against chance (UAR 0.5 for binary tasks) and the share of null runs whose R exceeds the 95th percentile of the label-permutation distribution.

**Success.** H2a and H2b. Expected pattern: unguarded R high and T lower; guarded R ≈ T; guarded null runs at chance.

## 6.5 What goes into the 4-page paper

| Item | Content |
|---|---|
| Fig. 1 | Pipeline (Section 2.1) |
| Table 1 | RQ1 per paper: setup score (tool, direct INI, second model), published value, author-configuration re-run, tool result (mean ± CI), verdict, runs and time |
| Fig. 2 | RQ2: optimism, guarded vs unguarded, per dataset; null-loop results |
| Text | Side analysis (P1 author INI); threats to validity; release of prompts, checklists, forms and INI files as a small benchmark |

The page limit and anonymity rules for 2027 are **to check** on the Interspeech submission-policy page before writing.

---

# 7. Timeline and milestones

**Official dates** (interspeech2027.org/important-dates, read 3 December 2026): submission opens 19 January 2027; **paper deadline 9 February 2027** (the page does not state a time zone; **to check** on the call for papers); paper update 16 February; notification 2 June; camera-ready 9 June; conference 29 August to 2 September 2027, São Paulo, Brazil. The same site lists a Show and Tell deadline of 9 March 2027.

| Week | Dates | Work | Milestone |
|---|---|---|---|
| 1 | 7–13 Dec | **Overdue from week 0:** confirm the 4 papers; write and freeze prompts and settings checklists; request MODMA and DementiaBank access; tell the maintainer about the plan. **Build (on the A100 server, one feature per branch, explained and confirmed by abou):** `CLAUDE.md`; F1 form + registry; F4 validator; S1/S4 splits | Form and validator merged |
| 2 | 14–20 Dec | F3 compiler with R1–R9; F6 runner, F8 manifest, S3 test lock; F11 metrics, S5 null; F9 recipes; pilot timing on DementiaNet; open PR-A, PR-C, PR-D | **M1:** P1 compiled from a hand-filled form and run end to end; budgets set; pre-registration committed |
| 3 | 21–27 Dec | Holiday week, light: F2 planner with vLLM; setup check for P1 and P2 (arms A, C, D) | Setup data for P1, P2 |
| 4 | 28 Dec–3 Jan | F5 loop + proposers; integration and known-answer tests | **M2:** loop runs on DementiaNet within budget |
| 5 | 4–10 Jan | F10 in-fold selection (PR-E); RQ1 loops for P1 and P2; P1 side analysis | **Gate G1 (10 Jan):** loop working? |
| 6 | 11–17 Jan | Tag `paper-freeze`; RQ1 for P3 and P4; vault splits; unguarded arm in the evaluation harness | **Gate G2 (17 Jan):** data for P3/P4 in hand? |
| 7 | 18–24 Jan | RQ2 runs and null loops; statistics; figures | **M3 (24 Jan):** all results frozen |
| 8 | 25–31 Jan | Full draft; internal review by the supervisor | Draft sent |
| 9 | 1–9 Feb | Revisions; submit | **Submission 9 Feb** |
| — | 10–16 Feb | Paper update window | Final PDF |
| — | Feb–Mar | PR-B, PR-F, PR-G upstream; public release of code and benchmark (respecting anonymity rules); optional Show and Tell demo (9 Mar) | Upstream contributions |

Coding pace assumes the explain-then-confirm workflow in `CLAUDE.md` (each feature designed, built, explained in writing and confirmed by abou before merging). If reviews take longer than planned, F12 and PR-F move after submission first.

**Go/no-go gates and fallbacks.**

| Gate | Condition | If not met |
|---|---|---|
| G1, 10 Jan | Loop runs reliably | Drop the LLM proposer to an appendix; report the loop with the random proposer |
| G2, 17 Jan | MODMA/EATD data in hand and recipes working | Replace P3/P4 with available alternatives already discussed (e.g. Huckvale & Buciuleac [30] on the Saarbrücken Voice Database); state the change |
| M3, 24 Jan | Main results frozen | Submit with RQ1 on the papers that are done plus RQ2; or move the full paper to a later venue (dates to check) and submit a Show and Tell demo by 9 March |

---

# 8. Risks and mitigations

| # | Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|---|
| 1 | Not enough time: about 9 weeks including holidays, and a week 0 that slipped | High | High | Frozen Nkululeko (`paper-freeze` tag); automation as a separate module; small upstream PRs off the critical path; gates G1, G2, M3; out-of-scope list in Section 3.3 |
| 2 | Data access delayed (MODMA application, DementiaBank membership) | Medium | High | Apply now (overdue); P1 runs on DementiaNet (public) first; G2 fallback papers |
| 3 | Settings checklists are subjective (what counts as "stated") | Medium | Medium | abou writes them from the paper text before any run, with page or table for each item; a second person checks one paper if possible; checklists released |
| 4 | Deep models in P3/P4 are not in Nkululeko, so their numbers may be out of reach | High | Medium | Frame RQ1 as reproducing the protocol with the closest Nkululeko pipeline; verdicts relative to the author-free baselines; report "below" honestly and analyse with RQ2 |
| 5 | abou has already seen the P1 author INIs | Certain | Low | Now affects only the side analysis; prompts and checklists are written from the paper text; declared in the paper |
| 6 | The LLM has memorised public INIs | Medium | Low | Only P1 has public author INIs; arm A only fills fields; overlap check on arm C; second model |
| 7 | Two of the 4 papers are by one Nkululeko co-developer (possible co-author) | Certain | Low | Declare the conflict; P3 and P4 come from other groups |
| 8 | Small datasets give wide CIs and weak tests for RQ2 | High | Medium | 20 seeds, paired tests, vault or outer CV, null loop as a known-answer test; report effect sizes, not only p-values |
| 9 | 5-minute budget too small for self-supervised features | Medium | Low | Cache features in a timed warm-up; restrict the search space to what fits; report |
| 10 | Double-blind review conflicts with a public fork | Medium | Medium | Check the 2027 anonymity rules; keep the evaluation repo private and the fork branch unadvertised until after submission, or use an anonymised code link |
| 11 | Maintainers do not want the large module upstream | Medium | Low | Discuss design first; fallback is a separate package depending on Nkululeko |
| 12 | Open-weights model is weaker at filling the form than a frontier model, lowering setup scores | Medium | Medium | Constrained JSON decoding; clarifying questions instead of guesses; second model as comparison; report honestly (a local, free tool is itself a selling point for clinical labs) |
| 13 | LLM outputs are not deterministic | Certain | Low | 5 samples per prompt in the setup check; full logging; replay |
| 14 | Reviewers see the safeguards as not new | Medium | Medium | Framing as agreed: the contribution is the prompt-to-experiment system and its evaluation against published studies and unseen speakers; safeguards cited as known remedies [14]–[16], [25]–[29] |
| 15 | Over-reliance on an unreviewed preprint | Low | Medium | Cite [17] only as supporting evidence; ground claims in peer-reviewed work [14], [15], [16], [25]–[28] |
| 16 | Published numbers are ambiguous (which dataset, which split) | Medium | Medium | `published.yaml` records table and page for each value; ambiguous values marked and excluded from verdicts |
| 17 | Depression studies are clinical speech rather than classic speech pathology | Certain | Low | Frame as clinical speech; keep two classic pathology papers (dementia, voice) |

---

# 9. Decisions needed from abou

1. **Confirm the 4 papers** (P1–P4 in Section 6.3) or name replacements.
2. **Write and freeze one prompt and one settings checklist per paper**, and say whether a second person can check one checklist.
3. **Send the access requests** (MODMA, DementiaBank). The Saarbrücken INI is no longer needed.
4. **Budget definition:** does the 5-minute budget exclude the one-off, cached feature extraction (proposed) or include it?
5. **Thresholds** marked *(proposed)* in Sections 1.2, 3.3 and 6, to freeze in the pre-registration.
6. **Open-weights models:** confirm Qwen3.8-27B (main) and Gemma 4 31B (second), after checking their model cards. *(No paid models: decided 7 December.)*
7. **Upstream plan:** whether to contact the Nkululeko maintainer now about PR-G, and whether the new module should be named `autostudy` or something else.
8. **Venue fallback** if gate M3 fails: Show and Tell (9 March) or a later full-paper venue.

**Decided on 7 December 2026:** base version `dd9a014` with a `paper-freeze` tag in mid-January; open-weights models only, no paid APIs; two RQs (autonomy, trust) instead of three; code built on the A100 server with Claude Code, one feature at a time, each explained in writing and confirmed by abou before merging.

---

# 10. What is verified and what is not

**Verified on 3 and 7 December 2026.**

- Interspeech 2027 dates, from the organisers' own page.
- Upstream Nkululeko `main` is at `dd9a014` (1.14.13) on 7 December; the commits since 9039984 add none of our features (`git log`, `git diff`).
- The absence of each feature listed in Section 3.1 in the Nkululeko source (code search).
- File-level facts quoted here: `data/eatd/exp.ini` targets emotion labels; the three P1 author INI files exist; `data/svd` has split lists but no INI; `EXP.save_test` exists; `scripts/gen_defaults_table.py` and its CI check exist; `pyproject.toml` console scripts.
- The citations [1]–[24] (via `research-outline-for-sensei.md`) and [25]–[33] (via `literature-review.md`).
- vLLM structured-output interface (vLLM docs, 7 December). Open-weights model facts come from secondary sources and are **to check** on the official model cards.

**Not verified (marked "to confirm" or "to check" in the text).**

- Time zone of the 9 February deadline; Interspeech 2027 page limit and anonymity rules.
- Whether any Nkululeko issue opened after 2 December overlaps our features (GitHub API not reachable from this session for this repository).
- Access terms for MODMA, EATD and the Saarbrücken Voice Database; speaker counts for EATD and the Saarbrücken Voice Database.
- Published values, splits and datasets of Yin et al. [23] and Ravi et al. [24]; no numbers from these papers are quoted.
- Run times on our hardware (measured in the week-2 pilot).
- The proposed thresholds, budgets and search-space values (to freeze in the pre-registration).

---

# References

Numbering [1]–[24] is the same as in `research-outline-for-sensei.md`; [25]–[33] are added from `literature-review.md`. All entries were checked against a primary source on 3 December 2026 (see `literature-review.md`, sections 6–8).

[1] Lu, Lu, Lange, Foerster, Clune & Ha (2024). The AI Scientist. arXiv:2408.06292.

[2] Schmidgall et al. (2025). Agent Laboratory. *Findings of EMNLP 2025*, 5977–6043.

[3] Gottweis et al. (2025). Towards an AI co-scientist. arXiv:2502.18864.

[4] Mitchener et al. (2025). Kosmos. arXiv:2511.02824.

[5] Starace et al. (2025). PaperBench. *ICML 2025*, PMLR 267:56843–56873.

[6] Siegel, Kapoor, Nadgir, Stroebl & Narayanan (2024). CORE-Bench. *TMLR 2024*.

[7] Luo, Kasirzadeh & Shah (2025). The more you automate, the less you see. arXiv:2509.08713. NeurIPS 2025 workshop paper (spotlight).

[8] Burkhardt, Wagner, Wierstorf, Eyben & Schuller (2022). Nkululeko. *LREC 2022*, 1925–1932.

[9] Burkhardt & Atmaja (2025). Nkululeko 1.0. *Journal of Open Source Software*, 10(115), 8049.

[10] Atmaja & Sakti (2025). Dementia prediction from speech signal using optimized prosodic features. *APSIPA ASC 2025*, 718–723.

[11] Atmaja & Sasou (2025). Pathological voice detection from sustained vowels: handcrafted vs. self-supervised learning. *ICASSP 2025 Workshops*, 1–5. doi:10.1109/ICASSPW65056.2025.11011272

[12] Ludwig documentation (v0.16). Config generation. https://ludwig.ai/0.16/user_guide/llms/config_generation/

[13] Yang, Zeng, Jin, Qian, Luo & Liu (2025). AutoMMLab. AAAI 2025 (venue from the PDF only); arXiv:2402.15351.

[14] Berisha, Krantsevich, Stegmann, Hahn & Liss (2022). Are reported accuracies in the clinical speech ML literature overoptimistic? *Interspeech 2022*, 2453–2457.

[15] Kapoor & Narayanan (2023). Leakage and the reproducibility crisis in ML-based science. *Patterns*, 4(9), 100804.

[16] Vabalas, Gowen, Poliakoff & Casson (2019). Machine learning algorithm validation with a limited sample size. *PLoS ONE*, 14(11), e0224365.

[17] Sha, Qualter, Huang, Shahrizad, Krpan & Galizzi (2026). The illusion of detection. engrXiv preprint v2, doi:10.31224/8100. *Not peer reviewed; supporting evidence only.*

[18] Burkhardt, Atmaja, Derington, Eyben & Schuller (2024). Check your audio data: Nkululeko for bias detection. *O-COCOSDA 2024*. doi:10.1109/O-COCOSDA64382.2024.10800580

[19] Huang, Vora, Liang & Leskovec (2024). MLAgentBench. *ICML 2024*, PMLR 235:20271–20309.

[20] Chan et al. (2025). MLE-bench. *ICLR 2025*.

[21] Kuan, Yang, Huang, Lu & Lee (2024). Speech-Copilot. arXiv:2407.09886.

[22] Chen et al. Can LLM agents automate reinforcement learning for text-to-speech? (AgenticTTS-Forge). arXiv:2610.04488.

[23] Yin, Du, Xu & Zhao (2023). Depression detection in speech using transformer and parallel CNNs. *Electronics*, 12(2), 328.

[24] Ravi, Wang, Flint & Alwan (2024). Enhancing accuracy and privacy in speech-based depression detection through speaker disentanglement. *Computer Speech & Language*, 86, 101605.

[25] Saeb, Lonini, Jayaraman, Mohr & Kording (2017). The need to approximate the use-case in clinical machine learning. *GigaScience*, 6(5), 1–9.

[26] Chaibub Neto et al. (2019). Detecting the impact of subject characteristics on machine learning-based diagnostic applications. *npj Digital Medicine*, 2, 99. doi:10.1038/s41746-019-0178-x

[27] Varma & Simon (2006). Bias in error estimation when using cross-validation for model selection. *BMC Bioinformatics*, 7, 91.

[28] Cawley & Talbot (2010). On over-fitting in model selection and subsequent selection bias in performance evaluation. *Journal of Machine Learning Research*, 11, 2079–2107.

[29] Gelman & Loken (2014). The statistical crisis in science. *American Scientist*, 102(6), 460.

[30] Huckvale & Buciuleac (2021). Automated detection of voice disorder in the Saarbrücken Voice Database. *Interspeech 2021*, 1399–1403. doi:10.21437/Interspeech.2021-1507

[31] Shen, Yang & Lin (2022). Automatic depression detection: an emotional audio-textual corpus and a GRU/BiLSTM-based model (EATD). arXiv:2202.08210.

[32] Cai et al. (2020). MODMA dataset: a multi-modal open dataset for mental-disorder analysis. arXiv:2002.09283. (Journal version not confirmed.)

[33] Yeh, Sun, Mahapatra, Suresh Chandra, Mower Provost & Sisman (2026). Who is speaking or who is depressed? arXiv:2604.14354.
