Changelog
=========

Version 1.14.13 (26-12-04)
-------------------------
* fix bug: `nkululeko.resample` ignored a separate dev split entirely. With `EXP.traindevtest = True` and a dedicated dev database at a different sample rate than the model's feature extractor expects, `python -m nkululeko.resample` resampled train and test but silently left the dev split's audio untouched, so feature extraction later read it at the wrong sample rate without any warning. `EXP.sample_selection` now accepts `dev` explicitly, and `all` includes the dev split when one is present (#493)

Version 1.14.12 (26-12-04)
-------------------------
* fix bug: with `[EXP] traindevtest = True`, `MODEL.type = mlp_reg`'s final "test" result was the **dev** score again, not the real test score (e.g. an Acted-Stress test set reported CCC 0.88, the dev CCC, instead of the true test CCC 0.35). `MLP_Reg_model` had no `reset_test()` override, so the base `Model.reset_test()` only replaced `df_test`/`feats_test` and left `testloader` built on the dev set from training. `MLP_Reg_model.reset_test()` now rebuilds the loader too, matching `MLPModel` (classification), which was unaffected. Contributed by PandaHUN777 (#496, fixes #495)

Version 1.14.11 (26-12-04)
-------------------------
* fix bug: CI's `pytest with coverage` job failed to even collect its test modules, with `ImportError: huggingface-hub>=2.4.0,<3.0 is required ..., but found huggingface-hub==1.33.0`. Its two-step dependency install resolved a current `transformers` (and a compatible `huggingface-hub`) from `pyproject.toml` first, then `requirements-test.lock` -- a hash-pinned closure that deliberately excludes `transformers`/torch as "too heavy for CI", but still transitively pins `huggingface-hub` -- silently downgraded it again to an incompatible version. Regenerated `requirements-test.lock` from scratch (same recipe as its own header documents) so it now resolves a current, compatible `huggingface-hub`
* fix bug: with the regenerated lockfile's newer pytest (>= 9.2), `nkululeko.glob_conf`'s compatibility module (whose legacy attributes like `target`/`config` are proxied to the active `ExperimentContext`, never actually stored in the module's own `__dict__`) crashed any test using `monkeypatch.setattr(glob_conf, <field>, ...)`, with `AttributeError: '_ContextAwareModule' object has no attribute '<field>'` during teardown. pytest >= 9.2 inspects `__dict__` directly when deciding how to undo a patch (a deliberate pytest fix, [pytest-dev/pytest#10644](https://github.com/pytest-dev/pytest/issues/10644)), so it always concludes a proxied field didn't exist before patching and calls `delattr()` on it, which `_ContextAwareModule` never implemented. It now resets the field to its dataclass default instead of raising

Version 1.14.10 (26-11-18)
-------------------------
* fix bug: a CSV-backed database (`DATA.<name>.type = csv`) with a missing value in its `file` column (e.g. a `process_database.py`-style script run before the real audio is available) crashed deep inside `os.path.join()` with `TypeError: join() argument must be str, bytes, or os.PathLike object, not 'NAType'`, once `DATA.<name>.audio_path` was joined onto the index in `Dataset_CSV.load()`. It now raises a clear error naming the database and the number of affected rows right after the index is built, before that join

Version 1.14.9 (26-11-10)
-------------------------
* fix bug: `nkululeko.utils.stats.check_na()` assumed a numpy array (`a.size`, `a[np.isnan(a)] = 0`), but its callers -- `df_to_categorical_dict()` among them -- can hand it a plain list, which raised `AttributeError: 'list' object has no attribute 'size'` as soon as it contained a NaN. This could abort an `explore` run (e.g. `value_counts` on a column with a missing value) before the other distributions/stats were written. `check_na()` now converts its input to a float numpy array (a copy, so the caller's own list/array is never mutated) before checking for NaNs; `cohen_d()`/`get_t_test_effect()`/etc., which already call `check_na()` first, now accept list input too (#490)

Version 1.14.8 (26-11-03)
-------------------------
* small cleanups, no behavior change intended:
  * `modelrunner.py`'s `MODEL.dann_columns`/`MODEL.domain_balanced_sampling` "cannot be combined with FEATS.balancing" error and "model type does not support this" warning were each a near-verbatim copy for DANN and for domain-balanced sampling (and, for the warning, a third copy for `MODEL.sam`). Now shared via `_reject_with_feature_balancing()`/`_warn_unsupported_model_type()`
  * `mlp`/`mlp_reg`/`adm`/`aasist`/the `[RNN]`-based models' `get_loader()` used `shuffle` (meant for the `DataLoader`) as a stand-in for "this is the train loader" to decide whether to call `Model._make_train_loader()` (which resets the domain-balanced-sampling state `_eval_trainloader()` reads). A later call with `shuffle=True` on non-train data would have replaced the stored train dataset and made `_eval_trainloader()` evaluate the wrong data. `get_loader()` now takes an explicit `train` argument for this instead
  * the RawBoost settings hash was computed separately in `augmenting/augmenter_rawboost.py` (naming the on-disk folder) and `utils/naming.py` (naming runs/files); both now call one `RawBoostParams.digest()`
  * `model_cnn.py`'s `__init__()`/`load()`/`load_path()` read `[MODEL] drop` and logged a "dropout set to" debug message, but `myCNN` takes no dropout argument -- the dead read and misleading message are removed
  * `get_loader()`'s now-unused `shuffle` parameter (see above) is removed outright, rather than left in place silently ignored, from `mlp`/`mlp_reg`/`adm`/`aasist`/the `[RNN]`-based models; its replacement, `train`, is keyword-only to rule out a positional-argument mixup with `domain_labels`

  **One naming change**: `cnn` is removed from the model types `naming.py` considers to read `MODEL.drop` (it never did -- `myCNN` takes no dropout argument). A `[MODEL] type = cnn` config that sets `drop` now gets the same run/result folder name as one that doesn't, instead of a name that implied a dropout setting with no effect
  (#484)

Version 1.14.7 (26-11-03)
-------------------------
* fix bug: `[AASIST] rawboost` (online RawBoost noise added to every training waveform) drew from numpy's global RNG (`nkululeko.augmenting.rawboost.apply_rawboost`), which `MODEL.random_seed` only seeded via `torch.manual_seed()`, not `np.random.seed()` -- so the noise differed between two runs with the same seed, even though the (torch-based) domain-balanced sampler was already reproducible. `apply_rawboost()` now takes an optional `rng` (default: numpy's global state, unchanged for every other caller); `AasistModel`'s training dataset derives a dedicated `RandomState` per sample from `(MODEL.random_seed, sample index)` instead of seeding the global RNG once, so the noise for a given row is identical across runs regardless of `MODEL.n_jobs`/worker-process layout or anything else that draws from numpy in the same process in between (#483)

Version 1.14.6 (26-11-02)
-------------------------
* fix bug: pooling datasets tagged every row's `source_db` with its DATA section name unconditionally, overwriting the per-row `source_db` that `aug_train.py`'s augmented-data CSV already carries through from before augmentation. So every augmented row counted as its own domain (`aug_<methods>`) for `MODEL.domain_balanced_sampling`/DANN instead of the real database it was augmented from, diluting the weight of the real databases in domain-balanced batches. `aug_train.py` now marks its dataset with `DATA.<name>.is_augmented = True`, and `Datasplitter.fill_train_and_tests()`/`Experiment.fill_tests()` (both now sharing `utils.dataframe.tag_source_db()`) only keep an existing `source_db` for a dataset marked this way -- any other dataset's own `source_db` column is still overwritten, so a CSV that merely happens to carry an unrelated column of that name isn't silently misread as augmented data; a partially tagged column has its missing values backfilled with the DATA section name rather than left without a domain (#482). Note: a `traindf.csv`/`testdf.csv`/`extra_testdf.csv` cached by a version before this fix already has a `source_db` column, just with the old, wrong per-row values for augmented rows -- that cache is not detected as stale automatically; set `DATA.no_reuse = True` once (or delete the cached CSVs) after upgrading if your experiment uses `aug_train.py`

Version 1.14.5 (26-10-31)
-------------------------
* fix bug: `nkululeko.augmenting.resampler.Resampler.resample()` only caught `RuntimeError` from `load_audio()`, so a missing or corrupt file (`audiofile` raises e.g. `FileNotFoundError`/`ValueError`) aborted the whole run; a caught error also left `signal` undefined (first file) or stale from the previous file (later files), so the next file would be silently resampled/written under the failing file's name. Now `(RuntimeError, OSError, ValueError)` is caught, counted and skipped. With `[RESAMPLE] replace = False`, a skipped row previously got no entry in the rebuilt file index (crashing at the end of the run) and the index rebuild itself (`set_levels`) mismatched row order against the file-level's sorted order whenever a file had multiple segments; both are fixed by tracking one result per row and rebuilding via `audformat.segmented_index()`. Also fixed: `[RESAMPLE] replace` read from an ini file is the raw string `"False"`, which is truthy in Python, so the ini-driven path (`resample.py`'s "all/train/test" mode) always replaced files in place regardless of the setting; `Resampler.__init__` now parses it properly (#479)
* fix bug: `nkululeko.utils.audio_io.load_audio()` treated a segmented index's whole-file rows (`end = pd.NaT`) as a real end time (`pd.NaT is not None`), producing `duration=NaN` for every feature extractor that reads `(file, start, end)` directly (wav2vec2, wavlm, hubert, ast, emotion2vec*, spectra, spkrec). `pd.isna(start)`/`pd.isna(end)` are now treated as `None`; fixed an adjacent bug in the same line that crashed when only `end` was given (#481)
* harden `mlp`/`mlp_reg`'s `[MODEL] drop` handling and checkpoint loading (`nkululeko.models.mlp_layers`):
  * `parse_drop_config` now rejects a bare `True`/`False` literal, `None`, a dict/set, a quoted string, and an out-of-range value (including inside a per-layer list), and warns when a per-layer list's length doesn't match the number of hidden layers; a tuple is now accepted like a list
  * loading a checkpoint saved before 1.14.3 (different hidden-layer key layout), a truncated/empty file, or a missing file all raised a raw traceback from `torch.load`/`load_state_dict`; `load`/`load_path` (`model_mlp.py`, `model_mlp_regression.py`) now share `load_mlp_state_dict()`, which passes `map_location` (so a CUDA-trained checkpoint still loads on a CPU-only machine) and turns every one of those into a clear `util.error()`, hinting at a pre-1.14.3 checkpoint or a changed `[MODEL] layers` only for an actual `Missing key(s)`/`Unexpected key(s)` mismatch (#480)

Version 1.14.4 (26-10-30)
-------------------------
* fix bug: `CNNModel.load_path()` (`[MODEL] type = cnn`) called `self.MLP(...)`, which doesn't exist on that class, raising `AttributeError` before the saved model was even loaded. Its sibling `load()` already builds the model correctly (`myCNN(layers, self.class_num)`); `load_path()` now does the same (#477)

Version 1.14.3 (26-10-30)
-------------------------
* fix bug: `mlp`/`mlp_reg`'s hidden-layer stack (`[MODEL] layers`) had three bugs in how it was built from the configured widths:
  * one activation function was dropped whenever there were 2+ hidden layers: the key used for the activation after the first later `Linear` layer collided with the one set before the loop, silently overwriting it instead of adding a new entry, so two `Linear` layers ended up stacked directly and the last hidden layer had no activation at all;
  * the configured widths were re-sorted ascending by value before building the network, instead of being used in the order given. Every example `.ini` in the repo configures `layers` narrowing (e.g. `{'l1': 1024, 'l2': 64}`), so this silently built the network widening instead (`in -> 64 -> 1024 -> out`), and `feat_dim` (what DANN's adversarial head and the output layer attach to) ended up as the widest hidden layer rather than the last configured one, not just for 2+ layer configs but for any non-ascending one;
  * dropout (`[MODEL] drop`) was placed one hidden layer later than intended: the first hidden layer never got it, a single hidden layer got none at all regardless of `drop`, and a per-layer dropout list's last entry was never used.

  All three are fixed together by building each hidden layer's Linear, activation and (if set) dropout in one loop, keyed by position, using the widths in the order configured. `mlp` and `mlp_reg` previously each carried their own copy of this code (already drifted: only `mlp`'s copy parsed `[MODEL] drop` correctly -- `mlp_reg`'s crashed with `ValueError` on `drop = False` or a per-layer list, since it passed the raw, unparsed ini string straight to `float()`); both now share one implementation (`nkululeko.models.mlp_layers.MLPBlock`), so a fix here only needs to happen once.

  **This changes the architecture of every `mlp`/`mlp_reg` config, including 1-hidden-layer ones** (the Linear layers are renumbered either way): a saved `.model` checkpoint from before this fix will fail to load (a `load_state_dict` key-mismatch error), not silently load with the old, wrong weights -- retrain to get a checkpoint that loads again (#467)

Version 1.14.2 (26-10-26)
-------------------------
* fix bug: with torchaudio >= 2.9, whose `load()`/`save()` need the optional `torchcodec` package (and a system FFmpeg), the feature extractors that read audio through `torchaudio.load()` (`wav2vec2`, `wavlm`, `hubert`, `ast`, `spectra`, `spkrec`, `emotion2vec`, `emotion2vec_emotion`, `squim`, `mos`) and the resampler stopped with "TorchCodec is required for load_with_torchcodec". They now read (and the resampler writes) the audio with `audiofile`, which is already a dependency, through `nkululeko.utils.audio_io.load_audio()`, which returns the same (channels, samples) float32 tensor (#474)

Version 1.14.1 (26-10-20)
-------------------------
* add two generalization methods for cross-corpus / cross-lingual training:
  * RawBoost waveform augmentation (Tak et al., ICASSP 2022): `[AUGMENT] augment = ['rawboost']` writes a noisy copy of each selected audio file (convolutive, impulsive and/or stationary noise, chosen with `rawboost_algo`, tuned with the `rawboost_*` keys), so the result can train any model; for `[MODEL] type = aasist`, `[AASIST] rawboost = True` instead adds new noise to every training waveform on the fly, every epoch. Off by default. The notch filters stay below the Nyquist frequency, so 8 kHz audio works too
  * domain-balanced sampling: `[MODEL] domain_balanced_sampling = True` makes every training batch of `aasist`, `mlp`, `mlp_reg`, `cnn`, `adm`, `lstm` and `lstm_reg` hold the same number of samples of each domain (`source_db` by default, or `domain_balanced_column`), instead of letting the biggest database dominate; an epoch keeps its usual size. Predictions on the train data use a plain loader, and the combination with `[FEATS] balancing` is rejected. It combines with DANN and SAM, and adds `_dombal` (and `_rawboost-algo<N>`) to the auto-generated run name (#473)
* fix bug: with several test databases, a model without a feature matrix (`[FEATS] type = []`, i.e. `aasist` and `finetune`) trained fine but crashed afterwards in the per-test-set evaluation, because it tried to filter `feats_test`, which is `None` for such models; each test set is now evaluated with its audio rows only (#473)
* fix bug: `aug_train` augmented the test files too (it set `AUGMENT.sample_selection`, but augmentation reads `DATA.sample_selection`) and added those copies to the training data; it now augments the train data only (#473)

Version 1.14.0 (26-10-16)
-------------------------
* add frame sequences as a data format (#471): with `[FEATS] level = frame`, features come as one row per frame, indexed `file`, `start`, `end`, `frame` (the frame's start time relative to the segment start); one-vector-per-sample data stays as it is. opensmile gives its low-level descriptors this way (this also fixes `level = lld`, which failed before), wav2vec2, HuBERT and WavLM their embeddings every 20 ms instead of their mean, and frame features can be imported from CSV (`[FEATS] type = ['import']`, recognized by a `frame` column). Models that take sequences get the frames; every other model gets them pooled to one vector per sample with `[FEATS] pooling` (default `['mean', 'std']`), so frame features work with all models, including `predict_sample`, bundles and `explore`. Feature scaling (also per speaker) works on frames, `[FEATS] balancing` gives a clear error. Frame-level labels use the same layout; `nkululeko.utils.sequences.align_frame_labels` brings labels with another frame rate to the feature frames (training on frame-level labels is not supported yet). Frame features are cached separately, and frame-level runs get `_level-frame` (and the pooling statistics) in their name. Documentation: `docs/source/sequence_data.md`
* add recurrent-network model types `[MODEL] type = lstm` (classification) and `lstm_reg` (regression) over frame sequences (`[FEATS] level = frame`): a stacked LSTM whose outputs are averaged over each utterance's frames, the label stays one value per utterance. Sequences keep their own length (padded batches, packed sequences, masked averaging). Settings go in a new `[RNN]` section (`hidden_size`, `num_layers`, `bidirectional` for a BLSTM, `batch_size`), named for the network family so a later GRU type can reuse it; the `[RNN]` keys that are set go into the automatic run name. Both types support DANN and SAM; `predict_sample`, SHAP and ONNX export are not supported yet. Example: `examples/exp_emodb_lstm.ini`, tutorial: `docs/source/rnn_classification.md` (#256)
* fix bug: `mlp` and `cnn` named the probability columns after the classes present in the test split instead of the network's outputs, so a test split lacking a class got mislabelled columns and lost one (#472)

Version 1.13.2 (26-10-14)
-------------------------
* add Sharpness-Aware Minimization (SAM, Foret et al. 2021) for every neural model that builds its optimizer from `[MODEL] optimizer` (`aasist`, `mlp`, `mlp_reg`, `cnn`, `adm`): `[MODEL] sam = True` wraps the optimizer (`adamw`, `adam` or `sgd`) so that each step takes the gradient at the worst nearby point (radius `sam_rho`, default 0.05) and applies it to the original weights, which favours flat minima that tend to transfer better to unseen domains. It costs two forward/backward passes per batch and combines with DANN and gradient clipping; a step with a NaN loss or gradient is skipped. The five models share one step helper, `Model._optimize()`. SAM is added to the auto-generated run name (`..._sam`, `..._sam-rho0-1`), and other model types ignore the keys with a warning (#470)

Version 1.13.1 (26-10-13)
-------------------------
* add domain-adversarial training (DANN) for `[MODEL] type = aasist`, `mlp`, `mlp_reg`, `cnn` and `adm`: `[MODEL] dann_columns = ['source_db']` attaches one domain classifier per listed column to the model's last shared layer through a gradient-reversal layer, so the learned representation becomes invariant to e.g. the corpus or language of a sample -- useful for cross-corpus / cross-lingual generalization. Tuned with `dann_lambda`, `dann_weight` and `dann_reverse`; the heads are used for training only and are not saved with the model. Other model types ignore the keys (with a warning). DANN cannot be combined with `[FEATS] balancing`, and the auto-generated run/result names now carry the DANN settings (`..._dann-source_db`) so DANN runs don't share result or checkpoint paths with plain runs (with `[EXP] res_name` set the name is yours, so use a different `res_name` for each run). `finetune` is not supported yet (#465)

Version 1.13.0 (26-10-12)
-------------------------
* `FEATS.audmodel.embeddings_name` now also accepts a list of output names (e.g. `['arousal', 'valence', 'emotion.acoustic']`), extracting all of them in a single ONNX forward pass instead of one experiment per head; each head's columns are prefixed with its own name (#459)
* add a generic `audmodel_pred` autopredict target, reusing `FEATS.audmodel.id`/`FEATS.audmodel.embeddings_name`, writing one `<head>_pred` column per configured head (the raw value for a single-dimension head, or the argmax class label for a multi-dimension one) -- run it with `python -m nkululeko.predict --model audmodel_pred --config your_feats_config.ini --list your_dataset.csv --outfile your_dataset_with_audmodel.csv`. Named `audmodel_pred`, not `audmodel`, to avoid shadowing the existing `--model audmodel` generic feature-extractor usage (#459)
* fix bug: a cached train/dev/test split (`store/traindf.csv`/`testdf.csv`) was reused purely by file existence, so adding a column to a CSV-backed database's data file after a prior run silently kept using the stale split -- `value_counts`/`feature_distributions` on the new column failed with "unknown feature" until `store/` was deleted by hand. The split is now also rebuilt automatically when the source CSV is newer than the cache (#459)
* `explore`'s `feature_distributions` now also plots a speaker-level distribution (using the feature's mean) when speaker ids are available, alongside the existing sample-level one -- one row per `(speaker, label)` for a classification target, one row per speaker for a regression target -- mirrors `value_counts`' existing speaker-level plot, and avoids significance tests being dominated by segment count rather than real effect size (#459)
* warn when CUDA was requested (`MODEL.device`) for an ONNX-based feature extractor (`audmodel`, `auddim`, `agender_agender`) but onnxruntime silently fell back to CPU, e.g. missing cuDNN 9 (#459)

Version 1.12.1 (26-10-08)
-------------------------
* fix bug: `Dataset._drop_or_fill_missing()` (#455/#456) filled missing non-target values with the literal string `"na"`, which crashed outright on Categorical-dtype scheme columns (the normal shape of a gender/age/speaker scheme), silently converted numeric columns to object dtype, made `DATA.<name>.required` conflate the sentinel with a column that legitimately contains the real value `"na"`, and collapsed every row with no speaker id into one fake "na" speaker for speaker-based splitting/`limit_samples_per_speaker`. Reverted to real `NaN`, which needs no special-casing by any downstream consumer; rows with no speaker id are now excluded from speaker-split sampling and always kept in train instead (#461)
* fix bug: `Dataset.split()`'s `specified` split strategy (`DATA.<name>.test_tables`/`train_tables`) still applied a blanket `dropna()` to the split tables, dropping rows missing a value in *any* column of that table, even one that's never used; now only requires the target column to be non-null, consistent with the #455 fix (#464)
* `nkululeko.explore` and `nkululeko.predict` accept the config file as a positional argument, not just `--config`, matching `nkululeko.train`/`nkululeko.ensemble`/`nkululeko.augment` (#458)
* fix bug: `explore`'s speaker-level `value_counts` represented each speaker by its first sample, so for a within-speaker design (every speaker has samples of every target class, e.g. paired recordings) every speaker was counted only for whichever class happened to sort first -- wrong speaker-level distributions, and a crash once the speaker-level data collapsed to a single class. A speaker is now represented once per class it actually has samples of; a statistic that ends up with fewer than 2 groups is skipped with a warning instead of aborting the whole explore run (#462)
* fix bug: `feats_audmodel.py`'s cache key (both the whole-dataset store and the per-sample cache) didn't include `FEATS.audmodel.embeddings_name`, so switching to a different output head of the same model silently reused the previous head's cached values; feature columns also lost their real labels (e.g. "sadness", "arousal") and came back as plain integers. Both the cache key and the column labels are now fixed (#459)

Version 1.12.0 (26-10-08)
-------------------------
* add `source_db` column to pooled train/dev/test rows, tagging each row with the name of the `[DATA]` section it came from -- needed for per-database analysis of a pooled run, or anything that must treat databases as separate domains (e.g. domain-balanced batch sampling, domain-adversarial training) (#457)
* add `[MODEL] type = aasist`: an SSL frontend (HuggingFace wav2vec2/XLS-R) feeding the AASIST spectro-temporal graph-attention back end (Jung et al., ICASSP 2022) for audio anti-spoofing / deepfake detection, trained end to end on raw audio. Binary classification only; settings go in a new `[AASIST]` section (`ssl_model`, `max_len`, `batch_size`, `ssl_layer_pooling`, `freeze_ssl_frontend`) (#460)

Version 1.11.8 (26-10-02)
-------------------------
* fix bug: `Dataset.load()` used a blanket `dropna()` after merging in auto-probed demographic columns (age/gender/speaker), so any row missing *any* of these -- not just the target -- was silently dropped, with no row count or warning logged; a source database lacking a demographic scheme entirely lost every one of its rows without any visible sign anything was wrong. Only the target now requires a non-null value; other columns get the literal string `"na"` instead of dropping the row, and both the drop and the fill are logged via `Util.debug()` (#455)

Version 1.11.7 (26-10-01)
-------------------------
* add `[EXP] res_name` to override the auto-constructed experiment name (databases + target + model description) used in result/plot/checkpoint filenames, which can get too long for a project with many databases or feature sets (#451)
* fix bug: `[EXP] save = False` was ignored -- `Experiment.run()` read it via `config_val()`, which returns the raw string `"False"` (truthy) with no type coercion, so the experiment was always saved regardless of the ini setting; now uses `config_val_bool()` (#452)

Version 1.11.6 (26-09-29)
-------------------------
* [MODEL] save now defaults to [EXP] save (was hard-coded True), so configs setting only [EXP] save=False no longer write every epoch.
* With traindevtest=True and save disabled, the single best dev checkpoint is kept (older best is deleted) so the test-split reload no longer crashes with 'model file not found'.

Version 1.11.5 (26-09-24)
-------------------------
* fix bug: with `[MODEL] class_weight = True`, SVM_model applied balanced
  weighting twice -- svm.SVC(...) was constructed with
  `class_weight="balanced"` *and* Model.train() separately fit with a
  balanced `sample_weight`. sklearn multiplies the two together, so each
  class ended up weighted by the square of its balanced weight (e.g. ~30x
  instead of ~5.5x on a 16% minority class), pushing predictions toward
  the minority class far more aggressively than intended. class_weight is
  no longer set on the SVC constructor; the generic sample_weight path in
  Model.train() (shared with XGB) is now the only place weighting is
  applied. Model.train() returns early into _do_logo()/_x_fold_cross() for
  `[MODEL] logo`/`k_fold_cross`, which fit each fold with no sample_weight
  at all -- previously masked by the now-removed constructor fallback, so
  those two helpers were updated to compute and pass a balanced
  sample_weight per fold themselves whenever class_weight is requested

Version 1.11.4 (26-09-24)
-------------------------
* fix bug: nkululeko.models.model_tuned.TunedModel.train() crashed with
  `AttributeError: 'Column' object has no attribute 'dtype'` on any finetune
  run under datasets>=4 (self.dataset["train"]["targets"] returns a lazy
  Column there instead of a list)
* fix bug: finetuning with [FINETUNE] class_weight = True on GPU crashed with
  `RuntimeError: expected scalar type Half but found Float` (fp16 logits vs.
  the class-weight tensor's float32 dtype in CrossEntropyLoss); loss is now
  computed in fp32, which is also numerically safer under fp16 -- and (a
  follow-up fix to the fix) regression targets are now aligned to the same
  already-fp32 logits, not the model's original (possibly Half) output
  dtype, which had reintroduced the identical mismatch for MSE/L1/CCC/PCC
  under fp16 regression finetuning
* fix bug: `[MODEL] type = finetune` crashed on a fresh install with
  `ImportError: ... requires accelerate>=0.26.0` (now a declared dependency)
  and then with `RuntimeError: TensorBoardCallback requires tensorboard to be
  installed` (TensorBoardCallback is now skipped gracefully when tensorboard
  isn't installed, since nkululeko has its own separate reporting/plotting
  and never reads what it writes)
* fix bug: classifier predictions (get_predictions() and predict_sample())
  took the winning label from argmax(predict_proba()) instead of predict();
  for calibrated classifiers like SVC(probability=True), predict_proba is a
  separate Platt-scaling fit that can disagree with the decision function,
  so `[MODEL] class_weight = True` correctly shifted the SVM decision
  boundary on imbalanced data, but argmax over the (unshifted) calibrated
  probabilities silently discarded that and fell back to near-majority-class
  predictions; predict_proba is still used for the probability/uncertainty
  columns themselves
* fix bug: with `[EXP] traindevtest = True`, the final "best result across
  all runs" debug line said `best (DEV) result=...` even though the printed
  value was the real test-set score (self.modelrunner.split_name is stale
  by the time that line runs, having already been reset back to "dev")
* fix bug: `[FEATS] balancing` failed silently -- any exception (e.g. a
  missing imblearn install) was logged at DEBUG level only, and training
  continued on the original, unbalanced data with the experiment/result
  filenames still tagged as if balancing had been applied; now fails loudly
* fix: declare the `imbalanced-learn` PyPI package directly instead of
  `imblearn`, a legacy alias frozen at a single meaningless `0.0` release
* fix bug: MLP's get_loader() called df_x.values (which re-materializes the
  whole feature matrix) once per row inside its loop instead of once total,
  making loader construction O(n^2) -- 16114 rows after `balancing = ros`
  took over 10 minutes and 22 GB RSS; ~30s once hoisted outside the loop
* fix bug: Emotion2vecModel.predict() built its input tensor with no
  .to(device), unlike the sibling Model.predict() fixed in #442 for the
  same reason -- raises "Expected all tensors to be on the same device"
  once a reloaded emotion2vec finetune actually lives on GPU
* fix bug: MLP/CNN's get_probas() wrote raw logits into the per-class
  probability columns with no softmax; logits aren't bounded to [0, 1] and
  don't sum to 1, so the saved probabilities -- and anything derived from
  them (uncertainty, session averaging, calibration, a probability
  threshold on ROC) -- were silently wrong. The predicted label (argmax)
  was already correct either way, since softmax is monotonic
* fix: `uv lock` could not regenerate `uv.lock` from a clean checkout --
  shap==0.50.0 declares a broken dependency on a llvmlite prerelease
  (llvmlite==0.46.0b1) that was never published to PyPI for
  python_full_version >= 3.14 on macOS, and shap>=0.51.0 (which fixes that)
  requires Python>=3.11, conflicting with this project's declared
  requires-python = ">=3.10". shap is only ever imported lazily inside
  FeatureAnalyser.analyse_shap() (`[EXPL] shap = True`), so it's moved out
  of the core dependencies into its own `shap` extra (and kept in the `all`
  extra), gated by `; python_version >= '3.11'` so the requirement doesn't
  apply at all below that floor

Version 1.11.3 (26-09-23)
-------------------------
* document FEATS.type = emotion2vec and [FINETUNE] pretrained_model = emotion2vec
  in ini_file.md (both were already implemented but undocumented)
* fix bug: nkululeko.autopredict's `--model emotion` target (ap_emotion.py) discarded
  the extracted emotion2vec features and always returned "neutral" for every sample;
  add FEATS.type = emotion2vec_emotion (the emotion2vec_plus_* checkpoints' own
  classification output) and use it for a real per-file predicted emotion

Version 1.11.2 (26-09-23)
-------------------------
* fix: predicting a single file crashes for finetuned models

Version 1.11.1 (26-09-22)
-------------------------
* add FEATS.type = voicesauce: VoiceSauce-style voice-quality measures (H1, H2, H4,
  A1, A2, A3, spectral-tilt differences H1H2/H1A1/H1A2/H1A3/H2H4, and CPP), computed
  via parselmouth/Praat rather than wrapping opensauce-python (which turned out to be
  abandoned since 2019 and missing exactly these measures); see
  examples/exp_emodb_voicesauce_xgb.ini for a runnable example
* nkululeko.augment: accept the config file as a positional argument, not just
  --config (matching nkululeko.py and multidb.py)
* fix bug: VoicesauceSet.extract_sample() wrote to a fixed relative filename,
  unsafe under concurrent calls and left behind in the caller's working
  directory; now uses a unique temp file, removed in a finally block

Version 1.11.0 (26-09-17)
-------------------------
* introducing LODO (leave-one-database-out) for multidb

Version 1.10.6 (26-09-16)
-------------------------
* generalize PLOT.combine_per_speaker to any column via PLOT.combine_per_speaker.col
  (e.g. session instead of speaker), defaulting to speaker for backward compatibility

Version 1.10.5 (26-09-16)
-------------------------
* avoid redundant retraining via opt-in EXP.reuse_train
* fix bug: non-unique feature cache names

Version 1.10.4 (26-09-10)
-------------------------
* add split_strategy=column: split a database into train/dev/test by the values
  of an arbitrary column (e.g. recording location), via DATA.<db>.split_column
  and DATA.<db>.train_vals/test_vals/dev_vals (also accepting the "_values"
  spelling); the value lists must be pairwise disjoint to prevent train/test
  leakage; see examples/exp_emodb_split_column.ini for a runnable example

Version 1.10.3 (26-09-09)
-------------------------
* add mean row/column (excluding self-result) to multidb heatmap
* multidb: share each database's whole-database feature extraction across every
  pair it appears in, instead of re-extracting it once per pair (set DATA.no_reuse
  or FEATS.no_reuse to disable)
* multidb: accept the config file as a positional argument, not just --config

Version 1.10.2 (26-09-01)
-------------------------
* add sensitivity and specificity to binary classification reports
* add all available measures to results
* fix EER positive-class selection to match DATA.labels order, not encoder alphabetization

Version 1.10.1 (26-08-31)
-------------------------
* add functionality to finetuning

Version 1.10.0 (26-08-26)
-------------------------
* re-design finetuning

Version 1.9.0 (26-08-25)
-------------------------
* add silero noise remover as augmentation
* add auglib augmentation methods
* reuse shared caching logic

Version 1.8.14 (26-08-17)
-------------------------
* simplified result names

Version 1.8.13 (26-08-17)
-------------------------
* aliased nkululeko with train

Version 1.8.12 (26-08-17)
-------------------------
* fix bug that scatter plots for regression were called violin

Version 1.8.11 (26-08-17)
-------------------------
* added svr model for feature importance
* changed default optimizer to adamw (MLP/CNN/MLP regression and optimizer factory default)

Version 1.8.10 (26-08-13)
-------------------------
* added pcc as a metric and a loss for regression
* fixed bug in pcc computation

Version 1.8.9 (26-08-13)
------------------------
* fixed serious bug: mlp didn't match features and labels
* removed necessity for --config 

Version 1.8.8 (26-08-12)
------------------------
* fixed bug in multidb that reported metric was always UAR

Version 1.8.7 (26-08-12)
------------------------
* (re) added re-use of selected samples 

Version 1.8.6 (26-08-11)
------------------------
* added resume for predict

Version 1.8.5 (26-08-11)
------------------------
* fixed bug: mlp_reg tensor to cpu
* removed demo_predictor (obsolete for predict module)

Version 1.8.4 (26-08-10)
------------------------
* fix bug: unguarded init_model

Version 1.8.3 (26-08-10)
------------------------
* fix bug: best model reload

Version 1.8.2 (26-08-10)
------------------------
* fix bug: pytorch save 

Version 1.8.1 (26-08-10)
------------------------
* Added default value docs and fix security issues

Version 1.8.0 (26-08-06)
------------------------
* added avqi

Version 1.7.17 (26-08-05)
-------------------------
* fixed bugs and added docstring documentation

Version 1.7.16 (26-08-04)
-------------------------
* Thread ExperimentContext through orchestration objects (use_context / ContextAware) instead of global glob_conf state, so nkululeko can be used as a library

Version 1.7.15 (26-07-30)
-------------------------
* Fix multiple bugs: bare except, O(n²) concat, LabelEncoder error messages, dead code, exp type overwrite
* fixed test run warnings

Version 1.7.14 (26-07-28)
-------------------------
* Configurable abort threshold via FEATS.fail_threshold (default 0.5)

Version 1.7.13 (26-07-27)
-------------------------
* Bugfix: Fix auto-detection silently overwriting user-configured experiment type

Version 1.7.12 (26-07-08)
-------------------------
* fixed security issues with pickle

Version 1.7.11 (26-07-06)
-------------------------
* minor bugfixes

Version 1.7.10 (26-06-18)
-------------------------
* fix: scatterplots

Version 1.7.9 (26-06-17)
------------------------
* fix: replace unsafe eval() with getattr(), config_val_bool(), and ast.literal_eval()

Version 1.7.8 (26-06-16)
------------------------
* added automated binning

Version 1.7.7 (26-06-09)
------------------------
* new features for SPTK: lfcc and cqcc
* configurable audMLD feature sets
* handle multiple name-target combinations in the flags module
* handle also explore module with flags, beneath nkululeko
* store statistical results as text

Version 1.7.6 (26-06-03)
------------------------
* ease the transfer of projects by aligning file_paths

Version 1.7.5 (26-06-02)
------------------------
* fixed bug in barplots for EXPL.feature distribution

Version 1.7.4 (26-06-02)
------------------------
* added different plots for EXPL.feature distribution

Version 1.7.3 (26-05-28)
------------------------
* added caching for audmodel
* add layer selection for audmodel

Version 1.7.2 (26-05-28)
------------------------
* fixed database.colnames bug

Version 1.7.1 (26-05-27)
------------------------
* Add label_smoothing support for cross-entropy loss
* add progress bar when predicting file lists


Version 1.7.0 (26-05-14)
------------------------
* complete re-write (unification) of demo, feature_demo, testing and predict modules
* changed tests in nkululeko module, delivers now a complete report on the best model without retraining


Version 1.6.3 (26-05-04)
------------------------
* caching for audwav2vwc2 features

Version 1.6.2 (26-04-28)
------------------------
* minor bug fixes: 
* mlp_reg model save, 
* plot title newlines
* regression test result metric
* ax titles for binned conf matrices

Version 1.6.1 (26-04-27)
------------------------
* fixed bug in classification experiments with continuous data
* add dropna() to data import

Version 1.6.0 (26-04-27)
------------------------
* added silent segments for segmentation
* added caching for pyannote segmentation
* save logs and ini files to log directory

Version 1.5.0 (26-04-22)
------------------------
* Introduces Datasplitter to centralize split creation, label encoding, filtering, and feature extraction across datasets.
* Updates Experiment to delegate split/feature extraction to Datasplitter, and adjusts the testing entrypoint accordingly.
* Updates several example INI files (notably around EMODB) and performs small string/formatting cleanups.
* Introduces EXP sample_selection as a single point to select processing of test/train/all splits
* Added ONNX export for non-ANN models

Version 1.4.1 (26-04-09)
------------------------
* Added logfile storage

Version 1.4.0 (26-03-25)
------------------------
* Add more support/config for the segment module. Now, it can output an audio file and work directly on a file or folder without a config file (similar to the resample module)

Version 1.3.5 (26-03-19)
------------------------
* Fixed a bug where the speaker column was expected for empty DataFrames

Version 1.3.4 (26-03-16)
------------------------
* add data selection from config to feature_demo module

Version 1.3.3 (26-03-16)
------------------------
* resample replace now uses the original filename (instead of .wav extension)

Version 1.3.2 (26-03-16)
------------------------
* Fix/skip corrupted audio in feature extractors

Version 1.3.1 (26-03-04)
------------------------
* simplified code (audformat database loading)

Version 1.3.0 (26-03-02)
------------------------
* multiple test sets with per-dataset result reporting

Version 1.2.3 (26-02-23)
------------------------
* refactored optimizer and ADM model

Version 1.2.2 (26-02-10)
------------------------
* fixed feature_demo -> didn't use model from config
* fixed feature_demo -> didn't work without args.folder
* fixed bug in demo -> no output for microphone results

Version 1.2.1 (26-02-09)
------------------------
* Refactored google_translator.py to batch translate texts instead of one-by-one, significantly improving performance for multi-segment transcriptions

Version 1.2.0 (26-02-08)
------------------------
* added ADM model for deepfake artifact detection
* added focal loss function
* added binary cross entropy loss
* added weighted binary cross entropy loss

Version 1.1.9 (26-01-26)
------------------------
* fixed bug that data without speaker column caused error

Version 1.1.8 (26-01-26)
------------------------
* added EER

Version 1.1.7 (26-01-21)
------------------------
* print out speaker ids

Version 1.1.6 (26-01-20)
------------------------
* fixed bug that csv databases didn't get binned

Version 1.1.5 (26-01-20)
------------------------
* added auglib augmentation methods

Version 1.1.4 (26-01-19)
------------------------
* fixed stratification problems
* moved cont2cat mapping to general data loading

Version 1.1.3 (26-01-14)
------------------------
* added demo feature extractor functionality
* added ANN activation to distinguishable results

Version 1.1.2 (26-01-08)
------------------------
* added different activation functions
* added short layer notation for CNN networks

Version 1.1.1 (25-12-11)
------------------------
* fixed bug that logo didn't work with xgb model


Version 1.1.0 (25-11-20)
------------------------
* added regression plots for two continuous features and a 3rd target variable

Version 1.0.3 (25-11-06)
------------------------
* added implementation to demo segmented index databases
* made experiment.save = True default


Version 1.0.2 (25-11-03)
------------------------
* Applied consistent label decoding logic across t-SNE, UMAP, PCA, and custom scatter plot generation
* Added automatic label decoding for visualization in scatter plots when labels have been encoded for classification tasks


Version 1.0.1 (25-10-16)
------------------------
* added text classification as predictor

Version 1.0.0 (25-10-14)
------------------------
* added sptk example
* removed unused files from distribution

Version 0.99.0 (25-10-10)
-------------------------
* added EATD dataset
* added English Dialect corpus
* added SPTK features
* fixed BERT test files
* fixed missing DOI in paper.bib

Version 0.98.6 (25-10-01)
-------------------------
* fixed bug

Version 0.98.5 (25-10-01)
-------------------------
* added general mappings
* add the possibility to not print out os or praat feature names


Version 0.98.4 (25-09-24)
-------------------------
* added comparison plots for run results
* added statistic tests for feature distribution plots

Version 0.98.3 (25-09-18)
-------------------------
* updated balancing and scaling examples and slides
* fixed confusionmatrix labels out of range

Version 0.98.2 (25-09-17)
-------------------------
* Various bugfixes and added warnings

Version 0.98.1 (25-09-05)
-------------------------
* Enhanced BERT feature extraction with trust_remote_code=True parameter for custom model support

Version 0.98.0 (25-08-19)
-------------------------
* Adds nkululeko.flags module for automated parameter combination experiments
* Applies black code formatting across the entire codebase for consistency
* Includes comprehensive test coverage for the new flags functionality


Version 0.97.6 (25-08-13)
-------------------------
* fixed several bugs with respect to traindevtest with extra test data

Version 0.97.5 (25-08-12)
-------------------------
* added possibility to specify all speakers for splits

Version 0.97.4 (25-08-12)
-------------------------
* fixed bug about traindevtest and feature scaling
* changed format of database filter to dictionary
* printing out speaker names for speaker_split method

Version 0.97.3 (25-08-06)
-------------------------
* added dropout lists
* added bert models
* fixed save_test bug

Version 0.97.2 (25-08-05)
-------------------------
* bugfix: save test did not work any more

Version 0.97.1 (25-08-05)
-------------------------
* changed renaming of columns from replacement to copy

Version 0.97.0 (25-08-04)
-------------------------
* scaling methods added

Version 0.96.8 (25-07-31)
-------------------------
* added Nan check for feature importance analyzer

Version 0.96.7 (25-07-31)
-------------------------
* added gender difference for feature plots
* added experiment name to uncertainty plots


Version 0.96.6 (25-07-30)
-------------------------
* fixed bug: confusion matrix UAR is now based on actual values
* storage cache now keeps version for intermediate embedding layers

Version 0.96.5 (25-07-23)
-------------------------
* change layers specification
* rename audmodel to audwav2vec2
* add audmodel import

Version 0.96.4 (25-07-22)
-------------------------
* add percentage to confusion matrices

Version 0.96.3 (25-07-22)
-------------------------
* bugfix: extracting Bert embeddings on cuda gave error
* bugfix: traindevtest was only working when models were stored by some other value

Version 0.96.2 (25-07-16)
-------------------------
* bugfix: scatter plot for regression problems was not generated any more
* add category counts to console output

Version 0.96.1 (25-07-16)
-------------------------
* bugfix: wrong labels in confmatrix plots

Version 0.96.0 (25-07-14)
-------------------------
* added Bert feature extractor

Version 0.95.9 (25-07-14)
-------------------------
* added google translation

Version 0.95.8 (25-07-14)
-------------------------
* fix bug that bool was not detected as categorical


Version 0.95.7 (25-07-11)
-------------------------
* infer gender and age from audb misc table
* fix result plots in run folder

Version 0.95.6 (25-07-10)
-------------------------
* added uncertainty_threshold plot

Version 0.95.5 (25-07-08)
-------------------------
* fixed bug that categorical targets couldn't be super mapped

Version 0.95.4 (25-07-08)
-------------------------
* add supercategory label mapping e.g. angry, sad -> negative
* fix bug that mlp_reg might crash with CCC (no variance in training batch)

Version 0.95.3 (25-07-03)
-------------------------
* fix bug with classifying integers

Version 0.95.2 (25-07-01)
-------------------------
* added optimizer module

Version 0.95.1 (25-06-28)
-------------------------
* Moving and updating the balancing code to use a new DataBalancer class.
* Adding new test cases for balancing methods and updating file paths in predictor and reporting modules.
* Updating documentation to reflect the new balancing methods.

Version 0.95.0 (25-06-26)
-------------------------
* added prediction of text via whisper

Version 0.94.4 (25-06-26)
-------------------------
* add finetune and autopredict from emotion2vec

Version 0.94.3 (25-06-25)
-------------------------
* save of SHAP analysis into CSV (in addition to image)
* show debug of shape, t-sne, and pca (so can be opened directly from terminal/vs code)
* fix UMAP on the explore module (no need to run the experiment again)

Version 0.94.2 (25-06-02)
-------------------------
* added better error message: util.py might not have a logger 

Version 0.94.1 (25-04-03)
-------------------------
* fixed bug: plot uncertainties had wrong file path
* added possibility to filter several values for type, e.g. [type = [a, b]]

Version 0.94.0 (25-03-26)
-------------------------
* added train/dev/test experiments

Version 0.93.16 (25-02-13)
--------------------------
* added possibilty to omit area filling in plots
* added Mann-Whitney U test for binary category feature importance plots

Version 0.93.15 (25-01-30)
--------------------------
* fixed bug that last confusion matrix was not plotted

Version 0.93.14 (25-01-27)
--------------------------
* print cohen's d results to store

Version 0.93.13 (25-01-27)
--------------------------
* plot: replaced "class_label" by target name for continuous distributions

Version 0.93.12
---------------
* bugfix: map_continuous_to_cat crashed on empty data

Version 0.93.11
---------------
* bugfix: silero segmenter assigned file duration values

Version 0.93.10
---------------
* added nan check for imported features
* added LOGO result output

Version 0.93.9
--------------
* added manual seed to torch models

Version 0.93.8
--------------
* fixed bugs in plot
* added import_files_append=False

Version 0.93.7
--------------
* added a safety to remove nan values after mapping

Version 0.93.6
--------------
* added error message and hint for data.target_tables_append

Version 0.93.5
--------------
* fixed bug in dataset loading

Version 0.93.4
--------------
* ccc in plots now configurable

Version 0.93.3
--------------
* bugfix in plot

Version 0.93.2
--------------
* changed class_label in plots to actual target

Version 0.93.1
--------------
* made explore module more robust

Version 0.93.0
--------------
* integrated pyannote for speaker prediction for predict module

Version 0.92.2
--------------
* added some output to automatic speaker id

Version 0.92.1
--------------
* added a speaker plot to pyannote results 

Version 0.92.0
--------------
* added first version of automatic speaker prediction for segment module

Version 0.91.3
--------------
* some additions for robustness

Version 0.91.2
--------------
* making lint work by excluding constants from check

Version 0.91.1
--------------
* minor refactoring in ensemble module

Version 0.91.0
--------------
* fixed duration display in segmentation
* added possibility to use original segmentations (without max. duration)

Version 0.90.4
--------------
* added plot format for multidb

Version 0.90.3
--------------
* refactorings and documentations

Version 0.90.2
--------------
* added probability output to finetuning classification models
* switched path to prob. output from "store" to "results"

Version 0.90.1
--------------
* Add balancing for finetune and update data README

Version 0.90.0
--------------
* augmentation can now be done without target
* random splicing params configurable
* made kde default for plot continous/categorical plots

Version 0.89.2
--------------
* fix shap value calculation

Version 0.89.1
--------------
* print and save result of feature importance

Version 0.89.0
--------------
* added Roc plots and classification report on Debug


Version 0.88.12
---------------
* added n_jobs for sklearn processing
* re_named num_workers n_jobs

Version 0.88.11
--------------
* removed hack in Praat script 

Version 0.88.10
--------------
* SVM C val defaults to 1
* fixed agender_agender naming bug

Version 0.88.9
--------------
* added performance_weighted ensemble

Version 0.88.8
--------------
* some cosmetics

Version 0.88.7
--------------
* added use_splits for multidb

Version 0.88.6
--------------
* added test speaker assign

Version 0.88.5
--------------
* add a unique name to the uncertainty plot
* fix error in speaker embedding (still need speechbrain < 1.0)
* add get_target_name function in util

Version 0.88.4
--------------
* added more ensemble methods, e.g. based on uncertainty

Version 0.88.3
--------------
* fixed bug in false uncertainty estimation
* changed demo live recording

Version 0.88.2
--------------
* changed combine speaker results to show speakers not samples

Version 0.88.1
--------------
* added obligatory scatter plot for regression

Version 0.88.0
--------------
* added ensemble late fusion and AST features

Version 0.87.0
--------------
* added class probability output and uncertainty analysis

Version 0.86.8
--------------
* handle single feature sets as strings in the config

Version 0.86.7
--------------
* handles now audformat tables where the target is in a file index

Version 0.86.6
--------------
* now best (not last) result is shown at end

Version 0.86.5
--------------
* fix audio path detection in data csv import

Version 0.86.4
--------------
* add finetuning to the demo module

Version 0.86.3
--------------
* bugfixed: nan in finetuned model and double saving
* import features now get multiindex automatically

Version 0.86.2
--------------
* plots epoch progression for finetuned models now

Version 0.86.1
--------------
* functionality to push to hub
* fixed bug that prevented wavlm finetuning

Version 0.86.0
--------------
* added regression to finetuning
* added other transformer models to finetuning
* added output the train/dev features sets actually used by the model

Version 0.85.2
--------------
* added data, and automatic task label detection

Version 0.85.1
--------------
* fixed bug in model_finetuned that label_num was constant 2

Version 0.85.0
--------------
* first version with finetuning wav2vec2 layers

Version 0.84.1
--------------
* made resample independent of config file

Version 0.84.0
--------------
* added SHAP analysis
* started with finetuning

Version 0.83.3
--------------
* fixed a naming error in trill features that prevented storage of experiment

Version 0.83.2
--------------
* added default cuda if present and not stated

Version 0.83.1
--------------
* add test module to nkuluflag

Version 0.83.0
--------------
* test module now prints out reports

Version 0.82.4
--------------
* fixed bug in wavlm 

Version 0.82.3
--------------
* fixed another audformat peculiarity to interprete time values as nanoseconds

Version 0.82.2
--------------
* fixed audformat peculiarity that dataframes can have only one column

Version 0.82.1
--------------
* Add more test for GC action

Version 0.82.0
--------------
* added nkuluflag module

Version 0.81.7
--------------
* bugfixes
* added whisper feature extractor

Version 0.81.6
--------------
* updated documentation
* updated crema-d
* updated tests

Version 0.81.5
--------------
* added sex=gender for speaker mappings

Version 0.81.4
--------------
* fixed bug in demo module
* removed [MODEL] save

Version 0.81.3
--------------
* added confidence intervals to result reporting

Version 0.81.2
--------------
* added a parselmouth.Praat error if pitch out of range
* changed file path for demo_predictor

Version 0.81.1
--------------
* fixed bugs in demo module 
* made kernel for SVM/SVR configurable

Version 0.81.0
--------------
* added test selection to test module

Version 0.80.4
--------------
* added test-file folder to demo file lists

Version 0.80.3
--------------
* made sounddevice use optional as Portaudio library causes difficulties

Version 0.80.2
--------------
* fixed bug that caused clash with GPU/CPU use

Version 0.80.1
--------------
* added support for string value in import_features
+ added support for multiple extra training databases when doing multi-db experiments

Version 0.80.0
--------------
* fixed bug no feature import
* add support for multiple import feature files

Version 0.79.5
--------------
* fixed bug on demo without in- or output
* fixed bug that demo with DL feature extractors did not work

Version 0.79.4
--------------
* added functionality in demo for regression

Version 0.79.3
--------------
* fixed bug that test module did not work
* fixed bug that demo module did not work for ANNs
* added csv output for demo mode and file lists

Version 0.79.2
--------------
* fixed bug and report number of epochs for early stopping 

Version 0.79.1
--------------
* root directory does not have to end with /

Version 0.79.0
--------------
* added extra_train for multidb experiment

Version 0.78.2
--------------
* added transformer layer selection for wav2vec2
* removed best_model and epoch progression for non-DL models

Version 0.78.1
--------------
* added evaluation loss

Version 0.78.0
--------------
* added 3-d scatter plots
* removed epoch-plots if epoch_num=1

Version 0.77.14
--------------
* fixed bug preventing bin scaling to work

Version 0.77.13
--------------
* added bins scaler

Version 0.77.12
--------------
* fixed bug with scatter plots for numeric targets
* made type of numeric target distributions selectable, default "hist"

Version 0.77.11
--------------
* added simple target distribution plots

Version 0.77.10
--------------
* show the best and not the last result for multidb

Version 0.77.9
--------------
* added results text for multidb

Version 0.77.8
--------------
* added caption to multidb heatmap
* renamed datasets to databases in multidb

Version 0.77.7
--------------
* added multidb module

Version 0.77.6
--------------
* added functions to call modules with config file path directly

Version 0.77.5
--------------
* fixed augmentation bug for python version 10

Version 0.77.4
--------------
* made traditional augmentations (audiomentation module) configurable

Version 0.77.3
--------------
* added augment and train interface

Version 0.77.2
--------------
* added models for features importance computation

Version 0.77.1
--------------
* added permutation algorithm to compute feature importance
* shifted util.py to utils

Version 0.77.0
--------------
* added more latex report output
* got splitutils from a package

Version 0.76.0
--------------
* added possibility to aggregate feature importance models

Version 0.75.0
--------------
* added max val for reversing
* added xgb for feature importance

Version 0.74.6
--------------
* added standard Wav2vec2 model

Version 0.74.5
--------------
* added praat feature extractor for one sample

Version 0.74.4
--------------
* fixed bug combining augmentations

Version 0.74.3
--------------
* audiomentations interface changed

Version 0.74.2
--------------
* combined augmentation methods

Version 0.74.1
--------------
* fixed various bugs with augmentation

Version 0.74.0 
--------------
* added patience (early stopping)
* added MAE loss and measure

Version 0.73.0
--------------
* added reverse and scale arguments to target variable
* also, the data store can now be csv

Version 0.72.0
--------------
* worked over explore value counts section
* added bin_reals for all columns

Version 0.71.4
--------------
* automatic epoch reset if not ANN
* scatter plots now show a regression line

Version 0.71.3
--------------
* enabled scatter plots for all variables

Version 0.71.2
--------------
* enabled scatter plots for continuous labels

Version 0.71.1
--------------
* made a wav2vec default 
* renamed praat features, ommiting spaces
* fixed plot distribution bugs
* added feature plots for continuous targets

Version 0.71.0
--------------
* added explore visuals. 
* all columns from databases should now be usable

Version 0.70.0
--------------
* added imb_learn balancing of training set

Version 0.69.0
--------------
* added CNN model and melspec extractor

Version 0.68.4
--------------
* bugfix: got_gender was uncorrectly set

Version 0.68.3
--------------
* Feinberg Praat scripts ignore error and log filename

Version 0.68.2
--------------
* column names in datasets are now configurable

Version 0.68.1
--------------
* added error message on file to praat extraction

Version 0.68.0
--------------
* added stratification framework for split balancing

Version 0.67.0
--------------
* added first version of spotlight integration

Version 0.66.13
---------------
* small changes related to github worker

Version 0.66.12
---------------
* fixed bug that prevented Praat features to be selected 

Version 0.66.11
---------------
* removed torch from automatic install. depends on cpu/gpu machine

Version 0.66.10
---------------
* Removed print statements from feats_wav2vec2

Version 0.66.9
--------------
* Version that should install without requiring opensmile which seems not to be supported by all Apple processors (arm CPU (Apple M1))

Version 0.66.8
--------------
* forgot __init__.py in reporting module

Version 0.66.7
--------------
* minor changes to experiment class

Version 0.66.6
--------------
* minor cosmetics

Version 0.66.5
--------------
* Latex report now with images

Version 0.66.4
--------------
* Pypi version mixup

Version 0.66.3
--------------
* made path to PDF output relative to experiment root

Version 0.66.2
--------------
* enabled data-pacthes with quotes 
* enabled missing category labels
* used tqdm for progress display

Version 0.66.1
--------------
* start on the latex report framework

Version 0.66.0
--------------
* added speechbrain speakerID embeddings 

Version 0.65.9
--------------
* added a filter that ensures that the labels have the same size as the features

Version 0.65.8
--------------
* changed default behaviour of resampler to "keep original files"

Version 0.65.7
--------------
* more databases and force wav while resampling

Version 0.65.6
--------------
* minor catch for seaborn in plots

Version 0.65.5
--------------
* added fill_na in plot effect size

Version 0.65.4
--------------
* added datasets to distribution
* changes in wav2vec2

Version 0.65.3
--------------
* various bugfixes

Version 0.65.2
--------------
* fixed bug in dataset.csv that prevented correct paths for relative files
* fixed bug in export module concerning new file directory

Version 0.65.1
--------------
* small enhancements with transformer features

Version 0.65.0
--------------
* introduced export module

Version 0.64.4
--------------
* added num_speakers for reloaded data
* re-formatted all with black

Version 0.64.3
--------------
* added number of speakers shown after data load

Version 0.64.2
--------------
* added __init__.py for submodules

Version 0.64.1
--------------
* fix error on csv

Version 0.64.0
--------------
* added bin_reals
* added statistics for effect size and correlation to plots

Version 0.63.4
--------------
* fixed bug in split selection

Version 0.63.3
--------------
* Introduced data.audio_path


Version 0.63.2
--------------
* re-introduced min and max_length for silero segmenatation

Version 0.63.1
--------------
* fixed bug in resample

Version 0.63.0
--------------
* added wavlm model
* added error on filename for models

Version 0.62.1
--------------
* added min and max_length for silero segmenatation

Version 0.62.0
--------------
* fixed segment silero bug
* added all Wav2vec2 models
* added resampler module
* added error on file for embeddings

Version 0.61.0
--------------
* added HUBERT embeddings

Version 0.60.0
--------------
* some bugfixes
* new package structure
* fixed wav2vec2 bugs
* removed "cross_data" strategy 


Version 0.59.1
--------------
* bugfix, after fresh install, it seems some libraries have changed
* added no_warnings
* changed print() to util.debug()
* added progress to opensmile extract

Version 0.59.0
--------------
* introduced SQUIM features
* added SDR predict
* added STOI predict

Version 0.58.0
--------------
* added dominance predict
* added MOS predict 
* added PESQ predict 

Version 0.57.0
--------------
* renamed autopredict predict
* added arousal autopredict
* added valence autopredict 


Version 0.56.0
--------------
* added autopredict module
* added snr as feature extractor
* added gender autopredict
* added age autopredict
* added snr autopredict

Version 0.55.1
--------------
* changed error message in plot class

Version 0.55.0
--------------
* added segmentation module

Version 0.54.0
--------------
* added audeering public age and gender model embeddings and age and gender predictions

Version 0.53.0
--------------
* added file checks: size in bytes and voice activity detection with silero

Version 0.52.1
--------------
* bugfix: min/max duration_of_sample was not working

Version 0.52.0
--------------
* added flexible value distribution plots

Version 0.51.0
--------------
* added datafilter

Version 0.50.1
--------------
* added caller information for debug and error messages in Util

Version 0.50.0
--------------
* removed loso and added pre-selected logo (leave-one-group-out), aka folds

Version 0.49.1
--------------
* bugfix: samples selection for augmentation didn't work

Version 0.49.0
--------------
* added random-splicing

Version 0.48.1
--------------
* bugfix: database object was not loaded when dataframe was reused

Version 0.48.0
--------------
* enabled specific feature selection for praat and opensmile features

Version 0.47.1
--------------
* enabled feature storage format csv for opensmile features

Version 0.47.0
--------------
* added praat speech rate features

Version 0.46.0
--------------
* added warnings for non-existent parameters
* added sample selection for scatter plotting

Version 0.45.4
--------------
* added version attribute to setup.cfg

Version 0.45.4
--------------
* added __version__ attribute


Version 0.44.1
--------------
* bugfixing: feature importance: https://github.com/felixbur/nkululeko/issues/23
* bugfixing: loading csv database with filewise index https://github.com/felixbur/nkululeko/issues/24 

Version 0.45.2
--------------
* bugfix: sample_selection in EXPL was required wrongly

Version 0.45.2
--------------
* added sample_selection for sample distribution plots

Version 0.45.1
--------------
* fixed dataframe.append bug

Version 0.45.0
--------------
* added auddim as features
* added FEATS store_format
* added device use to feat_audmodel

Version 0.44.1
--------------
* bugfixes

Version 0.44.0
--------------
* added scatter functions: tsne, pca, umap

Version 0.43.7
--------------
* added clap features

Version 0.43.6
--------------
* small bugs


Version 0.43.5
--------------
* because of difficulties with numba and audiomentations importing audiomentations only when augmenting

Version 0.43.4
--------------
* added error when experiment type and predictor don't match

Version 0.43.3
--------------
* fixed further bugs and added augmentation to the test runs

Version 0.43.2
--------------
* fixed a bug when running continuous variable as classification problem

Version 0.43.1
--------------
* fixed test_runs

Version 0.43.0
--------------
* added augmentation module based on audiomentation

Version 0.42.0
--------------
* age labels should now be detected in databases

Version 0.41.0
--------------
* added feature tree plot

Version 0.40.1
--------------
* fixed a bug: additional test database was not label encoded

Version 0.40.0
--------------
* added EXPL section and first functionality
* added test module (for test databases)

Version 0.39.0
--------------
* added feature distribution plots
* added plot format

Version 0.38.3
--------------
* added demo mode with list argument

Version 0.38.2
--------------
* fixed a bug concerned with "no_reuse" evaluation

Version 0.38.1
--------------
* demo mode with file argument

Version 0.38.0
--------------
* fixed demo mode

Version 0.37.2
--------------
* mainly replaced pd.append with pd.concat


Version 0.37.1
--------------
* fixed bug preventing praat feature extraction to work

Version 0.37.0
--------------
* fixed bug cvs import not detecting multiindex 

Version 0.36.3
--------------
* published as a pypi module

Version 0.36.0
--------------
* added entry nkululeko.py script


Version 0.35.0
--------------
* fixed bug that prevented scaling (normalization)

Version 0.34.2
--------------
* smaller bug fixed concerning the loss_string

Version 0.34.1
--------------
* smaller bug fixes and tried Soft_f1 loss


Version 0.34.0
--------------
* smaller bug fixes and debug ouputs

Version 0.33.0
--------------
* added GMM as a model type

Version 0.32.0
--------------
* added audmodel embeddings as features

Version 0.31.0
--------------
* added models: tree and tree_reg

Version 0.30.0
--------------
* added models: bayes, knn and knn_reg

Version 0.29.2
--------------
* fixed hello world example


Version 0.29.1
--------------
* bug fix for 0.29


Version 0.29.0
--------------
* added a new FeatureExtractor class to import external data

Version 0.28.2
--------------
* removed some Pandas warnings
* added no_reuse function to database.load()

Version 0.28.1
--------------
* with database.value_counts show only the data that is actually used


Version 0.28.0
--------------
* made "label_data" configuration automatic and added "label_result"


Version 0.27.0
--------------
* added "label_data" configuration to label data with trained model (so now there can be train, dev and test set)

Version 0.26.1
--------------
* Fixed some bugs caused by the multitude of feature sets
* Added possibilty to distinguish between absolut or relative pathes in csv datasets

Version 0.26.0
--------------
* added the rename_speakers funcionality to prevent identical speaker names in datasets

Version 0.25.1
--------------
* fixed bug that no features were chosen if not selected

Version 0.25.0
--------------
* made selectable features universal for feature sets

Version 0.24.0
--------------
* added multiple feature sets (will simply be concatenated)

Version 0.23.0
--------------
* added selectable features for Praat interface

Version 0.22.0
--------------
* added David R. Feinberg's Praat features, praise also to parselmouth

Version 0.21.0
--------------

* Revoked 0.20.0
* Added support for only_test = True, to enable later testing of trained models with new test data

Version 0.20.0
--------------

* implemented reuse of trained and saved models

Version 0.19.0
--------------

* added "max_duration_of_sample" for datasets


Version 0.18.6
--------------

* added support for learning and dropout rate as argument


Version 0.18.5
--------------

* added support for epoch number as argument

Version 0.18.4
--------------

* added support for ANN layers as arguments

Version 0.18.3
--------------

* added reuse of test and train file sets
* added parameter to scale continous target values: target_divide_by


Version 0.18.2
--------------

* added preference of local dataset specs to global ones

Version 0.18.1
--------------

* added regression value display for confusion matrices

Version 0.18.0
--------------

* added leave one speaker group out

Version 0.17.2
--------------

* fixed scaler, added robust



Version 0.17.0
--------------

* Added minimum duration for test samples


Version 0.16.4
--------------

* Added possibility to combine predictions per speaker (with mean or mode function)

Version 0.16.3
--------------

* Added minimal sample length for databases


Version 0.16.2
--------------

* Added k-fold-cross-validation for linear classifiers

Version 0.16.1
--------------

* Added leave-one-speaker-out for linear classifiers


Version 0.16.0
--------------

* Added random sample splits

