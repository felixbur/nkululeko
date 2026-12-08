# autostudy backlog

Known problems found while building, with the feature or pull request that
should fix them. Each entry says what is wrong, where, why it matters and
who fixes it.

## SVD recipe (`data/svd/process_database.py`): for F9 / PR-D

Found 8 December 2026 while designing F1. Not fixed yet.

1. **The speaker ID is dropped.** In the `data/svd/*.lst` files, column 1
   (index 0) is the recording session ID and column 4 (index 3, "column D")
   is the speaker ID. The script keeps only `file` (built from column 1) and
   `label`, so the CSVs it writes have no speaker column.
   *Why it matters:* without speaker IDs, the speaker-disjoint checks (S1, S2)
   cannot run, and the compiler must stop and ask (refusal rule R7). As
   shipped, SVD cannot be used by autostudy.
   *Fix:* write a `speaker` column (from index 3) to every CSV, and add
   `data/svd/autostudy.yml` once the registry (F1b) exists.

2. **Two missing commas in `audio_types`.** Python joins two string literals
   written next to each other into one string. So `'i_l' 'i_h'` becomes
   `'i_li_h'`, and `'all' 'aiu'` becomes `'allaiu'`.
   *Why it matters:* the script never writes CSVs for `i_l`, `i_h`, `all` or
   `aiu`. Instead it writes CSVs for the names `i_li_h` and `allaiu`, which
   point to audio files that do not exist.
   *Fix:* add the two commas.

3. **Minor:** the `print(f"Number of {name} samples: ...")` line runs after
   the inner loop, so it reports the size of the last audio type only.

## CNN load-path test fails on GPU machines: small upstream fix

Found 8 December 2026 while running `pytest tests/` for F1a. Not fixed yet.

`tests/models/test_model_cnn_load_path.py::test_load_path_builds_a_usable_model`
fails on a machine with a GPU:

```
RuntimeError: Input type (torch.FloatTensor) and weight type
(torch.cuda.FloatTensor) should be the same
```

*Cause:* `CNNModel.load_path` moves the model to the GPU when one is
available, but the test builds its input with `torch.rand(2, 3, 256, 256)`,
which stays on the CPU. CI installs CPU-only torch, so the test passes there.
With the GPU hidden (`CUDA_VISIBLE_DEVICES=""`) it passes on the A100 server
too.

*Why it matters:* `pytest tests/` on the A100 server always shows this one
failure, which can hide a real one.

*Fix:* create the test input on the model's device, e.g.
`torch.rand(2, 3, 256, 256, device=next(model.model.parameters()).device)`.
A small, separate upstream pull request from upstream `main` (only with
abou's OK).
