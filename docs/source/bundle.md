# Bundle: Export and Inference

Nkululeko provides a **bundle** module to export a trained experiment as a self-contained, portable directory. This bundle can then be shared with others and used for inference on new audio files without requiring the original training data or configuration.

## Overview

A bundle directory contains everything needed for inference:

- `manifest.json` — metadata and artifact paths
- `inference.ini` — sanitized config (no training paths or private data)
- `model.pkl` — the trained model
- `scaler.pkl` — the fitted scaler (if scaling was used)
- `label_encoder.pkl` — the label encoder (for classification)
- `feature_schema.json` — feature column names and dimensions
- `README.md` — human-readable description
- `model.pkl.sha256` etc. — checksums of the `.pkl` files. `infer` stops if a file doesn't match its checksum. This finds damaged files, but doesn't protect against bundles from untrusted sources, because anyone who changes a file can also change its checksum.

This is the *native* format, which only Nkululeko can read. To run a model without Nkululeko, scikit-learn or PyTorch, or to publish it, export an [ONNX bundle](#onnx-bundles), which contains no pickle files.

## Tutorial: Polish Emotion Recognition Bundle

This tutorial walks through training a model on the Polish emotion recognition dataset, exporting it as a bundle, and using the bundle for inference on new audio files.

### Prerequisites

1. Install nkululeko (see [Installation](installation.rst)).
2. Download and prepare the Polish dataset (see `data/polish/README.md`):

```bash
cd data/polish
unzip polish_speech_emotions.zip
python3 process_database.py
cd ../..
```

### Step 1: Train the Model

First, train a model using the Polish dataset. Use the tutorial config file `tutorials/tut_bundle_polish.ini`:

```ini
[EXP]
root = ./
name = results/exp_polish_bundle
runs = 1
epochs = 1
save = True

[DATA]
databases = ['train', 'dev', 'test']
train = ./data/polish/polish_train.csv
train.type = csv
train.absolute_path = False
train.split_strategy = train
dev = ./data/polish/polish_dev.csv
dev.type = csv
dev.absolute_path = False
dev.split_strategy = train
test = ./data/polish/polish_test.csv
test.type = csv
test.absolute_path = False
test.split_strategy = test
target = emotion
labels = ['anger', 'neutral', 'fear']

[FEATS]
type = ['os']
scale = standard

[MODEL]
type = xgb
save = True
```

Key settings:
- `[EXP] save = True` — saves the experiment state so it can be exported.
- `[MODEL] save = True` — saves the trained model file.
- `[FEATS] scale = standard` — applies standard scaling (bundled with the export).

Run the training:

```bash
python3 -m nkululeko.train --config tutorials/tut_bundle_polish.ini
```

### Step 2: Export the Bundle

After training, export the model as a bundle:

```bash
python3 -m nkululeko.bundle --config tutorials/tut_bundle_polish.ini
```

By default, the bundle is saved to `<root>/<name>/export/`. You can specify a custom output directory:

```bash
python3 -m nkululeko.bundle --config tutorials/tut_bundle_polish.ini --output ./my_polish_bundle
```

The exported bundle directory will contain:

```
my_polish_bundle/
├── manifest.json
├── inference.ini
├── model.pkl
├── model.pkl.sha256
├── scaler.pkl
├── scaler.pkl.sha256
├── label_encoder.pkl
├── label_encoder.pkl.sha256
├── feature_schema.json
└── README.md
```

### Step 3: Run Inference with the Bundle

Use the `nkululeko.infer` module to predict emotions on new audio files using the exported bundle.

#### Predict a single file

```bash
python3 -m nkululeko.infer ./my_polish_bundle --file /path/to/audio.wav
```

#### Predict multiple files

```bash
python3 -m nkululeko.infer ./my_polish_bundle --file file1.wav file2.wav file3.wav
```

#### Predict all audio files in a folder

```bash
python3 -m nkululeko.infer ./my_polish_bundle --folder /path/to/audio_folder --outfile predictions.csv
```

#### Predict files from a CSV list

```bash
python3 -m nkululeko.infer ./my_polish_bundle --list files.csv --outfile predictions.csv
```

### Step 4: Interpret Results

For classification tasks, the output includes:
- Per-class probabilities (e.g., `anger`, `neutral`, `fear`)
- The `predicted` column with the most likely label

Example output for a single file:

```
/path/to/audio.wav    anger: 0.85
/path/to/audio.wav    neutral: 0.10
/path/to/audio.wav    fear: 0.05
/path/to/audio.wav    predicted: anger
```

If the experiment has [several targets](ini_file.md), each of them has these columns with its name in front, e.g. `emotion_anger`, `emotion_predicted` and `gender_predicted`.

When using `--outfile`, results are saved as a CSV file with an audformat segmented index.

## Programmatic API

You can also use the bundle for inference in Python scripts:

```python
from nkululeko.infer import infer_from_bundle

results = infer_from_bundle(
    bundle_dir="./my_polish_bundle",
    files=["audio1.wav", "audio2.wav"],
)
print(results)
```

## ONNX bundles

An ONNX bundle holds the model as an [ONNX](https://onnx.ai) graph. It needs ONNX Runtime, but neither the training frameworks nor pickle, which can execute code when a file from an unknown source is loaded.

```bash
pip install nkululeko[onnx]
python3 -m nkululeko.bundle --config exp.ini --format onnx --output ./my_onnx_bundle
```

Without `--output`, the bundle is saved to `<root>/<name>/export_onnx/`. The training config needs `[EXP] save = True` and `[MODEL] save = True`, as for native bundles.

```
my_onnx_bundle/
├── manifest.json
├── model.onnx
├── feature_schema.json
├── inference.ini
└── README.md
```

`nkululeko.infer` reads ONNX bundles in the same way as native ones:

```bash
python3 -m nkululeko.infer ./my_onnx_bundle --file /path/to/audio.wav
```

The format is shared with [Sherox](https://github.com/bagustris/sherox), a tool to run models without Nkululeko (see [sherox#20](https://github.com/bagustris/sherox/issues/20)).

### What is supported

| | Supported | Refused, with an error |
|---|---|---|
| Classification | `svm`, `xgb`, `knn`, `tree`, `bayes`, `mlp` | all others, e.g. `gmm`, `cnn`, `lstm`, `finetune` |
| Regression | `svr`, `xgr`, `knn_reg`, `tree_reg`, `lin_reg`, `mlp_reg` | all others |
| `[DATA] target` | one target | several targets |
| `[FEATS] scale` | `standard`, `robust`, `minmax`, `maxabs`, none | `speaker`, `bins`, `normalizer`, `powertransformer`, `quantiletransformer` |
| `[MODEL] nan_strategy` | `zero`, `drop` | `mean`, `median` (the fill values are not stored) |
| `[FEATS] nan_strategy`, for `praat`, `voicesauce`, `import`, `sptk`, `lfcc` and `cqcc` | `zero`, `drop` | `mean`, `median` |

Before writing the bundle, the exporter predicts up to 256 training samples with both the trained model and the graph. If the results differ by more than 0.0001, or a predicted class differs, it stops and writes nothing. This is currently the case for `knn` with `weights = distance`, which the converter does not reproduce.

For `knn` and `knn_reg`, a sample can have several training samples at exactly the same distance, for example if the training data contains duplicates. ONNX Runtime and scikit-learn may then choose different neighbours, so that single predictions differ. Such samples are left out of the comparison. If this applies to all of them, the bundle is written with a warning that the predictions could not be compared.

For `svm`, the predicted class is not always the most probable one: scikit-learn estimates the probabilities separately from the decision. The graph therefore has a second output `label` with the class that the experiment reports.

The features are not part of the graph: another tool has to extract them exactly like Nkululeko, or get them ready-made. The bundle works with any feature type that yields one vector per sample. The complete path from audio file to prediction was tested with openSMILE (`os`). If a feature setting is a path on your computer (e.g. `wav2vec2.model = /data/my_model`), it is left out, listed as `omitted_settings`, and `nkululeko.infer` refuses to extract features.

### The manifest

An example for a classifier with three classes, shortened:

```json
{
  "bundle_version": "2.0",
  "format": "onnx",
  "nkululeko_version": "1.14.13",
  "task": "classification",
  "target": "emotion",
  "model_type": "svm",
  "artifacts": {
    "model": "model.onnx",
    "feature_schema": "feature_schema.json",
    "inference_config": "inference.ini"
  },
  "checksums": {"model.onnx": "fd25d2...", "feature_schema.json": "251a74...", "inference.ini": "14793e..."},
  "classes": [
    {"id": 0, "label": "anger"},
    {"id": 1, "label": "fear"},
    {"id": 2, "label": "neutral"}
  ],
  "labels": ["anger", "neutral", "fear"],
  "features": {
    "type": ["os"], "set": "eGeMAPSv02", "level": "functionals", "scale": "standard",
    "sampling_rate": 16000, "extractor_versions": {"opensmile": "2.6.0"}
  },
  "onnx": {
    "opset": {"ai.onnx.ml": 1, "": 9},
    "ir_version": 8,
    "input": {"name": "input", "dtype": "float32", "shape": [null, 88]},
    "outputs": [
      {"name": "probabilities", "role": "probabilities", "kind": "tensor", "dtype": "float32", "shape": [null, 3]},
      {"name": "label", "role": "label", "kind": "tensor", "dtype": "int64", "shape": [null]}
    ]
  },
  "prediction": {"source": "label", "output": "label"},
  "preprocessing": {"input_stage": "raw", "embedded": ["standard", "impute_zero"], "external": [], "nan": "graph"},
  "tolerance": {"atol": 0.0001, "rtol": 0.0001}
}
```

To predict with a bundle:

1. Check `format` and the major number of `bundle_version`, and compare the SHA-256 `checksums`. They detect damaged files, not a malicious sender.
2. Arrange the features by name in the order of `columns` in `feature_schema.json`. Missing features are an error, do not replace them by zeros. If two feature types have the same column names, the repeated ones are numbered in the order of the features, e.g. `0`, `0.1`, `0.2`.
3. Pass them as float32, **without scaling** (`input_stage` is `raw`). `null` in a shape is the batch size. NaN is allowed: the graph scales first and then replaces NaN by zero. Infinite values are not allowed.
4. Take the prediction from the output `prediction.output`, depending on `prediction.source`:

   | `source` | Used for | Prediction |
   |---|---|---|
   | `label` | `svm` | The output is the `id` of the predicted class in `classes`. |
   | `argmax` | all other classifiers | The index of the largest probability is the position in `classes`. |
   | `value` | regression | The output is the predicted value, its shape is `[null, 1]`. |

   The columns of `probabilities` have the order of `classes`. Do not use `labels` for this, it has the order of the config file.

If `target_divide_by` is present, the regression model was trained with a divided target; multiply its output by this number to get the original scale. `nkululeko.infer` does not do this: like the experiment, it reports the divided value, for native and for ONNX bundles.

`features.sampling_rate` is the sampling rate of the training files, or `null` if it is unknown or not the same for all (for more than 1000 files, only a part is checked). openSMILE and Praat features depend on it, because they are computed without resampling.

`features`, `labels`, `tolerance` and `onnx.exporter` are for information. New keys may be added in later versions, so ignore unknown ones.

With ONNX Runtime alone:

```python
import json
import numpy as np
import onnxruntime

with open("my_onnx_bundle/manifest.json") as f:
    manifest = json.load(f)
session = onnxruntime.InferenceSession("my_onnx_bundle/model.onnx")
features = np.zeros((2, 88), dtype=np.float32)  # your features
prediction = manifest["prediction"]
output = session.run([prediction["output"]], {manifest["onnx"]["input"]["name"]: features})[0]
classes = manifest["classes"]
if prediction["source"] == "label":
    labels = {c["id"]: c["label"] for c in classes}
    print([labels[i] for i in output.tolist()])
elif prediction["source"] == "argmax":
    print([classes[i]["label"] for i in output.argmax(axis=1)])
else:
    print(output[:, 0])
```

### Sharing on Hugging Face

Upload the files of the bundle directory to the top level of a model repository:

```bash
hf upload <user>/<model> ./my_onnx_bundle
```

Before that, add to `README.md`:

- the license of the model, also as `license:` in the [model card metadata](https://huggingface.co/docs/hub/model-cards). Check that the licenses of the training data and of a pretrained feature extractor allow sharing.
- the training data, the intended use, and the results on test data.
- for a pretrained feature extractor, the revision of its checkpoint, which the manifest does not contain.

The bundle has no training data or file names, but for `svm`, `svr`, `knn` and `knn_reg` the graph contains feature vectors of training samples.

## Notes

- The bundle is self-contained and does not require the original training data or configuration.
- Feature extraction is performed automatically during inference using the same settings used during training.
- A native bundle can be shared across machines as long as the same Python and nkululeko versions are available (check `manifest.json` for version info).
- Models of type `mlp` and `mlp_reg` need `--format onnx`, except if they were trained on several targets.
- Models that were trained on several targets need the native format, the default.
- For the Polish dataset, the labels are: `anger`, `neutral`, `fear`.
- Set `[EXP] save = True` and `[MODEL] save = True` in your training config before exporting.
