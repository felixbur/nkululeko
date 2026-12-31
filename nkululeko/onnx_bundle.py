# onnx_bundle.py
"""Pickle-free ONNX variant of the nkululeko bundle.

``export_onnx_bundle`` is used by ``nkululeko.bundle --format onnx``,
``load_onnx_bundle`` and ``predict_onnx`` by ``nkululeko.infer``. The manifest
is described in ``docs/source/bundle.md``; other tools (e.g. sherox) read it
too, so a change that breaks them needs a new major ``bundle_version``.
"""

import configparser
import copy
import hashlib
import importlib.metadata
import importlib.util
import json
import os

import audeer
import audiofile
import numpy as np
import pandas as pd

from nkululeko import onnx_export
from nkululeko.bundle import (
    _build_feature_schema,
    _build_inference_ini,
    _build_manifest,
    _build_readme,
    _get_scaler_obj,
)
from nkululeko.utils.files import safe_path
from nkululeko.utils.sequences import is_sequence
from nkululeko.utils.targets import get_multi_targets

BUNDLE_VERSION = "2.0"
CLASSIFIERS = ("svm", "xgb", "knn", "tree", "bayes", "mlp")
REGRESSORS = ("svr", "xgr", "knn_reg", "tree_reg", "lin_reg", "mlp_reg")
SCALERS = ("standard", "robust", "minmax", "maxabs")
# Largest accepted difference between the native model and the ONNX graph,
# absolute and relative to the native output.
TOLERANCE = 1e-4
PROBE_ROWS = 256
# Largest number of training files of which the sampling rate is read.
RATE_FILES = 1000
# [FEATS] options without a prefix that change the extracted features
FEATURE_OPTIONS = (
    "set",
    "level",
    "pooling",
    "features",
    "nan_strategy",
    "fft_win_dur",
    "fft_hop_dur",
    "fft_nbands",
    "size",
    "assignments",
    "with_os",
)
# feature types that fill missing values as set by [FEATS] nan_strategy
NAN_STRATEGY_TYPES = ("praat", "voicesauce", "import", "sptk", "lfcc", "cqcc")
# feature types (or their first part) and the package that computes them
EXTRACTOR_PACKAGES = {
    "os": "opensmile",
    "praat": "praat-parselmouth",
    "ast": "transformers",
    "bert": "transformers",
    "hubert": "transformers",
    "wav2vec2": "transformers",
    "wavlm": "transformers",
    "whisper": "transformers",
}

_PICKLES = ("model.pkl", "scaler.pkl", "label_encoder.pkl")


class BundleError(ValueError):
    """The ONNX bundle is invalid, or does not fit the features."""


# ---------------------------------------------------------------------------
# export
# ---------------------------------------------------------------------------


def _check_supported(util, model_type, feats_type, scale_type, scaler_feats, feats):
    """Stop with an error if the experiment can't be represented faithfully."""
    targets = get_multi_targets(util.context)
    if targets:
        util.error(
            f"ONNX bundles do not support several targets ({', '.join(targets)}). "
            "Use the native format."
        )
    supported = CLASSIFIERS if util.exp_is_classification() else REGRESSORS
    if model_type not in supported:
        util.error(
            f"ONNX bundles do not support [MODEL] type = {model_type} for this "
            f"task. Supported: {', '.join(supported)}."
        )
    if feats is None or feats.empty:
        util.error("The saved experiment has no training features.")
    if is_sequence(feats):
        util.error("ONNX bundles do not support frame-level feature sequences.")
    if scale_type:
        if scale_type not in SCALERS:
            util.error(
                f"ONNX bundles do not support [FEATS] scale = {scale_type}. "
                f"Supported: {', '.join(SCALERS)}."
            )
        if not hasattr(getattr(scaler_feats, "scaler", None), "n_features_in_"):
            util.error(
                f"[FEATS] scale = {scale_type} is set, but the saved experiment "
                "has no fitted scaler. Train the experiment again."
            )
    trained_scale = getattr(scaler_feats, "scaler_type", scale_type) or None
    if trained_scale != (scale_type or None):
        util.error(
            f"The experiment was trained with [FEATS] scale = {trained_scale}, but "
            f"the configuration has {scale_type or None}. Use the configuration "
            "of the training."
        )
    sections = ["MODEL"]
    if any(ft in NAN_STRATEGY_TYPES for ft in feats_type):
        sections.append("FEATS")
    for section in sections:
        strategy = str(util.config_val(section, "nan_strategy", "zero"))
        if strategy.strip().lower() in ("mean", "median"):
            util.error(
                f"ONNX bundles do not support [{section}] nan_strategy = "
                f"{strategy}: the fill values are not stored with the "
                "experiment. Use zero."
            )


def _classes(util, label_encoder, class_ids):
    """List class ids and labels in the order of the probability columns."""
    if label_encoder is None:
        return [{"id": int(c), "label": str(c)} for c in class_ids]
    known = len(label_encoder.classes_)
    if max(class_ids) >= known:
        util.error(
            f"The model has {len(class_ids)} classes, but only {known} occurred "
            "in the training data. Fix [DATA] labels and train again."
        )
    labels = label_encoder.inverse_transform([int(c) for c in class_ids])
    return [{"id": int(c), "label": str(l)} for c, l in zip(class_ids, labels)]


def _probe(feats_train, scaler):
    """Get raw float32 feature rows, the last one with a missing value."""
    values = feats_train.values[:PROBE_ROWS]
    if scaler is not None:
        # the experiment stores the features after scaling
        values = scaler.inverse_transform(values)
    values = np.vstack([values, values[:1]]).astype(np.float32)
    values[-1, 0] = np.nan
    return values


def _native_outputs(model, clf, feats, is_classifier):
    """Predict from scaled features with the native model.

    Returns:
        tuple: The probabilities or values, and the predicted class ids as
        reported by the experiment (None for regression).
    """
    if model.is_ann():
        import torch

        model.model.eval()
        with torch.no_grad():
            outputs = model.model(torch.from_numpy(feats).to(model.device))
            if is_classifier:
                outputs = torch.softmax(outputs, dim=1)
        outputs = outputs.cpu().numpy()
        return outputs, outputs.argmax(axis=1) if is_classifier else None
    if is_classifier:
        return clf.predict_proba(feats), clf.predict(feats)
    return np.asarray(clf.predict(feats)).reshape(-1, 1), None


def _tied_neighbours(clf, feats):
    """Find rows for which the choice of the k nearest neighbours is arbitrary.

    This happens with duplicates in the training data: if the k-th and the
    next neighbour are equally far, implementations may pick either one.
    """
    k = getattr(clf, "n_neighbors", None)
    if k is None or k >= clf.n_samples_fit_:
        return np.zeros(len(feats), dtype=bool)
    distances, _ = clf.kneighbors(feats, n_neighbors=k + 1)
    return np.isclose(distances[:, k - 1], distances[:, k])


def _undecided(clf, feats, probabilities, uses_votes):
    """Find rows for which rounding can change the predicted class."""
    if uses_votes:
        # an SVM decides between each pair of classes, the most votes win
        clf = copy.copy(clf)
        clf.decision_function_shape = "ovo"
        margins = np.abs(clf.decision_function(feats)).reshape(len(feats), -1)
        return margins.min(axis=1) <= TOLERANCE * max(1, margins.max())
    best = np.sort(probabilities, axis=1)[:, -2:]
    return best[:, -1] - best[:, 0] <= 2 * TOLERANCE


def _verify(util, graph_bytes, model, clf, scaler, raw, class_ids):
    """Compare the ONNX graph with the native model, stop if they differ.

    Both the probabilities (or values) and the final classes are compared,
    because the classes of an SVM do not follow from its probabilities.
    If all samples have tied neighbours, only the shape of the output is checked.
    """
    # like nkululeko.infer: scale, then replace NaN by zero
    feats = raw if scaler is None else scaler.transform(raw)
    feats = np.nan_to_num(feats, nan=0.0)
    clear = np.ones(len(feats), dtype=bool)
    if not model.is_ann():
        clear = ~_tied_neighbours(clf, feats)
    only_tied = not clear.any()
    if not only_tied:
        feats, raw = feats[clear], raw[clear]
    is_classifier = class_ids is not None
    expected, expected_ids = _native_outputs(model, clf, feats, is_classifier)
    actual, *label = _session(graph_bytes).run(None, {onnx_export.INPUT_NAME: raw})
    same = actual.shape == expected.shape
    if same and only_tied:
        util.warn(
            "The predictions of the ONNX graph could not be compared with the "
            "trained model: all tested samples have several equally distant "
            "neighbours, probably because of duplicates in the training data."
        )
        return
    same = same and np.allclose(actual, expected, rtol=TOLERANCE, atol=TOLERANCE)
    if same and is_classifier:
        ids = label[0] if label else np.asarray(class_ids)[actual.argmax(axis=1)]
        undecided = _undecided(clf, feats, expected, uses_votes=bool(label))
        same = np.all((ids == expected_ids) | undecided)
    if not same:
        util.error(
            "The ONNX graph does not reproduce the predictions of the trained "
            f"model within a tolerance of {TOLERANCE}, no bundle was written."
        )


def _feature_settings(util, feats_type):
    """Collect the [FEATS] settings that change the extracted features.

    Returns:
        tuple: The settings as a dict, and the names of settings left out
        because their value is a path on this computer.
    """
    settings, omitted = {}, []
    prefixes = {ft.split("-")[0] for ft in feats_type}
    if "audmodel" in prefixes:
        # the audmodel extractor reads wav2vec2.layer
        prefixes.add("wav2vec2")
    if "os" in prefixes:
        # state the defaults, other tools don't know them
        settings = {"set": "eGeMAPSv02", "level": "functionals"}
    options = util.config["FEATS"] if "FEATS" in util.config else {}
    for key, value in options.items():
        prefix, dot, _ = key.partition(".")
        if key not in FEATURE_OPTIONS and not (dot and prefix in prefixes):
            continue
        path = value.strip("'\" ")
        # a folder can have the name of a normal value, e.g. "frame"
        can_be_path = "/" in path or key.endswith(".model")
        if (
            path.startswith(("/", "~", "."))
            or "\\" in path
            or (can_be_path and os.path.exists(path))
        ):
            omitted.append(key)
        else:
            settings[key] = value
    return settings, omitted


def _sampling_rate(expr):
    """Get the sampling rate of the training files, None if mixed or unknown.

    For many files, only a part of them is read.
    """
    df_train = getattr(expr, "df_train", None)
    if df_train is None or "file" not in df_train.index.names:
        return None
    files = df_train.index.get_level_values("file").unique()
    rates = set()
    for file in files[:: -(-len(files) // RATE_FILES) or 1]:
        try:
            rates.add(audiofile.sampling_rate(file))
        except (OSError, RuntimeError):
            return None
        if len(rates) > 1:
            return None
    return rates.pop() if rates else None


def _unique_names(columns):
    """Number repeated names: two embeddings have both the columns 0, 1, 2...

    The first one keeps its name, the next ones become "0.1", "0.2" and so on.
    """
    names = [str(column) for column in columns]
    taken, seen, unique = set(names), set(), []
    for name in names:
        candidate, number = name, 0
        while candidate in seen or (number and candidate in taken):
            number += 1
            candidate = f"{name}.{number}"
        seen.add(candidate)
        unique.append(candidate)
    return unique


def _versions(packages):
    """Map the installed ones among some packages to their versions."""
    versions = {}
    for package in packages:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            pass
    return versions


def _tensor_info(value_info):
    """Describe a graph input or output; None is the dynamic batch axis."""
    from onnx import TensorProto

    tensor_type = value_info.type.tensor_type
    dims = tensor_type.shape.dim
    return {
        "name": value_info.name,
        "dtype": "int64" if tensor_type.elem_type == TensorProto.INT64 else "float32",
        "shape": [d.dim_value if d.HasField("dim_value") else None for d in dims],
    }


def _output_info(value_info):
    """Describe a graph output, its name also is its role."""
    info = _tensor_info(value_info)
    return {**info, "role": info["name"], "kind": "tensor"}


def _load_model(expr, util):
    """Load the best model on the CPU, also if it was trained on a GPU."""
    # the saved run manager can have its own copy of the configuration
    runmgr = expr.runmgr
    for owner in (util, runmgr, getattr(runmgr, "modelrunner", None)):
        config = getattr(getattr(owner, "context", None), "config", None)
        if config is not None:
            config["MODEL"]["device"] = "cpu"
    return runmgr.get_best_model()


def export_onnx_bundle(expr, util, output_dir, labels, feats_type, scale_type):
    """Write a trained experiment as a pickle-free ONNX bundle.

    The graph is compared with the native model before anything is written.

    Args:
        expr (Experiment): The loaded experiment.
        util (Util): Helper bound to the experiment's configuration.
        output_dir (str): Directory to write to.
        labels (list): Label names of the experiment, or None.
        feats_type (list): Feature types.
        scale_type (str): Scaler type, or None if features are not scaled.

    Returns:
        str: Path of the bundle directory.
    """
    for module in ("onnx", "onnxruntime", "skl2onnx", "onnxmltools"):
        if importlib.util.find_spec(module) is None:
            util.error(
                f"ONNX bundles need the package {module}. "
                "Install it with: pip install nkululeko[onnx]"
            )
    pickles = [p for p in _PICKLES if os.path.exists(os.path.join(output_dir, p))]
    if pickles:
        util.error(
            f"{output_dir} contains a native bundle ({', '.join(pickles)}). "
            "Choose another directory with --output."
        )

    is_classifier = util.exp_is_classification()
    if not is_classifier:
        # for regression these are the target values of all training samples
        labels = None
    model_type = util.config_val("MODEL", "type", "svm")
    target = util.config_val("DATA", "target", "emotion")
    scaler = _get_scaler_obj(expr) if scale_type else None
    feats_train = expr.feats_train
    scaler_feats = getattr(expr, "scaler_feats", None)
    _check_supported(
        util, model_type, feats_type, scale_type, scaler_feats, feats_train
    )

    model = _load_model(expr, util)
    n_features = feats_train.shape[1]
    clf = None
    if model.is_ann():
        core = onnx_export.mlp_to_onnx(model.model, n_features, is_classifier)
    else:
        clf = onnx_export.fitted_estimator(model.clf)
        if is_classifier and not hasattr(clf, "predict_proba"):
            util.error("ONNX bundles need a classifier with class probabilities.")
        core = onnx_export.sklearn_to_onnx(clf, [None, n_features])
    raw = _probe(feats_train, scaler)
    # the class that an SVM predicts can differ from the most probable one
    with_label = model_type == "svm"
    graph = onnx_export.build_graph(core, scaler, raw, is_classifier, with_label)
    graph_bytes = graph.SerializeToString()
    outputs = [_output_info(output) for output in graph.graph.output]
    class_ids = None
    if is_classifier:
        class_ids = range(outputs[0]["shape"][1]) if clf is None else clf.classes_
    _verify(util, graph_bytes, model, clf, scaler, raw, class_ids)

    manifest = _build_manifest(expr, util, labels, feats_type, scale_type, model_type)
    settings, omitted = _feature_settings(util, feats_type)
    features = {"type": feats_type, **settings}
    if scale_type:
        features["scale"] = scale_type
    features["sampling_rate"] = _sampling_rate(expr)
    features["granularity"] = "one vector per file or segment"
    features["extractor_versions"] = _versions(
        EXTRACTOR_PACKAGES[ft.split("-")[0]]
        for ft in feats_type
        if ft.split("-")[0] in EXTRACTOR_PACKAGES
    )
    if omitted:
        features["omitted_settings"] = omitted
        util.warn(
            f"not writing {omitted} to the bundle, because the values are local "
            "paths. The bundle can only be used with ready-made features."
        )
    source = "label" if with_label else "argmax" if is_classifier else "value"
    manifest.update(
        {
            "bundle_version": BUNDLE_VERSION,
            "format": "onnx",
            "artifacts": {
                "model": "model.onnx",
                "feature_schema": "feature_schema.json",
                "inference_config": "inference.ini",
            },
            "features": features,
            "onnx": {
                "opset": {o.domain: o.version for o in graph.opset_import},
                "ir_version": graph.ir_version,
                "input": _tensor_info(graph.graph.input[0]),
                "outputs": outputs,
                "exporter": _versions(
                    ["onnx", "torch"]
                    if model.is_ann()
                    else ["onnx", "skl2onnx", "onnxmltools", "scikit-learn", "xgboost"]
                ),
            },
            "prediction": {"source": source, "output": outputs[-1]["name"]},
            "preprocessing": {
                "input_stage": "raw",
                "embedded": ([scale_type] if scale_type else []) + ["impute_zero"],
                "external": [],
                "nan": "graph",
            },
            "tolerance": {"atol": TOLERANCE, "rtol": TOLERANCE},
        }
    )
    if is_classifier:
        label_encoder = getattr(expr, "label_encoder", None)
        manifest["classes"] = _classes(util, label_encoder, class_ids)
        if labels is not None:
            manifest["labels"] = [str(label) for label in labels]
    else:
        factor = util.config_val("DATA", "target_divide_by", False)
        if factor:
            # predictions are on the scale of the divided target
            manifest["target_divide_by"] = float(factor)

    schema = _build_feature_schema(feats_train)
    schema["columns"] = _unique_names(schema["columns"])
    config = _build_inference_ini(
        util, feats_type, scale_type, model_type, labels, target
    )
    config["FEATS"] = {"type": str(feats_type), **settings}

    output_dir = safe_path(output_dir)
    audeer.mkdir(output_dir)
    with open(os.path.join(output_dir, "model.onnx"), "wb") as f:
        f.write(graph_bytes)
    with open(os.path.join(output_dir, "feature_schema.json"), "w") as f:
        json.dump(schema, f, indent=2)
    with open(os.path.join(output_dir, "inference.ini"), "w", encoding="utf-8") as f:
        config.write(f)
    manifest["checksums"] = {
        name: _sha256(os.path.join(output_dir, name))
        for name in manifest["artifacts"].values()
    }
    with open(os.path.join(output_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    with open(os.path.join(output_dir, "README.md"), "w", encoding="utf-8") as f:
        f.write(_build_readme(manifest, getattr(expr, "name", "nkululeko_model")))
    return output_dir


# ---------------------------------------------------------------------------
# inference
# ---------------------------------------------------------------------------


def _sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def _session(model):
    """Open a model (path or bytes) with ONNX Runtime on the CPU."""
    import onnxruntime

    return onnxruntime.InferenceSession(model, providers=["CPUExecutionProvider"])


def _artifact(bundle_dir, manifest, key):
    """Return the path of an artifact after checking its name and checksum."""
    name = manifest["artifacts"][key]
    if os.path.isabs(name) or ".." in name.replace("\\", "/").split("/"):
        raise BundleError(f"artifact path leaves the bundle directory: {name}")
    path = safe_path(os.path.join(bundle_dir, name))
    if not os.path.isfile(path):
        raise BundleError(f"{key} file not found: {path}")
    if _sha256(path) != manifest["checksums"].get(name):
        raise BundleError(f"checksum of {name} does not match the manifest")
    return path


def _check_tensor(what, declared, actual):
    """Compare the manifest entry of a graph input or output with the graph."""
    shape = [d if isinstance(d, int) else None for d in actual.shape]
    # one label per sample, else one row per sample
    n_dims = 1 if declared.get("role") == "label" else 2
    if len(shape) != n_dims:
        raise BundleError(
            f"the {what} {actual.name} of the graph has the shape {shape}, "
            f"expected {n_dims} dimension(s)"
        )
    dtype = "int64" if declared.get("role") == "label" else "float32"
    if (declared["name"], declared["shape"], declared["dtype"], actual.type) != (
        actual.name,
        shape,
        dtype,
        "tensor(int64)" if dtype == "int64" else "tensor(float)",
    ):
        raise BundleError(
            f"the {what} of the graph ({actual.name}, {actual.type}, {shape}) "
            f"does not match the manifest ({declared})"
        )


def _check_outputs(manifest, actual):
    """Check that the graph outputs fit the task and the prediction source.

    Returns:
        dict: Output names by role.
    """
    declared = manifest["onnx"]["outputs"]
    names = {output["role"]: output["name"] for output in declared}
    source = manifest["prediction"]["source"]
    if manifest["task"] == "classification":
        columns = len(manifest["classes"])
        if len({c["id"] for c in manifest["classes"]}) != columns:
            raise BundleError("the class ids are not unique")
        sources = {
            "argmax": ["probabilities"],
            "label": ["probabilities", "label"],
        }
    else:
        columns = 1
        sources = {"value": ["value"]}
    if source not in sources:
        raise BundleError(f"unsupported prediction source: {source}")
    roles = sources[source]
    if len(declared) != len(roles) or set(names) != set(roles):
        raise BundleError(f"expected the outputs {roles}, found {list(names)}")
    if manifest["prediction"]["output"] != names[roles[-1]]:
        raise BundleError(f"the prediction does not use the output {roles[-1]}")
    by_name = {output.name: output for output in actual}
    if len(by_name) != len(declared) or set(by_name) != set(names.values()):
        raise BundleError(f"the graph has other outputs: {list(by_name)}")
    for output in declared:
        _check_tensor("output", output, by_name[output["name"]])
    n_outputs = by_name[names[roles[0]]].shape[1]
    if n_outputs != columns:
        raise BundleError(
            f"the graph has {n_outputs} output columns, the manifest "
            f"describes {columns}"
        )
    return names


def load_onnx_bundle(bundle_dir, manifest):
    """Load and validate an ONNX bundle. Nothing is unpickled.

    Args:
        bundle_dir (str): The bundle directory.
        manifest (dict): Content of its manifest.json.

    Returns:
        dict: The manifest, inference config, feature schema and ONNX Runtime
        session, with the same keys as for native bundles where they apply.

    Raises:
        BundleError: If the bundle is malformed, damaged or not supported.
    """
    version = str(manifest.get("bundle_version"))
    if version.split(".")[0] != BUNDLE_VERSION.split(".")[0]:
        raise BundleError(f"unsupported ONNX bundle version: {version}")
    try:
        preprocessing = manifest["preprocessing"]
        if preprocessing["input_stage"] != "raw" or preprocessing["external"]:
            raise BundleError("only fully embedded preprocessing is supported")
        config = configparser.ConfigParser()
        config.read(
            _artifact(bundle_dir, manifest, "inference_config"), encoding="utf-8"
        )
        with open(_artifact(bundle_dir, manifest, "feature_schema")) as f:
            schema = json.load(f)
        columns = schema["columns"]
        session = _session(_artifact(bundle_dir, manifest, "model"))
        inputs = session.get_inputs()
        if len(inputs) != 1:
            raise BundleError("expected a graph with one input")
        _check_tensor("input", manifest["onnx"]["input"], inputs[0])
        outputs = _check_outputs(manifest, session.get_outputs())
        if len(set(columns)) != len(columns) or len(columns) != inputs[0].shape[1]:
            raise BundleError(
                f"the feature schema lists {len(set(columns))} different features, "
                f"the graph expects {inputs[0].shape[1]}"
            )
    except (
        KeyError,
        TypeError,
        AttributeError,
        UnicodeDecodeError,
        configparser.Error,
        json.JSONDecodeError,
    ) as e:
        raise BundleError(f"malformed bundle: {type(e).__name__}: {e}") from e
    return {
        "manifest": manifest,
        "config": config,
        "label_encoder": None,
        "feature_schema": schema,
        "onnx_session": session,
        "onnx_outputs": outputs,
        "bundle_dir": bundle_dir,
    }


def predict_onnx(feats, bundle):
    """Predict from raw, unscaled features with a loaded ONNX bundle.

    Args:
        feats (pd.DataFrame): Features, one row per sample. Columns are matched
            by name, so their order does not matter and extra ones are ignored.
        bundle (dict): Result of :func:`load_onnx_bundle`.

    Returns:
        pd.DataFrame: One probability column per class (classification only)
        and the column ``predicted``.

    Raises:
        BundleError: If features are missing, ambiguous or infinite.
    """
    manifest = bundle["manifest"]
    columns = bundle["feature_schema"]["columns"]
    original = [str(column) for column in feats.columns]
    feats = feats.set_axis(_unique_names(original), axis=1)
    missing = [column for column in columns if column not in feats.columns]
    if missing:
        raise BundleError(f"{len(missing)} features are missing, e.g. {missing[:5]}")
    # of a repeated name the bundle must know all or none
    known = pd.Series(feats.columns.isin(columns)).groupby(original)
    if (known.any() != known.all()).any():
        raise BundleError("feature names are not unique")
    values = feats[columns].to_numpy(dtype=np.float32)
    if np.isinf(values).any():
        raise BundleError("features contain infinite values")

    session, names = bundle["onnx_session"], bundle["onnx_outputs"]
    values = {session.get_inputs()[0].name: values}
    outputs = dict(zip(names, session.run(list(names.values()), values)))
    results = pd.DataFrame(index=feats.index)
    if manifest["task"] == "classification":
        classes = {c["id"]: c["label"] for c in manifest["classes"]}
        probabilities = outputs["probabilities"]
        for i, label in enumerate(classes.values()):
            results[label] = probabilities[:, i]
        if "label" in outputs:
            ids = outputs["label"].tolist()
        else:
            ids = [list(classes)[i] for i in probabilities.argmax(axis=1)]
        unknown = set(ids) - set(classes)
        if unknown:
            raise BundleError(f"the graph predicts unknown classes: {unknown}")
        results["predicted"] = [classes[i] for i in ids]
    else:
        results["predicted"] = outputs["value"][:, 0]
    return results
