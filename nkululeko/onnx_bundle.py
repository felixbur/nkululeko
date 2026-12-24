# onnx_bundle.py
"""Pickle-free ONNX variant of the nkululeko bundle.

``export_onnx_bundle`` is used by ``nkululeko.bundle --format onnx``,
``load_onnx_bundle`` and ``predict_onnx`` by ``nkululeko.infer``. The manifest
is described in ``docs/source/bundle.md``; other tools (e.g. sherox) read it
too, so a change that breaks them needs a new major ``bundle_version``.
"""

import hashlib
import importlib.metadata
import importlib.util
import json
import os

import audeer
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
from nkululeko.constants import SAMPLING_RATE
from nkululeko.utils.files import safe_path
from nkululeko.utils.sequences import is_sequence

BUNDLE_VERSION = "2.0"
CLASSIFIERS = ("svm", "xgb", "knn", "tree", "bayes", "mlp")
REGRESSORS = ("svr", "xgr", "knn_reg", "tree_reg", "lin_reg", "mlp_reg")
SCALERS = ("standard", "robust", "minmax", "maxabs")
# Largest accepted difference between the native model and the ONNX graph,
# absolute and relative to the native output.
TOLERANCE = 1e-4
PROBE_ROWS = 256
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


def _check_supported(util, model_type, scale_type, scaler, feats_train):
    """Stop with an error if the experiment can't be represented faithfully."""
    supported = CLASSIFIERS if util.exp_is_classification() else REGRESSORS
    if model_type not in supported:
        util.error(
            f"ONNX bundles do not support [MODEL] type = {model_type} for this "
            f"task. Supported: {', '.join(supported)}."
        )
    if feats_train is None or feats_train.empty:
        util.error("The saved experiment has no training features.")
    if is_sequence(feats_train):
        util.error("ONNX bundles do not support frame-level feature sequences.")
    if scale_type:
        if scale_type not in SCALERS:
            util.error(
                f"ONNX bundles do not support [FEATS] scale = {scale_type}. "
                f"Supported: {', '.join(SCALERS)}."
            )
        if scaler is None or not hasattr(scaler, "n_features_in_"):
            util.error(
                f"[FEATS] scale = {scale_type} is set, but the saved experiment "
                "has no fitted scaler. Train the experiment again."
            )
    nan_strategy = str(util.config_val("MODEL", "nan_strategy", "zero")).lower()
    if nan_strategy in ("mean", "median"):
        util.error(
            f"ONNX bundles do not support [MODEL] nan_strategy = {nan_strategy}: "
            "the fill values are not stored with the experiment. Use zero."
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


def _native_outputs(model, feats, is_classifier):
    """Predict from scaled features with the native model."""
    if model.is_ann():
        import torch

        model.model.eval()
        with torch.no_grad():
            outputs = model.model(torch.from_numpy(feats).to(model.device))
            if is_classifier:
                outputs = torch.softmax(outputs, dim=1)
        return outputs.cpu().numpy()
    if is_classifier:
        return model.clf.predict_proba(feats)
    return np.asarray(model.clf.predict(feats)).reshape(-1, 1)


def _tied_neighbours(model, feats):
    """Find rows for which the choice of the k nearest neighbours is arbitrary.

    This happens with duplicates in the training data: if the k-th and the
    next neighbour are equally far, implementations may pick either one.
    """
    clf = getattr(model, "clf", None)
    k = getattr(clf, "n_neighbors", None)
    if k is None or k >= clf.n_samples_fit_:
        return np.zeros(len(feats), dtype=bool)
    distances, _ = clf.kneighbors(feats, n_neighbors=k + 1)
    return np.isclose(distances[:, k - 1], distances[:, k])


def _verify(util, graph_bytes, model, scaler, raw, is_classifier):
    """Compare the ONNX graph with the native model, stop if they differ."""
    # like nkululeko.infer: scale, then replace NaN by zero
    feats = raw if scaler is None else scaler.transform(raw)
    feats = np.nan_to_num(feats, nan=0.0)
    clear = ~_tied_neighbours(model, feats)
    expected = _native_outputs(model, feats, is_classifier)[clear]
    actual = _session(graph_bytes).run(None, {onnx_export.INPUT_NAME: raw})[0][clear]
    same = (
        len(expected) > 0
        and actual.shape == expected.shape
        and np.allclose(actual, expected, rtol=TOLERANCE, atol=TOLERANCE)
    )
    if same and is_classifier:
        # a different label is fine only if the native model has a tie
        rows = np.arange(len(expected))
        chosen = expected[rows, actual.argmax(axis=1)]
        same = np.all(expected.max(axis=1) - chosen <= 2 * TOLERANCE)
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
    if "os" in feats_type:
        # state the defaults, other tools don't know them
        settings = {"set": "eGeMAPSv02", "level": "functionals"}
    for key, value in util.config["FEATS"].items():
        prefix = key.split(".")[0]
        if key not in ("set", "level", "features") and not (
            "." in key and any(ft.startswith(prefix) for ft in feats_type)
        ):
            continue
        path = value.strip("'\" ")
        if (
            path.startswith(("/", "~", "."))
            or "\\" in path
            or os.path.exists(os.path.expanduser(path))
        ):
            omitted.append(key)
        else:
            settings[key] = value
    return settings, omitted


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
    dims = value_info.type.tensor_type.shape.dim
    return {
        "name": value_info.name,
        "dtype": "float32",
        "shape": [d.dim_value if d.HasField("dim_value") else None for d in dims],
    }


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
    _check_supported(util, model_type, scale_type, scaler, feats_train)

    # the export must work on a computer without the GPU used for training
    util.set_config_val("MODEL", "device", "cpu")
    model = expr.runmgr.get_best_model()
    n_features = feats_train.shape[1]
    if model.is_ann():
        core = onnx_export.mlp_to_onnx(model.model, n_features, is_classifier)
    else:
        if is_classifier and not hasattr(model.clf, "predict_proba"):
            util.error("ONNX bundles need a classifier with class probabilities.")
        core = onnx_export.sklearn_to_onnx(model.clf, [None, n_features])
    raw = _probe(feats_train, scaler)
    graph = onnx_export.build_graph(core, scaler, raw, is_classifier)
    graph_bytes = graph.SerializeToString()
    _verify(util, graph_bytes, model, scaler, raw, is_classifier)

    manifest = _build_manifest(expr, util, labels, feats_type, scale_type, model_type)
    settings, omitted = _feature_settings(util, feats_type)
    features = {"type": feats_type, **settings}
    if scale_type:
        features["scale"] = scale_type
    features["sampling_rate"] = SAMPLING_RATE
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
    output = _tensor_info(graph.graph.output[0])
    output["role"] = output["name"]
    output["kind"] = "tensor"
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
                "outputs": [output],
                "exporter": _versions(
                    ["onnx", "torch"]
                    if model.is_ann()
                    else ["onnx", "skl2onnx", "onnxmltools", "scikit-learn", "xgboost"]
                ),
            },
            "prediction": {
                "source": "argmax" if is_classifier else "value",
                "output": output["name"],
            },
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
        class_ids = range(output["shape"][1]) if model.is_ann() else model.clf.classes_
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
    schema["columns"] = [str(column) for column in schema["columns"]]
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
    with open(os.path.join(output_dir, "inference.ini"), "w") as f:
        config.write(f)
    manifest["checksums"] = {
        name: _sha256(os.path.join(output_dir, name))
        for name in manifest["artifacts"].values()
    }
    with open(os.path.join(output_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    with open(os.path.join(output_dir, "README.md"), "w") as f:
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
    if (declared["name"], declared["shape"]) != (actual.name, shape) or (
        declared["dtype"],
        actual.type,
    ) != ("float32", "tensor(float)"):
        raise BundleError(
            f"the {what} of the graph ({actual.name}, {actual.type}, {shape}) "
            f"does not match the manifest ({declared})"
        )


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
    import configparser

    version = str(manifest.get("bundle_version"))
    if version.split(".")[0] != BUNDLE_VERSION.split(".")[0]:
        raise BundleError(f"unsupported ONNX bundle version: {version}")
    try:
        preprocessing = manifest["preprocessing"]
        if preprocessing["input_stage"] != "raw" or preprocessing["external"]:
            raise BundleError("only fully embedded preprocessing is supported")
        config = configparser.ConfigParser()
        config.read(_artifact(bundle_dir, manifest, "inference_config"))
        with open(_artifact(bundle_dir, manifest, "feature_schema")) as f:
            schema = json.load(f)
        columns = schema["columns"]
        session = _session(_artifact(bundle_dir, manifest, "model"))
        inputs, outputs = session.get_inputs(), session.get_outputs()
        declared = manifest["onnx"]["outputs"]
        if len(inputs) != 1 or len(outputs) != 1 or len(declared) != 1:
            raise BundleError("expected a graph with one input and one output")
        _check_tensor("input", manifest["onnx"]["input"], inputs[0])
        _check_tensor("output", declared[0], outputs[0])
        if len(set(columns)) != len(columns) or len(columns) != inputs[0].shape[1]:
            raise BundleError(
                f"the feature schema lists {len(set(columns))} different features, "
                f"the graph expects {inputs[0].shape[1]}"
            )
        is_classifier = manifest["task"] == "classification"
        source = manifest["prediction"]["source"]
        if source != ("argmax" if is_classifier else "value"):
            raise BundleError(f"unsupported prediction source: {source}")
        n_outputs = len(manifest["classes"]) if is_classifier else 1
        if outputs[0].shape[1] != n_outputs:
            raise BundleError(
                f"the graph has {outputs[0].shape[1]} output columns, "
                f"the manifest describes {n_outputs}"
            )
    except (KeyError, TypeError, AttributeError, json.JSONDecodeError) as e:
        raise BundleError(f"malformed bundle: {type(e).__name__}: {e}") from e
    return {
        "manifest": manifest,
        "config": config,
        "label_encoder": None,
        "feature_schema": schema,
        "onnx_session": session,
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
    feats = feats.set_axis([str(column) for column in feats.columns], axis=1)
    missing = [column for column in columns if column not in feats.columns]
    if missing:
        raise BundleError(f"{len(missing)} features are missing, e.g. {missing[:5]}")
    feats = feats.loc[:, feats.columns.isin(columns)]
    if not feats.columns.is_unique:
        raise BundleError("feature names are not unique")
    values = feats[columns].to_numpy(dtype=np.float32)
    if np.isinf(values).any():
        raise BundleError("features contain infinite values")

    session = bundle["onnx_session"]
    output = session.run(None, {session.get_inputs()[0].name: values})[0]
    results = pd.DataFrame(index=feats.index)
    if manifest["task"] == "classification":
        labels = [c["label"] for c in manifest["classes"]]
        for i, label in enumerate(labels):
            results[label] = output[:, i]
        results["predicted"] = [labels[i] for i in output.argmax(axis=1)]
    else:
        results["predicted"] = output[:, 0]
    return results
