# targets.py - helpers for experiments with several targets (multitask, GH #86)
"""Several targets in one experiment: ``[DATA] target = ['emotion', 'gender']``.

Most of the code reads ``[DATA] target`` as the name of one column. To keep it
that way, normalize_targets() rewrites a list to its first entry (the "primary"
target) and stores the whole list as ``[DATA] targets`` and in
``ExperimentContext.targets``. Code that knows about several targets asks
get_multi_targets(); everything else goes on with the primary target.

The other targets are there to help the model learn the primary one. They
never cost it any samples: where one has no usable label, only that target is
left out for the sample. Their numeric labels (NaN = no label) are in columns
of their own, see label_column(), so the original columns stay as they are.
"""

import ast
import re

# Types that train one network with a shared trunk and one head per target.
MULTI_HEAD_MODEL_TYPES = frozenset({"mlp", "mlp_reg"})
# Types that train one independent estimator per target.
PER_TARGET_MODEL_TYPES = frozenset(
    {
        "svm",
        "svr",
        "xgb",
        "xgr",
        "bayes",
        "gmm",
        "knn",
        "knn_reg",
        "lin_reg",
        "tree",
        "tree_reg",
    }
)
MULTI_TARGET_MODEL_TYPES = MULTI_HEAD_MODEL_TYPES | PER_TARGET_MODEL_TYPES

# Modules (see Experiment.set_module) that handle all targets; None is an
# Experiment used directly from Python.
MULTI_TARGET_MODULES = frozenset({None, "nkululeko", "predict", "bundle"})
# Modules that only look at or transform the data: they go on with the primary
# target. All others would need a decision per target, so they are rejected.
PRIMARY_TARGET_MODULES = frozenset(
    {"explore", "augment", "segment", "resample", "export"}
)

# Options that are only defined for one target so far. Silently applying them
# to the primary target would give wrong results for the others.
_SINGLE_TARGET_OPTIONS = (
    ("DATA", "tests"),
    ("DATA", "label_data"),
    ("DATA", "target_divide_by"),
    ("EXP", "balancing"),
    ("EXP", "save_test"),
    ("EXP", "export_onnx"),
    ("MODEL", "logo"),
    ("MODEL", "k_fold_cross"),
    ("PLOT", "combine_per_speaker"),
    ("PLOT", "anim_progression"),
)
_SINGLE_TARGET_DATASET_OPTIONS = ("scale", "reverse")


def parse_targets(raw):
    """Parse a ``target`` value into a list of column names.

    A plain name gives a list with one entry, so ``emotion`` and
    ``['emotion']`` mean the same. Raises ValueError for anything that is not
    a name or a list of distinct names.
    """
    if isinstance(raw, str):
        if not raw.strip().startswith(("[", "(")):
            return [raw]
        try:
            raw = ast.literal_eval(raw.strip())
        except (ValueError, SyntaxError) as e:
            raise ValueError(f"cannot parse the list of targets {raw!r}") from e
    if (
        not isinstance(raw, (list, tuple))
        or not raw
        or not all(isinstance(t, str) and t.strip() for t in raw)
    ):
        raise ValueError(
            f"target must be a name or a list of names like ['emotion', 'gender'], "
            f"got: {raw!r}"
        )
    targets = [t.strip() for t in raw]
    if len(set(targets)) != len(targets):
        raise ValueError(f"the list of targets has duplicates: {targets}")
    return targets


def configured_targets(config):
    """The targets set in `config` as a list ([] if there are none)."""
    if config is None or "DATA" not in config:
        return []
    data = config["DATA"]
    raw = data.get("targets")
    if raw is None:
        raw = data.get("target")
    return [] if raw is None else parse_targets(raw)


def _normalize_labels(data, targets):
    """If DATA.labels is a dict with a list for each target, leave the list of
    the primary target there and move the others to DATA.other_labels."""
    raw = data.get("labels")
    if not isinstance(raw, str) or not raw.strip().startswith("{"):
        return
    try:
        labels = ast.literal_eval(raw.strip())
    except (ValueError, SyntaxError) as e:
        raise ValueError(f"cannot parse DATA.labels = {raw}") from e
    unknown = [t for t in labels if t not in targets]
    if unknown or not all(isinstance(v, list) and v for v in labels.values()):
        raise ValueError(
            f"DATA.labels must have a list of labels for some of the targets "
            f"{targets}, got: {raw}"
        )
    if targets[0] in labels:
        data["labels"] = str(labels.pop(targets[0]))
    else:
        data.pop("labels")
    if labels:
        data["other_labels"] = str(labels)


def get_other_labels(config, target):
    """The labels of a target other than the primary one that are to be used,
    or None for all."""
    raw = config["DATA"].get("other_labels")
    return ast.literal_eval(raw).get(target) if raw else None


def label_column(target):
    """The column with the numeric labels of a target other than the primary
    one (whose numeric labels are in the column with its own name)."""
    return f"encoded_{target}"


def label_text(value):
    """A label of a target other than the primary one as text. The same label
    can come as 3, "3" or (in a column with missing values) 3.0, depending on
    the database and on whether the split is read from its cache."""
    return re.sub(r"^(-?\d+)\.0$", r"\1", str(value))


def min_labels_to_evaluate(is_classification):
    """How many labeled samples a target other than the primary one needs to
    be evaluated: a regression report has a correlation, which needs two."""
    return 1 if is_classification else 2


def normalize_targets(config):
    """Rewrite `config` so that DATA.target is one column name again, and
    DATA.labels a list of its labels.

    Returns the list of all targets. DATA.targets is only kept if there is
    more than one, so a config with a single target ends up as it always was.
    Calling this on an already normalized config changes nothing.
    """
    targets = configured_targets(config)
    if not targets:
        return []
    target = config["DATA"].get("target")
    # the second form is what this function leaves behind
    if target is not None and parse_targets(target) not in (targets, targets[:1]):
        raise ValueError(
            f"DATA.target = {target} and DATA.targets = {targets} contradict "
            "each other, set only one of them"
        )
    config["DATA"]["target"] = targets[0]
    if len(targets) > 1:
        config["DATA"]["targets"] = str(targets)
    else:
        config["DATA"].pop("targets", None)
    _normalize_labels(config["DATA"], targets)
    return targets


def get_multi_targets(context):
    """All targets of a multi-target experiment, [] for a single target."""
    targets = getattr(context, "targets", None)
    if isinstance(targets, (list, tuple)) and len(targets) > 1:
        return list(targets)
    return []


def _is_set(value):
    return str(value).strip().lower() not in ("", "false", "none", "0", "[]")


def check_multi_target_config(util):
    """Raise an error if the config combines several targets with something
    that only works for one."""
    model_type = util.get_model_type()
    if model_type and model_type not in MULTI_TARGET_MODEL_TYPES:
        util.error(
            f"MODEL.type = {model_type} does not support several targets, use "
            f"one of: {', '.join(sorted(MULTI_TARGET_MODEL_TYPES))}"
        )
    found = [
        f"{section}.{key}"
        for section, key in _SINGLE_TARGET_OPTIONS
        if _is_set(util.config_val(section, key, False))
    ]
    if str(util.config_val("DATA", "type", False)).strip() == "continuous":
        found.append("DATA.type = continuous")
    if model_type in MULTI_HEAD_MODEL_TYPES and _is_set(
        util.config_val("FEATS", "balancing", False)
    ):
        # resampling balances the classes of one target only, which is fine
        # for one estimator per target but not for a shared network
        found.append(f"FEATS.balancing (with MODEL.type = {model_type})")
    for name in ast.literal_eval(util.config["DATA"].get("databases", "[]")):
        found += [
            f"DATA.{name}.{key}"
            for key in _SINGLE_TARGET_DATASET_OPTIONS
            if _is_set(util.config_val_data(name, key, False))
        ]
    if "other_labels" in util.config["DATA"] and not util.exp_is_classification():
        found.append("DATA.labels per target (in a regression experiment)")
    if found:
        util.error(f"not supported with several targets yet: {', '.join(found)}")


def get_target_weights(util, targets):
    """MODEL.target_weights as one float per target (default: all 1.0)."""
    raw = util.config_val("MODEL", "target_weights", False)
    if not _is_set(raw):
        return [1.0] * len(targets)
    try:
        weights = [float(w) for w in ast.literal_eval(str(raw))]
    except (ValueError, SyntaxError, TypeError):
        util.error(f"MODEL.target_weights = {raw} is not a list of numbers")
    if len(weights) != len(targets):
        util.error(
            f"MODEL.target_weights has {len(weights)} values, but there are "
            f"{len(targets)} targets: {targets}"
        )
    if not all(0 <= w < float("inf") for w in weights) or not any(weights):
        util.error(
            f"MODEL.target_weights = {raw} must be numbers >= 0, not all of them 0"
        )
    return weights
