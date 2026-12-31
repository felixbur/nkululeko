# onnx_export.py
"""Convert trained nkululeko models to ONNX graphs.

``sklearn_to_onnx`` and ``mlp_to_onnx`` convert the bare model. ``build_graph``
turns such a model into the graph used by the ONNX bundle: raw features in,
fitted scaling and NaN handling embedded, one dense output.

The converters are optional dependencies (``pip install nkululeko[onnx]``) and
are only imported when needed.
"""

import inspect
import io

import numpy as np

# Upper bounds, chosen so that older ONNX Runtime versions can load the graphs.
# A converter may emit a lower version.
TARGET_OPSET = {"": 17, "ai.onnx.ml": 3}
IR_VERSION = 8

INPUT_NAME = "input"
PROBABILITIES = "probabilities"
LABEL = "label"
VALUE = "value"


def _register_xgboost():
    """Teach skl2onnx to convert the xgboost estimators."""
    from onnxmltools.convert.xgboost.operator_converters.XGBoost import (
        convert_xgboost,
    )
    from skl2onnx import update_registered_converter
    from skl2onnx.common.shape_calculator import (
        calculate_linear_classifier_output_shapes,
        calculate_linear_regressor_output_shapes,
    )
    from xgboost import XGBClassifier, XGBRegressor

    update_registered_converter(
        XGBClassifier,
        "XGBoostXGBClassifier",
        calculate_linear_classifier_output_shapes,
        convert_xgboost,
        options={"nocl": [True, False], "zipmap": [True, False, "columns"]},
    )
    update_registered_converter(
        XGBRegressor,
        "XGBoostXGBRegressor",
        calculate_linear_regressor_output_shapes,
        convert_xgboost,
    )


def fitted_estimator(estimator):
    """Return the model that a hyperparameter search selected, if there was one."""
    return getattr(estimator, "best_estimator_", estimator)


def sklearn_to_onnx(estimator, input_shape):
    """Convert a fitted scikit-learn or xgboost estimator.

    Args:
        estimator: The fitted estimator, or a fitted search like GridSearchCV.
        input_shape (list): Input shape, e.g. ``[None, 88]`` for a dynamic
            batch of 88 features.

    Returns:
        onnx.ModelProto: Graph with one float32 input. Classifiers have two
        outputs, the class id and a dense probability matrix whose columns
        follow ``estimator.classes_``; regressors have one, of shape (N, 1).
    """
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType
    from sklearn.base import ClassifierMixin

    estimator = fitted_estimator(estimator)
    if type(estimator).__module__.split(".")[0] == "xgboost":
        _register_xgboost()
    options = None
    if isinstance(estimator, ClassifierMixin):
        # a plain matrix instead of a list of {class: probability} dicts
        options = {id(estimator): {"zipmap": False}}
    return convert_sklearn(
        estimator,
        initial_types=[(INPUT_NAME, FloatTensorType(input_shape))],
        options=options,
        target_opset=TARGET_OPSET,
    )


def mlp_to_onnx(net, n_features, is_classifier):
    """Convert a trained MLP network.

    Args:
        net (torch.nn.Module): The network, mapping (N, n_features) to logits
            or, for regression, to (N, 1) values.
        n_features (int): Number of input features.
        is_classifier (bool): If True, a softmax is added after the logits.

    Returns:
        onnx.ModelProto: Graph with a dynamic batch axis and one output.
    """
    import copy

    import onnx
    import torch

    # work on a copy: the caller's network keeps its device and mode
    net = copy.deepcopy(net).cpu()
    if is_classifier:
        net = torch.nn.Sequential(net, torch.nn.Softmax(dim=1))
    net.eval()
    output = PROBABILITIES if is_classifier else VALUE
    options = {}
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        # newer versions of torch use another exporter by default
        options["dynamo"] = False
    buffer = io.BytesIO()
    torch.onnx.export(
        net,
        (torch.zeros(2, n_features),),
        buffer,
        opset_version=TARGET_OPSET[""],
        input_names=[INPUT_NAME],
        output_names=[output],
        dynamic_axes={INPUT_NAME: {0: "batch"}, output: {0: "batch"}},
        **options,
    )
    return onnx.load_from_string(buffer.getvalue())


def scaler_steps(scaler):
    """Describe a fitted scaler as a list of per-feature operations.

    Args:
        scaler: A fitted scikit-learn scaler, or None.

    Returns:
        list: ``(ONNX operator, constants)`` tuples in the order in which
        scikit-learn applies them, or None if the scaler is not supported.
    """
    from sklearn.preprocessing import (
        MaxAbsScaler,
        MinMaxScaler,
        RobustScaler,
        StandardScaler,
    )

    if scaler is None:
        return []
    if isinstance(scaler, StandardScaler):
        return [("Sub", scaler.mean_), ("Div", scaler.scale_)]
    if isinstance(scaler, RobustScaler):
        return [("Sub", scaler.center_), ("Div", scaler.scale_)]
    if isinstance(scaler, MinMaxScaler):
        return [("Mul", scaler.scale_), ("Add", scaler.min_)]
    if isinstance(scaler, MaxAbsScaler):
        return [("Div", scaler.scale_)]
    return None


def _scaling_dtype(scaler, steps, probe):
    """Find the precision in which this scikit-learn version scales float32.

    Whether the fitted constants are cast to float32 first depends on the
    scaler and the scikit-learn version. The last bit matters: tree models put
    thresholds exactly on feature values.
    """
    ops = {"Sub": np.subtract, "Div": np.divide, "Mul": np.multiply, "Add": np.add}
    expected = scaler.transform(probe)
    for dtype in (np.float32, np.float64):
        x = probe
        for op, constants in steps:
            x = ops[op](x.astype(dtype), constants.astype(dtype)).astype(np.float32)
        if np.array_equal(x, expected, equal_nan=True):
            return dtype
    return np.float64


def build_graph(core, scaler, probe, is_classifier, with_label=False):
    """Embed scaling and NaN handling in front of a converted model.

    The result does what ``nkululeko.infer`` does: scale, then replace NaN by
    zero, then predict. The first output are the probabilities or the
    regression value. The class id is only needed for SVMs, where it can differ
    from the most probable class.

    Args:
        core (onnx.ModelProto): The converted model.
        scaler: The fitted scaler, or None.
        probe (np.ndarray): Some raw float32 feature rows.
        is_classifier (bool): Whether the model is a classifier.
        with_label (bool): If True, the class id is a second output.

    Returns:
        onnx.ModelProto: The complete, checked graph.
    """
    import onnx
    from onnx import TensorProto, compose, helper, numpy_helper

    core = compose.add_prefix(core, "model_")
    core_input = core.graph.input[0].name
    core_output = core.graph.output[-1]
    n_features = probe.shape[1]

    nodes, constants = [], []
    current = INPUT_NAME

    def add(op, inputs, **attributes):
        nonlocal current
        current = f"prep_{len(nodes)}_{op.lower()}"
        nodes.append(helper.make_node(op, inputs, [current], **attributes))

    steps = scaler_steps(scaler)
    dtype = _scaling_dtype(scaler, steps, probe) if steps else np.float32
    for i, (op, values) in enumerate(steps):
        name = f"prep_constants_{i}"
        constants.append(numpy_helper.from_array(values.astype(dtype), name))
        if dtype == np.float64:
            add("Cast", [current], to=TensorProto.DOUBLE)
        add(op, [current, name])
        if dtype == np.float64:
            add("Cast", [current], to=TensorProto.FLOAT)

    scaled = current
    constants.append(numpy_helper.from_array(np.zeros(1, np.float32), "prep_zero"))
    add("IsNaN", [scaled])
    nodes.append(
        helper.make_node("Where", [current, "prep_zero", scaled], [core_input])
    )

    output = PROBABILITIES if is_classifier else VALUE
    n_outputs = core_output.type.tensor_type.shape.dim[1].dim_value
    last = [helper.make_node("Identity", [core_output.name], [output])]
    outputs = [
        helper.make_tensor_value_info(output, TensorProto.FLOAT, ["batch", n_outputs])
    ]
    if with_label:
        label = core.graph.output[0].name
        last.append(helper.make_node("Cast", [label], [LABEL], to=TensorProto.INT64))
        outputs.append(
            helper.make_tensor_value_info(LABEL, TensorProto.INT64, ["batch"])
        )
    graph = helper.make_graph(
        nodes + list(core.graph.node) + last,
        "nkululeko",
        [
            helper.make_tensor_value_info(
                INPUT_NAME, TensorProto.FLOAT, ["batch", n_features]
            )
        ],
        outputs,
        initializer=constants + list(core.graph.initializer),
    )
    # converters may list a domain twice
    versions = {}
    for opset in core.opset_import:
        versions[opset.domain] = max(opset.version, versions.get(opset.domain, 0))
    model = helper.make_model(
        graph,
        producer_name="nkululeko",
        opset_imports=[helper.make_opsetid(d, v) for d, v in versions.items()],
        functions=list(core.functions),
    )
    model.ir_version = IR_VERSION
    onnx.checker.check_model(model)
    return model
