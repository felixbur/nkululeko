# modelrunner.py

import ast
import os

import numpy as np

from nkululeko.balance import DataBalancer
from nkululeko.experiment_context import (
    ContextAware,
    bind_experiment_context,
    use_context,
)
from nkululeko.reporting.reporter import Reporter
from nkululeko.utils.naming import (
    DANN_MODEL_TYPES,
    DOMAIN_BALANCED_MODEL_TYPES,
    OPTIMIZER_MODEL_TYPES,
    parse_dann_columns,
)
from nkululeko.utils.targets import (
    MULTI_HEAD_MODEL_TYPES,
    check_multi_target_config,
    get_multi_targets,
)
from nkululeko.utils.util import Util

# Fallback type-based heuristics used when a model instance is not yet available
# or when the model does not declare explicit is_classifier / is_regressor flags.
# Model types that only support classification
CLASSIFIER_TYPES = frozenset(
    {"svm", "xgb", "bayes", "gmm", "knn", "tree", "cnn", "mlp", "adm", "aasist", "lstm"}
)
# Model types that only support regression
REGRESSOR_TYPES = frozenset(
    {"svr", "xgr", "knn_reg", "lin_reg", "tree_reg", "mlp_reg", "lstm_reg"}
)


def validate_model_task_support(model_type: str, task: str, model=None) -> None:
    """Ensure model_type is compatible with the requested task.

    When a model instance is provided its own capability flags
    (``is_classifier`` / ``is_regressor``) take precedence over the
    type-based allow-lists.  This lets future model implementations declare
    their own capabilities without touching these sets.

    :param model_type: model type string (e.g. ``'svm'``, ``'svr'``)
    :param task: ``'classification'`` or ``'regression'``
    :param model: optional instantiated model; checked for
        ``is_classifier`` / ``is_regressor`` attributes when provided
    """
    util = Util("modelrunner")
    is_classifier = getattr(model, "is_classifier", None) if model is not None else None
    is_regressor = getattr(model, "is_regressor", None) if model is not None else None

    if task == "classification":
        _check_task_capability(
            util, model_type, task, is_classifier, "regressor", REGRESSOR_TYPES
        )
    elif task == "regression":
        _check_task_capability(
            util, model_type, task, is_regressor, "classifier", CLASSIFIER_TYPES
        )


def _check_task_capability(
    util, model_type, task, capability, opposite_label, forbidden_types
) -> None:
    """Validate a single task direction using capability flag or type fallback.

    :param util: Util instance used to report errors.
    :param model_type: model type string (e.g. ``'svm'``, ``'svr'``).
    :param task: ``'classification'`` or ``'regression'``.
    :param capability: the model's capability flag for this task
        (``is_classifier`` or ``is_regressor``); ``None`` when not declared.
    :param opposite_label: label of the opposite task (``'regressor'`` or
        ``'classifier'``) used in the fallback error message.
    :param forbidden_types: frozenset of model types that only support the
        opposite task.
    """
    # Explicit negative capability flag is a hard error.
    if capability is False:
        util.error(f"Model '{model_type}' does not support {task}.")
    # Explicit positive flag short-circuits the type-based fallback.
    if capability is True:
        return
    # Fall back to type-set heuristics for models without capability flags.
    if model_type in forbidden_types:
        util.error(
            f"Model '{model_type}' is a {opposite_label} but experiment type is {task}"
        )


@bind_experiment_context
class Modelrunner(ContextAware):
    """Class to model one run."""

    def __init__(
        self,
        df_train,
        df_test,
        feats_train,
        feats_test,
        run,
        split_name="test",
        context=None,
    ):
        """Constructor setting up the dataframes.

        Args:
            df_train: train dataframe
            df_test: test dataframe (or dev dataframe if using train/dev/test split)
            feats_train: train features
            feats_test: test features (or dev features if using train/dev/test split)
            run: run number
            split_name: name of the evaluation split ('dev' or 'test')
        """
        self.df_train, self.df_test, self.feats_train, self.feats_test = (
            df_train,
            df_test,
            feats_train,
            feats_test,
        )
        self.util = Util("modelrunner", context=context)
        self.context = self.util.context
        self.run = run
        self.split_name = split_name.upper()  # Store as uppercase for display
        self.target = self.context.config["DATA"]["target"]
        # intialize a new model
        model_type = self.context.config["MODEL"]["type"]
        with use_context(self.context):
            self._select_model(model_type)
        # None until the first epoch is scored (a numeric sentinel would
        # never be beaten by e.g. negative pcc/ccc scores)
        self.best_performance = None
        self.best_epoch = 0

    def _is_better(self, performance):
        """True if performance beats the best epoch so far (metric-aware)."""
        if self.best_performance is None:
            return True
        if self.util.high_is_good():
            return performance > self.best_performance
        return performance < self.best_performance

    def _remove_checkpoint(self, path):
        """Delete a stored model file together with its sidecar files."""
        for f in [path] + self.model.sidecar_paths(path):
            if os.path.isfile(f):
                os.remove(f)

    def _empty_test_report(self):
        """Report a trivial zero result instead of crashing on an empty split.

        An empty (0-sample) test/dev set reaches every sklearn-backed
        model's predict_proba()/predict() as a 0-row array, which sklearn
        rejects with ValueError -- well before Reporter's own
        empty-truths/preds guard (which defaults to a 0.0 result) is ever
        reached. Skipping the model call here lets that guard do its job,
        surfacing a clear silent-zero result instead of a crash.
        """
        self.util.warn(
            f"{self.split_name} set is empty (0 samples) -- skipping prediction "
            "and reporting a zero result for this run"
        )
        return Reporter(np.array([]), np.array([]), self.run, 0, context=self.context)

    @staticmethod
    def _is_empty_split(df_test, feats_test):
        """True if predict() would be called on an empty (0-sample) split.

        df_test is checked because it's the only thing guaranteed to exist
        for every model type - finetuned models have no feature matrix at
        all (feats_test is None, since FEATS.type = [] skips feature
        extraction), so only df_test can be checked there (GH #441).
        Every other model type's predict() consumes feats_test directly
        (see model.py's get_predictions()), not df_test, so an empty
        feats_test must still be caught even on the rare occasion it
        desyncs from a non-empty df_test.
        """
        if df_test is None or len(df_test) == 0:
            return True
        return feats_test is not None and len(feats_test) == 0

    def do_epochs(self):
        # initialze results
        reports = []
        plot_epochs = self.util.config_val("PLOT", "epochs", False)
        only_test = (
            str(self.util.config_val("MODEL", "only_test", False)).strip().lower()
            == "true"
        )
        # [MODEL] save falls back to [EXP] save, which most configs use
        exp_save = self.util.config_val("EXP", "save", True)
        save_models = ast.literal_eval(
            str(self.util.config_val("MODEL", "save", exp_save))
        )
        epoch_num = int(self.util.config_val("EXP", "epochs", 1))
        if not self.model.is_ann() and epoch_num > 1:
            self.util.warn(f"setting epoch num to 1 (was {epoch_num}) if model not ANN")
            epoch_num = 1
            self.context.config["EXP"]["epochs"] = "1"
        patience = self.util.config_val("MODEL", "patience", False)
        patience_counter = -1
        # None until the first epoch is scored (a numeric sentinel would
        # never be beaten by e.g. negative pcc/ccc scores)
        highest = None
        if self.model.model_type == "finetuned":
            # epochs are handled by Huggingface API
            self.model.train()
            if self._is_empty_split(self.df_test, self.feats_test):
                report = self._empty_test_report()
            else:
                report = self.model.predict()
            epoch = epoch_num
            report.set_id(self.run, epoch)
            plot_name = self.util.get_plot_name() + f"_{self.run}_{epoch:03d}_cnf"
            reports.append(report)
            test_score_metric = reports[-1].get_result().get_test_result()
            metric_label = reports[-1].get_result().metric.upper()
            # Raw score, not the .3f-rounded display string -- must match
            # what runmanager.search_best_result compares (GH #450 review).
            performance = reports[-1].get_result().get_result()
            formatted_performance = f"{performance:.4f}"
            self.util.debug(
                f"run: {self.run} epoch: {epoch}: result ({self.split_name}): "
                f"{test_score_metric.split(' ')[0]} {formatted_performance} {metric_label}"
            )
            if plot_epochs:
                self.util.debug(f"plotting conf matrix to {plot_name}")
                report.plot_confmatrix(plot_name, epoch)
        else:
            # for all epochs
            for epoch in range(epoch_num):
                if only_test:
                    self.model.load(self.run, epoch)
                    self.util.debug(f"reusing model: {self.model.store_path}")
                    self.model.reset_test(self.df_test, self.feats_test)
                else:
                    self.model.set_id(self.run, epoch)
                    self.model.train()
                if self._is_empty_split(self.df_test, self.feats_test):
                    report = self._empty_test_report()
                else:
                    report = self.model.predict()
                report.set_id(self.run, epoch)
                plot_name = self.util.get_plot_name() + f"_{self.run}_{epoch:03d}_cnf"
                reports.append(report)
                test_score_metric = report.get_result().get_test_result()
                # Raw score, not the .3f-rounded display string -- must
                # match what runmanager.search_best_result compares, or
                # near-tied epochs that round the same way can make this
                # method keep a different checkpoint than runmanager later
                # reloads as "best" (GH #450 review).
                performance = report.get_result().get_result()
                formatted_performance = f"{performance:.4f}"
                metric_label = report.get_result().metric.upper()
                self.util.debug(
                    f"run: {self.run} epoch: {epoch}: result ({self.split_name}): {test_score_metric.split(' ')[0]} {formatted_performance} {metric_label}"
                )
                # print(f"performance: {performance.split(' ')[1]}")
                # Update best performance based on metric direction (lower is better for EER, higher for UAR/ACC)
                if self._is_better(performance):
                    self.best_performance = performance
                    self.best_epoch = epoch
                if plot_epochs:
                    self.util.debug(f"plotting conf matrix to {plot_name}")
                    report.plot_confmatrix(plot_name, epoch)

                if save_models:
                    self.model.store()
                elif epoch == self.best_epoch and not only_test:
                    # (skipped for only_test: those models are reused from disk)
                    # later steps reload the best checkpoint from disk
                    # (get_best_model, traindevtest), so keep only the
                    # single best one instead of one per epoch
                    prev = getattr(self, "_kept_checkpoint", None)
                    self.model.store()
                    if prev and prev != self.model.store_path:
                        self._remove_checkpoint(prev)
                    self._kept_checkpoint = self.model.store_path
                if patience:
                    patience = int(patience)
                    result = report.result.get_result()
                    if highest is None:
                        highest = result
                        patience_counter = 0
                    elif self.util.high_is_good():
                        if result > highest:
                            highest = result
                            patience_counter = 0
                        else:
                            patience_counter += 1
                    else:
                        if result < highest:
                            highest = result
                            patience_counter = 0
                        else:
                            patience_counter += 1
                    if patience_counter >= patience:
                        self.util.debug(
                            f"reached patience ({str(patience)}): early stopping"
                        )
                        break
        return reports, epoch

    def eval_last_model(self, df_test, feats_test):
        self.model.reset_test(df_test, feats_test)
        if self._is_empty_split(df_test, feats_test):
            report = self._empty_test_report()
        else:
            report = self.model.predict()
        report.set_id(self.run, 0)
        return report

    def eval_specific_model(self, model, df_test, feats_test, split_name=None):
        """Evaluate a specific model on given test/dev data.

        Args:
            model: The model to evaluate
            df_test: Test dataframe
            feats_test: Test features
            split_name: Optional override for split name (e.g., 'test' for final evaluation)
        """
        self.model = model
        self.util.debug(f"evaluating model: {self.model.store_path}")
        self.model.reset_test(df_test, feats_test)

        # Temporarily override split_name if provided
        original_split_name = self.split_name
        if split_name:
            self.split_name = split_name.upper()

        if self._is_empty_split(df_test, feats_test):
            report = self._empty_test_report()
        else:
            report = self.model.predict()
        report.set_id(self.run, 0)

        # Restore original split_name
        self.split_name = original_split_name

        return report

    def _check_balancing(self):
        if self.util.config_val("EXP", "balancing", False):
            self.util.debug("balancing data")
            self.df_train, self.df_test = self.util.balance_data(
                self.df_train, self.df_test
            )
            self.util.debug(f"new train size: {self.df_train.shape}")
            self.util.debug(f"new test size: {self.df_test.shape}")

    def _dann_columns_set(self):
        """True if MODEL.dann_columns is set to anything but an "off" value;
        unlike Util.get_dann_columns() a malformed value does not raise."""
        raw = self.util.config_val("MODEL", "dann_columns", False)
        try:
            return bool(parse_dann_columns(raw))
        except ValueError:
            return True

    def _reject_with_feature_balancing(self, key, model_type, model_types, is_enabled):
        """Raise a clear error if `key` is enabled for a `model_type` in
        `model_types` together with FEATS.balancing: balancing rebuilds
        df_train with only the target column (and synthetic rows have no
        domain), so there is nothing left for `key` to use.

        `is_enabled` is called only once `model_type` is confirmed to be one
        that uses `key`: some of these checks raise on a malformed value,
        which should not happen for a model type that would ignore it anyway.
        """
        if (
            model_type in model_types
            and is_enabled()
            and self._feature_balancing_method()
        ):
            self.util.error(
                f"{key} cannot be combined with FEATS.balancing: balancing "
                "drops the domain columns (and oversampling methods such as "
                "smote create rows without a domain). Disable one of them."
            )

    def _warn_unsupported_model_type(
        self, key, model_type, model_types, is_enabled, reason
    ):
        """Warn and ignore `key` when it is set but `model_type` (not in
        `model_types`) does not support it. `is_enabled` is called only for
        an unsupported `model_type`, same reasoning as
        `_reject_with_feature_balancing`: a malformed value is not an error
        for them, just something to warn about."""
        if model_type not in model_types and is_enabled():
            self.util.warn(
                f"{key} is set, but model type '{model_type}' {reason}; it "
                f"is ignored (supported: {', '.join(sorted(model_types))})"
            )

    def _select_multi_target_model(self, model_type, targets):
        """Like _select_model(), for an experiment with several targets."""
        check_multi_target_config(self.util)
        data = (self.df_train, self.df_test, self.feats_train, self.feats_test)
        if model_type in MULTI_HEAD_MODEL_TYPES:
            from nkululeko.models.model_mlp_multi_target import MLPMultiTargetModel

            task = (
                "classification" if self.util.exp_is_classification() else "regression"
            )
            validate_model_task_support(model_type, task)
            self.model = MLPMultiTargetModel(*data)
            return self.model
        from nkululeko.models.model_multi_target import (
            MultiTargetModel,
            data_for_target,
        )

        if self.util.config_val("MODEL", "target_weights", False):
            self.util.warn(
                f"MODEL.target_weights is ignored: '{model_type}' trains one "
                "independent model per target"
            )
        models = {}
        for target in targets:
            kind = (target, target == self.target, self.util.exp_is_classification())
            df_train, feats_train = data_for_target(
                *kind, self.df_train, self.feats_train
            )
            df_test, feats_test = data_for_target(*kind, self.df_test, self.feats_test)
            # a runner for each target does all that _select_model() does
            models[target] = Modelrunner(
                df_train,
                df_test,
                feats_train,
                feats_test,
                self.run,
                split_name=self.split_name,
                context=self.context.for_target(target),
            ).model
        self.model = MultiTargetModel(models, *data)
        return self.model

    def _select_model(self, model_type):
        targets = get_multi_targets(self.context)
        if targets:
            return self._select_multi_target_model(model_type, targets)
        self._reject_with_feature_balancing(
            "MODEL.dann_columns",
            model_type,
            DANN_MODEL_TYPES,
            self.util.get_dann_columns,
        )
        self._reject_with_feature_balancing(
            "MODEL.domain_balanced_sampling",
            model_type,
            DOMAIN_BALANCED_MODEL_TYPES,
            lambda: self.util.config_val_bool(
                "MODEL", "domain_balanced_sampling", False
            ),
        )
        self._check_balancing()
        self._check_feature_balancing()

        # Validate model/experiment type compatibility before instantiation
        task = "classification" if self.util.exp_is_classification() else "regression"
        validate_model_task_support(model_type, task)
        self._warn_unsupported_model_type(
            "MODEL.dann_columns",
            model_type,
            DANN_MODEL_TYPES,
            self._dann_columns_set,
            "does not support domain-adversarial training",
        )
        self._warn_unsupported_model_type(
            "MODEL.domain_balanced_sampling",
            model_type,
            DOMAIN_BALANCED_MODEL_TYPES,
            lambda: self.util.config_val_bool(
                "MODEL", "domain_balanced_sampling", False
            ),
            "does not train on batches from a data loader",
        )
        self._warn_unsupported_model_type(
            "MODEL.sam",
            model_type,
            OPTIMIZER_MODEL_TYPES,
            lambda: self.util.config_val_bool("MODEL", "sam", False),
            "does not use a gradient optimizer that SAM can wrap",
        )

        if model_type == "svm":
            from nkululeko.models.model_svm import SVM_model

            self.model = SVM_model(
                self.df_train, self.df_test, self.feats_train, self.feats_test
            )
        elif model_type == "svr":
            from nkululeko.models.model_svr import SVR_model

            self.model = SVR_model(
                self.df_train, self.df_test, self.feats_train, self.feats_test
            )
        elif model_type == "xgb":
            from nkululeko.models.model_xgb import XGB_model

            self.model = XGB_model(
                self.df_train, self.df_test, self.feats_train, self.feats_test
            )
        elif model_type == "xgr":
            from nkululeko.models.model_xgr import XGR_model

            self.model = XGR_model(
                self.df_train, self.df_test, self.feats_train, self.feats_test
            )
        elif model_type == "bayes":
            from nkululeko.models.model_bayes import Bayes_model

            self.model = Bayes_model(
                self.df_train, self.df_test, self.feats_train, self.feats_test
            )
        elif model_type == "finetune":
            from nkululeko.models.model_tuned import TunedModel

            self.model = TunedModel(
                self.df_train, self.df_test, self.feats_train, self.feats_test
            )
        elif model_type == "gmm":
            from nkululeko.models.model_gmm import GMM_model

            self.model = GMM_model(
                self.df_train, self.df_test, self.feats_train, self.feats_test
            )
        elif model_type == "knn":
            from nkululeko.models.model_knn import KNN_model

            self.model = KNN_model(
                self.df_train, self.df_test, self.feats_train, self.feats_test
            )
        elif model_type == "knn_reg":
            from nkululeko.models.model_knn_reg import KNN_reg_model

            self.model = KNN_reg_model(
                self.df_train, self.df_test, self.feats_train, self.feats_test
            )
        elif model_type == "lin_reg":
            from nkululeko.models.model_lin_reg import Lin_reg_model

            self.model = Lin_reg_model(
                self.df_train, self.df_test, self.feats_train, self.feats_test
            )
        elif model_type == "tree":
            from nkululeko.models.model_tree import Tree_model

            self.model = Tree_model(
                self.df_train, self.df_test, self.feats_train, self.feats_test
            )
        elif model_type == "tree_reg":
            from nkululeko.models.model_tree_reg import Tree_reg_model

            self.model = Tree_reg_model(
                self.df_train, self.df_test, self.feats_train, self.feats_test
            )
        elif model_type == "cnn":
            from nkululeko.models.model_cnn import CNNModel

            self.model = CNNModel(
                self.df_train, self.df_test, self.feats_train, self.feats_test
            )
        elif model_type == "mlp":
            from nkululeko.models.model_mlp import MLPModel

            self.model = MLPModel(
                self.df_train, self.df_test, self.feats_train, self.feats_test
            )
        elif model_type == "mlp_reg":
            from nkululeko.models.model_mlp_regression import MLP_Reg_model

            self.model = MLP_Reg_model(
                self.df_train, self.df_test, self.feats_train, self.feats_test
            )
        elif model_type == "adm":
            from nkululeko.models.model_adm import ADMModel

            self.model = ADMModel(
                self.df_train, self.df_test, self.feats_train, self.feats_test
            )
        elif model_type == "aasist":
            from nkululeko.models.model_aasist import AasistModel

            self.model = AasistModel(
                self.df_train, self.df_test, self.feats_train, self.feats_test
            )
        elif model_type == "lstm":
            from nkululeko.models.model_lstm import LSTMModel

            self.model = LSTMModel(
                self.df_train, self.df_test, self.feats_train, self.feats_test
            )
        elif model_type == "lstm_reg":
            from nkululeko.models.model_lstm_regression import LSTM_Reg_model

            self.model = LSTM_Reg_model(
                self.df_train, self.df_test, self.feats_train, self.feats_test
            )
        else:
            self.util.error(f"unknown model type: '{model_type}'")
        # Re-validate using the instantiated model's own capability flags so
        # that models declaring is_classifier/is_regressor are honored even
        # when their model_type is absent from the legacy type allow-lists.
        validate_model_task_support(model_type, task, model=self.model)
        from nkululeko.utils.sequences import is_sequence

        input_kind = getattr(self.model, "input_kind", "vector")
        if input_kind == "vector" and is_sequence(self.feats_train):
            self.util.error(
                f"MODEL.type = {model_type} takes one feature vector per "
                "sample, but got frame sequences"
            )
        return self.model

    def _feature_balancing_method(self):
        """FEATS.balancing as an algorithm name, or None when it is off.

        config_val returns the raw INI string, so an explicit 'False' (or
        'none', or an empty value) must not count as an algorithm.
        """
        balancing = self.util.config_val("FEATS", "balancing", False)
        if not balancing or str(balancing).strip().lower() in ("", "false", "none"):
            return None
        return balancing

    def _check_feature_balancing(self):
        """Check and apply feature balancing using the dedicated DataBalancer class."""
        balancing = self._feature_balancing_method()
        if balancing:
            from nkululeko.utils.sequences import is_sequence

            if is_sequence(self.feats_train):
                self.util.error(
                    "FEATS.balancing can't be used with frame sequences "
                    "(FEATS.level = frame and a sequence model): it would "
                    "create single frames, not whole sequences"
                )
            self.util.debug("Applying feature balancing using DataBalancer")

            # Get random state from config, fallback to 42 for backward compatibility
            random_state = int(
                self.util.config_val("FEATS", "balancing_random_state", 42)
            )

            # Initialize the data balancer with configurable random state
            balancer = DataBalancer(random_state=random_state, context=self.context)

            # Apply balancing
            self.df_train, self.feats_train = balancer.balance_features(
                df_train=self.df_train,
                feats_train=self.feats_train,
                target_column=self.target,
                method=balancing,
            )
