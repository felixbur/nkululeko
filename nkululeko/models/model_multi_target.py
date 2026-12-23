# model_multi_target.py

from nkululeko.models.model import Model
from nkululeko.reporting.multi_target_reporter import MultiTargetReporter
from nkululeko.utils.targets import label_column, min_labels_to_evaluate


def data_for_target(target, is_main, is_classification, df, feats):
    """The rows of `df` and `feats` that have a label for `target`, with its
    numeric labels in the column `target`. (None, None) if there are none."""
    if is_main or df is None or df.shape[0] == 0:
        return df, feats
    labels = df[label_column(target)]
    labeled = labels.notna().to_numpy()
    if not labeled.any():
        return None, None
    labels = labels[labeled].astype(int if is_classification else float)
    return df[labeled].assign(**{target: labels}), feats[labeled]


class MultiTargetModel(Model):
    """One independent classic model per target, behind the interface of one.

    This is what scikit-learn's MultiOutputClassifier/-Regressor do as well.
    Keeping one nkululeko model per target instead of wrapping the estimator
    means that everything that depends on the labels (class weights, tuning,
    balancing, early stopping of xgb) works for each target as it does for a
    single one. The models don't share anything, so unlike with the MLP the
    other targets can't improve the first one.
    """

    def __init__(self, models, df_train, df_test, feats_train, feats_test):
        """Constructor.

        Args:
            models (dict[str, Model]): the model of each target, each made in
                the context of its target (ExperimentContext.for_target)
        """
        super().__init__(df_train, df_test, feats_train, feats_test)
        self.models = models
        self.name = "multi_target"

    @property
    def clf(self):
        """The estimator of each target. Model.store() and load() use this,
        so all of them are in one checkpoint."""
        return {target: model.clf for target, model in self.models.items()}

    @clf.setter
    def clf(self, estimators):
        if set(estimators) != set(self.models):
            self.util.error(
                f"the stored model is for the targets {sorted(estimators)}, "
                f"not {sorted(self.models)}"
            )
        for target, estimator in estimators.items():
            self.models[target].clf = estimator

    def set_id(self, run, epoch):
        super().set_id(run, epoch)
        for model in self.models.values():
            model.set_id(run, epoch)

    def train(self):
        for target, model in self.models.items():
            self.util.debug(f"training the model for target {target}")
            model.train()

    def predict(self):
        """Evaluate each target on the samples that have a label for it."""
        reports = {}
        is_classification = self.util.exp_is_classification()
        for i, (target, model) in enumerate(self.models.items()):
            df, feats = data_for_target(
                target, i == 0, is_classification, self.df_test, self.feats_test
            )
            count = 0 if df is None else df.shape[0]
            if i > 0 and count < min_labels_to_evaluate(is_classification):
                continue
            model.reset_test(df, feats)
            reports[target] = model.predict()
        return MultiTargetReporter(reports, self.run, self.epoch, context=self.context)

    def get_predictions(self):
        """Predict all targets for all samples.

        Returns:
            tuple: two dicts with the targets as keys, for the predictions and
            the class probabilities (None for regression) of each.
        """
        results = {}
        for target, model in self.models.items():
            model.reset_test(self.df_test, self.feats_test)
            results[target] = model.get_predictions()
        return (
            {t: predictions for t, (predictions, _) in results.items()},
            {t: probas for t, (_, probas) in results.items()},
        )

    def get_estimators(self):
        """The trained scikit-learn (compatible) estimator of each target."""
        return self.clf

    def predict_sample(self, features):
        """Predict one sample: a dict with the prediction of each target."""
        return {t: model.predict_sample(features) for t, model in self.models.items()}
