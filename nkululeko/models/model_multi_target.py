# model_multi_target.py

from nkululeko.models.model import Model
from nkululeko.reporting.multi_target_reporter import MultiTargetReporter


class MultiTargetModel(Model):
    """One independent classic model per target, behind the interface of one.

    This is what scikit-learn's MultiOutputClassifier/-Regressor do as well.
    Keeping one nkululeko model per target instead of wrapping the estimator
    means that everything that depends on the labels (class weights, tuning,
    balancing, early stopping of xgb) works for each target as it does for a
    single one.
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

    def set_testdata(self, data_df, feats_df):
        super().set_testdata(data_df, feats_df)
        for model in self.models.values():
            model.set_testdata(data_df, feats_df)

    def reset_test(self, df_test, feats_test):
        super().reset_test(df_test, feats_test)
        for model in self.models.values():
            model.reset_test(df_test, feats_test)

    def train(self):
        for target, model in self.models.items():
            self.util.debug(f"training the model for target {target}")
            model.train()

    def predict(self):
        reports = {target: model.predict() for target, model in self.models.items()}
        return MultiTargetReporter(reports, self.run, self.epoch, context=self.context)

    def get_predictions(self):
        """Predict all targets.

        Returns:
            tuple: two dicts with the targets as keys, for the predictions and
            the class probabilities (None for regression) of each.
        """
        results = {t: model.get_predictions() for t, model in self.models.items()}
        return (
            {t: predictions for t, (predictions, _) in results.items()},
            {t: probas for t, (_, probas) in results.items()},
        )

    def predict_sample(self, features):
        """Predict one sample: a dict with the prediction of each target."""
        return {t: model.predict_sample(features) for t, model in self.models.items()}
