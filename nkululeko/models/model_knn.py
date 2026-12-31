# model_knn.py

from sklearn.neighbors import KNeighborsClassifier

from nkululeko.models.model import Model, get_tuning_params


def get_knn_weights(util):
    """Return the weight function for KNN, [MODEL] weights.

    KNN_weights is the older name, it is only used without weights.
    """
    if "weights" in get_tuning_params(util):
        # the option lists the values to try
        return "uniform"
    method = util.config_val("MODEL", "KNN_weights", "uniform")
    return util.config_val("MODEL", "weights", method)


class KNN_model(Model):
    """An KNN model"""

    is_classifier = True

    def __init__(self, df_train, df_test, feats_train, feats_test):
        super().__init__(df_train, df_test, feats_train, feats_test)
        self.name = "knn"
        method = get_knn_weights(self.util)
        k = int(self.util.config_val("MODEL", "K_val", "5"))
        self.clf = KNeighborsClassifier(
            n_neighbors=k, weights=method
        )  # set up the classifier
