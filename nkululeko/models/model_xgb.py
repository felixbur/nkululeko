# model_xgb.py

import ast

from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from nkululeko.models.model import Model


class XGB_model(Model):
    """An XGBoost model with early stopping support"""

    def __init__(self, df_train, df_test, feats_train, feats_test):
        super().__init__(df_train, df_test, feats_train, feats_test)
        self.name = "xgb"
        self.is_classifier = True

        # Configure XGBoost parameters
        xgb_params = {}

        # Get early stopping configuration
        self.early_stopping_rounds = self.util.config_val(
            "MODEL", "early_stopping_rounds", False
        )
        self.eval_metric = self.util.config_val("MODEL", "eval_metric", "logloss")

        # Set up other XGBoost parameters that can be configured
        n_estimators = self.util.config_val("MODEL", "n_estimators", 100)
        max_depth = self.util.config_val("MODEL", "max_depth", 6)
        learning_rate = self.util.config_val("MODEL", "learning_rate", 0.3)
        subsample = self.util.config_val("MODEL", "subsample", 1.0)

        # a parameter that is tuned has a list of values, see Model._tune()
        tuned = self._tuning_params()
        if "n_estimators" not in tuned:
            xgb_params["n_estimators"] = int(n_estimators)
        if "max_depth" not in tuned:
            xgb_params["max_depth"] = int(max_depth)
        if "learning_rate" not in tuned:
            xgb_params["learning_rate"] = float(learning_rate)
        if "subsample" not in tuned:
            xgb_params["subsample"] = float(subsample)

        # Set random state for reproducibility
        xgb_params["random_state"] = 42

        # Add early stopping parameters to model initialization if configured
        if self.early_stopping_rounds:
            xgb_params["early_stopping_rounds"] = int(self.early_stopping_rounds)
            xgb_params["eval_metric"] = self.eval_metric

        # Initialize classifier with parameters
        self.clf = XGBClassifier(**xgb_params)

    def train(self):
        """Train the XGBoost model with optional early stopping."""
        self.feats_train = self._handle_model_nan(self.feats_train, "Model, train")

        # then if leave one speaker group out validation is wanted
        if self.logo:
            self._do_logo()
            return
        # then if x fold cross validation is wanted
        if self.xfoldx:
            self._x_fold_cross()
            return

        feats = self.feats_train.to_numpy()
        labels = self.df_train[self.target]

        # Configure fitting parameters
        fit_params = {}

        # Check if early stopping is configured
        if self.early_stopping_rounds:
            # Check if we're in split3 mode (train/dev/test) where validation data is available
            split3 = ast.literal_eval(
                self.util.config_val("EXP", "traindevtest", "False")
            )

            if split3 and self.feats_test is not None and self.df_test is not None:
                # In split3 mode, self.feats_test and self.df_test are actually the dev set
                labels_dev = self.df_test[self.target]

                self.feats_test = self._handle_model_nan(self.feats_test, "Model, dev")
                feats_dev = self.feats_test.to_numpy()

                # Set up early stopping with validation data
                eval_set = [(feats, labels), (feats_dev, labels_dev)]
                fit_params["eval_set"] = eval_set
                fit_params["verbose"] = True

                self.util.debug("Training XGBoost with early stopping (using dev set):")
                self.util.debug(
                    f"  - early_stopping_rounds: {self.early_stopping_rounds}"
                )
                self.util.debug(f"  - eval_metric: {self.eval_metric}")
                self.util.debug(f"  - validation set size: {feats_dev.shape[0]}")
            else:
                # For train/test split only: use a portion of training data for validation
                # Get validation split ratio (default 0.2 = 20% of training data)
                val_split = float(
                    self.util.config_val("MODEL", "validation_split", 0.2)
                )

                # Split training data into train and validation
                feats_train_split, feats_val, labels_train_split, labels_val = (
                    train_test_split(
                        feats,
                        labels,
                        test_size=val_split,
                        random_state=42,
                        stratify=labels,
                    )
                )

                # Set up early stopping with validation split
                eval_set = [
                    (feats_train_split, labels_train_split),
                    (feats_val, labels_val),
                ]
                fit_params["eval_set"] = eval_set
                fit_params["verbose"] = True

                # Use the split training data for actual training
                feats = feats_train_split
                labels = labels_train_split

                self.util.debug(
                    "Training XGBoost with early stopping (using validation split):"
                )
                self.util.debug(
                    f"  - early_stopping_rounds: {self.early_stopping_rounds}"
                )
                self.util.debug(f"  - eval_metric: {self.eval_metric}")
                self.util.debug(f"  - validation_split: {val_split}")
                self.util.debug(f"  - training set size: {feats_train_split.shape[0]}")
                self.util.debug(f"  - validation set size: {feats_val.shape[0]}")

        # Handle class weights if configured
        class_weight = self.util.config_val("MODEL", "class_weight", False)
        if class_weight:
            self.util.debug("using class weight")
            classes_weights = compute_sample_weight(class_weight="balanced", y=labels)
            fit_params["sample_weight"] = classes_weights

        # Train the model
        if self._tuning_params():
            self._tune(feats, labels, **fit_params)
        else:
            self.clf.fit(feats, labels, **fit_params)

        # Log information about the trained model
        trained = getattr(self.clf, "best_estimator_", self.clf)
        if hasattr(trained, "best_iteration"):
            self.util.debug(f"Best iteration: {trained.best_iteration}")
        if hasattr(trained, "best_score"):
            self.util.debug(f"Best score: {trained.best_score}")

    def get_type(self):
        return "xgb"
