# datasplitter.py
import ast
import os
import os.path
import pickle
import secrets

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from nkululeko.experiment_context import ContextAware
from nkululeko.file_checker import FileChecker
from nkululeko.filter_data import DataFilter
from nkululeko.utils.dataframe import (
    latest_source_csv_mtime,
    read_cached_df,
    should_reuse_split,
    split_cache_paths,
    tag_source_db,
    write_split_targets,
)
from nkululeko.utils.sequences import n_segments
from nkululeko.utils.targets import (
    get_multi_targets,
    get_other_labels,
    label_column,
    label_text,
    min_labels_to_evaluate,
)
from nkululeko.utils.util import Util


def encode_labels(df, target, label_encoder, split_name, util):
    """Replace the labels of a split by the numbers used in the training.

    Args:
        df (pd.DataFrame): The samples of the split, changed in place.
        target (str): The name of the column with the labels.
        label_encoder (LabelEncoder): The encoder fitted on the training labels.
        split_name (str): The name of the split for the error message.
        util (Util): Used to report labels that don't occur in the training.
    """
    try:
        df[target] = label_encoder.transform(df[target])
    except ValueError:
        # Drop NaNs: missing labels aren't real classes and would break
        # sorted() below when mixed with string class labels.
        split_labels = set(df[target].dropna().unique())
        train_labels = set(label_encoder.classes_.tolist())
        unseen = sorted(split_labels - train_labels)
        util.error(
            f"{split_name} set contains labels not seen in training: {unseen}. "
            f"Training labels are: {sorted(train_labels)}. "
            "Consider using a combined split strategy or filtering unseen labels."
        )


class Datasplitter(ContextAware):
    def __init__(self, datasets, context=None):
        self.util = Util("datasplitter", context=context)
        self.context = self.util.context
        self.datasets = datasets
        self.split3 = self.context.split3
        self.target = self.context.target
        self.got_speaker = self.context.got_speaker

    def get_sample_selection(self) -> pd.DataFrame:
        """Get the dataframe based on the sample selection configuration.

        Returns:
            pd.DataFrame: The selected dataframe based on the configuration.
        """
        sample_selection = self.util.config_val("EXP", "sample_selection", "all")
        if sample_selection == "all":
            df = pd.concat([self.df_train, self.df_test])
        elif sample_selection == "train":
            df = self.df_train
        elif sample_selection == "test":
            df = self.df_test
        else:
            self.util.error(
                f"unknown selection specifier {sample_selection},"
                " should be [all | train | test]"
            )
        return df

    def _ensure_class_label(self, df):
        """Guarantee df has a class_label backup of the original target values.

        Several upstream code paths (e.g. continuous-classification binning in
        dataset.py) already set class_label to a more informative value before
        this point; we only fill it in when missing so we never clobber that.
        Must run before any label_encoder.transform()/fit_transform() call so
        the pre-encoding labels are always recoverable downstream.

        Mutates df in place (adding the column, when missing) and returns
        None; do not use in an expression chain.
        """
        if df is not None and not df.empty and self.target in df.columns:
            if "class_label" not in df.columns:
                df["class_label"] = df[self.target]

    def _encode_labels_safe(self, df, split_name):
        """Encode labels in df using the fitted label encoder.

        Emits a helpful error if df contains labels unseen during training.
        """
        encode_labels(df, self.target, self.label_encoder, split_name, self.util)

    def _encode_other_targets(self):
        """With several targets, add a column with the numeric labels of each
        but the first one, see nkululeko.utils.targets.label_column().

        A label that is missing, not selected by DATA.labels, or that does not
        occur in the train split (e.g. the speakers of a speaker-disjoint test
        split) becomes NaN: the sample is still used for the other targets.
        """
        targets = get_multi_targets(self.context)
        if not targets or self.df_train.empty:
            return
        splits = {"train": self.df_train, "test": self.df_test}
        if self.split3:
            splits["dev"] = self.df_dev
        splits = {name: df for name, df in splits.items() if not df.empty}
        is_classification = self.util.exp_is_classification()
        encoders = {self.target: self.label_encoder} if is_classification else None
        for target in targets[1:]:
            labels = {name: df[target] for name, df in splits.items()}
            if is_classification:
                labels = {
                    name: values.astype("object").map(label_text, na_action="ignore")
                    for name, values in labels.items()
                }
            found = sorted(labels["train"].dropna().unique())
            if len(found) < 2:
                self.util.error(
                    f"the train split has less than two different labels for "
                    f"target '{target}': {found}"
                )
            if is_classification:
                selected = get_other_labels(self.context.config, target)
                if selected:
                    selected = [label_text(label) for label in selected]
                    classes = [label for label in found if label in selected]
                    if len(classes) < 2:
                        self.util.error(
                            f"less than two of the labels {selected} for target "
                            f"'{target}' are in the train split, it has: {found}"
                        )
                else:
                    classes = found
                encoders[target] = LabelEncoder().fit(classes)
                codes = {c: float(i) for i, c in enumerate(encoders[target].classes_)}
                labels = {name: values.map(codes) for name, values in labels.items()}
            counts = []
            for name, df in splits.items():
                df[label_column(target)] = labels[name].astype(float)
                count = labels[name].notna().sum()
                counts.append(f"{name}: {count} of {df.shape[0]}")
                if name != "train" and count < min_labels_to_evaluate(
                    is_classification
                ):
                    self.util.warn(
                        f"target '{target}' is not evaluated on the {name} split: "
                        f"{count} samples with a label known from training"
                    )
            self.util.debug(
                f"samples with a label for target '{target}': {', '.join(counts)}"
            )
        self.context.label_encoders = encoders

    def _add_random_target(self, df):
        labels = self.context.labels
        a = [None] * len(df)
        for i in range(0, len(df)):
            a[i] = secrets.choice(labels)
        df[self.target] = a
        return df

    def fill_train_and_tests(self):
        """Set up train and development sets. The method should be specified in the config.

        The final selection (after per-dataset splitting, file checks, and
        DATA/EXP filters have all run once) is cached to
        ``{store}traindf.csv``/``testdf.csv``/``devdf.csv``. A later run of
        the same experiment reuses that exact selection -- regardless of any
        filters in place at the time -- instead of recomputing it, unless
        ``DATA.no_reuse`` is set to ``True``. Dataset.prepare() must also
        skip its own random sample-limiting filters on the same condition
        (see should_reuse_split) or the raw per-dataset data can drift out
        of sync with what this cache actually reflects.
        """
        self.df_dev = None
        all_datasets = list(self.datasets.values())
        store = self.util.get_path("store")
        source_mtime = latest_source_csv_mtime(self.datasets.keys(), self.util)
        targets = get_multi_targets(self.context)
        used_cache = should_reuse_split(
            self.util,
            self.split3,
            source_mtime=source_mtime,
            targets=targets,
        )
        cache_paths = split_cache_paths(store, self.split3)

        if used_cache:
            self.util.debug(
                f"reusing previously stored train/test"
                f"{'/dev' if self.split3 else ''} split from {store} "
                "(set DATA.no_reuse=True to force a fresh split)"
            )
            # the other targets' labels as in the run that wrote the split
            text = targets[1:] if self.util.exp_is_classification() else []
            self.df_train = read_cached_df(cache_paths["train"], self.target, text)
            self.df_test = read_cached_df(cache_paths["test"], self.target, text)
            if self.split3:
                self.df_dev = read_cached_df(cache_paths["dev"], self.target, text)
        else:
            # source_db tags each row with its originating DATA section name
            # before pooling, so the pooled frames still say which database a
            # row came from, for MODEL.domain_balanced_sampling/DANN (GH #482).
            # See tag_source_db()'s docstring for why aug_train.py's dataset
            # is the one exception that keeps its own per-row values.
            train_dfs, test_dfs, dev_dfs = [], [], []
            for d in all_datasets:
                if self.split3:
                    d.split_3()
                else:
                    d.split()
                # Prepare labels only for supervised experiments
                if self.target is not None and self.target != "none":
                    d.prepare_labels()
                is_augmented = self.util.config_val_data(d.name, "is_augmented", False)
                if d.df_train.shape[0] == 0:
                    self.util.debug(f"warn: {d.name} train empty")
                else:
                    train_dfs.append(
                        tag_source_db(d.df_train, d.name, is_augmented, self.util)
                    )
                if d.df_test.shape[0] == 0:
                    self.util.debug(f"warn: {d.name} test empty")
                else:
                    test_dfs.append(
                        tag_source_db(d.df_test, d.name, is_augmented, self.util)
                    )
                if self.split3:
                    if d.df_dev.shape[0] == 0:
                        self.util.debug(f"warn: {d.name} dev empty")
                    else:
                        dev_dfs.append(
                            tag_source_db(d.df_dev, d.name, is_augmented, self.util)
                        )

            self.df_train = pd.concat(train_dfs) if train_dfs else pd.DataFrame()
            self.df_test = pd.concat(test_dfs) if test_dfs else pd.DataFrame()
            if self.split3:
                self.df_dev = pd.concat(dev_dfs) if dev_dfs else pd.DataFrame()
            # not every database has a column for the other targets
            for df in (self.df_train, self.df_test, self.df_dev):
                for target in targets[1:]:
                    if df is not None and not df.empty and target not in df.columns:
                        df[target] = np.nan

        # Aggregate boolean flags across all datasets (any-wins semantics):
        # a combined DataFrame is labeled / has speaker / gender / age if ANY
        # contributing dataset has that attribute set.
        # NOTE: self.{flag} must be updated here so that the subsequent
        # copy_flags(self, ...) calls propagate the correctly aggregated values
        # onto each split DataFrame.
        if all_datasets:
            active_splits = [self.df_train, self.df_test]
            if self.split3:
                active_splits.append(self.df_dev)
            for flag in ("is_labeled", "got_gender", "got_age", "got_speaker"):
                aggregated = any(getattr(d, flag, False) for d in all_datasets)
                setattr(self, flag, aggregated)
                for split_df in active_splits:
                    setattr(split_df, flag, aggregated)

        # Return early for unlabeled/unsupervised runs, but still return the split dataframes
        if self.target is None or self.target == "none":
            if self.split3:
                return self.df_train, self.df_test, self.df_dev
            return self.df_train, self.df_test
        self.util.copy_flags(self, self.df_test)
        self.util.copy_flags(self, self.df_train)
        if self.split3:
            self.util.copy_flags(self, self.df_dev)

        # Skip file checks and filters entirely on a cache hit: the whole
        # point of reusing a prior split is that it stays exactly as it was
        # regardless of the current filter config. Both FileChecker (via
        # DATA.check_size) and DataFilter (via DATA.limit_samples/
        # limit_speakers) can randomly subsample, so both must be skipped,
        # not just DataFilter.
        if not used_cache:
            # Try data checks
            datachecker = FileChecker(self.df_train)
            self.df_train = datachecker.all_checks()
            datachecker.set_data(self.df_test)
            self.df_test = datachecker.all_checks()
            if self.split3:
                datachecker.set_data(self.df_dev)
                self.df_dev = datachecker.all_checks()

            # Check for filters
            filter_sample_selection = self.util.config_val(
                "EXP", "filter.sample_selection", "all"
            )
            if filter_sample_selection == "all":
                datafilter = DataFilter(self.df_train, context=self.context)
                self.df_train = datafilter.all_filters()
                datafilter = DataFilter(self.df_test, context=self.context)
                self.df_test = datafilter.all_filters()
                if self.split3:
                    datafilter = DataFilter(self.df_dev, context=self.context)
                    self.df_dev = datafilter.all_filters()
            elif filter_sample_selection == "train":
                datafilter = DataFilter(self.df_train, context=self.context)
                self.df_train = datafilter.all_filters()
            elif filter_sample_selection == "test":
                datafilter = DataFilter(self.df_test, context=self.context)
                self.df_test = datafilter.all_filters()
            else:
                msg = (
                    "unknown filter sample selection specifier"
                    f" {filter_sample_selection}, should be [all | train | test]"
                )
                self.util.error(msg)

            # Cache the exact final selection (post-filecheck, post-filter,
            # pre-label-encoding) so a later run can reuse it verbatim via
            # DATA.no_reuse (default) -- see fill_train_and_tests docstring.
            write_split_targets(store, [])  # in case writing is interrupted
            self.df_train.to_csv(cache_paths["train"])
            self.df_test.to_csv(cache_paths["test"])
            if self.split3:
                self.df_dev.to_csv(cache_paths["dev"])
            write_split_targets(store, targets)

        # Always back up the pre-encoding labels before anything below reads
        # or transforms self.target, so class_label is reliably present
        # regardless of which upstream code path produced these splits.
        self._ensure_class_label(self.df_train)
        self._ensure_class_label(self.df_test)
        if self.split3:
            self._ensure_class_label(self.df_dev)

        # encode the labels
        if self.util.exp_is_classification():
            datatype = self.util.config_val("DATA", "type", "dummy")
            if datatype == "continuous":
                if not self.df_test.empty:
                    test_cats = self.df_test["class_label"].unique()
                if not self.df_train.empty:
                    train_cats = self.df_train["class_label"].unique()
                if self.split3 and not self.df_dev.empty:
                    dev_cats = self.df_dev["class_label"].unique()
            else:
                if not self.df_test.empty:
                    # is_labeled is an ad-hoc attribute (not a real pandas
                    # column), set by earlier flag-aggregation/copy_flags
                    # calls in this method; guard both reads with getattr
                    # so a future code path that skips that setup fails
                    # safe (treated as unlabeled) instead of raising
                    # AttributeError.
                    if getattr(self.df_test, "is_labeled", False):
                        # get printable string of categories and their counts
                        test_cats = self.df_test[self.target].value_counts().to_string()
                    else:
                        # if there is no target, copy a dummy label
                        # .astype() returns a new DataFrame, which drops the
                        # ad-hoc is_labeled attribute set on the original -
                        # preserve it explicitly to avoid an AttributeError
                        # the next time self.df_test.is_labeled is read.
                        is_labeled = getattr(self.df_test, "is_labeled", False)
                        self.df_test = self._add_random_target(self.df_test).astype(
                            "str"
                        )
                        self.df_test.is_labeled = is_labeled
                        self._ensure_class_label(self.df_test)
                if not self.df_train.empty:
                    train_cats = self.df_train[self.target].value_counts().to_string()
                if self.split3 and not self.df_dev.empty:
                    dev_cats = self.df_dev[self.target].value_counts().to_string()
            # encode the labels as numbers
            self.label_encoder = LabelEncoder()
            self.context.label_encoder = self.label_encoder
            if not self.df_train.empty:
                self.util.debug(f"Categories train: {train_cats}")
                self.df_train[self.target] = self.label_encoder.fit_transform(
                    self.df_train[self.target]
                )
            if not self.df_test.empty:
                if self.df_test.is_labeled:
                    self.util.debug(f"Categories test: {test_cats}")
                if not self.df_train.empty:
                    self._encode_labels_safe(self.df_test, "Test")
            if self.split3 and not self.df_dev.empty:
                self.util.debug(f"Categories dev: {dev_cats}")
                if not self.df_train.empty:
                    self._encode_labels_safe(self.df_dev, "Dev")
        self._encode_other_targets()
        if self.got_speaker:
            speakers_train = (
                0
                if self.df_train.empty or "speaker" not in self.df_train.columns
                else self.df_train.speaker.nunique()
            )
            speakers_test = (
                0
                if self.df_test.empty or "speaker" not in self.df_test.columns
                else self.df_test.speaker.nunique()
            )
            self.util.debug(
                f"{speakers_test} speakers in test and"
                f" {speakers_train} speakers in train"
            )
            if self.split3:
                speakers_dev = (
                    0
                    if self.df_dev.empty or "speaker" not in self.df_dev.columns
                    else self.df_dev.speaker.nunique()
                )
                self.util.debug(f"{speakers_dev} speakers in dev")

        target_factor = self.util.config_val("DATA", "target_divide_by", False)
        if target_factor:
            self.df_test[self.target] = self.df_test[self.target] / float(target_factor)
            self.df_train[self.target] = self.df_train[self.target] / float(
                target_factor
            )
            if self.split3:
                self.df_dev[self.target] = self.df_dev[self.target] / float(
                    target_factor
                )
            if not self.util.exp_is_classification():
                self.df_test["class_label"] = self.df_test["class_label"] / float(
                    target_factor
                )
                self.df_train["class_label"] = self.df_train["class_label"] / float(
                    target_factor
                )
                if self.split3:
                    self.df_dev["class_label"] = self.df_dev["class_label"] / float(
                        target_factor
                    )
        if self.split3:
            shapes = f"{self.df_train.shape}/{self.df_dev.shape}/{self.df_test.shape}"
            self.util.debug(f"train/dev/test shape: {shapes}")
            if self.got_speaker and "speaker" in self.df_dev.columns:
                dev_spkrs = list(map(str, self.df_dev.speaker.unique()))
                self.util.debug(f"dev speakers: {dev_spkrs}")
        else:
            self.util.debug(
                f"train/test shape: {self.df_train.shape}/{self.df_test.shape}"
            )
        if not self.df_train.empty and "speaker" in self.df_train.columns:
            train_spkrs = list(map(str, self.df_train.speaker.unique()))
            self.util.debug(f"train speakers: {train_spkrs}")
        if not self.df_test.empty and "speaker" in self.df_test.columns:
            test_spkrs = list(map(str, self.df_test.speaker.unique()))
            self.util.debug(f"test speakers: {test_spkrs}")

        # Build per-dataset test mapping for multi-test-set evaluation
        self._build_test_ds_df()
        if not used_cache:
            # Persist each dataset's slice too, so a later cache-hit run's
            # _build_test_ds_df() can reconstruct this same per-dataset
            # breakdown without needing the (skipped) per-dataset split()
            # results.
            for name, ds_test in self.test_ds_df.items():
                ds_test.to_csv(f"{store}{name}_testdf.csv")

        if self.split3:
            return self.df_train, self.df_test, self.df_dev
        else:
            return self.df_train, self.df_test

    def _build_test_ds_df(self):
        """Build a dict mapping dataset name to its portion of the (encoded) test set.

        This enables per-dataset evaluation when multiple datasets contribute test
        samples. The mapping is built from the in-memory dataset splits
        (``dataset.df_test``), falling back to a ``{name}_testdf.csv`` cache
        (written by fill_train_and_tests() on a fresh run, read back here on
        a later split-reuse cache-hit run where per-dataset split() was
        skipped) and then to legacy ``{name}_testdf.pkl`` caches if needed.
        """
        self.test_ds_df = {}
        if self.df_test.empty:
            return
        store_path = self.util.get_path("store")
        for name, dataset in self.datasets.items():
            ds_test_source = getattr(dataset, "df_test", None)
            if ds_test_source is not None and ds_test_source.shape[0] > 0:
                ds_test = self.df_test[self.df_test.index.isin(ds_test_source.index)]
                if ds_test.shape[0] > 0:
                    self.test_ds_df[name] = ds_test
                continue
            storage_test_csv = f"{store_path}{name}_testdf.csv"
            if os.path.isfile(storage_test_csv):
                ds_test_cached = read_cached_df(storage_test_csv, self.target)
                if ds_test_cached.shape[0] > 0:
                    ds_test = self.df_test[
                        self.df_test.index.isin(ds_test_cached.index)
                    ]
                    if ds_test.shape[0] > 0:
                        self.test_ds_df[name] = ds_test
                continue
            storage_test = f"{store_path}{name}_testdf.pkl"
            if os.path.isfile(storage_test):
                try:
                    ds_test_cached = pd.read_pickle(storage_test)
                    if ds_test_cached.shape[0] > 0:
                        ds_test = self.df_test[
                            self.df_test.index.isin(ds_test_cached.index)
                        ]
                        if ds_test.shape[0] > 0:
                            self.test_ds_df[name] = ds_test
                except (pickle.UnpicklingError, ValueError, AttributeError) as e:
                    self.util.warn(f"{name}: could not load split cache: {e}")

    def extract_feats_for_datasets(self):
        all_feats = pd.DataFrame()
        feats_types = self.util.config_val("FEATS", "type", "os")
        if isinstance(feats_types, str):
            if feats_types.startswith("[") and feats_types.endswith("]"):
                feats_types = ast.literal_eval(feats_types)
            else:
                feats_types = [feats_types]
        if len(feats_types) == 0:
            return all_feats
        for d in self.datasets.values():
            d_feats, self.feature_extractor = d.extract_features(feats_types)
            all_feats = pd.concat([all_feats, d_feats])
        self.util.debug(f"All dataset features shape: {all_feats.shape}")
        return all_feats

    def extract_feats(self):
        """Extract the features for train and dev sets.

        They will be stored on disk and need to be removed manually.

        The string FEATS.feats_type is read from the config, defaults to os.

        """
        all_feats = self.extract_feats_for_datasets()
        self.feats_test, self.feats_train = pd.DataFrame(), pd.DataFrame()
        if self.split3:
            self.feats_dev = pd.DataFrame()
        else:
            self.feats_dev = None
        # for some models no features are needed
        if all_feats.empty:
            self.util.debug("no feature extractor specified.")
            if self.split3:
                return None, None, None
            else:
                return None, None
        if not self.df_train.empty:
            self.feats_train = self.util.filter_filepath(self.df_train, all_feats)
        if not self.df_test.empty:
            self.feats_test = self.util.filter_filepath(self.df_test, all_feats)
        if self.split3:
            if not self.df_dev.empty:
                self.feats_dev = self.util.filter_filepath(self.df_dev, all_feats)
                shps = f"{self.feats_train.shape}/{self.feats_dev.shape}/{self.feats_test.shape}"
                self.util.debug(f"Train/dev/test features:{shps}")
        else:
            self.util.debug(
                f"All features: train shape : {self.feats_train.shape}, test"
                f" shape:{self.feats_test.shape}"
            )
        if n_segments(self.feats_train) < self.df_train.shape[0]:
            self.util.warn(
                f"train feats ({n_segments(self.feats_train)}) != train labels"
                f" ({self.df_train.shape[0]})"
            )
            self.df_train = self.util.filter_filepath(self.feats_train, self.df_train)
            self.util.warn(f"new train labels shape: {self.df_train.shape[0]}")
        if n_segments(self.feats_test) < self.df_test.shape[0]:
            self.util.warn(
                f"test feats ({n_segments(self.feats_test)}) != test labels"
                f" ({self.df_test.shape[0]})"
            )
            self.df_test = self.util.filter_filepath(self.feats_test, self.df_test)
            self.util.warn(f"new test labels shape: {self.df_test.shape[0]}")
        if self.split3:
            if n_segments(self.feats_dev) < self.df_dev.shape[0]:
                self.util.warn(
                    f"dev feats ({n_segments(self.feats_dev)}) != dev labels"
                    f" ({self.df_dev.shape[0]})"
                )
                self.df_dev = self.util.filter_filepath(self.feats_dev, self.df_dev)
                self.util.warn(f"new dev labels shape: {self.df_dev.shape[0]}")

            return self.feats_train, self.feats_test, self.feats_dev
        else:
            return self.feats_train, self.feats_test
