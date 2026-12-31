# feats_praat.py
import os
import re
import tempfile

import numpy as np
import pandas as pd

from nkululeko.feat_extract import feats_praat_core
from nkululeko.feat_extract.featureset import Featureset


def keep_corpus_features(context, util, trained_columns):
    """Use JitterPCA, ShimmerPCA and pF only if a model was trained with them.

    Otherwise, the number of features would not fit the model, whatever
    [FEATS] praat.corpus_features is in the current configuration.
    They are left out by default since they depend on the other files.

    Args:
        context: The context of the experiment or bundle, its config is changed.
        util: Used for the warning.
        trained_columns: Names of the features the model was trained with. If
            there are none, the option is not changed.
    """
    if len(trained_columns) == 0:
        return
    used = [n for n in feats_praat_core.CORPUS_FEATURES if n in trained_columns]
    if used:
        context.config["FEATS"]["praat.corpus_features"] = "True"
        util.warn(
            f"The model was trained with the praat features {used}. They depend on"
            " the files that are processed together, so predictions can differ"
            " from the experiment. Training the model again without them avoids"
            " this, see [FEATS] praat.corpus_features."
        )
    elif _uses_corpus_features(util):
        context.config["FEATS"]["praat.corpus_features"] = "False"
        util.warn(
            "[FEATS] praat.corpus_features = True is ignored, because the model"
            " was trained without these features."
        )


def _uses_corpus_features(util):
    keep = util.config_val("FEATS", "praat.corpus_features", "False")
    return str(keep).strip().lower() == "true"


class PraatSet(Featureset):
    """A feature extractor for the Praat software.

    Based on David R. Feinberg's Praat scripts for the parselmouth python interface.
    https://osf.io/6dwr3/

    """

    def __init__(self, name, data_df, feats_type):
        super().__init__(name, data_df, feats_type)
        self.print_feats = (
            self.util.config_val("FEATS", "print_feats", "False").lower() == "true"
        )
        listed = [
            str(self.util.config_val("FEATS", key, ""))
            for key in ("features", "praat.features")
        ]
        self.unused_features = []
        if not _uses_corpus_features(self.util):
            self.unused_features = [
                name
                for name in feats_praat_core.CORPUS_FEATURES
                if not re.search(rf"\b{name}\b", " ".join(listed))
            ]

    def extract(self):
        """Extract the features based on the initialized dataset or re-open them when found on disk."""
        store = self.util.get_path("store")
        store_format = self.util.config_val("FEATS", "store_format", "pkl")
        storage = f"{store}{self.name}.{store_format}"

        if self._needs_extraction(storage):
            self.util.debug("extracting Praat features, this might take a while...")
            self.df = feats_praat_core.compute_features(self.data_df.index)
            self.df = self.df.set_index(self.data_df.index)
            self.util.write_store(self.df, storage, store_format)
            try:
                self.context.config["DATA"]["needs_feature_extraction"] = "false"
            except KeyError:
                pass
        else:
            self.util.debug(f"reusing extracted Praat features: {storage}.")
            self.df = self.util.get_store(storage, store_format)
        # The stored file has all features, so changing the option needs no
        # new extraction
        self.df = self.df.drop(columns=self.unused_features, errors="ignore")
        # Only now: a value missing in an unused feature must not drop a file
        self.df = self.util.handle_nan(self.df, context="praat features")
        if self.print_feats:
            self.util.debug(f"praat feature names: {self.df.columns}")
        self.df = self.df.astype(float)

    def extract_sample(self, signal, sr):
        import audformat
        import audiofile

        # A unique file: with a fixed name, a parallel process could overwrite
        # the audio before it is read, see also feats_voicesauce.py
        fd, tmp_audio_name = tempfile.mkstemp(suffix=".wav")
        os.close(fd)
        try:
            audiofile.write(tmp_audio_name, signal, sr, bit_depth=32)
            df = pd.DataFrame(index=[tmp_audio_name])
            index = audformat.utils.to_segmented_index(df.index, allow_nat=False)
            df = feats_praat_core.compute_features(index)
        finally:
            os.remove(tmp_audio_name)
        df = df.drop(columns=self.unused_features)
        df = self.util.handle_nan(df, context="praat features")
        df = df.astype(float)
        self.sample_columns = list(df.columns)
        return df.to_numpy()
