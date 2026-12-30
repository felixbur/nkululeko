# feats_praat.py
import os
import tempfile

import numpy as np
import pandas as pd

from nkululeko.feat_extract import feats_praat_core
from nkululeko.feat_extract.featureset import Featureset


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

    def extract(self):
        """Extract the features based on the initialized dataset or re-open them when found on disk."""
        store = self.util.get_path("store")
        store_format = self.util.config_val("FEATS", "store_format", "pkl")
        storage = f"{store}{self.name}.{store_format}"

        if self._needs_extraction(storage):
            self.util.debug("extracting Praat features, this might take a while...")
            self.df = feats_praat_core.compute_features(self.data_df.index)
            self.df = self.df.set_index(self.data_df.index)
            self.df = self.util.handle_nan(self.df, context="praat features")

            self.util.write_store(self.df, storage, store_format)
            try:
                self.context.config["DATA"]["needs_feature_extraction"] = "false"
            except KeyError:
                pass
        else:
            self.util.debug(f"reusing extracted Praat features: {storage}.")
            self.df = self.util.get_store(storage, store_format)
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
        df = self.util.handle_nan(df, context="praat features")
        df = df.astype(float)
        self.sample_columns = list(df.columns)
        return df.to_numpy()
