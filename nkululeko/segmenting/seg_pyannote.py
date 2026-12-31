"""seg_pyannote.py.

Segment a dataset with the Pyannote segmenter.
Also adds speaker ids to the segments.

"""

import ast
import os
import pandas as pd
from pyannote.audio import Pipeline
import torch
from tqdm import tqdm
import audeer
import audformat
from audformat import segmented_index

from nkululeko.segmenting.split import speech_in_sample
from nkululeko.utils.files import sample_cache_name
from nkululeko.utils.pyannote_compat import load_pipeline, speaker_turns
from nkululeko.utils.util import Util


SAMPLING_RATE = 16000


class Pyannote_segmenter:
    def __init__(self, not_testing=True):
        # initialize the VAD model
        torch.set_num_threads(1)
        self.no_testing = not_testing
        self.util = Util("pyannote_segmenter")
        hf_token = self.util.config_val("MODEL", "hf_token", None)
        if hf_token is None:
            self.util.error(
                "speaker id prediction needs huggingface token: [MODEL][hf_token]"
            )
        self.pipeline = load_pipeline(
            Pipeline, "pyannote/speaker-diarization-3.1", hf_token
        )
        device = self.util.config_val("MODEL", "device", "cpu")
        if device == "cpu":
            self.util.warn(
                "running pyannote on CPU can be really slow, consider using a GPU"
            )
        self.pipeline.to(torch.device(device))

    def get_speaker_turns(self, file):
        """Return the start, end and speaker of all turns in a file, from the cache if possible."""
        segment_cache = audeer.mkdir(
            audeer.path(self.util.get_path("cache"), "segments_paynnote")
        )
        cache_path = audeer.path(segment_cache, sample_cache_name(file) + ".csv")
        if os.path.isfile(cache_path):
            turns = pd.read_csv(cache_path, dtype={"speaker": str})
        else:
            turns = pd.DataFrame(
                speaker_turns(self.pipeline(file)), columns=["start", "end", "speaker"]
            )
            turns.to_csv(cache_path, index=False)
        return list(turns.itertuples(index=False, name=None))

    def get_segmentation(self, file, min_length=0, max_length=None):
        files, starts, ends, speakers = [], [], [], []
        for start, end, speaker in self.get_speaker_turns(file[0]):
            for part in speech_in_sample(start, end, file, min_length, max_length):
                files.append(file[0])
                starts.append(part[0])
                ends.append(part[1])
                speakers.append(speaker)
        seg_index = segmented_index(files, starts, ends)
        return seg_index, speakers

    def segment_dataframe(self, df):
        dfs = []
        min_length = 2.0
        max_length = ast.literal_eval(self.util.config_val("SEGMENT", "max_length", "False"))
        if max_length:
            if self.no_testing:
                min_length = float(self.util.config_val("SEGMENT", "min_length", 2))
            self.util.debug(f"segmenting with max length: {max_length + min_length}")
        for file, values in tqdm(df.iterrows()):
            index, speakers = self.get_segmentation(file, min_length, max_length)
            df_file = pd.DataFrame(values.to_dict(), index)
            df_file["speaker"] = speakers
            # necessary to avoid type issues when concatenating dataframes at the end
            for column in df_file.columns:
                df_file[column] = df_file[column].astype("object")
            dfs.append(df_file)
        return audformat.utils.concat(dfs)


def main():
    files = pd.Series(["test_wavs/very_long.wav"])
    df_sample = pd.DataFrame(index=files)
    df_sample["target"] = "anger"
    df_sample.index = audformat.utils.to_segmented_index(
        df_sample.index, allow_nat=False
    )
    segmenter = Pyannote_segmenter(not_testing=False)
    df_seg = segmenter.segment_dataframe(df_sample)

    def calc_dur(x):
        starts = x[1]
        ends = x[2]
        return (ends - starts).total_seconds()

    df_seg["duration"] = df_seg.index.to_series().map(lambda x: calc_dur(x))
    print(df_seg.head(100))


if __name__ == "__main__":
    main()
