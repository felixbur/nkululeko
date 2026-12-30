""" "
A predictor for sid - Speaker ID.
"""

import hashlib
import os
import tempfile

from pyannote.audio import Pipeline
import torch


from nkululeko.utils.files import concat_files
from nkululeko.utils.pyannote_compat import load_pipeline, speaker_turns
from nkululeko.utils.util import Util


class SIDPredictor:
    """SIDPredictor.

    predicting speaker id.
    """

    def __init__(self, df):
        self.df = df
        self.util = Util("sidPredictor")
        hf_token = self.util.config_val("MODEL", "hf_token", None)
        if hf_token is None:
            self.util.error(
                "speaker id prediction needs huggingface token: [MODEL][hf_token]"
            )
        self.pipeline = load_pipeline(
            Pipeline, "pyannote/speaker-diarization-3.1", hf_token
        )
        device = self.util.config_val("MODEL", "device", "cpu")
        self.pipeline.to(torch.device(device))

    def predict(self, split_selection):
        self.util.debug(f"estimating speaker id for {split_selection} samples")
        return_df = self.df.copy()
        # the result is only valid for these samples in this order
        samples = hashlib.md5(str(return_df.index.to_list()).encode("utf-8"))
        sname = f"pyannotation_{samples.hexdigest()}"
        if self.util.exist_pickle(sname):
            turns = self.util.from_pickle(sname)
        else:
            with tempfile.TemporaryDirectory() as folder:
                # 1) concat all audio files
                tmp_file = os.path.join(folder, "samples.wav")
                concat_files(return_df.index, tmp_file)
                # 2) get segmentations with pyannote
                turns = speaker_turns(self.pipeline(tmp_file))
            self.util.to_pickle(turns, sname)
        if not turns:
            self.util.error("no speech found in the samples, can't predict speakers")
        starts = [turn[0] for turn in turns]
        speakers = [turn[2] for turn in turns]
        # 3) map pyannote segments with orginal ones and assign speaker id
        target_speakers = []
        position = 0
        for idx, (file, start, end) in enumerate(return_df.index.to_list()):
            seg_start = start.total_seconds()
            seg_end = end.total_seconds()
            # file_duration = audiofile.duration(file)
            seg_duration = seg_end - seg_start
            # the middle of this sample in the concatenated file
            offset = position + seg_duration / 2
            r = [i for i, x in enumerate(starts) if x < offset]
            # the first speaker, if nobody has spoken yet
            s_index = r.pop() if r else 0
            # self.util.debug(f"offset: {offset}, speaker = {speakers[s_index]}")
            position += seg_duration
            target_speakers.append(speakers[s_index])
        return_df["speaker"] = target_speakers
        return return_df
