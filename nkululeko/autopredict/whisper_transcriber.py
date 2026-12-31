import os
import tempfile

import pandas as pd
import torch
from tqdm import tqdm

import audeer
import audiofile

from nkululeko.utils.files import sample_cache_name

try:
    import whisper
except ImportError:
    whisper = None


class Transcriber:
    def __init__(self, model_name="turbo", device=None, language="en", util=None):
        if whisper is None:
            raise ImportError(
                "The 'whisper' package is not installed or could not be loaded. "
                "Install it with: pip install openai-whisper\n"
                "Note: whisper requires numba, which requires NumPy <= 2.3."
            )
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = str(device)
        self.model = whisper.load_model(model_name, device=self.device)
        self.model_name = model_name
        self.language = language
        self.util = util

    def transcribe_file(self, audio_path):
        """Transcribe the audio file at the given path.

        :param audio_path: Path to the audio file to transcribe.
        :return: Transcription text.
        """
        # Disable fp16 on CPU to avoid runtime errors
        kwargs = {
            "language": self.language,
            "without_timestamps": True,
        }
        if "cpu" in self.device.lower():
            kwargs["fp16"] = False
        result = self.model.transcribe(audio_path, **kwargs)
        result = result["text"].strip()
        return result

    def transcribe_array(self, signal, sampling_rate):
        """Transcribe the audio file at the given path.

        :param audio_path: Path to the audio file to transcribe.
        :return: Transcription text.
        """
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "signal.wav")
            audiofile.write(path, signal, sampling_rate, format="wav")
            return self.transcribe_file(path)

    def transcribe_index(self, index: pd.Index) -> pd.DataFrame:
        """Transcribe the audio files in the given index.

        :param index: Index containing tuples of (file, start, end).
        :return: DataFrame with transcriptions indexed by the original index.
        :rtype: pd.DataFrame
        """
        transcriptions = []
        transcriber_cache = audeer.mkdir(
            audeer.path(self.util.get_path("cache"), "transcriptions")
        )
        for file, start, end in tqdm(index.to_list()):
            cache_name = sample_cache_name(
                file, start, end, self.model_name, self.language
            )
            cache_path = audeer.path(transcriber_cache, cache_name + ".json")
            if os.path.isfile(cache_path):
                transcription = self.util.read_json(cache_path)["transcription"]
            else:
                dur = end.total_seconds() - start.total_seconds()
                y, sr = audiofile.read(file, offset=start, duration=dur)
                transcription = self.transcribe_array(y, sr)
                self.util.save_json(
                    cache_path,
                    {
                        "transcription": transcription,
                        "file": file,
                        "start": start.total_seconds(),
                        "end": end.total_seconds(),
                    },
                )
            transcriptions.append(transcription)

        df = pd.DataFrame({"text": transcriptions}, index=index)
        return df
