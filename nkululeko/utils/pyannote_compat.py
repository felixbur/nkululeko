"""Differences between the versions 3 and 4 of pyannote.audio."""

import inspect


def load_pipeline(pipeline_class, name, hf_token):
    """Load a pretrained pipeline with a huggingface token."""
    parameters = inspect.signature(pipeline_class.from_pretrained).parameters
    argument = "use_auth_token" if "use_auth_token" in parameters else "token"
    return pipeline_class.from_pretrained(name, **{argument: hf_token})


def speaker_turns(result):
    """Return a list of (start, end, speaker) from the result of a diarization pipeline."""
    if not hasattr(result, "itertracks"):
        # version 4 returns an object with several annotations
        result = result.speaker_diarization
    return [
        (turn.start, turn.end, speaker)
        for turn, _, speaker in result.itertracks(yield_label=True)
    ]
