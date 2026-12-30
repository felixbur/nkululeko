"""Fit the detected speech to the samples, and cut long segments."""

import pandas as pd


def split_segment(start, end, min_length, max_length):
    """Cut a segment into consecutive parts, without losing any of it.

    Args:
        start: start of the segment in seconds.
        end: end of the segment in seconds.
        min_length: if the rest after a cut is shorter than this, it is added
            to the part before.
        max_length: segments that are longer than this are cut.

    Returns:
        A list of (start, end). Segments that are not longer than max_length
        are returned as they are, even if they are shorter than min_length.
    """
    parts = []
    while end - start > max_length and end - (start + max_length) >= min_length:
        parts.append((start, start + max_length))
        start += max_length
    parts.append((start, end))
    return parts


def speech_in_sample(start, end, sample, min_length=0, max_length=None):
    """Return the parts of detected speech that are inside of a sample.

    The speech is detected in the whole file, but a sample can be only a part of it.

    Args:
        start: start of the speech in seconds.
        end: end of the speech in seconds.
        sample: index entry (file, start, end) of the sample.
        min_length: see split_segment().
        max_length: see split_segment(), None or False to not cut.

    Returns:
        A list of (start, end), empty if the speech is outside of the sample.
    """
    _, sample_start, sample_end = (*sample, None, None)[:3]
    if not pd.isna(sample_start):
        start = max(start, sample_start.total_seconds())
    if not pd.isna(sample_end):
        end = min(end, sample_end.total_seconds())
    if end <= start:
        return []
    if not max_length:
        return [(start, end)]
    return split_segment(start, end, min_length, max_length)
