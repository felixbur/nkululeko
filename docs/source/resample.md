# nkululeko.resample

The `nkululeko.resample` module checks and normalizes sampling rates across audio files, ensuring feature extractors operate consistently.

## Why Resample?
* Different sampling rates can skew spectral features.
* Some extractors expect uniform sampling frequency.

## Invocation
```bash
python -m nkululeko.resample --config examples/exp_emodb_os_svm.ini
```

## Behavior
* Scans dataset paths from `[DATA]`.
* Reports any deviations and optionally writes resampled copies.

## INI Options
```ini
[DATA]
databases = ['train']
train = ./train.csv
train.type = csv
train.absolute_path = False
[RESAMPLE]
# True: overwrite the original files, False: write copies
replace = False
```

All files are resampled to 16 kHz. Without a `target` in the `[DATA]` section,
no split is needed to resample all files. Set `sample_selection` in the `[EXP]`
section to resample only a part of the data (*train*, *test* or *dev*).

## Outputs
Log report of sampling rates; optionally new audio files in structured folders if fixing.

## Tips
* Prefer fixing before large feature extraction runs.
* Keep an original backup to avoid irreversible transformations.

## Related
`segment.md` (VAD / segmentation), `experiment.md` (pipeline integration).
