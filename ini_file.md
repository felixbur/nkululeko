# Overview of options for the nkululeko framework

* To be specified in a .ini file, [config parser syntax](https://zetcode.com/python/configparser/)
* Kind of all (well, most) values have defaults
* For a machine-generated cross-check of every default value actually used in the
  code (including candidate inconsistencies across call sites), see
  [config_defaults_reference.md](config_defaults_reference.md).

## Contents

- [Overview of options for the nkululeko framework](#overview-of-options-for-the-nkululeko-framework)
  - [Contents](#contents)
  - [Sections](#sections)
    - [EXP](#exp)
    - [DATA](#data)
    - [AUGMENT](#augment)
    - [SEGMENT](#segment)
    - [FEATS](#feats)
    - [MODEL](#model)
    - [FINETUNE](#finetune)
    - [AASIST](#aasist)
    - [RNN](#rnn)
    - [EXPL](#expl)
    - [PREDICT](#predict)
    - [EXPORT](#export)
    - [CROSSDB](#crossdb)
    - [PLOT](#plot)
    - [RESAMPLE](#resample)
    - [REPORT](#report)
    - [OPTIM](#optim)
    - [FLAGS](#flags)

## Sections

### EXP

General experiment settings: paths, naming, run count, and output options.

* **root**: experiment root folder
  * root = ./results/
* **type**: the kind of experiment
  * type = classification
  * possible values:
    * **classification**: supervised learning experiment with a restricted set of categories (e.g., emotion categories).
    * **regression**: supervised learning experiment with continuous values (e.g., speaker age in years).
* **store**: (relative to *root*) folder for caches
  * store = ./store/
* **name**: a name for debugging output
  * name = emodb_exp
* **res_name**: optional override for the auto-constructed experiment name used in result/plot/checkpoint filenames (which is otherwise built from the databases, target, and model description, and can get very long for a project with many databases or feature sets); see [examples/exp_emodb_res_name.ini](https://github.com/felixbur/nkululeko/blob/main/examples/exp_emodb_res_name.ini)
  * res_name = my_exp_result
* **fig_dir**: (relative to *root*) folder for plots
  * fig_dir = ./images/
* **res_dir**: (relative to *root*) folder for result output
  * res_dir = ./results/
* **models_dir**: (relative to *root*) folder to save models
  * models_dir = ./models/
* **runs**: number of runs (e.g., to average over random initializations)
  * runs = 1
* **epochs**: number of epochs for ANN training
  * epochs = 1
* **save**: save the experiment as a pickle file to be restored again later (True or False)
  * save = False
  * this also acts as the default for `[MODEL] save`; see there for the single best checkpoint that is kept even when *False*
* **save_test**: save the test predictions as a new database in CSV format (default is False)
  * save_test = ./my_saved_test_predictions.csv
* **databases**: name of databases to compare for the *multidb* module
  * databases = ['emodb', 'timit']
* **use_splits**: can be used for multidb module to use the orginal split sets when train or test database. Else the whole database is used.
  * use_splits = True
* **reuse_train**: for the *multidb* module only. By default, multidb retrains a fresh model for every (train, test) pair in the matrix, even the ones that share the same training database. Set to True to train each database only once and reuse that saved model for every other database it's tested against, instead of retraining. Not compatible with `train_extra` or an `[AUGMENT]` section.
  * reuse_train = False
* **lodo**: for the *multidb* module only. Leave-one-dataset-out mode: instead of the default N x N pairwise matrix, rotate which database in `databases` is held out as the fold's test set, training on every other database in the list pooled together. Produces one result per fold (in `results_lodo.txt` and a `lodo.png` bar chart), not a matrix. `databases` needs at least 2 entries. Not compatible with `reuse_train`, `train_extra`, or `use_splits`.
  * lodo = False
* **lodo_dev**: optional, only used with `lodo = True`. Name of a database to exclude from the fold rotation and use as a fixed, genuine dev split (`split_strategy = dev`) in every fold, for real early-stopping instead of scoring epochs against the fold's own test set. Forces `traindevtest = True` when set. Must not also appear in `databases`.
  * lodo_dev = for2sec
* **lodo_runs**: optional, only used with `lodo = True`. Number of times to repeat each fold (must be an integer >= 1), forcing `EXP.runs = 1` per repeat, then reporting each fold's mean +/- std across those repeats. Set this instead of `EXP.runs` for honest multi-seed averaging in LODO mode: with `EXP.runs > 1`, nkululeko returns only the single best-of-N-runs result per fold (picked by dev performance), not their mean, which would fold multiple random seeds into one slightly-oracle-ish number. If `MODEL.random_seed` is set, every repeat would otherwise be bit-for-bit identical, so `lodo_runs` is forced back down to 1 (with a warning), the same guard `EXP.runs` gets.
  * lodo_runs = 1
* **traindevtest**: set to true if you want to specify an extra dev set, that will be used for early stopping (patience) in neural net experiments.
  * traindevtest = False
* **sample_selection**: select the samples to process (e.g. for augmentation, re-sampling, etc.): either *train*, *test*, or *all*. `nkululeko.resample` additionally accepts *dev*, and includes the dev split in *all*, when `traindevtest = True` gave a separate dev set.
  * sample_selection = all
* **export_onnx** = export the best trained model in [ONNX format](https://github.com/onnx/onnx): *True* to store it in the model directory, or the path of the file to write. Works for scikit-learn and XGBoost models, *mlp* and *mlp_reg*, and needs `pip install nkululeko[onnx]` and `MODEL.save = True`. This is the bare model, which expects features that are already scaled; to get the scaling, feature names and labels as well, use an [ONNX bundle](docs/source/bundle.md#onnx-bundles).
  * export_onnx = False


### DATA

Database loading, label mapping, and train/test split configuration.

* **type**: just a flag now to mark continuous data, so it can be binned to categorical data (using *bins* and *labels*)
  * type = continuous
* **databases**: list of databases to be used in the experiment
  * databases = ['emodb', 'timit']
* **tests**: Datasets to be used as test data for the stored best model.
  The databases listed here do **not** have to appear in the `databases`
  field.  When `nkululeko.train` is run with this option set **and** a
  saved experiment file already exists on disk, training is skipped
  entirely: the module loads the stored best model, evaluates it on the
  listed test databases, and writes a confusion matrix, a per-class text
  report, and a predictions CSV (with all original test columns plus a
  `predicted` column) to the results directory.  On the very first run
  (no saved file yet) the module trains normally and saves the experiment.
  See [test_new_database.md](test_new_database.md) for a step-by-step guide.
  * tests = ['emovo']
  * tests = ['ravdess', 'cremad']   ; multiple databases are concatenated
* **root_folders**: specify an additional configuration specifically for all entries starting with a dataset name, acting as global defaults.
  * root_folders = data_roots.ini
* **db_name**: path with audformatted repository for each database listed in 'databases*. If this path is not absolute, it will be treated relative to the experiment folder.
  * emodb = /home/data/audformat/emodb/
* **db_name.type**: type of storage, e.g., audformat database or 'csv' (needs header: file, speaker, task)
  * emodb.type = audformat
* **db_name.absolute_path**: only for 'csv' databases: are the audio file paths relative or absolute? If not absolute, they will be treated relative to the database parent folder. NOT the experiment root folder.
  * my_data.absolute_path = True
* **db_name.audio_path**: only for 'csv' databases: are the audio files in a special common folder?
  * my_data.audio_path = wav_files/
* **db_name.mapping**: mapping python dictionary to map between categories for cross-database experiments (format: {'target_emo':'source_emo'})
  * emodb.mapping = {'anger':'angry', 'happiness':'happy', 'sadness':'sad', 'neutral':'neutral'}
  * can also be used for general mapping
  * emodb.mapping = {'gender':{'male':0, 'female':1}, 'emotion':{'anger':'stress', 'neutral':'no stress'}}
* **db_name.columns**: names of the columns to load from the data (only for audformat databases) 
  * my_data.columns = ["age", "gender", "speaker", "diagnosis"]
* **db_name.label**: name of the target variable for this database (if different from DATA.target) 
  * my_data.label = "expression"
* **db_name.colnames**: mapping to rename columns to standard names
  * my_data.colnames = {'speaker':'Participant ID', 'sex':'gender', 'Age': 'age'}
* **db_name.split_strategy**: How to identify sets for train/development data splits within one database
  * emodb.split_strategy = reuse
  * Possible values:
    * **database**: default (*task*.train, *task*.dev and *task*.test)
    * **specified**: specify the tables (an opportunity to assign multiple or no tables to train or dev set)
      * emodb.train_tables = ['emotion.categories.train.gold_standard']
      * emodb.dev_tables = ['emotion.categories.dev.gold_standard']
      * emodb.test_tables = ['emotion.categories.test.gold_standard']
    * **speaker_split**: split samples randomly but speaker disjunct, given a percentage of speakers for the test (and dev) set.
      * emodb.test_size = 50 (default:20)
      * emodb.dev_size = 20 # for train-dev-test experiments
    * **list of test speakers**: you can simply provide a list of test ids
      * emodb.split_strategy = [12, 14, 15, 16]
    * **speakers_stated**: explicitly state the speaker names for all splits (test and dev are required)
      * emodb.test = [14, 8]
      * emodb.dev = [12, 15]
      * emodb.train = [3, 9, 10, 11, 13, 16]
    * **random**: split samples randomly (but NOT speaker disjunct, e.g., no speaker info given or each sample a speaker), given a percentage of samples for the test set.
      * emodb.tests_size = 50 (default:20)
    * **column**: split by the values of an arbitrary column (e.g. recording location), instead of by speaker or a random percentage. Runnable example: [examples/exp_emodb_split_column.ini](examples/exp_emodb_split_column.ini)
      * **the split column must be listed in DATA.*db_name*.columns (see below), or it isn't loaded and split_strategy=column fails with "split_column '...' not found in the data"** -- this applies even to columns that feel "standard", like gender
        * emodb.columns = ["age", "gender"]
      * emodb.split_column = gender
      * emodb.train_vals = ['male']
      * emodb.test_vals = ['female']
      * emodb.dev_vals = ['...']  # only used for train/dev/test experiments
      * train_vals/test_vals/dev_vals can also be spelled train_values/test_values/dev_values
      * the train/test/dev value lists must be pairwise disjoint (the same value can't be assigned to two splits); rows whose value is in none of the configured lists are excluded from every split
    * **reuse**: reuse the splits after a *speaker_split* run to save time with feature extraction.
    * **train**: use the entire database for training
    * **test**: use the entire database for evaluation / testing
    * **dev**: use the entire database for evaluation / development
    * **balanced**: [stratify the data splits](https://blog.syntheticspeech.de/2023/11/07/nkululeko-automatically-stratify-your-split-sets/)
      * balance = {'emotion':2, 'age':1, 'gender':1}
      * age_bins = 2
* **db_name.target_tables**: tables that contain the target / speaker / sex labels
  * emodb.target_tables = ['emotion']
* **target_tables_append**: set this to True if the multiple tables should be combined row-wise, else they are combined column-wise
  * target_tables_append = False
* **db_name.files_tables**: tables that contain the audio file names
  * emodb.files_tables = ['files']
* **db_name.test_tables**: tables that should be used for testing
  * emodb.test_tables = ['emotion.categories.test.gold_standard']
* **db_name.train_tables**: tables that should be used for training
  * emodb.train_tables = ['emotion.categories.train.gold_standard']
* **db_name.as_test**: use only the test split (for automatic experiments)
  * emodb.as_test = False
* **db_name.as_train**: use only the train split (for automatic experiments)
  * emodb.as_train = False
* **db_name.limit_samples**: maximum number of random N samples per table (for testing with very large data mainly)
  * emodb.limit_samples = 20
* **db_name.required**: force a data set to have a specific feature (for example, filter all sets that have gender labeled in a database where this is not the case for all samples, e.g. MozillaCommonVoice)
  * emodb.required = gender
* **db_name.limit_samples_per_speaker**: maximum number of samples per speaker (for leveling data where the same speakers have a large number of samples)
  * emodb.limit_samples_per_speaker = 20
* **db_name.min_duration_of_sample**: limit the samples to a minimum length (in seconds)
  * emodb.min_duration_of_sample = 0.0
* **db_name.max_duration_of_sample**: limit the samples to a maximum length (in seconds)
  * emodb.max_duration_of_sample = 0.0
* **db_name.rename_speakers**: add the database name to the speaker names, e.g., because several databases use the same names
  * emodb.rename_speakers = False
* **db_name.filter**: don't use all the data but only selected values from columns: [col, val]*
  * emodb.filter = {'gender': ['female', 'diverse']}
* **db_name.scale**: [scale (standard normalize) the target variable](http://blog.syntheticspeech.de/2024/03/13/nkululeko-how-to-tweak-the-target-variable-for-database-comparison/) (if numeric)
  * my_data.scale = True
* **db_name.reverse**: reverse the target variable (if numeric). I.e. f(x) = abs(x-max)
* **db_name.reverse.max**: max value to be used in the formula above. If omitted, the distribution will start with 0.
* **target**: the task name, e.g. *age* or *emotion*
  * target = emotion
  * A list trains on [several targets](#several-targets) at once:
    * target = ['emotion', 'gender']
* **labels**: for classification experiments: the names of the categories (is also used for regression when binning the values)
  * labels = ['anger', 'boredom', 'disgust', 'fear', 'happiness', 'neutral', 'sadness']
  * With [several targets](#several-targets), a dictionary has the labels of each: labels = {'emotion': ['anger', 'happiness'], 'gender': ['female', 'male']}
  * For binary classification, the order matters: the first label is treated as the negative class and the second as the positive class for sensitivity/specificity and EER reporting (see [MODEL.measure](#model)), regardless of alphabetical/encoder order.
    * labels = ["neutral", "anger"]  # "neutral" = negative, "anger" = positive
* **bins**: array of integers to be used for binning continuous data
  * bins  = [-100, 40, 50, 60, 70, 100]
* **no_reuse**: if False (default), reuse cached tables, and -- once a
  train/dev/test split has been computed (after any filters have been
  applied) -- reuse that exact split verbatim on later runs of the same
  experiment, regardless of any filters in place at the time. Set to True
  to always start completely fresh instead. Also controls whether the
  *silero-denoise* augmentation method (see [AUGMENT](#augment)) reuses
  files it already denoised in a previous run, instead of redoing that
  (slow) work. For a CSV-backed database (`DATA.<name>.type = csv`), a
  cached split is also automatically rebuilt -- regardless of this setting
  -- if the source CSV file's modification time is newer than the cache,
  e.g. after adding a column to it.
  * no_reuse = False
* **min_dur_test**: specify a minimum duration for test samples (in seconds)
  * min_dur_test = 3.5
* **target_divide_by**: divide the target values by some factor, e.g., to make age smaller and encode years from .0 to 1
  * target_divide_by = 100
* **limit_samples**: maximum number of random N samples per sample selection
  * limit_samples = 20
* **limit_samples_per_speaker**: maximum number of samples per speaker per sample selection
  * limit_samples_per_speaker = 20
* **min_duration_of_sample**: limit the samples to a minimum length (in seconds) per sample selection
  * min_duration_of_sample = 0.0
* **max_duration_of_sample**: limit the samples to a maximum length (in seconds) per sample selection
  * max_duration_of_sample = 0.0
* **check_size**: check the filesize of all samples in train and test splits in bytes
  * check_size = 1000
* **check_vad**: check if the files contain speech, using [silero VAD](https://github.com/snakers4/silero-vad)
  * check_vad = True
* **filter.sample_selection**: restrict the filters to either [train, test, all]
  * filter.sample_selection=all

#### Several targets

With a list as *target* (`targets` works as well), one experiment learns several targets. The first one is the main target; the others are there to help the model learn it. Runnable example: [examples/exp_emodb_mlp_multi_target.ini](https://github.com/felixbur/nkululeko/blob/main/examples/exp_emodb_mlp_multi_target.ini)

```ini
[DATA]
target = ['emotion', 'gender']
```

* What is trained depends on `MODEL.type`:
  * **mlp**, **mlp_reg**: one network (multitask learning). The hidden layers are shared, and each target has its own output layer and loss. The training loss is the sum of these losses, see [MODEL.target_weights](#model).
  * **svm**, **svr**, **xgb**, **xgr**, **bayes**, **gmm**, **knn**, **knn_reg**, **lin_reg**, **tree**, **tree_reg**: one independent model per target. The results are the same as those of separate runs on the same data, so the other targets can't improve the main one.
  * Other model types are not supported.
* All targets are of the same kind, set by `EXP.type`: either all are categories, or (`type = regression`) all are numbers.
* The overall result, which also selects the best epoch and run, is the score of the first target, so it can be compared with that of a run with only this target. Each target gets its own confusion matrix and result files, with the target name in the file name.
* Samples without a label for the first target are dropped. If only the label of another target is missing, the sample is still used for the remaining targets. The same goes for labels that don't occur in the training data: *speaker* can be a target with speaker-disjoint splits, it is then trained on but not evaluated.
* *labels* selects the categories of the first target, as usual. A dictionary selects them for several targets (all are used for a target that is not in it):
  * labels = {'emotion': ['anger', 'happiness'], 'speaker': [3, 8, 10]}
  * For the first target, samples with other labels are dropped. For another target, they are kept, but not used to train that target. To drop samples by the value of any column, use *db_name.filter*.
* *bins* applies to the first target; the bins for the other targets' confusion matrices are derived from their values.
* *db_name.mapping* with one dictionary per column changes the labels of any target; *db_name.label* applies to the first one.
* Whether another target helps depends on the data, so compare with a run that has only the first one. Weights below 1 for the others ([MODEL.target_weights](#model)) are a good start.
* Not supported together with several targets yet (you get an error): *tests*, *label_data*, *target_divide_by*, *type = continuous*, *db_name.scale* and *db_name.reverse*, `EXP.save_test`, `EXP.export_onnx`, `EXP.balancing`, `MODEL.logo`, `MODEL.k_fold_cross`, `PLOT.combine_per_speaker`, `PLOT.anim_progression`, and `FEATS.balancing` for *mlp*.
* *predict* (with `--type model`) and *infer* write the columns of each target with its name in front, e.g. *emotion_anger*, *emotion_predicted* and *gender_predicted*. *bundle* puts the models of all targets in one bundle; with several targets this includes *mlp* and *mlp_reg*.
* Of the other modules, *explore*, *augment*, *segment*, *resample* and *export* go on with the first target (with a warning); the rest, like *test*, *flags* or *optim*, stop with an error.

### AUGMENT

Data augmentation options to artificially expand the training set.

* **augment**: select the methods to augment: either *traditional* or *random_splice*
  * augment = ['traditional', 'auglib', 'random_splice']
  * choices are:
    * *traditional*: uses the [audiomentations package](https://github.com/iver56/audiomentations)
    * *auglib*: uses [audEERING's auglib package](https://audeering.github.io/auglib/)
    * *silero-denoise*: denoises/enhances speech with [Silero's denoise model](https://github.com/snakers4/silero-models) (requires internet access on first use to download the model via `torch.hub`)
    * *rawboost*: adds [RawBoost](https://arxiv.org/abs/2111.04433) noise (Tak et al., ICASSP 2022) to each file: random convolutive and/or impulsive and/or colored background noise on the raw waveform, meant to make anti-spoofing / deepfake detectors robust to unseen recording and transmission conditions. It only writes noisy copies of the audio files, so the result can train any model. Settings: the `rawboost_*` keys below
    * *random_splice*: randomly re-orders short splices (obfuscates the words)
* **p_reverse**: for random_splice: probability of some samples to be in reverse order (default: 0.3)
* **top_db**: for random_splice: top db level for silence to be recognized (default: 12)
* **result**: file name to store the augmented data (can then be added to training)
  * result = augmented.csv
* **augmentations**: select the augmentation methods for the audiomentation module. Default provided.
  * augmentations = Compose([AddGaussianNoise(min_amplitude=0.001, max_amplitude=0.05),Shift(p=0.5),BandPassFilter(min_center_freq=100.0, max_center_freq=6000),])
  * only [audiomentations](https://github.com/iver56/audiomentations) transforms with plain values as arguments are allowed, no other Python code
* **transformations**: select the augmentation methods for the auglib package. Defaults to ["room", "music", "noise", "babble", "crop", "cough"]. Each transform's external assets (a room-impulse-response set, music/speech clips, cough samples) are only downloaded the first time that specific transform is selected -- e.g. `transformations = ['noise', 'babble', 'room']` never touches the music assets.
  * transformations = ['music', 'room', 'cough']
  * possible values:
    * **noise**: pink noise
    * **babble**: babble noise (mixes in multiple overlapping background speakers)
    * **room**: convolves with a room impulse response (reverberation)
    * **music**: mixes in background music
    * **cough**: appends a cough/sneeze sound
    * **crop**: trims to a fixed duration (see `crop_dur`)
* **bypass_prob**: probability that a given transform is skipped for any one sample, applied independently per transform (default: 0.3)
  * bypass_prob = 0.3
* **crop_dur**: duration in seconds to crop to when `crop` is selected (default: 1.0)
  * crop_dur = 1.0
* **silero_model**: which Silero denoise model variant to use (only relevant for *silero-denoise*)
  * silero_model = small_slow
  * choices are, in order of best to worst output quality (per Silero's own
    docs): *small_slow* (default), *large_fast*, *small_fast*
* **rawboost_algo**: which noises *rawboost* adds (also used by `[AASIST] rawboost`, see [AASIST](#aasist))
  * rawboost_algo = 4
  * default: 5 (the default of the authors' training script). Possible values: 1 linear and non-linear convolutive noise (a bank of random notch filters applied to the signal and its powers), 2 impulsive signal-dependent noise (a random share of the samples gets a random gain), 3 stationary signal-independent noise (colored Gaussian noise at a random signal-to-noise ratio), 4 = 1, 2 and 3 in series, 5 = 1 and 2, 6 = 1 and 3, 7 = 2 and 3, 8 = 1 and 2 in parallel
* **rawboost_n_f**, **rawboost_n_bands**, **rawboost_min_f**, **rawboost_max_f**, **rawboost_min_bw**, **rawboost_max_bw**, **rawboost_min_coeff**, **rawboost_max_coeff**, **rawboost_min_g**, **rawboost_max_g**, **rawboost_min_bias_lin_nonlin**, **rawboost_max_bias_lin_nonlin**, **rawboost_p**, **rawboost_g_sd**, **rawboost_snr_min**, **rawboost_snr_max**: the numbers of the noise generators (the defaults are those of the authors' training script: 5, 5, 20, 8000, 100, 1000, 10, 100, 0, 0, 5, 20, 10, 2, 10, 40): harmonics and filters of the convolutive noise, centre frequency (Hz), bandwidth (Hz) and number of taps of the notch filters, their gain (dB) and the gain bias of the non-linear terms, the highest percentage of samples changed by the impulsive noise and its gain, and the signal-to-noise ratio range (dB) of the stationary noise. Notches above half the sampling rate are moved below it, so the defaults also suit 8 kHz audio
  * The files are written under `store/rawboost/` in a folder named after the settings, so changing a setting does not reuse files made with other ones. Every channel of a multi-channel file gets its own noise. A fixed copy has one noise realization per file; for AASIST, `[AASIST] rawboost = True` draws new noise every epoch instead

The augmented table (`result`) can be added to the training data as an extra database in `[DATA]`, or `aug_train` does that for you (it adds the database `aug_rawboost`). Note that such a database counts as a domain of its own in `source_db` (for DANN and for domain-balanced sampling, see [MODEL](#model)); to keep a copy with its original, use another column for the domains (`domain_balanced_column`, `dann_columns`).

### SEGMENT

Audio segmentation settings for splitting recordings into smaller chunks (e.g., by silence or fixed duration).

* **result**: name of the segmented data table as a result. Additionally, a segment file with the gaps will be generated: *segmented_silence.csv*. 
  * result = segmented.csv
* **method**: select the model
  * method = [silero](https://github.com/snakers4/silero-vad)
* **min_length**: the minimum length of the rest after a segment was cut at *max_length* (in seconds). A shorter rest is added to the part before, which can then be longer than *max_length*. Short segments that were not cut are kept.
  * min_length = 2
* **max_length**: the maximum length of segments; longer ones are cut here.  (in seconds)
  * max_length = 10 # if not set, original segmentation is used
* **output_audio**: export actual audio files for each detected segment (default: False)
  * output_audio = True
* **audio_format**: output audio format when *output_audio* is True (default: wav)
  * audio_format = wav  # supported values: wav, flac, mp3
* **audio_dir**: output directory for audio segments, relative to the experiment data directory (`{root}/{name}`, default: segments)
  * audio_dir = segments
* **sampling_rate**: resample exported audio segments to this rate in Hz; omit to preserve the original sample rate
  * sampling_rate = 16000
* **include_silence_borders**: for the result file that represent the gaps between speech: include the borders, i.e. the silence before the first and after the last speech segment of each file? Files without any speech are not listed.
  * include_silence_borders = False

### FEATS

Feature extraction settings. Multiple feature types can be combined by listing them together; they are concatenated column-wise.

* **type**: a comma-separated list of types of features; they will be column-wise concatenated
  * type = ['os']
  * possible values:
    * **import**: [already computed features](http://blog.syntheticspeech.de/2022/10/18/how-to-import-features-from-outside-the-nkululeko-software/)
      * **import_file** = pathes to files with features in CSV format
        * import_file = ['path1/file1.csv', 'path2/file1.csv2']  
        * a file with a `frame` column holds frame sequences (columns `file`, `start`, `end`, `frame`, all times in seconds, `frame` relative to the segment start), see [Sequence data](sequence_data.md)
      * **import_files_append** = set this to False if you want the files to be concatenated column-wise, else it's done row-wise
        * import_files_append = True  
    * **mld**: [mid-level-descriptors](http://www.essv.de/paper.php?id=447)
      * **mld.model** = *path to the mld sources folder*
      * **mld.df** = *MLD class to use for feature extraction* (default: `Mld`)
        * accepted values: `Mld`, `MldSust`, `MldStruct`
        * example: `mld.df = MldSust`
      * **min_syls** = *minimum number of syllables*
    * **os**: [open smile features](https://audeering.github.io/opensmile-python/)
      * **set** = eGeMAPSv02 *(features set)*
      * **level** = functionals *(or frame: low-level descriptors per frame, see* [level](#feats)*)*
      * **os.features**: list of selected opensmile features (disregard others), takes precedence over [features](#feats)
    * **praat**: Praat selected features thanks to [David R. Feinberg scripts](https://github.com/drfeinberg/PraatScripts)
      * **praat.features**: list of selected Praat features (disregard others), takes precedence over [features](#feats)
      * **praat.corpus_features** = False *(also use `JitterPCA`, `ShimmerPCA` and `pF`)*
        * these features depend on the other files that are processed together, so they are not comparable between training and test data, and they are always 0 in `predict`
        * they are also used if they are listed in `features` or `praat.features`, or if a loaded model was trained with them; with a model that was trained without them, the option is ignored
    * **voicesauce**: VoiceSauce-style voice-quality measures (H1, H2, H4, A1, A2, A3, and the spectral-tilt differences H1H2, H1A1, H1A2, H1A3, H2H4, plus CPP), computed via parselmouth/Praat rather than wrapping the (abandoned, incomplete) [opensauce-python](https://github.com/voicesauce/opensauce-python) tool -- see `nkululeko/feat_extract/feats_voicesauce_core.py` for details and caveats
    * **spectra**: Melspecs for convolutional networks
      * **fft_win_dur** = 25 *(msec analysis frame/window length)*
      * **fft_hop_dur** = 10 *(msec hop duration)*
      * **fft_nbands** = 64 *(number of frequency bands)*
    * **ast**: [audio spectrogram transformer](https://arxiv.org/abs/2104.01778) features from MIT
    <!-- * **trill**: [TRILL embeddings](https://ai.googleblog.com/2020/06/improving-speech-representations-and.html) from Google
      * **trill.model** = *path to the TRILL model folder, optional* -->
    * **wav2vec variants**: [wav2vec2 embeddings](https://huggingface.co/facebook/wav2vec2-large-robust-ft-swbd-300h) from facebook
      * "wav2vec2-large-robust-ft-swbd-300h"
      * **wav2vec2.model** = *path to the wav2vec2 model folder*
      * **wav2vec2.layer** = *which last hidden layer to use*
    * **bert variants**: [Bert embeddings](https://huggingface.co/transformers/v3.0.2/model_doc/bert.html#bertmodel)
      * **bert.model** = path to the bert model folder (without the google-bert/)
      * **bert.layer** = which last hidden layer to use
      * **bert.text_column** = which column to use for text analysis
        * *bert.text_column = text*
    * **Hubert variants**: [facebook Hubert models](https://ai.meta.com/blog/hubert-self-supervised-representation-learning-for-speech-recognition-generation-and-compression/)
      * "hubert-base-ls960", "hubert-large-ll60k", "hubert-large-ls960-ft", hubert-xlarge-ll60k, "hubert-xlarge-ls960-ft"
    * **WavLM**:
      * "wavlm-base", "wavlm-base-plus", "wavlm-large"
    * **emotion2vec variants**: [emotion2vec embeddings](https://github.com/ddlBoJack/emotion2vec) (FunASR, `pip install funasr`)
      * "emotion2vec", "emotion2vec-base", "emotion2vec-seed", "emotion2vec-large"
      * **emotion2vec.model** = *HuggingFace model path, overrides the default mapping for the chosen variant*
    * **emotion2vec_emotion variants**: the same emotion2vec `_plus_*` checkpoints' own emotion classification output (one score column per class: angry/happy/neutral/...), rather than the raw embedding -- backs `nkululeko.predict --model emotion`
      * "emotion2vec_emotion", "emotion2vec_emotion-base", "emotion2vec_emotion-seed", "emotion2vec_emotion-large"
      * **emotion2vec.model** = *HuggingFace model path, overrides the default mapping for the chosen variant (shared with the plain emotion2vec option above)*
    * **Whisper**: [whisper models](https://huggingface.co/models?other=whisper)
      * "whisper-base", "whisper-large", "whisper-medium", "whisper-tiny"
    * **audmodel**: generic [audmodel format model](https://audeering.github.io/audmodel/index.html) import
      * **audmodel.id** = audmodel id 
      * **audmodel.embeddings_name** = hidden_states, or a list of output names to extract several heads in one pass, e.g. `['arousal', 'valence', 'emotion.acoustic']` (ONNX models only; concatenated and prefixed per head, e.g. `emotion.acoustic_angry`, while a single-dimension head like `valence` keeps just its own name)
    * **audwav2vec2**: [audEERING emotion model embeddings](https://arxiv.org/abs/2203.07378), wav2vec2.0 model finetuned on [MSPPodcast](https://www.lab-msp.com/MSP/MSP-Podcast.html) emotions, embeddings
      * **aud.model** = ./audmodel/ (*path to the audEERING model folder*)
    * **auddim**: [audEERING emotion model dimensions](https://arxiv.org/abs/2203.07378), wav2vec2.0 model finetuned on [MSPPodcast](https://ecs.utdallas.edu/research/researchlabs/msp-lab/MSP-Podcast.html) arousal, dominance, valence
    * **agender**: [audEERING age and gender model embeddings](https://arxiv.org/abs/2306.16962), wav2vec2.0 model finetuned on [several age databases](https://github.com/audeering/w2v2-age-gender-how-to), embeddings
      * **agender.model** = ./agender/ (*path to the audEERING model folder*)
    * **agender_agender**: [audEERING age and gender model age and gender predictions](https://arxiv.org/abs/2306.16962), wav2vec2.0 model finetuned on [several age and gendeer databases](https://github.com/audeering/w2v2-age-gender-how-to): age, female, male, child
    * **clap**: [Laion's Clap embedding](https://github.com/LAION-AI/CLAP)
    * **xbow**: [open crossbow](https://github.com/openXBOW) features codebook computed from open smile features
      * **xbow.model** = *path to xbow root folder (containing xbow.jar)*
      * **size** = 500 *(codebook size, rule of thumb: should grow with datasize)*
      * **assignments** = 10 *(number of words in the bag representation where the counter is increased for each input LLD, rule of thumb: should grow/shrink with codebook size)*
    * **snr**: estimated SNR (signal-to-noise ratio)
    * **mos**: estimated [MOS](https://arxiv.org/pdf/2304.01448.pdf) (mean opinion score)
    * **pesq**: estimated [PESQ](https://arxiv.org/pdf/2304.01448.pdf) (Perceptual Evaluation of Speech Quality)
    * **sdr**: estimated [SDR](https://arxiv.org/pdf/2304.01448.pdf) (Perceptual Evaluation of Speech Quality)
    * **spkrec**: speaker-id: [speechbrain embeddings](https://huggingface.co/speechbrain/spkrec-xvect-voxceleb)
    * **stoi**: estimated [STOI](https://arxiv.org/pdf/2304.01448.pdf) (Perceptual Evaluation of Speech Quality)
    * **squim**: [TorchAudio SQUIM](https://pytorch.org/audio/stable/tutorials/squim_tutorial.html) (Speech Quality and Intelligibility Measures)
    * **trill**: [Google Research TRILL features](https://ai.googleblog.com/2020/06/improving-speech-representations-and.html)
    * **wav2vec2**: [Facebook's wav2vec2 models](https://huggingface.co/docs/transformers/model_doc/wav2vec2)
    * **whisper**: [OpenAI's Whisper ASR model](https://openai.com/research/whisper)
    * **xbow**: [openXBOW processed opensmile features](https://github.com/openXBOW/openXBOW)
    * **audmodel**: [audEERING's models](https://github.com/audeering/audmodel)
* **balancing**: [balance the data with respect to class distribution](https://imbalanced-learn.org/stable/)
  * balancing = smote
  * possible values:
    * **ros**: Random Over Sampler
    * **smote**: SMOTE
    * **adasyn**: ADASYN
    * **borderlinesmote**: Borderline SMOTE
    * **svmsmote**: SVM SMOTE
    * **smoteenn**: SMOTE + Edited Nearest Neighbours
    * **smotetomek**: SMOTE + Tomek links
    * **clustercentroids**: Cluster Centroids
    * **randomundersampler**: Random Under Sampler
    * **editednearestneighbours**: Edited Nearest Neighbours
    * **tomeklinks**: Tomek Links
* **scale**: scale (standard/normalize) the features
  * scale = standard
  * possible values:
    * **standard**: z-transformation (mean of 0 and std of 1) based on the training set
    * **robust**: robust scaler 
    * **speaker**: like *standard* but based on individual speaker sets (also for the test)  
    * **bins**: convert feature values into 0, .5 and 1 (for low, mid and high)  
    * **minmax**: rescales the data set such that all feature values are in the range [0, 1] 
    * **maxabs**: similar to MinMaxScaler except that the values are mapped across several ranges depending on whether negative OR positive values are present  
    * **normalizer**: scales each sample (row) individually to have unit norm (e.g., L2 norm)
    * **powertransformer**: applies a power transformation to each feature to make the data more Gaussian-like in order to stabilize variance and minimize skewness
    * **quantiletransformer**: applies a non-linear transformation such that the probability density function of each feature will be mapped to a uniform or Gaussian distribution (range [0, 1])  
* **set**: name of opensmile feature set, e.g. eGeMAPSv02, ComParE_2016, GeMAPSv01a, eGeMAPSv01a
  * set = eGeMAPSv02
* **level**: one feature vector per sample, or frame sequences
  * level = frame
  * default: functionals
  * possible values:
    * **functionals**: one vector per sample (aggregated over the whole segment)
    * **frame** (or **lld**): one row per frame, index `file`, `start`, `end`, `frame`, with `frame` the frame's start time relative to the segment start; see [Sequence data](sequence_data.md). Models that take sequences (`lstm`, `lstm_reg`) get the frames, every other model gets them pooled to one vector per sample (see *pooling*). Feature types with frame output: `os` (opensmile low-level descriptors, every 10 ms) and `wav2vec2`, `hubert`, `wavlm` (embeddings every 20 ms instead of their mean); other feature types give one vector per sample and log a warning. Frame-level runs get `_level-frame` in the automatic run name
* **pooling**: statistics that turn a frame sequence into one vector per sample, for models that take vectors
  * pooling = ['mean', 'max']
  * default: ['mean', 'std']
  * possible values: mean, std (population standard deviation), min, max, median
  * each feature gets one column per statistic, named `<feature>_<statistic>`; the statistics go into the automatic run name
* **no_reuse**: don't re-use any feature files, but start fresh
  * no_reuse = False
* **nan_strategy**: how to replace missing feature values; there is always a warning that tells how many values are replaced
  * nan_strategy = zero
  * possible values: zero, mean, median, drop (removes the samples)
  * default: zero; the feature types `sptk`, `lfcc` and `cqcc` use mean
* **fail_threshold**: abort feature extraction if the failure rate exceeds this ratio (0.0–1.0)
  * fail_threshold = 0.5
* **features**: disregard all other features and only use the ones stated here. Applied to each feature type; a type with none of these features keeps all its features. To select features of one type only, use *os.features* or *praat.features*
  * features = ['speechrate_nsyll_dur', 'F0semitoneFrom27.5Hz_sma3nz_amean']
* **needs_feature_extraction**: force the features to be freshly extracted
  * needs_feature_extraction = False
* **print_feats**: set this to False if you don't want os and praat feature names to be printed out
  * print_feats = True
* **store_format**: in which format to store the feature data frames [pkl | csv]
  * store_format = pkl

### MODEL

Model and training specifications. In general, default values should work for classification tasks.

* **type**: select the model
  * type = xgb
  * possible values:
    * **xgb**: [XGBoost](http://blog.syntheticspeech.de/2021/07/13/nkululeko-how-to-use-xgboost-for-speech-emotion-recognition/)
    * **xgr**: XGBoost for regression  
    * **svm**: [Support vector machine](http://blog.syntheticspeech.de/2021/07/08/nkululeko-how-to-use-support-vector-machines-for-speech-emotion-recognition/)
    * **svr**: Support vector machine for regression
    * **knn**: [k nearest neighbors](http://blog.syntheticspeech.de/2021/08/19/nkululeko-k-nearest-neighbors/)
    * **knn_reg**: k nearest neighbors for regression
    * **tree**: Decision tree
    * **tree_reg**: Decision tree for regression
    * **nb**: Naive Bayes  
    * **mlp**: [Multi-layer perceptron](http://blog.syntheticspeech.de/2021/08/30/nkululeko-multi-layer-perceptron/) (neural network)  
    * **cnn**: [Convolutional neural network](http://blog.syntheticspeech.de/2022/01/17/how-to-use-convolutional-neural-networks-with-nkululeko/)  
    * **aasist**: [AASIST](#aasist) anti-spoofing / audio deepfake detection: SSL (wav2vec2/XLS-R) frontend + spectro-temporal graph attention backend, trained end-to-end on raw audio (binary classification only; requires `[FEATS] type = []`). Settings go in a dedicated [`[AASIST]`](#aasist) section below.
    * **lstm**: [LSTM](#rnn) recurrent network over frame sequences (requires `[FEATS] level = frame`). Settings go in a dedicated [`[RNN]`](#rnn) section below; see the [RNN tutorial](rnn_classification.md).
    * **lstm_reg**: LSTM for regression, same as `lstm` with a single output. Settings go in the [`[RNN]`](#rnn) section.
    * **finetune**: [Fine-tuning](http://blog.syntheticspeech.de/2022/10/07/nkululeko-how-to-fine-tune-a-wav2vec2-model/) for pre-trained models. Settings go in a dedicated [`[FINETUNE]`](#finetune) section below.
* **class_weight**: add class_weight to the linear classifier (XGB, SVM) fit methods for imbalanced data (True or False)
  * class_weight = False
* **logo**: leave-one-speaker group out. Will disregard train/dev splits and split the speakers in *logo* groups and then do a LOGO evaluation. If you want LOSO (leave one speaker out), simply set the number to the number of speakers.
  * logo = 10
* **k_fold_cross**: k-fold-cross validation. Will disregard train/dev splits and do a stratified cross validation (meaning that classes are balanced across folds). speaker id is ignored.
  * k_fold_cross = 10
* **learning_rate**: learning rate for neural networks
  * learning_rate = 0.0001
* **optimizer**: optimizer type for neural networks (case insensitive)
  * optimizer = adamw
  * possible values:
    * **adamw**: AdamW optimizer with weight decay (default; decouples weight
      decay from the adaptive gradient update, generally preferred over Adam
      for transformer-style architectures such as wav2vec2)
    * **adam**: Adam optimizer
    * **sgd**: SGD optimizer with momentum
  * related parameters:
    * **weight_decay**: weight decay for AdamW optimizer (default: 0.01)
      * weight_decay = 0.01
    * **momentum**: momentum for SGD optimizer (default: 0.9)
      * momentum = 0.9
* **scheduler**: learning rate scheduler for neural networks (case insensitive)
  * scheduler = cosine
  * possible values:
    * **cosine**: cosine annealing with linear warmup (default); steps per batch
    * **step**: step decay — reduces LR by gamma every step_size epochs; steps per epoch
    * **exponential**: exponential decay — multiplies LR by gamma each epoch; steps per epoch
    * **none** / **false**: no scheduler
  * related parameters:
    * **warmup_epochs**: number of warmup epochs for cosine scheduler (default: 5)
      * warmup_epochs = 5
    * **scheduler.step_size**: epoch interval for step scheduler (default: 10)
      * scheduler.step_size = 10
    * **scheduler.gamma**: decay factor for step and exponential schedulers
      * step default: 0.5; exponential default: 0.95
      * scheduler.gamma = 0.5
* **drop**: dropout rate for neural networks (0 to 1)  
  * drop = 0.1
* **batch_size**: batch size for neural networks
  * batch_size = 8
* **loss**: loss function for neural networks
  * loss = cross
  * possible values:
    * **bce**: BinaryCrossEntropyLoss (for binary classification)
    * **cross**: CrossEntropyLoss
    * **f1**: F1 loss  
    * **focal**: Focal loss (for imbalanced classification)
    * **1-ccc**: concordance correlation coefficient
    * **1-pcc**: Pearson correlation coefficient
    * **mse**: Mean squared error (for regression)
    * **mae**: Mean absolute error (for regression)
    * **weighted_bce**: Weighted BinaryCrossEntropyLoss (for imbalanced binary classification)
* **label_smoothing**: label smoothing for cross-entropy loss. Accepts either a boolean or a float in [0.0, 1.0]. Helps prevent overconfidence and can improve generalization.
  * label_smoothing = 0.1
  * Set to `True` to use the default value of 0.1
  * Set to a float between 0.0 and 1.0 for a custom smoothing factor
  * Invalid or out-of-range values fall back to 0.0 with a warning
  * Default: 0.0 (no smoothing)
* **measure**: A measure/metric to report progress with experiments. For classification, default is UAR. For regression, default is MSE.
  * measure = mse
  * possible values:
    * **uar**: Unweighted Average Recall (default for classification)
    * **eer**: Equal Error Rate (for binary classification, commonly used in biometric systems and deepfake detection)
    * **mse**: Mean Squared Error (default for regression)
    * **mae**: Mean Absolute Error (for regression)
    * **ccc**: Concordance Correlation Coefficient (for regression)
    * **pcc**: Pearson Correlation Coefficient (for regression)
  * Note: When EER is specified, both EER and UAR will be reported
  * Note: For binary classification (exactly 2 labels), sensitivity and specificity are always additionally reported in the results text file, regardless of which `measure` is selected. The positive/negative class follows the order of [DATA.labels](#data), not alphabetical order.
  * Note: For regression, the results text file always reports every applicable metric (mse, mae, ccc, pcc, r2), not just the one selected as `measure`.
* **activation**: The activation function for MLPs. One of ["relu", "sigmoid", "tanh", "leaky_relu"]
  * activation = relu
* **layers**: specify the layer architecture for MLP
  * layers = [64, 16]
* **target_weights**: for *mlp* and *mlp_reg* with [several targets](#several-targets): the weight of each target's loss in the sum that is trained on, in the order of `DATA.target` (default: all 1)
  * target_weights = [1, 0.5]
* **C_val**: regularization value for SVM
  * C_val = 1.0
* **gamma**: gamma value for SVM (kernel coefficient)  
  * gamma = scale
* **kernel**: kernel type for SVM
  * kernel = rbf
  * possible values: linear, poly, rbf, sigmoid
* **K_val**: number of neighbors for KNN
  * K_val = 5
* **weights**: weight function for KNN, also as *KNN_weights* (the older name, ignored if *weights* is set)
  * weights = uniform  
  * possible values: uniform, distance
* **n_estimators**: number of trees for XGBoost (xgb and xgr)
  * n_estimators = 100
* **max_depth**: maximum depth of trees for XGBoost
  * max_depth = 6
* **subsample**: subsample ratio for XGBoost
  * subsample = 1.0
* **colsample_bytree**: subsample ratio of columns for XGBoost
  * colsample_bytree = 1.0
* **tuning_params**: names of parameters to optimize with a grid search on the training data (5-fold cross-validation, the folds can share speakers). For models based on scikit-learn or XGBoost, e.g. svm, svr, knn, tree, xgb and xgr. Use the names of the library, e.g. *C* instead of *C_val*, and list the values to try for each one. Not used with *logo* or *k_fold_cross*. For more ways to optimize, see [OPTIM](#optim).
  * tuning_params = ['max_depth', 'subsample']
  * max_depth = [3, 6, 9]
  * subsample = [0.5, 1.0]
  * scoring = recall_macro
* **scoring**: measure for *tuning_params*, a [scikit-learn scorer name](https://scikit-learn.org/stable/modules/model_evaluation.html#string-name-scorers), e.g. *recall_macro* (which is UAR) or *r2* for regression. Needed if *tuning_params* is set.
* **early_stopping_rounds**: for `type = xgb`, stop adding trees if the validation result has not improved for this number of rounds (default: False, no early stopping). The validation data is the dev set with *traindevtest*, else a part of the training data
  * early_stopping_rounds = 10
* **eval_metric**: [XGBoost metric](https://xgboost.readthedocs.io/en/stable/parameter.html#learning-task-parameters) for early stopping
  * eval_metric = mlogloss
  * default: logloss for two classes, mlogloss for more
* **validation_split**: part of the training data used as validation data for early stopping, if there is no dev set
  * validation_split = 0.2
* **random_seed**: random seed for reproducible results
  * random_seed = 42
  * a fixed seed makes every run produce an identical result, so `[EXP] runs` is automatically forced to 1 (with a warning) whenever this is set
* **device**: device for neural network training
  * device = cpu
  * possible values: cpu, cuda
* **patience**: early stopping patience for neural networks  
  * patience = 5
* **save**: set this to *False* to avoid storing one model file per epoch
  * save = True
  * if not set, this falls back to `[EXP] save`, so a config that only sets `[EXP] save = False` no longer stores every epoch
  * *False* does not mean zero model files: the single best checkpoint (by dev/test score) is still kept, because later steps (`traindevtest`, ONNX export, `save_test`, SHAP, per-database test evaluation) reload it from disk. Older, worse epochs are deleted as soon as a better one is found. With `only_test = True` nothing is deleted, as the models are reused from disk.

#### Domain-adversarial training (DANN)

Available for `type = aasist`, `mlp`, `mlp_reg`, `cnn`, `adm`, `lstm` and `lstm_reg` (other model types ignore it and log a warning; classic models such as svm or xgb have no gradients to reverse, and `finetune` is not supported yet). Meant for cross-corpus or cross-lingual setups where the model should not rely on which database or language a clip comes from (Ganin & Lempitsky 2015). One small classifier head is attached per listed column, reading the model's last hidden features (AASIST: its pooled readout; MLP, MLP regression and CNN: the last hidden layer; ADM: the concatenated penultimate activations of its branches; LSTM: the recurrent outputs mean-pooled over time). A gradient-reversal layer trains the shared features to make that head fail, while the main head trains as usual.

* **dann_columns**: dataframe columns that hold the label to become invariant to
  * dann_columns = ['source_db']
  * default: [] (DANN off)
  * `source_db` is the database a row came from (added automatically); any other column of the training data works too, e.g. `language`. List several to attach several heads. Each column needs at least 2 distinct values in the training split and must have no missing values there (DANN stops with an error if it finds any). DANN cannot be combined with `[FEATS] balancing` (that option drops the domain columns); this raises an error. The heads are used only for training; they are not applied to dev/test data and are not saved with the model
* **dann_lambda**: strength of the gradient reversal (used only when `dann_reverse = True`; ignored otherwise)
  * dann_lambda = 1.0
* **dann_weight**: weight of each domain loss relative to the task loss
  * dann_weight = 1.0
* **dann_reverse**: if `False`, the gradient is not reversed, so the heads become ordinary auxiliary classifiers that encourage the features to carry the domain information (useful as an ablation)
  * dann_reverse = True

The DANN settings are added to the auto-generated experiment name (e.g. `..._dann-source_db`), so DANN and plain runs keep separate results and checkpoints. If you set `[EXP] res_name`, that name is used as is: give DANN runs their own `res_name`.

Examples: [exp_emodb_aasist_dann.ini](https://github.com/felixbur/nkululeko/blob/main/examples/exp_emodb_aasist_dann.ini) and [exp_emodb_mlp_dann.ini](https://github.com/felixbur/nkululeko/blob/main/examples/exp_emodb_mlp_dann.ini) (the same keys work for the other models).

#### Sharpness-Aware Minimization (SAM)

Available for `type = aasist`, `mlp`, `mlp_reg`, `cnn`, `adm`, `lstm` and `lstm_reg`, i.e. every model that uses the `optimizer` above (other model types ignore it and log a warning; `finetune` has its own training loop). SAM (Foret et al., ICLR 2021) wraps the optimizer: each step first moves the weights to the worst nearby point (within radius `sam_rho`), takes the gradient there, and then updates the original weights with it. This favours flat minima, which tend to generalize better to unseen domains such as another corpus. It costs two forward/backward passes per batch, so training is about twice as slow. Dropout is drawn separately in the two passes.

* **sam**: wrap the optimizer in SAM
  * sam = True
  * default: False
  * works with `adamw`, `adam` and `sgd`; they keep their own settings (learning rate, weight decay, ...)
* **sam_rho**: radius of the neighborhood SAM searches, in weight space
  * sam_rho = 0.05
  * default: 0.05 (the paper's value); must be a number >= 0 (0 takes the plain optimizer's update from a second pass, at twice the cost; with dropout the gradient comes from a different dropout mask, so it is not identical to a plain run)

SAM is added to the auto-generated experiment name (`..._sam`, or `..._sam-rho0-1` for a non-default `sam_rho`), so SAM and plain runs keep separate results and checkpoints. If you set `[EXP] res_name`, that name is used as is: give SAM runs their own `res_name`. It combines with DANN. A step with a NaN or infinite loss or gradient is skipped: the weights stay as they were and that batch is left out of the epoch loss.

#### Domain-balanced sampling

Available for `type = aasist`, `mlp`, `mlp_reg`, `cnn`, `adm`, `lstm` and `lstm_reg` (other model types ignore it and log a warning). When databases (or languages) are pooled for training, the biggest one fills most batches and dominates the gradients. With domain-balanced sampling every training batch holds the same number of samples of each domain, which helps the model not to favour the biggest source and is a simple way to improve generalization to an unseen domain. An epoch has as many samples as without balancing (to within half a batch): the samples of a domain that is bigger than its share are drawn without repetition (and all seen over the epochs), those of a smaller domain are repeated.

* **domain_balanced_sampling**: draw batches with the same number of samples of every domain
  * domain_balanced_sampling = True
  * default: False
  * `batch_size` is rounded down to a multiple of the number of domains and must not be smaller than it. The train split needs at least 2 domains (with a single one a warning is logged and the batches are shuffled as usual) and no missing domain values. It cannot be combined with `[FEATS] balancing` (that option drops the domain columns); this raises an error. Only the train loader is affected; predictions on the train data still go over each sample once. It combines with DANN and SAM. The batches follow torch's random state, so `[MODEL] random_seed` makes them repeatable (`mlp`, `mlp_reg`, `adm` and `aasist` seed torch with it, `cnn` does not)
* **domain_balanced_column**: dataframe column whose values are the domains
  * domain_balanced_column = language
  * default: source_db, the database a row came from (added automatically when several databases are used; a split cached before that needs `[DATA] no_reuse = True` once)

It is added to the auto-generated experiment name (`..._dombal`, or `..._dombal-language` for another column), so balanced and plain runs keep separate results and checkpoints. If you set `[EXP] res_name`, that name is used as is: give such runs their own `res_name`.

### FINETUNE

Settings specific to `[MODEL] type = finetune` - finetuning a pretrained transformer (wav2vec2, WavLM, HuBERT, emotion2vec) end-to-end instead of using it as a fixed feature extractor. Only read when `[MODEL] type = finetune`; every key below is optional and has a default. See [finetune.md](https://github.com/felixbur/nkululeko/blob/main/docs/source/finetune.md) for a full walkthrough and worked examples.

* **pretrained_model**: HuggingFace model name to finetune
  * pretrained_model = facebook/wav2vec2-large-robust-ft-swbd-300h
  * any name containing `emotion2vec` (e.g. `emotion2vec`, `emotion2vec-base`, `emotion2vec-seed`, `emotion2vec-large`, or an explicit `iic/emotion2vec...` HuggingFace path) finetunes an emotion2vec (FunASR) backbone instead of a HuggingFace transformer; `freeze_layers` and `num_layers` below are not supported for emotion2vec and are ignored with a warning
* **learning_rate**: learning rate
  * learning_rate = 0.0001
* **batch_size**: batch size (reduce if you hit out-of-memory errors)
  * batch_size = 8
* **device**: device for training
  * device = 0
  * possible values: a GPU index (e.g. `0`, or `0,1`), `cuda:0` (the index is extracted), or `cpu`; autodetects if unset
* **max_duration**: max audio duration in seconds; the rest of longer clips is discarded
  * max_duration = 8
* **freeze_layers**: number of pretrained encoder layers (counted from the input side) to keep frozen during finetuning
  * freeze_layers = 0
  * `0` (default) finetunes the whole backbone
* **num_layers**: total number of encoder layers to build the model with, truncating the pretrained architecture
  * num_layers = 6
  * empty/unset (default) uses the pretrained model's full depth
* **drop**: dropout applied in the classification/regression head
  * drop = 0.1
  * default: 0 (no dropout)
* **head_layers**: hidden layer sizes of the classification/regression head sitting on top of the pretrained backbone
  * head_layers = [1024, 256]
  * empty/unset (default) uses a single hidden layer sized to the backbone's own hidden size
  * matches `[MODEL] layers` for `mlp`/`mlp_reg`, so both approaches' final network can be configured identically
* **head_activation**: activation function in the head
  * head_activation = relu
  * possible values: relu, tanh, sigmoid, leaky_relu
  * default: tanh
  * matches `[MODEL] activation` for `mlp`/`mlp_reg`
* **pooling**: how framewise encoder output is pooled into one vector per utterance
  * pooling = meanvar
  * possible values:
    * **mean**: mean over time (default)
    * **meanvar**: concatenates mean and variance, doubling the head's input dimension
* **layer_pooling**: which encoder layer(s) feed the pooling step above
  * layer_pooling = weighted
  * possible values:
    * **last**: only the final encoder layer's hidden states (default)
    * **weighted**: a learnable, softmax-normalized scalar per layer combines every layer's hidden states - the SUPERB-benchmark "weighted sum of hidden states" technique, useful when relevant signal isn't concentrated in the last layer. Turns off LayerDrop (randomly skipping layers in training)
* **warmup_ratio**: fraction of total training steps spent linearly ramping the learning rate up from 0 before the (also linear) decay begins
  * warmup_ratio = 0.1
  * default: 0 (no warmup at all - the full learning rate hits the head and pretrained backbone simultaneously from step 1)
* **push_to_hub**: upload the finetuned model to HuggingFace Hub
  * push_to_hub = True
  * default: False
* **balancing**: training-set balancing (as in `[FEATS]`, only for finetune it needs to be defined here)
  * balancing = smote
  * possible values: ros, smote, adasyn
* **loss**: loss function
  * loss = 1-ccc
  * default: cross (classification) / 1-ccc (regression)
  * possible values: cross (classification); 1-ccc, 1-pcc, mse, mae (regression)
* **class_weight**: weight the loss by inverse class frequency (classification only)
  * class_weight = True
  * default: False
* **measure**: evaluation metric used for early-stopping/best-checkpoint selection (regression only; classification always uses UAR)
  * measure = ccc
  * possible values: ccc, pcc, mse, mae
  * default: ccc

### AASIST

Settings specific to `[MODEL] type = aasist` - AASIST (spectro-temporal graph attention network, Jung et al., ICASSP 2022) with an SSL (wav2vec2/XLS-R) frontend, trained end-to-end on raw waveforms. It is a binary (two-class) model, intended for tasks such as audio deepfake detection. Only read when `[MODEL] type = aasist`; every key below is optional and has a default. Requires `[FEATS] type = []` (no precomputed features - the model reads audio directly, the same way `[MODEL] type = finetune` does). `[MODEL] learning_rate`/`optimizer`/`weight_decay`/`loss`/`class_weight`/`patience`/`random_seed`/`device`/`n_jobs` are read from the shared `[MODEL]` section (matching `adm`), not from `[AASIST]`. Only `loss = cross` is supported.

* **ssl_model**: HuggingFace SSL frontend checkpoint
  * ssl_model = facebook/wav2vec2-xls-r-300m
  * Input audio is normalized (zero mean, unit variance per utterance) if the checkpoint's own preprocessor config says `do_normalize = True`, as `finetune` does.
* **max_len**: fixed waveform length in samples every clip is padded (by tiling) or truncated to
  * max_len = 64600
  * default: 64600 (~4.0375s at 16kHz), matching the upstream AASIST paper's own setting
* **batch_size**: batch size (reduce if you hit out-of-memory errors)
  * batch_size = 24
  * `[MODEL] n_jobs` (shared, default 8) sets the DataLoader's `num_workers`, parallelizing each sample's audio read against GPU compute - set `n_jobs = 0` to fall back to a single-process loader
* **ssl_layer_pooling**: which SSL encoder layer(s) feed the AASIST backend
  * ssl_layer_pooling = weighted
  * default: last
  * possible values:
    * **last**: only the final encoder layer's hidden states (default)
    * **weighted**: a learnable, softmax-normalized scalar per hidden-state layer (the CNN feature-extractor's output plus every transformer layer) combines all of them - the same technique `[FINETUNE] layer_pooling=weighted` already offers for `type = finetune`. Motivation: for spoof detection, useful signal in wav2vec2/XLS-R can sit in lower/middle layers rather than only the last one
  * `weighted` disables the SSL model's own LayerDrop regularization internally (forces it to 0), since LayerDrop's random per-layer skipping during training makes the number of returned hidden-state layers vary call to call, which a fixed-size learned combination can't tolerate
* **freeze_ssl_frontend**: skip training the SSL frontend's own parameters entirely
  * freeze_ssl_frontend = True
  * default: False
  * PyTorch's autograd then builds no backward graph through the pretrained frontend at all (not just skipping its weight update), so training is considerably faster. With `ssl_layer_pooling = weighted` the learned layer weights are not frozen: they are new parameters of the pooling step, not pretrained weights. The frontend's forward pass is still computed for every batch in every epoch; its output is not cached
* **rawboost**: add RawBoost noise (Tak et al., ICASSP 2022) to every training waveform on the fly, with new noise every epoch (the dev/test audio is left alone)
  * rawboost = True
  * default: False
  * the noise settings are the `rawboost_*` keys of the [AUGMENT](#augment) section, e.g. `rawboost_algo`, which are shared with the offline *rawboost* augmentation (that one works for every model, this one only for waveform models). Reading the audio and generating the noise happens in the data loader workers (`[MODEL] n_jobs`); expect a slower epoch on few workers. It is added to the auto-generated experiment name (`..._rawboost-algo5`, plus a short hash if other `rawboost_*` settings were changed); with `[EXP] res_name` set, give such runs their own

### RNN

Settings for the recurrent-network model types `[MODEL] type = lstm` (classification) and `lstm_reg` (regression). The section is named after the network family rather than the cell type, because none of its keys is specific to LSTM cells. Only read for these types; every key below is optional and has a default. The models take frame sequences from the feature extraction, so they need `[FEATS] level = frame` and a feature type with frame output (e.g. `type = ['os']`), or frame sequences imported from CSV. Each sequence keeps its own length; the recurrent outputs are averaged over its frames and then classified (or, for `lstm_reg`, mapped to one value). `[MODEL] learning_rate` (default 0.001)/`optimizer`/`weight_decay`/`scheduler`/`loss`/`class_weight`/`measure`/`drop`/`patience`/`random_seed`/`device` are read from the shared `[MODEL]` section, not from `[RNN]`. `[MODEL] layers` and `activation` do not apply. Every `[RNN]` key you set goes into the automatic run name, so runs with different settings don't overwrite each other. `lstm` and `lstm_reg` support [DANN](#domain-adversarial-training-dann) and [SAM](#sharpness-aware-minimization-sam), but not `[FEATS] balancing`, `predict_sample`, SHAP explanations or ONNX export. Tutorial: [RNN classification](rnn_classification.md).

* **hidden_size**: number of units per recurrent layer (and direction)
  * hidden_size = 64
* **num_layers**: number of stacked recurrent layers (`[MODEL] drop` is applied between them)
  * num_layers = 2
* **bidirectional**: run each layer in both directions (BLSTM); doubles the size of the pooled features
  * bidirectional = True
  * default: False
* **batch_size**: batch size
  * batch_size = 32

### EXPL

Feature exploration and visualisation options, used by the `explore` module.

If the data has no *target* yet (see the [DATA section](#data)), *value_counts* plots the distributions of the columns and their correlations with each other, and *scatter* needs *scatter.target*. *feature_distributions* and *shap* only work with a target.

* **feature_distributions**: plot distributions for features and analyze importance
  * feature_distributions = False
  * possible values: True, False; `all` and `top` mean the same as True
  * when speaker ids are available, a speaker-level distribution plot (feature averaged by mean) is also produced alongside the sample-level one, mirroring `value_counts`' existing speaker-level plot -- avoids significance tests being dominated by segment count rather than real effect size. One row per `(speaker, label)` for a classification target (a speaker with samples of more than one class contributes once per class); one row per speaker for a regression target (label and feature both averaged, since a continuous label varies per sample even within one speaker)
* **ignore_gender**: ignore gender when plotting feature distribution
  * ignore_gender = False
* **model**: Which model to use to estimate feature importance.
  * model = ['log_reg'] # can be all models from the [MODEL](#model) section, If they are combined, the mean result is used.
* **max_feats**: Maximal number of important features
  * max_feats = 10
* **permutation**: use [feature permutation](https://scikit-learn.org/stable/modules/permutation_importance.html) to determine the best features. Make sure to test the models before.
  * permutation = True
* **scatter**: make a scatter plot of combined train and test data, colored by label.
  * scatter = ['tsne', 'umap', 'pca']
* **scatter.target**: target for the scatter plot (defaults to *target* value).
  * scatter.target = ['age', 'gender', 'likability']
* **scatter.dim**: dimension of reduction, can be 2 or 3.
  * scatter.dim = 2
* **plot_tree**: Plot a decision tree for classification (Requires model = tree)
  * plot_tree = False
* **value_counts**: plot distributions of target for the samples and speakers (in the *image_dir*)
  * value_counts = [['gender'], ['age'], ['age', 'duration']]
* **column.bin_reals**: If the column variable is real numbers (instead of categories), should it be binned? for any value in *value_counts* as well as the target variable
  * age.bin_reals = True
* **dist_type**: type of plot for value counts, either histogram (hist) or density estimation (kde)
  * dist_type = kde
* **spotlight**: open a web-browser window to inspect the data with the [spotlight software](https://github.com/Renumics/spotlight). Needs package *renumics-spotlight* to be installed!
  * spotlight = False
* **shap**: compute [SHAP](https://shap.readthedocs.io/en/latest/) values, need to run the model first.
  * shap = False
* **print_stats**: whether (possibly extensive) results from statistical tests should be printed out on the debug channel
  * print_stats = False
* **print_colvals**: print the unique values for all columns in the data
  * print_colvals = False
* **plot_features**: plot distributions for this features in any case, irrespective of their importance
  * plot_features = ["speechrate", "mean_f0"]
* **regplot**: do scatter plots for two features, and show categories. When two values are given, the target is used as category, else one could be stated.
  * regplot = [["feat_a", "feat_b"], ["feat_a", "feat_b", "emotion"], ["feat_a", "feat_b", "age"]]

### [PREDICT](#predict)

Automatic soft-label prediction using pre-trained models (e.g., age, gender, arousal).

* **targets**: Speaker/speech characteristics to be predicted by some models
  * targets = ['text', 'translation', 'textclassification', 'speaker', 'gender', 'age', 'snr', 'arousal', 'valence', 'dominance', 'pesq', 'mos']
  * textclassifier.candidates = ["sadness", "anger", "neutral"]: for target *textclassification*: the labels for the categories that should be predicted (using [joeddav/xlm-roberta-large-xnli](https://huggingface.co/joeddav/xlm-roberta-large-xnli))
* **target_language**: target language for the translation prediction
  * target_language = en

Note: a generic *audmodel_pred* predictor also exists, reusing the same `FEATS.audmodel.id`/`FEATS.audmodel.embeddings_name` keys as the `audmodel` feature extractor (see [FEATS](#feats), including its multi-head list form) and writing one `<head>_pred` column per configured head: the raw value for a single-dimension head (e.g. `valence_pred`), or the argmax class label for a multi-dimension head (e.g. `emotion.acoustic_pred`) -- every multi-dimension head is assumed categorical, so only configure heads whose columns are genuinely class scores, not a continuous output like the `hidden_states` default. Named *audmodel_pred*, not *audmodel*, to avoid shadowing the pre-existing, documented `--model audmodel` generic feature-extractor usage (see [predict.md](https://github.com/felixbur/nkululeko/blob/main/docs/source/predict.md)). It is **not** usable via this `targets` list -- only via the standalone `nkululeko.predict --model audmodel_pred` CLI (see [emotion_prediction.md](https://github.com/felixbur/nkululeko/blob/main/docs/source/emotion_prediction.md) for the same CLI pattern applied to another autopredict target).

### EXPORT

Options for exporting the dataset (audio files and annotations) to a new location or format.

* **target_root**: New root directory for the database, will be created. The former name of this option, *root*, still works.
  * target_root = ./exported_data/
* **orig_root**: Path to folder that is parent to the original audio files (default: the folder that contains all files)
  * orig_root = ../data/emodb/wav
* **data_name**: Name for the CSV file
  * data_name = exported_database
* **segments_as_files**: Whether original files should be used, or segments split (resulting potentially in many new files).
  * segments_as_files = False
* **bundle_path**: Output directory for [the portable model bundle](bundle.md) created by `python -m nkululeko.bundle`. Defaults to `<root>/<name>/export`. Overridden by the `--output` CLI flag.
  * bundle_path = ./my_polish_bundle

### CROSSDB

Cross-database experiment settings for evaluating generalisation across datasets.

* **train_extra**: add a additional training partition to all experiments in [the cross database series](http://blog.syntheticspeech.de/2024/01/02/nkululeko-compare-several-databases/). This extra data should be described [in a root_folders file](http://blog.syntheticspeech.de/2022/02/21/specifying-database-disk-location-with-nkululeko/)
  * train_extra = ['addtrain_db_1', 'addtrain_db_2']

### PLOT

Plot styling and output options for result figures.

* **name**: special name as a prefix for all plots (stored in *img_dir*).
  * name = my_special_config_within_the_experiment
* **epochs**: whether to make a plot each for every epoch result.
  * epochs = False
* **anim_progression**: generate an **animated** GIF from the epoch plots
  * anim_progression = False
* **fps**: frames per second for the animated GIF
  * fps = **1**
* **epoch_progression**: plot the progression of test, train and loss results over epochs
  * epoch_progression = False
* **best_model**: search for the best performing model and plot conf matrix (needs *MODEL.store* to be turned on)
  * best_model = False
* **combine_per_speaker**: print an extra confusion plot where the predictions per speaker are combined, with either the `mode` or the `mean` function. Also writes a textual result entry (the combined-level score, not just the plot) to `<combine_per_speaker.col>_combined_<function>_<model_description>.txt` in the results folder.
  * combine_per_speaker = mode
* **combine_per_speaker.col**: group by this column instead of *speaker* (e.g. *session*, or any other column loaded via `DATA.*db_name*.columns`). Defaults to *speaker*, so existing configs are unaffected.
  * combine_per_speaker.col = session
* **format**: format for plots, either *png* or *eps* (for scalable graphics)
  * format = png
* **ccc**: show concordance correlation coefficient in plot headings
  * ccc = False
* **fill_areas**: should areas, e.g. in distribution plots, be filled?
  * fill_areas = False
* **uncertainty_threshold**: plot a confusionmatrix with samples removed that are less uncertain
  * uncertainty_threshold = .6
* **runs_compare**: generate plots to compare the run results: compare *features*, *models* or *databases*  
  * runs_compare = features
* **titles**: if titles should be added to the plots
  * titles = True
* **kind**: kind of plot for EXPL.feature distributions: [violin, bar, box, swarm, strip]
  * kind = violin

### RESAMPLE

Audio resampling settings for converting sample rates across a dataset. A list of databases in the [DATA section](#data) is enough, no *target* is needed.

* **replace**: whether samples should be replaced right where they are, or copies done and a new dataframe given
  * replace = False
* **target**: the name of the new dataframe, if replace==false
  * target = data_resampled.csv

### REPORT

Controls how experiment results are collected, displayed, and persisted.

* **show**: print the report at the end
  * show = False
* **fresh**: start a new report
* **latex**: generate a latex and PDF document: name of document
  * latex = my_latex_document
* **title**: title for document
* **author**: author for document

### OPTIM

Hyperparameter optimisation settings for automated model tuning.

* **model**: the model type to optimize (e.g., 'mlp', 'svm', 'xgb')
  * model = mlp
* **search_strategy**: intelligent search strategy for faster optimization
  * search_strategy = random
  * possible values:
    * **grid**: exhaustive grid search (default, slowest but thorough)
    * **random**: random search with n_iter samples (faster, often as good as grid)
    * **halving_random**: successive halving random search (fastest, requires sklearn >= 0.24)
    * **halving_grid**: successive halving grid search (compromise between speed and thoroughness)
* **metric**: evaluation metric for optimization
  * metric = uar
  * possible values:
    * **uar**: Unweighted Average Recall (balanced accuracy, good for imbalanced datasets)
    * **accuracy**: Standard accuracy (default)
    * **f1**: Macro-averaged F1-score (balance of precision and recall)
    * **precision**: Macro-averaged precision
    * **recall**: Macro-averaged recall
    * **sensitivity**: Sensitivity (same as recall)
    * **specificity**: Specificity (true negative rate)
* **n_iter**: number of parameter combinations to try for random search
  * n_iter = 50
* **cv_folds**: number of cross-validation folds for hyperparameter evaluation
  * cv_folds = 3
* **Parameter specifications**: Define search spaces for hyperparameters using tuples for ranges and lists for discrete choices
  * **nlayers**: number of hidden layers for neural networks
    * nlayers = (1, 3)  # search from 1 to 3 layers
  * **nnodes**: number of nodes per layer for neural networks  
    * nnodes = (16, 256)  # search powers of 2 from 16 to 256
  * **lr**: learning rate for neural networks
    * lr = [0.0001, 0.001, 0.01, 0.1]  # discrete log-scale choices (recommended)
    * lr = (0.0001, 0.01)  # or range with automatic log-scale sampling
  * **bs**: batch size for neural networks
    * bs = (2, 256)  # search powers of 2 from 2 to 256
  * **loss**: loss function for neural networks
    * loss = ["cross", "f1"]  # discrete choices
  * **do**: dropout rate for neural networks
    * do = (0.1, 0.5, 0.1)  # search from 0.1 to 0.5 with step 0.1
  * **Traditional ML parameters**: For SVM, XGB, etc., use parameter names from sklearn
    * C = [0.1, 1.0, 10.0]  # SVM regularization parameter
    * n_estimators = [50, 100, 200]  # XGB number of estimators
    * max_depth = [3, 6, 9]  # XGB maximum depth

**Parameter specification formats**:
* **(min, max)**: Range with automatic step selection based on parameter type
  * For learning rates: uses logarithmic sampling (5-8 values)
  * For dropout: uses linear sampling (5 values)
  * For integers: uses linear sampling
* **(min, max, step)**: Range with explicit step size
* **[val1, val2, ...]**: Discrete list of values to try (recommended for most cases)
* **value**: Single value (equivalent to [value])

**Recommended parameter ranges**:
* **Learning rate**: `[0.0001, 0.001, 0.01, 0.1]` (log-scale discrete values)
* **Dropout**: `[0.1, 0.3, 0.5, 0.7]` (common dropout rates)
* **SVM C**: `[0.1, 1.0, 10.0, 100.0]` (regularization parameter)
* **XGB n_estimators**: `[50, 100, 200]` (number of trees)
* **XGB max_depth**: `[3, 6, 9, 12]` (tree depth)

**Usage**: Run with `python3 -m nkululeko.optim --config exp.ini`


### FLAGS  

Running different values at once. All listed parameters are combined via Cartesian product — one experiment is run per combination. Example:  
* **models** = ['xgb', 'svm']
* **features** = ['praat', 'os']   
* **balancing** = ['none', 'ros', 'smote']  
* **scale** = ['none', 'standard', 'robust', 'minmax']
* **name_target** = *list of (EXP.name, DATA.target) pairs iterated as a unit*
  * Each pair sets `EXP.name` and `DATA.target` together for one experiment slot, then that slot is combined via product with any other FLAGS parameters.
  * Label DataFrames are reloaded per pair; audio features are extracted once and reused across all pairs.
  * example:
    ```ini
    name_target = [("grade", "grade"), ("roughness", "roughness"), ("strain", "strain")]
    models = ['xgb', 'mlp']
    ```
    → runs 3 × 2 = 6 experiments

  The FLAGS mechanism can also drive the `explore` module (feature analysis / visualisation) instead of model training. Pass `--mod explore` on the command line:

  ```bash
  python -m nkululeko.flags --config exp.ini --mod explore
  ```

  No result score is reported; output plots are stored per experiment under `{EXP.root}/{EXP.name}/images/`.
