"""Run settings, constants and data locations.

A run is described by one ``settings`` dict, built by :func:`build_settings`. Its keys are upper case
because the dict is written as-is to ``settings.json`` in every results folder, and that file format is
shared with the results reported in the paper.

Settings keys
-------------
ALGORITHM                 'LSTM_HO' or 'SVM-GHMM' ('HaGuide' only when evaluating the MATLAB reference).
IS_TEST_SET               True: train on the 2021 set and classify the held-out test set.
                          False: repeated k-fold cross-validation on the training set.
IS_CLUSTER                Use the cluster folder layout (data and results under the home folder).
NUM_FOLDS                 Folds for cross-validation, and for the inner hyperparameter-search split.
NUM_ITERS, ITERATION      Cross-validation repeats. ITERATION >= 0 runs only that repeat (cluster jobs).
DISTINCT_NCA_CLASSES      LSTM: keep pre-thalamic, post-thalamic and post-STN NCA as separate classes.
DO_LOG                    Take log10 of the band powers.
FEATURES_TO_INCLUDE       Feature names read from the MATLAB feature files, in matrix column order.
FREQUENCY_BANDS           Bands (Hz) whose mean power becomes the 'power_in_bands' feature.
REGION_DICT               Region name -> label id (see :mod:`divide_and_conquer.regions`).
USE_FIRST_SITES           Read the feature variant that includes the normalization sites (LSTM).
XLS_PATH, MAT_PATH        Folders holding the label spreadsheets and the MATLAB feature files.
SAVE_PARENT_FOLDER        Folder in which each run creates its own results folder.

LSTM hyperparameter search (LSTM_HO only):
NUM_SAMPLES               Trials per search.
LIMITED_SEARCH_SPACE      Use the alternative search space (see :mod:`divide_and_conquer.lstm.tuning`).
EVAL_METHOD               Score reported to the search: 'f1', 'clinical', 'both' or 'both_patient_wise'.
AVERAGE_CONFIG            Combine the top configurations instead of taking the single best one.
RANDOM_TRUNCATE           Randomly shorten the duplicated training trajectories.
DUPLICATE_DATA            Train on 10 copies of every training trajectory.
REGION_CONTINUOUS_STRAT   How to resolve thalamus predicted after STN when scoring a trial.

Filled in by the hyperparameter search (None until then, and for SVM-GHMM):
NUM_EPOCHS, LEARNING_RATE, NUM_LAYERS_LSTM, LAYER_SIZE, BATCH_SIZE, BIDIRECTIONAL, DROPOUT, OPTIMIZER.
"""

import logging
import os

from divide_and_conquer.regions import REGION_DICT

logger = logging.getLogger(__name__)

REPO_FOLDER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

LSTM_HO = 'LSTM_HO'
SVM_GHMM = 'SVM-GHMM'
HAGUIDE = 'HaGuide'  # the MATLAB reference algorithm: its results are evaluated, never produced here
ALGORITHMS = (LSTM_HO, SVM_GHMM)

# Scores the LSTM hyperparameter search can rank trials by (see lstm.tuning.score_epoch).
EVAL_METHODS = ('f1', 'clinical', 'both', 'both_patient_wise')

# The first sites of every trajectory are used to normalize the recording, so no prediction is made or
# scored for them. Predictions are made for trajectories truncated to 10, 11, ..., max_len - 1 sites.
NUM_CALIBRATION_SITES = 10

FREQUENCY_BANDS = {"delta": [1, 4],
                   "theta": [5, 7],
                   "alpha": [8, 12],
                   "beta": [13, 30],
                   "gamma": [31, 80],
                   "high_freq": [81, 200],
                   }

# Both algorithms use the same features. Spike-dependent features need a detected spike; the others
# are computed from the raw signal. 'norm' features are normalized per patient.
FEATURES = ['nrms', 'power_in_bands', 'meanSpk', 'normMeanSpk',
            'modifiedBurstIndex', 'pauseIndex', 'pauseRatio',  # spike dependent
            'overallSpikeRate', 'trimmedAmplitudes_80',  # spike dependent
            'sdPeakTimes',  # spike dependent
            'meanCurveLength', 'meanNumPeaks', 'meanNonlinearEnergy',  # spike independent
            'zeroCrossings',  # spike independent
            'normMeanCurveLength', 'normMeanNumPeaks', 'normMeanNonlinearEnergy',  # patient normalized, spike independent
            'normZeroCrossings',  # patient normalized, spike independent
            ]

# Data layout, relative to the data root (by default the folder that contains this repository).
LABELS_FOLDER = 'SurgeryDatabase_excel_files'
FEATURES_FOLDER = os.path.join('Matlab_features', 'newVersionFeatures_addedFeats')
NORMALIZATION_SITES_SUBFOLDER = 'includeNormalizationSites'

# Hyperparameters chosen by the LSTM search; recorded in settings.json once chosen.
LSTM_HYPERPARAMETER_KEYS = ('NUM_EPOCHS', 'LEARNING_RATE', 'NUM_LAYERS_LSTM', 'LAYER_SIZE', 'BATCH_SIZE',
                            'BIDIRECTIONAL', 'DROPOUT', 'OPTIMIZER')


def default_data_root(is_cluster=False):
    """Folder holding Matlab_features/ and SurgeryDatabase_excel_files/."""
    return os.path.expanduser('~') if is_cluster else os.path.dirname(REPO_FOLDER)


def default_results_folder(is_cluster=False):
    """Folder in which each run creates its own timestamped results folder."""
    if is_cluster:
        return os.path.join(os.path.expanduser('~'), 'LSTM_for_cluster', 'results')
    return os.path.join(REPO_FOLDER, 'results')


def features_for_algorithm(algorithm):
    """Return (use_first_sites, features) for an algorithm.

    The LSTM reads the feature files that include the normalization sites, so it sees whole
    trajectories; SVM-GHMM reads the files without them. HaGuide is only evaluated, so needs no features.
    """
    if algorithm == LSTM_HO:
        return True, FEATURES
    if algorithm == SVM_GHMM:
        return False, FEATURES
    if algorithm == HAGUIDE:
        return False, []
    raise ValueError(f'Unknown algorithm {algorithm!r}; expected one of {ALGORITHMS + (HAGUIDE,)}')


def build_settings(algorithm, is_test_set=False, is_cluster=False, data_root=None, results_folder=None,
                   num_folds=5, num_iters=100, iteration=-1, distinct_nca_classes=False,
                   num_samples=20, limited_search_space=False, eval_method='f1', average_config=False,
                   random_truncate=False, duplicate_data=False, region_continuous_strat='thal_to_nca'):
    """Build the settings dict for one run. See the module docstring for the meaning of each key."""
    use_first_sites, features = features_for_algorithm(algorithm)
    if data_root is None:
        data_root = default_data_root(is_cluster)
    if results_folder is None:
        results_folder = default_results_folder(is_cluster)

    xlsx_path = os.path.join(data_root, LABELS_FOLDER)
    mat_path = os.path.join(data_root, FEATURES_FOLDER)
    if use_first_sites:
        mat_path = os.path.join(mat_path, NORMALIZATION_SITES_SUBFOLDER)

    settings = dict(
        DO_LOG=True,
        FEATURES_TO_INCLUDE=features,
        FREQUENCY_BANDS=FREQUENCY_BANDS,
        ALGORITHM=algorithm,
        USE_FIRST_SITES=use_first_sites,
        REGION_DICT=REGION_DICT,
        IS_TEST_SET=is_test_set,
        NUM_EPOCHS=None,
        NUM_FOLDS=num_folds,
        LEARNING_RATE=None,
        XLS_PATH=xlsx_path,
        MAT_PATH=mat_path,
        NUM_LAYERS_LSTM=None,
        LAYER_SIZE=None,
        NUM_ITERS=num_iters,
        BATCH_SIZE=None,
        BIDIRECTIONAL=None,
        DROPOUT=None,
        OPTIMIZER=None,
        ITERATION=iteration,
        SAVE_PARENT_FOLDER=results_folder,
        DISTINCT_NCA_CLASSES=distinct_nca_classes,
        RANDOM_TRUNCATE=random_truncate,
        EVAL_METHOD=eval_method,
        DUPLICATE_DATA=duplicate_data,
        IS_CLUSTER=is_cluster,
        LIMITED_SEARCH_SPACE=limited_search_space,
        NUM_SAMPLES=num_samples,
        AVERAGE_CONFIG=average_config,
        REGION_CONTINUOUS_STRAT=region_continuous_strat,
    )
    logger.info('Settings: %s', settings)
    return settings
