"""Load the MATLAB feature files and the label spreadsheets, and split the data into trajectories.

Each recording site is one row of the feature matrix. Sites are grouped into trajectories (one
electrode track through the brain) by the 'traj' field of the feature file.
"""

import logging
import os
from collections import Counter

import numpy as np
import pandas as pd
import scipy.io as sp

from divide_and_conquer.config import LSTM_HO, SVM_GHMM
from divide_and_conquer.regions import label_ncas_by_position, merge_into_nca

logger = logging.getLogger(__name__)

TRAIN_LABELS_FILE = 'SurgeryDatabase_current_2.xlsx'
TEST_LABELS_FILE = 'SurgeryDatabase_testset_2.xlsx'
TRAIN_FEATURES_FILE = 'features_all_regions_2021.mat'
TEST_FEATURES_FILE = 'features_all_regions_test_2021.mat'

_MATLAB_HEADER_FIELDS = ("__header__", "__version__", "__globals__")


def get_file_names(settings):
    """Paths of the label spreadsheets and feature files to load (test entries are '' without a test set)."""
    test_database_file = ''
    test_features_file = ''
    train_database_file = os.path.join(settings['XLS_PATH'], TRAIN_LABELS_FILE)
    train_features_file = os.path.join(settings['MAT_PATH'], TRAIN_FEATURES_FILE)
    if settings['IS_TEST_SET']:
        test_database_file = os.path.join(settings['XLS_PATH'], TEST_LABELS_FILE)
        test_features_file = os.path.join(settings['MAT_PATH'], TEST_FEATURES_FILE)
    return {'train_database_file': train_database_file, 'train_features_file': train_features_file,
            'test_database_file': test_database_file, 'test_features_file': test_features_file}


# ---------------------------------------------------------------------------------------------------
# Unpacking MATLAB structures
# ---------------------------------------------------------------------------------------------------

def unpack_feature(feature):
    """A per-trajectory cell array of per-site values -> one array over all sites."""
    return np.squeeze(np.concatenate(np.squeeze(feature), axis=1))


def reshape_cell_data(data):
    """A cell of cells of 1 x n vectors (PSDs, mean spikes) -> num_sites x n array."""
    return np.transpose(np.concatenate([np.concatenate(np.squeeze(item), axis=1) for item in np.squeeze(data)], axis=1))


def unpack_strings(field):
    """A cell array of MATLAB strings -> list of python strings."""
    return [(np.squeeze(item_)).item(0).item(0) for item_ in np.squeeze(field)]


def dict_unpack(mat_contents):
    """Unpack every field of a loaded feature file into python/numpy types, in place."""
    for field in mat_contents:
        if field in _MATLAB_HEADER_FIELDS:
            continue
        elif field == "f":  # PSD frequencies, stored as an (n, 1) array
            mat_contents[field] = np.squeeze(mat_contents[field])
        elif field in ('psd', 'meanSpk', 'normMeanSpk'):
            mat_contents[field] = reshape_cell_data(mat_contents[field])
        elif field in ('diagnosis', 'target'):
            mat_contents[field] = unpack_strings(mat_contents[field])
        else:
            mat_contents[field] = unpack_feature(mat_contents[field])
    return mat_contents


# ---------------------------------------------------------------------------------------------------
# Feature matrix
# ---------------------------------------------------------------------------------------------------

def get_mean_power_in_band(psd, f_bands, band, f):
    return psd[:, np.argwhere((f >= f_bands[band][0]) & (f <= f_bands[band][1]))].mean(axis=1)


def extract_frequency_bands(f_bands, psd, f):
    """Mean PSD power in each frequency band: num_sites x num_bands."""
    power_in_bands = [get_mean_power_in_band(psd, f_bands, band, f) for band in f_bands]
    return np.transpose(np.squeeze(np.array(power_in_bands)))


def make_feature_matrix(f_bands, mat_contents, do_log, features_to_include):
    """Assemble the requested features into a num_sites x num_features matrix.

    Returns the matrix and, for each feature name, the [start, end) range of its columns.
    """
    mat_contents['power_in_bands'] = extract_frequency_bands(f_bands, mat_contents['psd'], mat_contents['f'])
    if do_log:
        # Element-wise on purpose: this is how the paper's features were computed, and calling
        # np.log10 on the whole array is not guaranteed to round identically.
        log10_vec = np.vectorize(np.log10)
        mat_contents['power_in_bands'] = log10_vec(mat_contents['power_in_bands'])
    all_features = []
    feature_indices = {}
    feature_count = 0
    for feature_type in features_to_include:
        feature_indices[feature_type] = [feature_count]
        this_feature = mat_contents[feature_type]
        if this_feature.ndim == 1:
            all_features.append(this_feature)
            feature_count += 1
        else:
            for feature_idx in range(np.size(this_feature, 1)):
                all_features.append(this_feature[:, feature_idx])
                feature_count += 1
        feature_indices[feature_type].append(feature_count)
    all_features = np.transpose(np.array(all_features))
    return all_features, feature_indices


def load_feature_set(settings, database_file, features_file):
    """Load one set (train or test): label spreadsheet, unpacked feature file and feature matrix."""
    database = pd.read_excel(database_file)
    mat_contents = dict_unpack(sp.loadmat(features_file))
    all_features, all_features_indices = make_feature_matrix(settings['FREQUENCY_BANDS'], mat_contents,
                                                             settings['DO_LOG'], settings['FEATURES_TO_INCLUDE'])
    return database, mat_contents, all_features, all_features_indices


def get_all_features(settings, files_dict):
    """Load the training set, and the test set too when settings['IS_TEST_SET']."""
    logger.info('Loading data')
    train_database, mat_contents_train, all_features_train, all_features_indices = (
        load_feature_set(settings, files_dict['train_database_file'], files_dict['train_features_file']))
    if settings['IS_TEST_SET']:
        test_database, mat_contents_test, all_features_test, _ = (
            load_feature_set(settings, files_dict['test_database_file'], files_dict['test_features_file']))
    else:
        test_database, all_features_test, mat_contents_test = [], [], []

    return dict(train_database=train_database, all_features_train=all_features_train,
                all_features_indices=all_features_indices, unpacked_features_train=mat_contents_train,
                test_database=test_database, all_features_test=all_features_test,
                unpacked_features_test=mat_contents_test)


def load_targets(settings):
    """The DBS target ('STN' or 'PSA') of every trajectory in the set being evaluated."""
    files = get_file_names(settings)
    features_file = files['test_features_file'] if settings['IS_TEST_SET'] else files['train_features_file']
    return unpack_strings(sp.loadmat(features_file, variable_names=['target'])['target'])


# ---------------------------------------------------------------------------------------------------
# Splitting into trajectories
# ---------------------------------------------------------------------------------------------------

def extract_from_all_features(all_features, train_test='train'):
    unpacked = all_features[f'unpacked_features_{train_test}']
    traj_features_indices = unpacked['traj']
    unique_trajs = np.unique(traj_features_indices)
    features = all_features[f'all_features_{train_test}']
    labels = unpacked["labels"].astype(np.int8)
    depths = unpacked['depths']
    return traj_features_indices, unique_trajs, features, labels, depths


def pad_data(traj_features, traj_labels, traj_depths, max_traj_length):
    """Zero-pad one trajectory to max_traj_length sites. The mask is 1 for real sites, 0 for padding."""
    num_samples = traj_features.shape[0]
    pad_length = max_traj_length - num_samples
    mask = np.ones(max_traj_length, dtype=int)
    mask[num_samples:] = 0
    traj_features = np.pad(traj_features, ((0, pad_length), (0, 0)), mode='constant', constant_values=0)
    traj_labels = np.pad(traj_labels, (0, pad_length), mode='constant', constant_values=0)
    traj_depths = np.pad(traj_depths, (0, pad_length), mode='constant', constant_values=0)
    return traj_features, traj_labels, traj_depths, mask


def segment_data_trajs(features, labels, unique_trajs, traj_features_indices, depths, max_traj_length, to_pad):
    """Split site-level arrays into per-trajectory lists (optionally zero-padded, with masks)."""
    all_traj_features, all_traj_labels, all_traj_depths, all_masks = [], [], [], []
    for traj in unique_trajs:
        traj_indices = np.where(traj_features_indices == traj)[0]
        traj_features, traj_labels, traj_depths = features[traj_indices, :], labels[traj_indices], depths[traj_indices]
        if to_pad:
            traj_features, traj_labels, traj_depths, mask = pad_data(traj_features, traj_labels, traj_depths, max_traj_length)
        else:
            mask = []
        all_traj_features.append(traj_features)
        all_traj_labels.append(traj_labels)
        all_traj_depths.append(traj_depths)
        all_masks.append(mask)
    return all_traj_features, all_traj_labels, all_traj_depths, all_masks


def _relabel(labels, traj_features_indices, unique_trajs, set_scratching_to_nca, set_post_stn_to_nca,
             set_post_thal_nca_to_two):
    if set_post_thal_nca_to_two:
        labels = label_ncas_by_position(labels, traj_features_indices, unique_trajs)
    return merge_into_nca(labels, set_scratching_to_nca, set_post_stn_to_nca)


def reshape_features_by_traj(all_features, settings, to_pad=True, set_scratching_to_nca=True, set_post_stn_to_nca=True,
                             set_post_thal_nca_to_two=False):
    """Split the loaded data into per-trajectory lists.

    Args:
        all_features: output of :func:`get_all_features`.
        to_pad: zero-pad every trajectory to the length of the longest one (train and test together).
        set_scratching_to_nca, set_post_stn_to_nca: merge these labels into NCA (0).
        set_post_thal_nca_to_two: give NCA below the thalamus label 2 (and below the STN label 4).

    Returns a dict. For the training set: 'features', 'labels', 'depths', 'mask' (lists with one entry
    per trajectory), 'traj_idx' (trajectory ids), 'unique_labels', 'feature_indices', 'target',
    'is_padded'. The same with a 'test_' prefix for the test set ('test_masks' for the masks), or empty
    lists without a test set.
    """
    traj_features_indices, unique_trajs, features, labels, depths = extract_from_all_features(all_features, 'train')
    labels = _relabel(labels, traj_features_indices, unique_trajs, set_scratching_to_nca, set_post_stn_to_nca,
                      set_post_thal_nca_to_two)
    max_traj_length = Counter(traj_features_indices).most_common(1)[0][1]  # number of sites in the longest trajectory
    unique_labels = np.unique(labels)
    logger.info('Labels present: %s', unique_labels)
    if settings['IS_TEST_SET']:
        test_traj_features_indices, test_unique_trajs, test_features, test_labels, test_depths = (
            extract_from_all_features(all_features, 'test'))
        test_labels = _relabel(test_labels, test_traj_features_indices, test_unique_trajs, set_scratching_to_nca,
                               set_post_stn_to_nca, set_post_thal_nca_to_two)
        max_traj_test_length = Counter(test_traj_features_indices).most_common(1)[0][1]
        max_traj_length = np.max([max_traj_length, max_traj_test_length])

    traj_features, traj_labels, traj_depths, masks = segment_data_trajs(
        features, labels, unique_trajs, traj_features_indices, depths, max_traj_length, to_pad)

    if settings['IS_TEST_SET']:
        # padded to the same length as the training set
        test_traj_features, test_traj_labels, test_traj_depths, test_masks = segment_data_trajs(
            test_features, test_labels, test_unique_trajs, test_traj_features_indices, test_depths,
            max_traj_length, to_pad)
        test_targets = all_features['unpacked_features_test']['target']
    else:
        test_traj_features, test_traj_labels, test_traj_depths, test_masks, test_unique_trajs, test_targets = [], [], [], [], [], []

    return {'features': traj_features, 'labels': traj_labels, 'traj_idx': unique_trajs, 'is_padded': to_pad,
            'mask': masks, 'feature_indices': all_features['all_features_indices'], 'unique_labels': unique_labels,
            'depths': traj_depths, 'target': all_features['unpacked_features_train']['target'], 'test_features':
            test_traj_features, 'test_labels': test_traj_labels, 'test_traj_idx': test_unique_trajs,
            'test_depths': test_traj_depths, 'test_masks': test_masks, 'test_target': test_targets}


def load_trajectories(settings):
    """Load the data and arrange it by trajectory, with the label scheme the algorithm trains on.

    LSTM_HO: trajectories are zero-padded; scratching is NCA. With DISTINCT_NCA_CLASSES the three NCA
    segments keep separate labels (0, 2, 4), otherwise all NCA is 0.
    SVM-GHMM: trajectories keep their own length; all NCA and scratching is 0.
    """
    all_features = get_all_features(settings, get_file_names(settings))
    if settings['ALGORITHM'] == LSTM_HO:
        if settings['DISTINCT_NCA_CLASSES']:
            return reshape_features_by_traj(all_features, settings, to_pad=True, set_scratching_to_nca=True,
                                            set_post_stn_to_nca=False, set_post_thal_nca_to_two=True)
        return reshape_features_by_traj(all_features, settings, to_pad=True, set_scratching_to_nca=True,
                                        set_post_stn_to_nca=True, set_post_thal_nca_to_two=False)
    if settings['ALGORITHM'] == SVM_GHMM:
        return reshape_features_by_traj(all_features, settings, to_pad=False, set_scratching_to_nca=True,
                                        set_post_stn_to_nca=True, set_post_thal_nca_to_two=False)
    raise ValueError(f"Cannot train algorithm {settings['ALGORITHM']!r}")


def split_by_trajectory(values, traj_idx):
    """Site-level array -> list with one array per trajectory, in order of trajectory id."""
    return [values[traj_idx == traj] for traj in np.unique(traj_idx)]
