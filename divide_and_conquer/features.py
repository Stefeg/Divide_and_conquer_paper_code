"""Feature preprocessing, fitted on the training set and applied to the test set.

1. Standardize every feature.
2. Replace each mean-spike waveform feature ('meanSpk', 'normMeanSpk') by its principal components
   covering 99% of the variance, then standardize again.
3. Keep only the features whose one-way ANOVA across classes has p < 0.05.
"""

import logging

import numpy as np
from sklearn.decomposition import PCA
from sklearn.feature_selection import f_classif
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)

SPIKE_WAVEFORM_FEATURES = ["meanSpk", "normMeanSpk"]
PCA_VARIANCE_TO_KEEP = 0.99
FEATURE_SELECTION_P_VALUE = 0.05


def do_pca(spk_features_train, spk_features_test, percentage_variance):
    """Project spike waveforms onto the first principal components that cover ``percentage_variance``.

    Args:
        spk_features_train, spk_features_test: num_sites x num_samples_in_spike arrays. The PCA is
            fitted on the training set only.

    Returns:
        The projected train and test features, and one weight per waveform sample: the components'
        loadings weighted by their explained variance (used to plot which part of the spike matters).
    """
    pca = PCA().fit(spk_features_train)
    cumulative_var_ratio = np.cumsum(pca.explained_variance_ratio_)
    pca_feature_indices = np.arange(0, np.argwhere(cumulative_var_ratio >= percentage_variance)[0])
    pcas_to_use = pca.components_[pca_feature_indices]
    logger.info('Number of PCs: %d', len(pca_feature_indices))

    train_features = np.matmul(spk_features_train, pcas_to_use.T)
    test_features = np.matmul(spk_features_test, pcas_to_use.T)
    pca_summed_weights = np.matmul(pcas_to_use.T, pca.explained_variance_ratio_[pca_feature_indices])
    return train_features, test_features, pca_summed_weights


def standardize_features(train_features, test_features):
    scaler = StandardScaler()
    return scaler.fit_transform(train_features), scaler.transform(test_features)


def do_spike_pca(features_to_include, feature_indices, train_features, test_features,
                 percentage_variance=PCA_VARIANCE_TO_KEEP):
    """Replace the spike waveform columns by their principal components, then standardize everything.

    The components are appended after the other features. Returns the new train and test features and
    ``{'pca': {feature name: per-sample weights}}``.
    """
    indices_to_remove = []
    all_weights = {"pca": {}}
    for spk_feat in SPIKE_WAVEFORM_FEATURES:
        if spk_feat in features_to_include:
            start_idx, end_idx = feature_indices[spk_feat]
            train_spk_features, test_spk_features, pcas_weights = do_pca(
                train_features[:, start_idx:end_idx], test_features[:, start_idx:end_idx], percentage_variance)
            train_features = np.hstack((train_features, train_spk_features))
            test_features = np.hstack((test_features, test_spk_features))
            all_weights["pca"][spk_feat] = pcas_weights
            indices_to_remove.extend(np.arange(start_idx, end_idx))

    train_features = np.delete(train_features, indices_to_remove, axis=1)
    test_features = np.delete(test_features, indices_to_remove, axis=1)
    train_features, test_features = standardize_features(train_features, test_features)
    return train_features, test_features, all_weights


def select_features(train_features, test_features, train_labels):
    """Keep the features whose ANOVA F-test across the training classes has p < 0.05."""
    _, p_values = f_classif(train_features, train_labels)
    selected_features = np.where(p_values < FEATURE_SELECTION_P_VALUE)[0]
    return train_features[:, selected_features], test_features[:, selected_features]


def preprocess_features(settings, x_train, x_test, y_train, feature_indices):
    """Standardize, PCA the spike waveforms and select features. Returns (train, test, weights)."""
    train_features, test_features = standardize_features(x_train, x_test)
    train_features, test_features, all_weights = do_spike_pca(settings['FEATURES_TO_INCLUDE'], feature_indices,
                                                              train_features, test_features)
    train_features, test_features = select_features(train_features, test_features, y_train)
    return train_features, test_features, all_weights
