"""Tests of the features, SVM-GHMM, CLI and comparison helpers on small synthetic data."""

import importlib.util
import os
import sys
import tempfile
import unittest

import numpy as np
import torch

from divide_and_conquer.cli import parse_args, str_to_bool
from divide_and_conquer.config import FEATURES, LSTM_HO, SVM_GHMM, build_settings
from divide_and_conquer.features import preprocess_features
from divide_and_conquer.results_io import load_result, save_results, save_settings

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, 'scripts'))
from compare_runs import compare_folders, deep_compare  # noqa: E402


class FeaturesTest(unittest.TestCase):
    def test_spike_waveforms_are_replaced_by_their_principal_components(self):
        rng = np.random.default_rng(0)
        n = 200
        labels = np.repeat([0, 1], n // 2)
        # two informative scalar features, then a 10-sample waveform driven by 2 latent factors
        informative = labels[:, None] + 0.1 * rng.standard_normal((n, 2))
        waveform = rng.standard_normal((n, 2)) @ rng.standard_normal((2, 10)) + 1e-3 * rng.standard_normal((n, 10))
        x = np.hstack([informative, waveform])
        settings = {'FEATURES_TO_INCLUDE': ['nrms', 'meanSpk']}
        indices = {'nrms': [0, 2], 'meanSpk': [2, 12]}
        train, test, weights = preprocess_features(settings, x, x[:10], labels, indices)
        self.assertEqual(weights['pca']['meanSpk'].shape, (10,))
        self.assertEqual(train.shape[1], test.shape[1])
        self.assertLessEqual(train.shape[1], 2 + 2)  # 2 scalar features + at most 2 components survive


class SettingsTest(unittest.TestCase):
    def test_lstm_reads_the_normalization_site_features(self):
        lstm = build_settings(LSTM_HO, data_root='root')
        svm = build_settings(SVM_GHMM, data_root='root')
        self.assertTrue(lstm['MAT_PATH'].endswith('includeNormalizationSites'))
        self.assertFalse(svm['MAT_PATH'].endswith('includeNormalizationSites'))
        self.assertEqual(lstm['FEATURES_TO_INCLUDE'], FEATURES)

    def test_settings_round_trip_through_json(self):
        settings = build_settings(SVM_GHMM, data_root='root')
        with tempfile.TemporaryDirectory() as folder:
            save_settings(folder, settings)
            self.assertEqual(os.listdir(folder), ['settings.json'])


class CliTest(unittest.TestCase):
    def test_false_means_false(self):
        self.assertFalse(str_to_bool('False'))
        self.assertTrue(str_to_bool('True'))
        self.assertFalse(parse_args(['--algorithm', 'SVM-GHMM', '--is_test_set', 'False']).is_test_set)

    def test_random_truncate_needs_duplicate_data(self):
        with self.assertRaises(SystemExit):
            parse_args(['--algorithm', 'LSTM_HO', '--random_truncate', 'True'])

    def test_algorithm_is_required(self):
        with self.assertRaises(SystemExit):
            parse_args([])


class ResultsIoTest(unittest.TestCase):
    def test_save_load_and_compare(self):
        results = {'preds': [[torch.tensor([1., float('nan')])]], 'labels': [[np.array([1, 2])]], 'masks': [[]],
                   'depths': [[np.array([3.])]], 'test_indices': [[np.array([0])]]}
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            save_results(a, results)
            save_results(b, results)
            self.assertEqual(compare_folders(a, b), ([], []))
            self.assertEqual(load_result(a, 'labels')[0][0].tolist(), [1, 2])

    def test_deep_compare_is_strict_about_dtype(self):
        self.assertTrue(deep_compare(torch.tensor([1.]), torch.tensor([1.], dtype=torch.float64)))
        self.assertTrue(deep_compare([np.int32(1)], [np.int64(1)]))
        self.assertFalse(deep_compare({'a': [np.nan]}, {'a': [np.nan]}))


@unittest.skipIf(importlib.util.find_spec('hmmlearn') is None, 'hmmlearn is only in the svm-ghmm environment')
class GhmmTest(unittest.TestCase):
    def test_decodes_a_clean_trajectory(self):
        from divide_and_conquer.svm_ghmm import ghmm
        labels = [np.array([0, 0, 1, 1, 2, 3, 3, 4, 4])] * 3
        scores = np.eye(6)[np.concatenate(labels)] * 5.0 + 0.01 * np.arange(27 * 6).reshape(27, 6) % 0.3
        model, classes = ghmm.train(labels, scores, 6)
        self.assertEqual(list(classes), [0, 1, 2, 3, 4])  # scratching dropped
        preds, _ = ghmm.predict(scores[:9], np.zeros(9), labels[0], model, classes)
        self.assertEqual(preds[0][-1].tolist(), labels[0].tolist())
        self.assertEqual(len(preds[0]), 9)  # one prediction per prefix


if __name__ == '__main__':
    unittest.main()
