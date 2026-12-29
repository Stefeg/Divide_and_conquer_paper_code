import unittest

import numpy as np
import torch

from divide_and_conquer.regions import (label_ncas_by_position, label_ncas_serially, make_regions_continuous,
                                        merge_into_nca)


class MakeRegionsContinuousTest(unittest.TestCase):
    def check(self, preds, strategy, expected):
        result = make_regions_continuous(torch.tensor(preds), strategy)
        self.assertEqual(result.tolist(), expected)

    def test_fills_gaps_in_thalamus_and_stn(self):
        self.check([0, 1, 0, 1, 0, 3, 0, 3, 0, 0], 'thal_to_nca', [0, 1, 1, 1, 0, 3, 3, 3, 0, 0])

    def test_last_site_is_never_overwritten(self):
        # the fill stops before the final site, as in the paper's runs
        self.check([0, 3, 0, 3], 'thal_to_nca', [0, 3, 3, 3])
        self.check([0, 3, 0, 0, 3], 'thal_to_nca', [0, 3, 3, 3, 3])
        self.check([0, 3, 0, 0, 0, 3], 'thal_to_nca', [0, 3, 3, 3, 3, 3])

    def test_no_regions_is_unchanged(self):
        self.check([0, 0, 0], 'thal_to_nca', [0, 0, 0])

    def test_thalamus_below_stn(self):
        preds = [0, 3, 3, 0, 1, 0, 0]
        self.check(preds, 'thal_to_nca', [0, 3, 3, 0, 0, 0, 0])
        self.check(preds, 'thal_to_thal', [0, 3, 3, 1, 1, 0, 0])  # the gap below the STN becomes thalamus
        self.check(preds, 'thal_to_stn', [0, 3, 3, 3, 3, 0, 0])
        self.check(preds, 'stn_to_thal', [0, 1, 1, 0, 1, 0, 0])

    def test_input_is_not_modified(self):
        preds = torch.tensor([0, 1, 0, 1, 0])
        make_regions_continuous(preds, 'thal_to_nca')
        self.assertEqual(preds.tolist(), [0, 1, 0, 1, 0])


class LabelTransformsTest(unittest.TestCase):
    def test_merge_into_nca(self):
        labels = np.array([0, 1, 3, 4, 5])
        self.assertEqual(merge_into_nca(labels, True, True).tolist(), [0, 1, 3, 0, 0])
        self.assertEqual(merge_into_nca(labels, True, False).tolist(), [0, 1, 3, 4, 0])
        self.assertEqual(labels.tolist(), [0, 1, 3, 4, 5])  # copy

    def test_label_ncas_by_position(self):
        labels = np.array([0, 1, 0, 3, 0, 0, 1, 0, 0, 3])
        traj = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
        result = label_ncas_by_position(labels, traj, np.unique(traj))
        # below the STN the original 0 becomes 4; between thalamus and STN 0 becomes 2
        self.assertEqual(result.tolist(), [0, 1, 2, 3, 4, 0, 1, 2, 2, 3])

    def test_label_ncas_serially(self):
        labels = torch.tensor([0, 1, 0, 3, 0])
        self.assertEqual(label_ncas_serially(labels).tolist(), [0, 1, 2, 3, 4])


if __name__ == '__main__':
    unittest.main()
