import unittest

import numpy as np

from divide_and_conquer.evaluation.error_types import check_all_error_types

# One site per mm, from 20 mm above target down to 1 mm above.
DEPTHS = np.arange(20, 0, -1).astype(float)
#               NCA ............ thalamus  NCA      STN ............ NCA
TRUE = np.array([0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 3, 3, 3, 3, 3, 3, 0, 0, 0, 0])


def errors(pred):
    result = check_all_error_types(TRUE, np.array(pred), DEPTHS)
    return {err: result[f'len_{err}'] for err in ('fp', 'ee', 'exe', 'missed')}


class ErrorTypesTest(unittest.TestCase):
    def test_perfect_prediction_has_no_errors(self):
        self.assertEqual(errors(TRUE), {'fp': 0, 'ee': 0, 'exe': 0, 'missed': 0})

    def test_partial_prediction_before_stn_has_no_errors(self):
        self.assertEqual(errors(TRUE[:9]), {'fp': 0, 'ee': 0, 'exe': 0, 'missed': 0})

    def test_stn_predicted_and_left_before_true_entry_is_false_positive(self):
        pred = TRUE[:9].copy()
        pred[4:7] = 3  # STN in the thalamus, then back out, before the true STN is reached
        self.assertEqual(errors(pred)['fp'], DEPTHS[4] - DEPTHS[6])

    def test_early_stn_that_continues_into_true_stn_is_entry_error_not_false_positive(self):
        pred = TRUE.copy()
        pred[4:7] = 3
        result = errors(pred)
        self.assertEqual(result['fp'], 0)
        self.assertEqual(result['ee'], DEPTHS[10] - DEPTHS[4])  # negative: entered too early

    def test_stn_predicted_after_true_exit_is_false_positive(self):
        pred = TRUE.copy()
        pred[10:16] = 0
        pred[17:19] = 3
        self.assertGreater(errors(pred)['fp'], 0)

    def test_late_entry_is_entry_error(self):
        pred = TRUE.copy()
        pred[10:12] = 0  # enters STN two sites late
        result = errors(pred)
        self.assertEqual(result['ee'], DEPTHS[10] - DEPTHS[12])
        self.assertEqual(result['fp'], 0)

    def test_early_exit_is_exit_error(self):
        pred = TRUE.copy()
        pred[14:16] = 0  # leaves STN two sites early
        self.assertEqual(errors(pred)['exe'], DEPTHS[15] - DEPTHS[13])

    def test_missed_stn(self):
        pred = TRUE.copy()
        pred[10:16] = 0
        result = errors(pred)
        self.assertEqual(result['missed'], DEPTHS[10] - DEPTHS[15])
        self.assertEqual(result['ee'], 0)  # a missed region is not also an entry error

    def test_missed_is_only_judged_after_the_true_exit(self):
        pred = TRUE[:14].copy()
        pred[10:14] = 0
        self.assertEqual(errors(pred)['missed'], 0)


if __name__ == '__main__':
    unittest.main()
