import unittest

import numpy as np
import torch

from divide_and_conquer.lstm.model import LSTMModel
from divide_and_conquer.lstm.training import (build_model, duplicate_data, encode_labels, make_loader,
                                              predict_first_sites, zero_pad_truncated_tensors)


class EncodeLabelsTest(unittest.TestCase):
    def test_maps_region_labels_to_contiguous_classes(self):
        train, test = encode_labels(np.array([0, 1, 3, 2]), np.array([3, 1, 0]))
        self.assertEqual(train.tolist(), [0, 1, 2, 0])  # post-thalamic NCA (2) is NCA
        self.assertEqual(test.tolist(), [2, 1, 0])


class ModelTest(unittest.TestCase):
    def test_padding_gives_zero_output_and_does_not_affect_real_sites(self):
        torch.manual_seed(0)
        model = LSTMModel(input_size=3, hidden_size=4, output_size=3, num_layers=1)
        x = torch.randn(1, 6, 3)
        mask = torch.tensor([[1, 1, 1, 1, 0, 0]], dtype=torch.float32)
        out = model(x, mask)
        self.assertTrue(torch.all(out[0, 4:] == 0))
        x_changed_padding = x.clone()
        x_changed_padding[0, 4:] = 100
        self.assertTrue(torch.equal(out, model(x_changed_padding, mask)))

    def test_unknown_optimizer_raises(self):
        with self.assertRaises(ValueError):
            build_model(3, 3, hidden_size=4, num_layers=1, lr=0.1, optimizer='rmsprop')


class LoaderTest(unittest.TestCase):
    def setUp(self):
        self.max_len = 5
        # two trajectories, of 5 and 3 real sites
        self.features = np.arange(20, dtype=float).reshape(10, 2)
        self.labels = np.zeros(10, dtype=int)
        self.masks = np.array([1, 1, 1, 1, 1, 1, 1, 1, 0, 0])

    def test_num_sites_truncates_masks_without_touching_input(self):
        loader, _ = make_loader(self.features, self.labels, self.masks, self.max_len, num_sites=2, batch_size=8)
        _, _, mask = next(iter(loader))
        self.assertEqual(mask.tolist(), [[1, 1, 0, 0, 0], [1, 1, 0, 0, 0]])
        self.assertEqual(self.masks.tolist(), [1, 1, 1, 1, 1, 1, 1, 1, 0, 0])

    def test_predictions_are_padded_back_to_full_length(self):
        loader, depths = make_loader(self.features, self.labels, self.masks, self.max_len, num_sites=2,
                                     depths=np.arange(10.), batch_size=8)
        model = LSTMModel(input_size=2, hidden_size=3, output_size=3, num_layers=1)
        preds, batch_depths, labels, masks = predict_first_sites(model, loader, 8, 2, depths)
        self.assertEqual(preds[0].shape, (2, 5))
        self.assertEqual(preds[0].dtype, torch.float32)  # zero padding makes them float, as saved
        self.assertTrue(torch.equal(batch_depths[0], depths))

    def test_zero_pad_restores_shape(self):
        padded = zero_pad_truncated_tensors(torch.ones(2, 3, dtype=torch.long), torch.zeros(2, 5))
        self.assertEqual(padded.tolist(), [[1, 1, 1, 0, 0], [1, 1, 1, 0, 0]])

    def test_duplicate_data_gives_copies_new_trajectory_ids(self):
        data = {'train_features': self.features, 'train_labels': self.labels, 'train_mask': self.masks,
                'train_traj_idx': np.repeat([0, 1], 5)}
        duplicate_data(data, dup_num=3)
        self.assertEqual(data['train_features'].shape, (30, 2))
        self.assertEqual(np.unique(data['train_traj_idx']).tolist(), [0, 1, 2, 3, 4, 5])
        self.assertEqual(data['dup_num'], 3)


if __name__ == '__main__':
    unittest.main()


class ApplyChosenConfigTest(unittest.TestCase):
    def setUp(self):
        import pandas as pd
        self.top_configs = pd.DataFrame({
            'f1_score': [0.9, 0.8, 0.7],
            'config/batch_size': [64, 32, 32],
            'config/hidden_size': [128, 16, 16],
            'config/lr': [1e-2, 1e-4, 1e-4],
            'config/epochs': [10, 20, 20],
            'config/num_layers': [1, 2, 2],
            'config/bidirectional': [False, True, True],
            'config/optimizer': [torch.optim.Adam, torch.optim.SGD, torch.optim.SGD],
            'config/dropout': [0.0, 0.3, 0.3],
        })

    def apply(self, average):
        from divide_and_conquer.lstm.tuning import apply_chosen_config
        settings = {'AVERAGE_CONFIG': average}
        apply_chosen_config(settings, self.top_configs)
        return settings

    def test_takes_the_best_row(self):
        settings = self.apply(average=False)
        self.assertEqual((settings['BATCH_SIZE'], settings['LAYER_SIZE'], settings['OPTIMIZER']), (64, 128, 'adam'))

    def test_average_takes_most_common_values(self):
        settings = self.apply(average=True)
        self.assertEqual(settings['BATCH_SIZE'], 32)  # from batch sizes, not hidden sizes (16)
        self.assertEqual((settings['LAYER_SIZE'], settings['NUM_EPOCHS'], settings['OPTIMIZER']), (16, 20, 'sgd'))
        self.assertAlmostEqual(settings['LEARNING_RATE'], 10 ** (-10 / 3))
        self.assertAlmostEqual(settings['DROPOUT'], 0.2)
