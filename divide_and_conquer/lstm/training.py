"""Training the LSTM and predicting trajectories site by site.

Data arrive as site-level arrays in which every trajectory is zero-padded to ``max_len`` sites (see
:func:`divide_and_conquer.data.reshape_features_by_traj`), so a 2D (num_trajs * max_len, num_features)
array reshapes to (num_trajs, max_len, num_features).

Prediction mimics surgery: for every n from NUM_CALIBRATION_SITES to max_len - 1, each test trajectory is
cut to its first n sites and the model labels those n sites.
"""

import logging
import random

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from divide_and_conquer.config import NUM_CALIBRATION_SITES
from divide_and_conquer.lstm.model import LSTMModel
from divide_and_conquer.regions import NCA, POST_THAL_NCA

logger = logging.getLogger(__name__)

NUM_DUPLICATES = 10  # copies of the training set made when settings['DUPLICATE_DATA']
MIN_TRUNCATED_LENGTH = 10  # shortest trajectory produced by random truncation


# ---------------------------------------------------------------------------------------------------
# Labels and data
# ---------------------------------------------------------------------------------------------------

def encode_labels(train_labels, test_labels):
    """Map labels to 0..n-1 as the LSTM needs: NCA 0, thalamus 1, STN 2 (from 0, 1, 3).

    Post-thalamic NCA (2), if present, is merged into NCA first. The mapping is built from the training
    labels. Returns new arrays.
    """
    train_labels = np.where(train_labels == POST_THAL_NCA, NCA, train_labels)
    test_labels = np.where(test_labels == POST_THAL_NCA, NCA, test_labels)
    label_mapping = {old: new for new, old in enumerate(sorted(np.unique(train_labels)))}
    train_labels = np.array([label_mapping[label] for label in train_labels])
    test_labels = np.array([label_mapping[label] for label in test_labels])
    return train_labels, test_labels


def duplicate_data(data_for_classification, dup_num=NUM_DUPLICATES):
    """Tile the training set ``dup_num`` times, giving each copy its own trajectory ids. In place.

    Combined with random truncation, the copies (all but the first) are cut to random lengths, so the
    model sees partial trajectories as it will during surgery.
    """
    data_for_classification['train_features'] = np.tile(data_for_classification['train_features'], (dup_num, 1))
    data_for_classification['train_labels'] = np.tile(data_for_classification['train_labels'], dup_num)
    data_for_classification['train_mask'] = np.tile(data_for_classification['train_mask'], dup_num)
    data_for_classification['train_traj_idx'] = (data_for_classification['train_traj_idx']).astype(np.int32)
    max_traj_idx = max(data_for_classification['train_traj_idx'])
    expanded_trajs = data_for_classification['train_traj_idx'].copy().tolist()
    for i in range(1, dup_num):
        expanded_trajs.extend(data_for_classification['train_traj_idx'] + i * (max_traj_idx + 1))
    data_for_classification['train_traj_idx'] = np.array(expanded_trajs)
    data_for_classification['dup_num'] = dup_num
    return data_for_classification


def maybe_duplicate_data(data_for_classification, settings):
    if settings['DUPLICATE_DATA']:
        return duplicate_data(data_for_classification)
    data_for_classification['dup_num'] = None
    return data_for_classification


def generate_random_lengths(traj_lens, num_duplicates):
    """Keep the first copy of the training set whole; draw a random length for every other trajectory."""
    new_list = []
    first_copy_trajs = len(traj_lens) / num_duplicates
    for i, traj_len in enumerate(traj_lens):
        if i < first_copy_trajs:
            new_list.append(traj_len)
        else:
            new_list.append(random.randint(MIN_TRUNCATED_LENGTH, traj_len))
    return new_list


def make_loader(features, labels, masks, max_len, num_sites=None, depths=None, batch_size=32,
                random_truncation=False, num_duplicates=None):
    """Arrange site-level arrays by trajectory and wrap them in an (unshuffled) DataLoader.

    Args:
        num_sites: if given, mask every trajectory down to its first ``num_sites`` sites.
        depths: optional site depths; returned as a (num_trajs, max_len) tensor.
        random_truncation: cut the duplicated trajectories to random lengths (training only).

    Returns:
        The loader, yielding (features, labels, mask) batches, and the depths tensor (or None).
    """
    num_trajs = int(features.shape[0] / max_len)
    num_features = features.shape[1]
    stacked_features = features.reshape(num_trajs, max_len, num_features)
    concatenated_labels = labels.reshape(num_trajs, max_len)
    concatenated_masks = np.array(masks).reshape(num_trajs, max_len)
    if depths is not None:
        concatenated_depths = np.array(depths).reshape(num_trajs, max_len)

    if num_sites is not None:
        for mask in concatenated_masks:
            if num_sites < mask.sum():
                mask[:num_sites] = 1
                mask[num_sites:] = 0
    elif random_truncation:
        # Kept as it produced the paper's results: the length is the index of the last real site,
        # so even the untruncated first copy loses its final site here.
        traj_lens = [np.where(np.array(mask) == 1)[0][-1] for mask in concatenated_masks]
        rand_lens = generate_random_lengths(traj_lens, num_duplicates)
        for i, rand_len in enumerate(rand_lens):
            concatenated_masks[i][rand_len:] = 0

    features_tensor = torch.tensor(stacked_features, dtype=torch.float32)
    labels_tensor = torch.tensor(concatenated_labels, dtype=torch.long)
    masks_tensor = torch.tensor(concatenated_masks, dtype=torch.float32)
    depths_tensor = torch.tensor(concatenated_depths, dtype=torch.float32) if depths is not None else None

    data_loader = DataLoader(TensorDataset(features_tensor, labels_tensor, masks_tensor),
                             batch_size=batch_size, shuffle=False)
    return data_loader, depths_tensor


# ---------------------------------------------------------------------------------------------------
# Model, training and prediction
# ---------------------------------------------------------------------------------------------------

OPTIMIZERS = {'ADAM': optim.Adam, 'SGD': optim.SGD, 'ADAMW': optim.AdamW}


def build_model(num_features, num_classes, hidden_size, num_layers, lr, dropout=0, bidirectional=False,
                optimizer='adam'):
    """Create the model, its loss and its optimizer ('adam', 'sgd' or 'adamw')."""
    if optimizer.upper() not in OPTIMIZERS:
        raise ValueError(f'Optimizer {optimizer!r} not implemented; expected one of {list(OPTIMIZERS)}')
    model = LSTMModel(input_size=num_features, hidden_size=hidden_size, output_size=num_classes,
                      num_layers=num_layers, dropout=dropout, bidirectional=bidirectional)
    criterion = nn.CrossEntropyLoss()
    return model, criterion, OPTIMIZERS[optimizer.upper()](model.parameters(), lr=lr)


def get_masked_loss(mask, loss):
    """Weight ``loss`` by the mask and normalize by the number of real sites.

    Note: ``criterion`` averages over all sites, so ``loss`` is a scalar and this returns ``loss``
    itself (up to rounding); padded sites are therefore included in the training loss. Kept as it
    produced the paper's results.
    """
    masked_loss = loss * mask.reshape(-1)
    return masked_loss.sum() / mask.sum()


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train_epoch(model, train_loader, optimizer, criterion, num_classes):
    """One pass over the training data. Returns the mean batch loss."""
    device = get_device()
    model = model.to(device)
    model.train()
    running_loss = 0.0
    for inputs, labels, mask in train_loader:
        inputs, labels, mask = inputs.to(device), labels.to(device), mask.to(device)
        optimizer.zero_grad()
        outputs = model(inputs, mask)
        loss = criterion(outputs.view(-1, num_classes), labels.view(-1))
        masked_loss = get_masked_loss(mask, loss)
        masked_loss.backward()
        optimizer.step()
        running_loss += masked_loss.item()
    return running_loss / len(train_loader)


def zero_pad_truncated_tensors(truncated_tensor, untruncated_tensor):
    """Zero-pad ``truncated_tensor`` back to the shape of ``untruncated_tensor`` (along one dimension).

    The padding is float32, so a padded integer tensor comes back as float32; saved predictions and
    labels therefore have dtype float32.
    """
    shape_diff = tuple(s2 - s1 for s1, s2 in zip(truncated_tensor.shape, untruncated_tensor.shape))
    non_zero_index = torch.nonzero(torch.tensor(shape_diff))
    assert len(non_zero_index) <= 1
    if len(non_zero_index) == 0:  # not truncated
        return truncated_tensor
    zero_tensor_shape = np.array(truncated_tensor.shape)
    truncated_dim = non_zero_index.squeeze().item()
    zero_tensor_shape[truncated_dim] = shape_diff[truncated_dim]
    zero_tensor = torch.zeros(tuple(zero_tensor_shape))
    return torch.cat((truncated_tensor, zero_tensor), dim=truncated_dim)


def predict_first_sites(model, loader, batch_size, num_sites, depths_tensor=None):
    """Predict every trajectory from its first ``num_sites`` sites only.

    Returns per-batch lists of predictions, depths, labels and masks, each zero-padded back to the full
    trajectory length (depths are only collected when ``depths_tensor`` is given).
    """
    device = get_device()
    model.to(device)
    model.eval()
    all_predicted, all_depths, all_labels, all_masks = [], [], [], []
    with torch.no_grad():
        for batch_idx, (inputs, labels, mask) in enumerate(loader):
            inputs, labels, mask = inputs.to(device), labels.to(device), mask.to(device)
            start_idx = batch_idx * batch_size
            end_idx = start_idx + inputs.to("cpu").size(0)

            mask_trunc = mask[:, :num_sites]
            labels_trunc = labels[:, :num_sites]
            outputs = model(inputs[:, :num_sites, :], mask_trunc)
            _, predicted = torch.max(outputs, 2)  # predicted class at each site

            mask = zero_pad_truncated_tensors(mask_trunc, mask)
            labels = zero_pad_truncated_tensors(labels_trunc, labels)
            predicted = zero_pad_truncated_tensors(predicted, labels)

            all_predicted.append(predicted)
            if depths_tensor is not None:
                all_depths.append(depths_tensor[start_idx:end_idx])
            all_labels.append(labels)
            all_masks.append(mask)
    return all_predicted, all_depths, all_labels, all_masks


def train_and_predict(data_for_classification, settings):
    """Train the LSTM with the chosen hyperparameters and predict the test trajectories site by site.

    Uses the hyperparameters in ``settings`` (set by the search) and the keys of
    ``data_for_classification`` described in :func:`divide_and_conquer.pipeline.prepare_for_classification`.

    Returns (predictions, labels, masks, depths): lists with one entry per number of sites
    (NUM_CALIBRATION_SITES .. max_len - 1), each a list of per-batch tensors.
    """
    train_labels = data_for_classification['train_labels']
    test_labels = data_for_classification['test_labels']
    if not settings['DISTINCT_NCA_CLASSES']:
        train_labels, test_labels = encode_labels(train_labels, test_labels)
    train_features = data_for_classification['train_features']
    max_len = data_for_classification['max_len']
    num_classes = max(train_labels) + 1
    batch_size = settings['BATCH_SIZE']

    model, criterion, optimizer = build_model(train_features.shape[1], num_classes,
                                              hidden_size=settings['LAYER_SIZE'], num_layers=settings['NUM_LAYERS_LSTM'],
                                              lr=settings['LEARNING_RATE'], dropout=settings['DROPOUT'],
                                              bidirectional=settings['BIDIRECTIONAL'], optimizer=settings['OPTIMIZER'])
    train_loader, _ = make_loader(train_features, train_labels, data_for_classification['train_mask'], max_len,
                                  batch_size=batch_size, random_truncation=settings['RANDOM_TRUNCATE'],
                                  num_duplicates=data_for_classification['dup_num'])
    for epoch in range(settings['NUM_EPOCHS']):
        loss = train_epoch(model, train_loader, optimizer, criterion, num_classes)
        logger.info('Epoch %d: training loss %.4f', epoch, loss)

    all_predicted, all_true, all_masks, all_depths = [], [], [], []
    for num_sites in np.arange(NUM_CALIBRATION_SITES, max_len):
        test_loader, depths_tensor = make_loader(data_for_classification['test_features'], test_labels,
                                                 data_for_classification['test_mask'], max_len, num_sites=num_sites,
                                                 depths=data_for_classification['test_depths'], batch_size=batch_size)
        predicted, depths, labels, mask = predict_first_sites(model, test_loader, batch_size, num_sites, depths_tensor)
        all_true.append(labels)
        all_masks.append(mask)
        all_depths.append(depths)
        all_predicted.append(predicted)
    return all_predicted, all_true, all_masks, all_depths
