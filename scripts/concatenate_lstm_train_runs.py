"""Combine the per-iteration LSTM_HO cross-validation runs of a cluster job into one results folder.

On the cluster every cross-validation iteration runs as its own job (``--iteration i``), producing one
results folder per iteration whose name ends in ``_<i>``. This script loads iterations 0..N-1 and saves
them, gzip-compressed, as a single results folder with one entry per iteration.

    python scripts/concatenate_lstm_train_runs.py INPUT_FOLDER OUTPUT_FOLDER [--num_iters 100]
"""

import argparse
import gzip
import os
import re
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from divide_and_conquer.results_io import RESULT_FILES  # noqa: E402

ITERATION_SUFFIX = re.compile(r'.*_([0-9]+)$')


def find_iteration_folders(parent_folder, num_iters):
    folders = [f for f in os.listdir(parent_folder)
               if os.path.isdir(os.path.join(parent_folder, f)) and ITERATION_SUFFIX.match(f)]
    folders.sort(key=lambda x: int(ITERATION_SUFFIX.match(x).group(1)))
    found = [int(ITERATION_SUFFIX.match(f).group(1)) for f in folders]
    if sorted(found) != list(range(num_iters)):
        missing = sorted(set(range(num_iters)) - set(found))
        extra = sorted(set(found) - set(range(num_iters)))
        raise ValueError(f'Expected iterations 0..{num_iters - 1} once each; missing {missing}, extra {extra}')
    return [os.path.join(parent_folder, f) for f in folders]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('input_folder', help='Folder containing one results folder per iteration.')
    parser.add_argument('output_folder', help='Where to write the combined (.pth.gz) results.')
    parser.add_argument('--num_iters', type=int, default=100)
    args = parser.parse_args(argv)

    folders = find_iteration_folders(args.input_folder, args.num_iters)
    combined = {name: [] for name in RESULT_FILES}
    for folder in folders:
        print(f'loading {folder}')
        for name, file_name in RESULT_FILES.items():
            combined[name].append(torch.load(os.path.join(folder, file_name))[0])  # each job holds one iteration

    os.makedirs(args.output_folder, exist_ok=True)
    for name, file_name in RESULT_FILES.items():
        print(f'saving {name}')
        with gzip.open(os.path.join(args.output_folder, file_name + '.gz'), 'wb') as file:
            torch.save(combined[name], file)


if __name__ == '__main__':
    main()
