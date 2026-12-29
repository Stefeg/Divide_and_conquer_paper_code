"""Check that two results folders hold identical results, file by file.

    python scripts/compare_runs.py RESULTS_FOLDER_A RESULTS_FOLDER_B

Result files (.pth, .pth.gz, .mat, metadata.json) must match exactly: same types, dtypes, shapes and
values (NaN equals NaN). settings.json is compared key by key; keys present in only one file are listed
but are not a failure, because older versions of the code wrote settings that have since been removed.
Older settings.json files (a sequence of JSON objects) are read too. Exits with status 1 on any difference.
"""

import argparse
import gzip
import json
import math
import os
import sys

import numpy as np
import scipy.io
import torch

MAT_HEADER_KEYS = ('__header__', '__version__', '__globals__')


def _is_nan(x):
    return isinstance(x, (float, np.floating)) and math.isnan(x)


def deep_compare(a, b, path='', diffs=None):
    """Recursively compare two objects; returns a list of human-readable differences."""
    if diffs is None:
        diffs = []
    if type(a) is not type(b):
        diffs.append(f'{path}: type {type(a).__name__} != {type(b).__name__}')
        return diffs
    if isinstance(a, torch.Tensor):
        if a.dtype != b.dtype or a.shape != b.shape:
            diffs.append(f'{path}: tensor {a.dtype}{tuple(a.shape)} != {b.dtype}{tuple(b.shape)}')
        elif not bool(((a == b) | (torch.isnan(a) & torch.isnan(b)) if a.is_floating_point() else (a == b)).all()):
            diffs.append(f'{path}: tensor values differ ({int((a != b).sum())} elements)')
    elif isinstance(a, np.ndarray):
        if a.dtype != b.dtype or a.shape != b.shape:
            diffs.append(f'{path}: array {a.dtype}{a.shape} != {b.dtype}{b.shape}')
        elif a.dtype == object:
            for idx in np.ndindex(a.shape):
                deep_compare(a[idx], b[idx], f'{path}{list(idx)}', diffs)
        elif not np.array_equal(a, b, equal_nan=a.dtype.kind in 'fc'):
            diffs.append(f'{path}: array values differ')
    elif isinstance(a, dict):
        if list(a.keys()) != list(b.keys()):
            diffs.append(f'{path}: keys {list(a.keys())} != {list(b.keys())}')
        for key in a.keys() & b.keys():
            deep_compare(a[key], b[key], f'{path}[{key!r}]', diffs)
    elif isinstance(a, (list, tuple)):
        if len(a) != len(b):
            diffs.append(f'{path}: length {len(a)} != {len(b)}')
        for i, (x, y) in enumerate(zip(a, b)):
            deep_compare(x, y, f'{path}[{i}]', diffs)
    elif _is_nan(a) and _is_nan(b):
        pass
    elif a != b:
        diffs.append(f'{path}: {a!r} != {b!r}')
    return diffs


def load_any(path):
    if path.endswith('.pth.gz'):
        with gzip.open(path, 'rb') as file:
            return torch.load(file)
    if path.endswith('.pth'):
        return torch.load(path)
    if path.endswith('.mat'):
        return {k: v for k, v in scipy.io.loadmat(path).items() if k not in MAT_HEADER_KEYS}
    if path.endswith('.json'):
        return read_json_objects(path)
    with open(path, 'rb') as file:  # any other file (logs, pickles): compare the raw bytes
        return file.read()


def read_json_objects(path):
    """Read a JSON file, or a file of several concatenated JSON objects (merged into one dict)."""
    with open(path) as file:
        text = file.read()
    decoder, merged, pos = json.JSONDecoder(), {}, 0
    while pos < len(text):
        while pos < len(text) and text[pos].isspace():
            pos += 1
        if pos == len(text):
            break
        obj, pos = decoder.raw_decode(text, pos)
        merged.update(obj)
    return merged


def compare_folders(folder_a, folder_b):
    """Returns (differences, notes). Differences are failures; notes are informational."""
    diffs, notes = [], []
    files_a, files_b = set(os.listdir(folder_a)), set(os.listdir(folder_b))
    for name in sorted(files_a ^ files_b):
        diffs.append(f'{name}: only in {folder_a if name in files_a else folder_b}')
    for name in sorted(files_a & files_b):
        a, b = load_any(os.path.join(folder_a, name)), load_any(os.path.join(folder_b, name))
        if name == 'settings.json':
            for key in sorted(a.keys() ^ b.keys()):
                notes.append(f'settings.json: {key!r} only in {"A" if key in a else "B"}')
            for key in a.keys() & b.keys():
                deep_compare(a[key], b[key], f'settings.json[{key!r}]', diffs)
        else:
            deep_compare(a, b, name, diffs)
    return diffs, notes


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('folder_a')
    parser.add_argument('folder_b')
    args = parser.parse_args(argv)
    diffs, notes = compare_folders(args.folder_a, args.folder_b)
    for note in notes:
        print(f'note: {note}')
    for diff in diffs:
        print(f'DIFFERENT: {diff}')
    print('IDENTICAL' if not diffs else f'{len(diffs)} difference(s)')
    return 1 if diffs else 0


if __name__ == '__main__':
    sys.exit(main())
