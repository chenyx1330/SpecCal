"""Loads a trained model checkpoint and makes predictions on a dataset."""

from src.chemprop_wrapper.chemprop_IR.chemprop.parsing import parse_fingerprint_args
from src.chemprop_wrapper.chemprop_IR.chemprop.train import create_fingerprints

if __name__ == '__main__':
    args = parse_fingerprint_args()
    create_fingerprints(args)
