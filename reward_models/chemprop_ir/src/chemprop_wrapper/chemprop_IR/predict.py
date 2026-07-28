"""
Loads a trained model checkpoint and makes predictions on a dataset.

This script supports two modes:
1. CSV mode (original): Provide test_path, features_path, checkpoint_dir, and preds_path
   Example: python predict.py --test_path data.csv --features_path features.csv --checkpoint_dir checkpoints --preds_path output.csv

2. Single molecule mode: Provide test_smiles and checkpoint_dir, optionally test_features
   Example: python predict.py --test_smiles "CCO" --checkpoint_dir checkpoints --test_features 0.5 0.3 0.2
"""

import sys
from src.chemprop_wrapper.chemprop_IR.chemprop.parsing import parse_predict_args, parse_single_predict_args
from src.chemprop_wrapper.chemprop_IR.chemprop.train import make_predictions
from src.chemprop_wrapper.chemprop_IR.chemprop.train.predict_single import predict_single


def main():
    # Check if single-molecule mode is being used
    # Single-molecule mode uses --test_smiles instead of --test_path
    if '--test_smiles' in sys.argv:
        print("Running in single-molecule prediction mode...\n")
        args = parse_single_predict_args()
        
        # Make prediction for single molecule
        result = predict_single(
            test_smiles=args.test_smiles,
            test_features=args.test_features,
            checkpoint_dir=args.checkpoint_dir if args.checkpoint_dir else args.checkpoint_paths[0],
            cuda=args.cuda,
            gpu=args.gpu
        )
        
        print("\n" + "="*50)
        print("PREDICTION RESULT")
        print("="*50)
        print(f"SMILES: {args.test_smiles}")
        if args.test_features:
            print(f"Features: {args.test_features}")
        if result is not None:
            print(f"Predictions: {result}")
        else:
            print("Invalid SMILES - prediction failed")
        print("="*50 + "\n")
        
        return result
    
    else:
        # CSV mode (original behavior)
        print("Running in CSV file mode...\n")
        args = parse_predict_args()
        make_predictions(args)


if __name__ == '__main__':
    main()
