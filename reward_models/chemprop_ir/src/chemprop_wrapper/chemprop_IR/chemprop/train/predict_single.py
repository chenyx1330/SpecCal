"""Makes predictions for a single molecule (SMILES + features) without using CSV files."""

from argparse import Namespace
from typing import List, Optional

import numpy as np
import torch

from .predict import predict
from src.chemprop_wrapper.chemprop_IR.chemprop.data import MoleculeDataset, StandardScaler, MoleculeDatapoint
from src.chemprop_wrapper.chemprop_IR.chemprop.utils import load_args, load_checkpoint, load_scalers


def predict_single(test_smiles: str,
                   test_features: Optional[List[float]],
                   models=None,
                   train_args=None,
                   scaler=None,
                   features_scaler=None,
                   checkpoint_dir: str = None,
                   cuda: bool = True,
                   gpu: Optional[int] = None) -> Optional[List[float]]:
    """
    Makes a prediction for a single molecule.
    :param test_smiles: SMILES string of the molecule to predict on
    :param test_features: Optional list of additional features for the molecule
    :param checkpoint_dir: Directory containing model checkpoints to ensemble
    :param cuda: Whether to use CUDA
    :param gpu: Which GPU to use (if cuda is True)
    :return: A list of predictions for the molecule (one per task), or None if SMILES is invalid
    """
    if gpu is not None and cuda:
        torch.cuda.set_device(gpu)

    # 如果传入了模型和参数，则直接用这些
    if models is not None :
        use_loaded = True
    else:
        use_loaded = False

    if not use_loaded:
        print('Loading training args...')
        import os
        from pathlib import Path
        checkpoint_paths = []
        checkpoint_path = Path(checkpoint_dir)
        if checkpoint_path.is_file() and str(checkpoint_path).endswith('.pt'):
            checkpoint_paths.append(str(checkpoint_path))
        elif checkpoint_path.is_dir():
            checkpoint_paths = [str(p) for p in checkpoint_path.glob('*.pt')]
        if not checkpoint_paths:
            raise ValueError(f"No checkpoint files found in {checkpoint_dir}")
        checkpoint_paths = sorted(checkpoint_paths)
        scaler, features_scaler = load_scalers(checkpoint_paths[0])
        train_args = load_args(checkpoint_paths[0])
        from src.chemprop_wrapper.chemprop_IR.chemprop.utils import load_checkpoint
        models = [load_checkpoint(cp, cuda=cuda) for cp in checkpoint_paths]

    print('Creating data point...')
    placeholder_targets = [''] * train_args.num_tasks
    feature_array = np.array(test_features, dtype=np.float32) if test_features is not None else None
    mol_datapoint = MoleculeDatapoint(
        line=[test_smiles] + placeholder_targets,
        args=train_args,
        features=feature_array,
        use_compound_names=False
    )
    
    # Check if SMILES is valid
    if mol_datapoint.mol is None:
        print(f'Invalid SMILES: {test_smiles}')
        return None
    
    # Create dataset
    test_data = MoleculeDataset([mol_datapoint])
    
    # Normalize features if needed
    if train_args.features_scaling:
        test_data.normalize_features(features_scaler)
    
    print(f'Predicting with an ensemble of {len(models)} models...')

    # Initialize sum arrays based on dataset type
    if train_args.dataset_type == 'multiclass':
        sum_preds = np.zeros((1, train_args.num_tasks, train_args.multiclass_num_classes))
    else:
        sum_preds = np.zeros((1, train_args.num_tasks))

    # Predict with each model and sum
    for model in models:
        model_preds = predict(
            model=model,
            args=train_args,
            data=test_data,
            batch_size=1,
            scaler=scaler
        )
        sum_preds += np.array(model_preds)

    # Average predictions
    avg_preds = sum_preds / len(models)
    avg_preds = avg_preds[0].tolist()  # Get first (and only) row
    # print(f'Prediction result: {avg_preds}')
    return avg_preds


def predict_single_batch(test_smiles_list: List[str],
                         test_features_list: Optional[List[List[float]]],
                         checkpoint_dir: str,
                         cuda: bool = True,
                         gpu: Optional[int] = None,
                         batch_size: int = 50) -> List[Optional[List[float]]]:
    """
    Makes predictions for multiple molecules in batch mode without using CSV files.
    
    :param test_smiles_list: List of SMILES strings
    :param test_features_list: Optional list of feature lists for each molecule
    :param checkpoint_dir: Directory containing model checkpoints to ensemble
    :param cuda: Whether to use CUDA
    :param gpu: Which GPU to use (if cuda is True)
    :param batch_size: Batch size for processing
    :return: A list of predictions, where each element is a list of predictions for one molecule
             or None if the SMILES is invalid
    """
    if gpu is not None and cuda:
        torch.cuda.set_device(gpu)
    
    print('Loading training args...')
    
    # Find checkpoint files in the directory
    import os
    from pathlib import Path
    checkpoint_paths = []
    checkpoint_path = Path(checkpoint_dir)
    if checkpoint_path.is_file() and str(checkpoint_path).endswith('.pt'):
        checkpoint_paths.append(str(checkpoint_path))
    elif checkpoint_path.is_dir():
        checkpoint_paths = [str(p) for p in checkpoint_path.glob('*.pt')]
    
    if not checkpoint_paths:
        raise ValueError(f"No checkpoint files found in {checkpoint_dir}")
    
    checkpoint_paths = sorted(checkpoint_paths)
    
    # Load training arguments and scalers from first checkpoint
    scaler, features_scaler = load_scalers(checkpoint_paths[0])
    train_args = load_args(checkpoint_paths[0])
    
    print('Creating data points...')
    # Create MoleculeDatapoints
    mol_datapoints = []
    valid_indices = []
    
    placeholder_targets = [''] * train_args.num_tasks
    for i, smiles in enumerate(test_smiles_list):
        features = test_features_list[i] if test_features_list else None
        feature_array = np.array(features, dtype=np.float32) if features is not None else None
        mol_datapoint = MoleculeDatapoint(
            line=[smiles] + placeholder_targets,
            args=train_args,
            features=feature_array,
            use_compound_names=False
        )
        if mol_datapoint.mol is not None:
            mol_datapoints.append(mol_datapoint)
            valid_indices.append(i)
        else:
            print(f'Invalid SMILES at index {i}: {smiles}')
    
    if not mol_datapoints:
        return [None] * len(test_smiles_list)
    
    # Create dataset
    test_data = MoleculeDataset(mol_datapoints)
    
    # Normalize features if needed
    if train_args.features_scaling:
        test_data.normalize_features(features_scaler)
    
    print(f'Predicting with an ensemble of {len(checkpoint_paths)} models...')
    
    # Initialize sum arrays based on dataset type
    if train_args.dataset_type == 'multiclass':
        sum_preds = np.zeros((len(test_data), train_args.num_tasks, train_args.multiclass_num_classes))
    else:
        sum_preds = np.zeros((len(test_data), train_args.num_tasks))
    
    # Predict with each model and sum
    for checkpoint_path in checkpoint_paths:
        print(f'  Loading {checkpoint_path}...')
        model = load_checkpoint(checkpoint_path, cuda=cuda)
        
        model_preds = predict(
            model=model,
            args=train_args,
            data=test_data,
            batch_size=batch_size,
            scaler=scaler
        )
        
        sum_preds += np.array(model_preds)
    
    # Average predictions
    avg_preds = sum_preds / len(checkpoint_paths)
    avg_preds = avg_preds.tolist()
    
    # Fill in None for invalid SMILES
    full_preds = [None] * len(test_smiles_list)
    for i, valid_idx in enumerate(valid_indices):
        full_preds[valid_idx] = avg_preds[i]
    
    return full_preds
