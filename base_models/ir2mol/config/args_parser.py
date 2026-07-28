# config/args_parser.py
import argparse
import os
from .settings import DEFAULT_CONFIG, get_device

def parse_args():
    """命令行参数"""
    parser = argparse.ArgumentParser(description='SpecCal: IR2Mol candidate calibration with MCTS')
    
    # === 必需参数 ===
    parser.add_argument('--ir2mol_model', type=str, required=True,
                        help='Path to IR2Mol checkpoint (.pt file)')
    parser.add_argument('--chemprop_model', type=str, default=None,
                        help='Path to ChempropIR checkpoint file (required when --reward_mode=chem)')
    # === 可选参数 ===
    parser.add_argument('--device', type=str, default='auto',
                        choices=['cuda', 'cpu', 'auto'],
                        help='Device to use (default: auto)')
    parser.add_argument('--output_dir', type=str, default='./results',
                        help='Output directory for results')
    parser.add_argument('--spectra_file', type=str, default=None,
                        help='Optional TXT file containing multiple IR spectra for batch refinement')
    parser.add_argument('--target_spectra_file', type=str, default=None,
                        help='Optional TXT file containing raw target IR spectra aligned with initial_predictions_file')
    parser.add_argument('--initial_predictions_file', type=str, default=None,
                        help='Optional TXT file containing initial SMILES predictions aligned with spectra_file')
    parser.add_argument('--phase', type=str, default='gas',
                        choices=['gas', 'liquid', 'kbr', 'nujolmull', 'ccl4', 'all'],
                        help='Phase feature mode: gas/liquid/kbr/nujolmull/ccl4/all (all = try all phases)')
    parser.add_argument('--reward_mode', type=str, default='chem',
                        choices=['chem', 'nochem'],
                        help='Reward mode: chem uses Chemprop IR SID, nochem uses formula-matching score only')
    parser.add_argument('--use_gaussian_smoothing', action='store_true',
                        help='Enable Gaussian convolution smoothing before SID scoring')

    # === MCTS参数 ===
    parser.add_argument('--mcts_iterations', type=int,
                        default=30,
                        help='Maximum MCTS iterations')
    parser.add_argument('--reward_threshold', type=float,
                        default=0.85,
                        help='MCTS reward threshold for early stopping')
    parser.add_argument('--mcts_c', type=float,
                        default=1.4,
                        help='MCTS exploration parameter C')
    parser.add_argument('--sample_tokens', type=int,
                        default=2,
                        help='Number of tokens to sample during expansion')
    parser.add_argument('--num_pos', type=int,
                        default=1,
                        help='Number of lowest-confidence positions used for resampling per expansion')
    parser.add_argument('--max_sampling_attempts', type=int,
                        default=5,
                        help='Max resampling attempts to get valid SMILES per expansion')
    parser.add_argument('--temperature', type=float,
                        default=1.0,
                        help='Sampling temperature for token selection during expansion')
    parser.add_argument('--position_penalty_weight', type=float,
                        default=0.2,
                        help='Penalty weight for later token positions in resampling target_pos selection')
    parser.add_argument('--mmr_lambda', type=float,
                        default=0.7,
                        help='MMR trade-off: reward weight in re-ranking (0~1, larger favors reward)')
    parser.add_argument('--similarity_dedup_threshold', type=float,
                        default=0.9,
                        help='Near-duplicate threshold by Tanimoto similarity (>= threshold will be deduplicated)')
    parser.add_argument('--refined_quota', type=int,
                        default=7,
                        help='Fixed number of refined candidates kept in final top-N before filling from initial predictions')

    # === Soft formula constraint ===
    parser.add_argument('--formula_penalty_weight', type=float,
                        default=0.2,
                        help='Penalty weight for formula mismatch (0 disables; applied as reward -= w * mismatch_norm)')
    
    
    args = parser.parse_args()

    if args.reward_mode == 'chem' and not args.chemprop_model:
        parser.error('--chemprop_model is required when --reward_mode=chem')
    
    # 后处理参数
    args.device = get_device(args.device if args.device != 'auto' else None)
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    return args


