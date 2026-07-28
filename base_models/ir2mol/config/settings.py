# config/settings.py
import os
import torch

# 根目录
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 设备检测函数
def get_device(device_arg=None):
    """根据参数或自动检测设备"""
    if device_arg:
        return device_arg
    return 'cuda' if torch.cuda.is_available() else 'cpu'

# 默认参数（可被命令行覆盖）
DEFAULT_CONFIG = {
    'initial_top_k_smiles': 10,
    'mcts_max_iterations': 100,
    'mcts_reward_threshold': 0.9,
    'mcts_c_param': 1.414,
    'expansion_top_n_uncertain_tokens': 5,
    'expansion_num_sample_tokens': 3,
    'expansion_sampling_temperature': 1.0,
    'use_gaussian_smoothing': False,
}
