# SpecCal IR2Mol MCTS node.

from typing import List, Optional

class Node:
    def __init__(self, smiles: str, parent: Optional['Node'] = None, is_root: bool = False, smiles_tokenized: Optional[str] = None):
        self.smiles = smiles  # 当前 SMILES 字符串（canonical，无空格）
        self.smiles_tokenized = smiles_tokenized  # 训练词表token之间有空格的SMILES
        self.parent = parent  # 父节点
        self.children: List['Node'] = []  # 子节点列表
        self.visits = 0  # 访问次数 (visit_count)
        self.value = 0.0  # 值 V（累积奖励 / visits）
        self.reward = 0.0  # 本节点的即时奖励（SIS）
        self.average_reward = 0.0  # 平均奖励 (映射到 value)
        self.is_root = is_root  # 是否根节点
        self.features: Optional[List[float]] = None  # chemprop-IR 预测所需额外特征

    def is_leaf(self) -> bool:
        """是否是叶子节点"""
        return len(self.children) == 0

    def add_child(self, child_node: 'Node'):
        """添加子节点"""
        self.children.append(child_node)

    def update_reward(self, reward: float):
        """更新节点的奖励，并同步 average_reward"""
        self.reward = reward
        # 如果是新节点，初始化 value 和 average_reward
        if self.visits == 0:
            self.value = reward
            self.average_reward = reward
        else:
            self.value = (self.value * self.visits + reward) / (self.visits + 1)
            self.average_reward = self.value

    def __repr__(self):
        return f"Node(smiles='{self.smiles}', average_reward={self.average_reward:.4f}, visits={self.visits}, is_root={self.is_root})"
