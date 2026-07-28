from typing import List, Optional


class Node:
    """MCTS tree node representing a candidate SMILES."""

    def __init__(
        self,
        smiles: str,
        parent: Optional["Node"] = None,
        is_root: bool = False,
        smiles_tokenized: Optional[str] = None,
    ):
        self.smiles = smiles          # canonical SMILES (no spaces)
        self.smiles_tokenized = smiles_tokenized
        self.parent = parent
        self.children: List["Node"] = []
        self.visits = 0
        self.value = 0.0              # running average reward (= average_reward)
        self.reward = 0.0             # latest evaluation reward
        self.average_reward = 0.0
        self.is_root = is_root
        self.features: Optional[List[float]] = None

    def is_leaf(self) -> bool:
        return len(self.children) == 0

    def add_child(self, child: "Node") -> None:
        self.children.append(child)

    def update_reward(self, reward: float) -> None:
        self.reward = reward
        if self.visits == 0:
            self.value = reward
            self.average_reward = reward
        else:
            self.value = (self.value * self.visits + reward) / (self.visits + 1)
            self.average_reward = self.value

    def __repr__(self) -> str:
        return (
            f"Node(smiles='{self.smiles}', "
            f"average_reward={self.average_reward:.4f}, "
            f"visits={self.visits}, "
            f"is_root={self.is_root})"
        )
