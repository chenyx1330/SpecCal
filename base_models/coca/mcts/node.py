from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class Node:
    smiles: str
    parent: Optional["Node"] = None
    is_root: bool = False
    smiles_tokenized: Optional[str] = None
    children: List["Node"] = field(default_factory=list)
    visits: int = 0
    value: float = 0.0
    reward: float = 0.0
    average_reward: float = 0.0
    features: Optional[List[float]] = None

    def is_leaf(self) -> bool:
        return len(self.children) == 0

    def add_child(self, child_node: "Node") -> None:
        self.children.append(child_node)

    def update_reward(self, reward: float) -> None:
        self.reward = float(reward)
        if self.visits == 0:
            self.value = float(reward)
            self.average_reward = float(reward)
        else:
            self.value = (self.value * self.visits + float(reward)) / (self.visits + 1)
            self.average_reward = self.value
