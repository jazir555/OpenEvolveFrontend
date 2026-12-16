"""MCTS protocols for RESE stages (selection/expansion/simulation/backprop)."""
from __future__ import annotations
import math
import random
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional


@dataclass
class MCTSNode:
    state: Any
    parent: Optional["MCTSNode"] = None
    children: List["MCTSNode"] = field(default_factory=list)
    visits: int = 0
    value: float = 0.0

    def uct(self, c: float = 1.41) -> float:
        if not self.visits:
            return float("inf")
        exploit = self.value / self.visits
        explore = c * math.sqrt(math.log(max(1, self.parent.visits if self.parent else 1)) / self.visits)
        return exploit + explore


class MCTSProtocol:
    """Minimal honest UCT loop; rollout_fn/score_fn injectable for stage use."""

    def __init__(self, exploration_c: float = 1.41, max_iterations: int = 50):
        self.exploration_c = exploration_c
        self.max_iterations = max_iterations

    def search(self, root_state: Any, expand_fn: Callable[[Any], List[Any]],
               rollout_fn: Callable[[Any], float]) -> Dict[str, Any]:
        root = MCTSNode(state=root_state)
        for _ in range(self.max_iterations):
            node = self._select(root)
            if not node.children:
                for s in expand_fn(node.state) or []:
                    node.children.append(MCTSNode(state=s, parent=node))
            leaf = max(node.children, key=lambda c: c.uct(self.exploration_c)) if node.children else node
            reward = rollout_fn(leaf.state)
            self._backprop(leaf, reward)
        best = max(root.children, key=lambda c: c.visits) if root.children else root
        return {"best_state": best.state, "visits": best.visits,
                "value": best.value, "root_visits": root.visits}

    def _select(self, node: MCTSNode) -> MCTSNode:
        while node.children:
            node = max(node.children, key=lambda c: c.uct(self.exploration_c))
        return node

    @staticmethod
    def _backprop(node: MCTSNode, reward: float) -> None:
        while node is not None:
            node.visits += 1
            node.value += reward
            node = node.parent  # type: ignore
