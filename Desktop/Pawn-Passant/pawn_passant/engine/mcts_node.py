"""Monte Carlo Tree Search node."""

from __future__ import annotations

from dataclasses import dataclass, field

import chess


@dataclass
class MCTSNode:
    """Node in the MCTS search tree."""

    board: chess.Board
    parent: MCTSNode | None = None
    move: chess.Move | None = None
    prior: float = 0.0
    visit_count: int = 0
    total_value: float = 0.0
    children: dict[int, MCTSNode] = field(default_factory=dict)
    is_expanded: bool = False

    @property
    def mean_value(self) -> float:
        if self.visit_count == 0:
            return 0.0
        return self.total_value / self.visit_count

    def is_terminal(self) -> bool:
        return self.board.is_game_over(claim_draw=True)

    def add_child(self, action: int, child: MCTSNode) -> None:
        self.children[action] = child

    def select_child(self, c_puct: float) -> tuple[int, MCTSNode]:
        """Select child with highest PUCT score."""
        best_score = float("-inf")
        best_action = -1
        best_child: MCTSNode | None = None

        total_visits = sum(child.visit_count for child in self.children.values())
        sqrt_total = (total_visits + 1) ** 0.5

        for action, child in self.children.items():
            q = -child.mean_value  # Negate because opponent's perspective
            u = c_puct * child.prior * sqrt_total / (1 + child.visit_count)
            score = q + u
            if score > best_score:
                best_score = score
                best_action = action
                best_child = child

        if best_child is None or best_action < 0:
            raise RuntimeError("No child available for selection")
        return best_action, best_child

    def backup(self, value: float) -> None:
        """Backpropagate value, alternating perspective at each level."""
        node: MCTSNode | None = self
        current_value = value
        while node is not None:
            node.visit_count += 1
            node.total_value += current_value
            current_value = -current_value
            node = node.parent
