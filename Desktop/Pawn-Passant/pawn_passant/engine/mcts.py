"""Lightweight Monte Carlo Tree Search with PUCT selection."""

from __future__ import annotations

import numpy as np
import torch

import chess
from pawn_passant.chess.legal_moves import create_legal_move_mask, policy_from_logits
from pawn_passant.chess.move_encoder import ACTION_SPACE_SIZE, decode_move
from pawn_passant.engine.inference import NetworkInference
from pawn_passant.engine.mcts_node import MCTSNode


class MCTS:
    """Policy-and-value-guided Monte Carlo Tree Search."""

    def __init__(
        self,
        inference: NetworkInference,
        c_puct: float = 1.5,
        dirichlet_alpha: float = 0.0,
        dirichlet_epsilon: float = 0.0,
    ) -> None:
        self.inference = inference
        self.c_puct = c_puct
        self.dirichlet_alpha = dirichlet_alpha
        self.dirichlet_epsilon = dirichlet_epsilon

    def search(
        self,
        board: chess.Board,
        num_simulations: int,
        add_root_noise: bool = False,
    ) -> tuple[torch.Tensor, float]:
        """Run MCTS and return visit-count policy and root value.

        Returns:
            visit_policy: Probability distribution over legal moves from visit counts.
            root_value: Network value estimate from current player perspective.
        """
        root = MCTSNode(board=board.copy(stack=False))

        if root.is_terminal():
            return torch.zeros(ACTION_SPACE_SIZE), 0.0

        policy_logits, legal_policy, root_value = self.inference.evaluate_position(board)
        legal_mask = create_legal_move_mask(board)

        self._expand_node(root, policy_logits, legal_mask)

        if add_root_noise and self.dirichlet_alpha > 0 and root.children:
            self._add_dirichlet_noise(root)

        for _ in range(num_simulations):
            node = root
            search_path = [node]

            while node.is_expanded and not node.is_terminal() and node.children:
                _, node = node.select_child(self.c_puct)
                search_path.append(node)

            if node.is_terminal():
                terminal_value = self._terminal_value(node.board)
                node.backup(terminal_value)
                continue

            policy_logits, legal_policy, leaf_value = self.inference.evaluate_position(node.board)
            leaf_mask = create_legal_move_mask(node.board)

            if leaf_mask.any():
                self._expand_node(node, policy_logits, leaf_mask)
            else:
                leaf_value = torch.tensor(self._terminal_value(node.board))

            value = float(leaf_value.item()) if isinstance(leaf_value, torch.Tensor) else leaf_value
            node.backup(value)

        visit_policy = self._visit_count_policy(root, legal_mask)
        return visit_policy, float(
            root_value.item() if isinstance(root_value, torch.Tensor) else root_value
        )

    def _expand_node(
        self,
        node: MCTSNode,
        policy_logits: torch.Tensor,
        legal_mask: torch.Tensor,
    ) -> None:
        if node.is_expanded or node.is_terminal():
            return

        legal_policy = policy_from_logits(policy_logits, legal_mask)

        for action_idx in legal_mask.nonzero(as_tuple=True)[0].tolist():
            move = decode_move(action_idx, node.board)
            child_board = node.board.copy(stack=False)
            child_board.push(move)
            prior = float(legal_policy[action_idx].item())
            child = MCTSNode(
                board=child_board,
                parent=node,
                move=move,
                prior=prior,
            )
            node.add_child(action_idx, child)

        node.is_expanded = True

    def _add_dirichlet_noise(self, root: MCTSNode) -> None:
        actions = list(root.children.keys())
        if not actions:
            return
        noise = np.random.dirichlet([self.dirichlet_alpha] * len(actions))
        for idx, action in enumerate(actions):
            child = root.children[action]
            child.prior = (
                1 - self.dirichlet_epsilon
            ) * child.prior + self.dirichlet_epsilon * noise[idx]

    def _terminal_value(self, board: chess.Board) -> float:
        """Return value from perspective of player to move."""
        if board.is_checkmate():
            return -1.0
        return 0.0

    def _visit_count_policy(
        self,
        root: MCTSNode,
        legal_mask: torch.Tensor,
    ) -> torch.Tensor:
        visit_policy = torch.zeros(ACTION_SPACE_SIZE, dtype=torch.float32)
        if not root.children:
            return visit_policy

        total_visits = sum(child.visit_count for child in root.children.values())
        if total_visits == 0:
            # Fall back to uniform over legal moves
            legal_count = legal_mask.sum().item()
            if legal_count > 0:
                visit_policy[legal_mask] = 1.0 / legal_count
            return visit_policy

        for action, child in root.children.items():
            visit_policy[action] = child.visit_count / total_visits

        return visit_policy

    def get_best_move(
        self,
        board: chess.Board,
        num_simulations: int,
        temperature: float = 0.0,
        add_root_noise: bool = False,
    ) -> tuple[chess.Move, torch.Tensor]:
        """Run search and select a move."""
        visit_policy, _ = self.search(
            board,
            num_simulations,
            add_root_noise=add_root_noise,
        )
        legal_mask = create_legal_move_mask(board)

        if temperature <= 0:
            legal_indices = legal_mask.nonzero(as_tuple=True)[0]
            best_idx = visit_policy[legal_indices].argmax()
            action = int(legal_indices[best_idx].item())
        else:
            adjusted = visit_policy.clone()
            adjusted = adjusted ** (1.0 / temperature)
            adjusted = adjusted * legal_mask.float()
            total = adjusted.sum()
            if total > 0:
                adjusted = adjusted / total
            action = int(torch.multinomial(adjusted, 1).item())

        move = decode_move(action, board)
        return move, visit_policy
