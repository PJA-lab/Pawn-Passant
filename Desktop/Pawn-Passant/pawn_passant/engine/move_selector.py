"""Move selection combining MCTS and network policy."""

import chess
from pawn_passant.chess.legal_moves import create_legal_move_mask, select_move_from_policy
from pawn_passant.engine.inference import NetworkInference
from pawn_passant.engine.mcts import MCTS


class MoveSelector:
    """Select moves using MCTS with configurable exploration."""

    def __init__(
        self,
        inference: NetworkInference,
        c_puct: float = 1.5,
        dirichlet_alpha: float = 0.0,
        dirichlet_epsilon: float = 0.0,
    ) -> None:
        self.inference = inference
        self.mcts = MCTS(
            inference=inference,
            c_puct=c_puct,
            dirichlet_alpha=dirichlet_alpha,
            dirichlet_epsilon=dirichlet_epsilon,
        )

    def select_move(
        self,
        board: chess.Board,
        num_simulations: int,
        temperature: float = 0.0,
        add_root_noise: bool = False,
        move_number: int = 1,
        temperature_cutoff: int = 30,
    ) -> tuple[chess.Move, dict[str, object]]:
        """Select a move using MCTS with temperature scheduling."""
        if board.is_game_over(claim_draw=True):
            raise ValueError("Cannot select move in terminal position")

        effective_temp = temperature if move_number < temperature_cutoff else 0.0

        move, visit_policy = self.mcts.get_best_move(
            board,
            num_simulations=num_simulations,
            temperature=effective_temp,
            add_root_noise=add_root_noise,
        )

        return move, {
            "visit_policy": visit_policy.numpy(),
            "temperature": effective_temp,
            "simulations": num_simulations,
        }

    def select_move_direct_policy(
        self,
        board: chess.Board,
        temperature: float = 0.0,
    ) -> chess.Move:
        """Select move directly from network policy without MCTS."""
        policy_logits, legal_policy, _ = self.inference.evaluate_position(board)
        legal_mask = create_legal_move_mask(board)
        action = select_move_from_policy(legal_policy, legal_mask, temperature)
        from pawn_passant.chess.move_encoder import decode_move

        return decode_move(action, board)
