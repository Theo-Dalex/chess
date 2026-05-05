"""Monte Carlo Tree Search guided by the neural network.

All values are stored from white's absolute perspective (+1 = white winning).
best_child() flips the sign for black so both players maximise their UCB score.
"""

import math
import chess
import numpy as np
import torch
import torch.nn.functional as F
from typing import Optional

from .encoder import encode_board, move_to_idx, legal_mask

C_PUCT = 1.5


class MCTSNode:
    __slots__ = ('board', 'parent', 'prior', 'children', 'N', 'W')

    def __init__(self, board: chess.Board,
                 parent: Optional['MCTSNode'] = None,
                 prior: float = 0.0):
        self.board    = board
        self.parent   = parent
        self.prior    = float(prior)
        self.children: dict[chess.Move, 'MCTSNode'] = {}
        self.N = 0
        self.W = 0.0

    @property
    def Q(self) -> float:
        return self.W / self.N if self.N > 0 else 0.0

    def is_leaf(self) -> bool:
        return not self.children

    def best_child(self) -> 'MCTSNode':
        # White maximises Q, black minimises Q (= maximises -Q)
        sign = 1.0 if self.board.turn == chess.WHITE else -1.0
        sqrt_N = math.sqrt(self.N) if self.N > 0 else 1.0
        return max(
            self.children.values(),
            key=lambda n: sign * n.Q + C_PUCT * n.prior * sqrt_N / (1 + n.N),
        )

    def expand(self, priors: np.ndarray) -> None:
        for move in self.board.legal_moves:
            child_board = self.board.copy(stack=False)
            child_board.push(move)
            self.children[move] = MCTSNode(
                child_board, parent=self, prior=float(priors[move_to_idx(move)])
            )

    def backup(self, value: float) -> None:
        self.N += 1
        self.W += value
        if self.parent:
            self.parent.backup(value)  # same sign: white-perspective throughout


class MCTS:
    def __init__(self, model, n_simulations: int = 100, device: str = 'cpu'):
        self.model         = model
        self.n_simulations = n_simulations
        self.device        = device

    @torch.no_grad()
    def _evaluate(self, board: chess.Board) -> tuple[np.ndarray, float]:
        """Returns (masked & normalised policy probs, value)."""
        self.model.eval()
        state  = encode_board(board).unsqueeze(0).to(self.device)
        logits, value = self.model(state)

        logits = logits.squeeze(0).cpu().numpy()
        mask   = legal_mask(board)
        logits[mask == 0] = -1e9
        # Stable softmax over legal moves only
        logits -= logits.max()
        probs   = np.exp(logits) * mask
        s = probs.sum()
        probs /= s if s > 0 else 1.0

        return probs, float(value.item())

    def get_move(self, board: chess.Board) -> chess.Move:
        root = MCTSNode(board.copy(stack=False))
        priors, _ = self._evaluate(board)
        root.expand(priors)

        for _ in range(self.n_simulations):
            node = root

            # 1. Selection
            while not node.is_leaf():
                node = node.best_child()

            # 2. Terminal check
            if node.board.is_game_over():
                if node.board.is_checkmate():
                    # node.board.turn is the player who got checkmated (lost)
                    val = -1.0 if node.board.turn == chess.WHITE else 1.0
                else:
                    val = 0.0
                node.backup(val)
                continue

            # 3. Expansion + evaluation
            priors, val = self._evaluate(node.board)
            node.expand(priors)
            node.backup(val)

        # Pick the most-visited child (robust to value noise)
        return max(root.children.items(), key=lambda kv: kv[1].N)[0]
