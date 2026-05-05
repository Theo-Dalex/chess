"""ChessAgent: wraps ChessNet + MCTS and runs them in a background thread."""

import threading
from queue import Queue, Empty

import chess

from .model import ChessNet
from .mcts  import MCTS

try:
    import torch
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
except ImportError:
    DEVICE = 'cpu'

MODEL_PATH = 'model.pt'


class ChessAgent:
    def __init__(self, n_simulations: int = 100):
        self.model = ChessNet()

        try:
            import torch
            self.model.load_state_dict(
                torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True)
            )
            print(f"[agent] loaded weights from {MODEL_PATH}")
        except FileNotFoundError:
            print("[agent] no saved model — using random weights (run train.py to train)")

        self.model.to(DEVICE)
        self.model.eval()

        self.mcts      = MCTS(self.model, n_simulations=n_simulations, device=DEVICE)
        self._queue    : Queue        = Queue()
        self._thinking : bool         = False

    def request_move(self, board: chess.Board) -> None:
        """Kick off MCTS in a daemon thread; call poll_move() to collect the result."""
        self._thinking = True

        def _run(b: chess.Board) -> None:
            move = self.mcts.get_move(b)
            self._thinking = False
            self._queue.put(move)

        threading.Thread(target=_run, args=(board.copy(stack=False),), daemon=True).start()

    def poll_move(self) -> chess.Move | None:
        """Returns the computed move if ready, else None."""
        try:
            return self._queue.get_nowait()
        except Empty:
            return None

    @property
    def is_thinking(self) -> bool:
        return self._thinking

    def save(self, path: str = MODEL_PATH) -> None:
        import torch
        torch.save(self.model.state_dict(), path)
        print(f"[agent] saved to {path}")
