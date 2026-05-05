"""Self-play training loop for ChessNet.

Usage
-----
    python train.py                             # defaults
    python train.py --iterations 20 --games 40 --sims 50
"""

import argparse
import random
from collections import deque

import chess
import numpy as np
import torch
import torch.nn.functional as F

from ai.encoder import encode_board, move_to_idx, legal_mask, POLICY_SIZE
from ai.model   import ChessNet
from ai.mcts    import MCTS, MCTSNode

MODEL_PATH  = 'model.pt'
BUFFER_MAX  = 100_000
BATCH_SIZE  = 256


# ── Self-play ─────────────────────────────────────────────────────────────────

def _run_mcts(mcts: MCTS, board: chess.Board, n_sims: int) -> dict:
    """Run MCTS from *board* and return {move: visit_count}."""
    root = MCTSNode(board.copy(stack=False))
    priors, _ = mcts._evaluate(board)
    root.expand(priors)

    for _ in range(n_sims):
        node = root
        while not node.is_leaf():
            node = node.best_child()

        if node.board.is_game_over():
            if node.board.is_checkmate():
                val = -1.0 if node.board.turn == chess.WHITE else 1.0
            else:
                val = 0.0
            node.backup(val)
            continue

        p, v = mcts._evaluate(node.board)
        node.expand(p)
        node.backup(v)

    return {move: child.N for move, child in root.children.items()}


def self_play_game(mcts: MCTS, n_sims: int) -> list[tuple]:
    """Play one game; return list of (state_tensor, policy_target, value_target)."""
    board   = chess.Board()
    history = []   # (encoded_state, policy_array, turn)

    while not board.is_game_over(claim_draw=True) and board.fullmove_number <= 150:
        visits = _run_mcts(mcts, board, n_sims)
        total  = sum(visits.values())

        policy = np.zeros(POLICY_SIZE, dtype=np.float32)
        for move, cnt in visits.items():
            policy[move_to_idx(move)] = cnt / total

        history.append((encode_board(board), policy, board.turn))

        # Temperature: explore early, exploit late
        temp = 1.0 if board.fullmove_number <= 12 else 0.1
        moves   = list(visits.keys())
        weights = np.array([visits[m] ** (1.0 / temp) for m in moves], dtype=np.float64)
        weights /= weights.sum()
        move = moves[np.random.choice(len(moves), p=weights)]
        board.push(move)

    result = board.result(claim_draw=True)
    outcome = {'1-0': 1.0, '0-1': -1.0}.get(result, 0.0)

    samples = []
    for state, policy, turn in history:
        # Value target: positive for the winner, from white's perspective
        value_target = outcome if turn == chess.WHITE else -outcome
        samples.append((state, policy, np.float32(value_target)))
    return samples


# ── Training ──────────────────────────────────────────────────────────────────

def train_epoch(model: ChessNet, optimizer: torch.optim.Optimizer,
                buffer: deque, device: str) -> tuple[float, float]:
    batch = random.sample(list(buffer), min(BATCH_SIZE, len(buffer)))
    states, policies, values = zip(*batch)

    x  = torch.stack(states).to(device)
    pi = torch.tensor(np.array(policies), dtype=torch.float32).to(device)
    z  = torch.tensor(values,  dtype=torch.float32).unsqueeze(1).to(device)

    model.train()
    logits, v = model(x)

    # Cross-entropy against MCTS policy distribution
    log_probs   = F.log_softmax(logits, dim=1)
    policy_loss = -(pi * log_probs).sum(dim=1).mean()
    value_loss  = F.mse_loss(v, z)
    loss        = policy_loss + value_loss

    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()

    return policy_loss.item(), value_loss.item()


# ── Main ──────────────────────────────────────────────────────────────────────

def main(iterations: int, games: int, sims: int, epochs: int, lr: float) -> None:
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device : {device}")
    print(f"Config : {iterations} iterations × {games} games × {sims} sims\n")

    model = ChessNet().to(device)
    try:
        model.load_state_dict(
            torch.load(MODEL_PATH, map_location=device, weights_only=True)
        )
        print(f"Resuming from {MODEL_PATH}\n")
    except FileNotFoundError:
        print("Starting from scratch\n")

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)
    mcts      = MCTS(model, n_simulations=sims, device=device)
    buffer    : deque = deque(maxlen=BUFFER_MAX)

    for it in range(1, iterations + 1):
        print(f"══ Iteration {it}/{iterations} ══")

        # ── Self-play ──
        total_samples = 0
        for g in range(1, games + 1):
            samples = self_play_game(mcts, sims)
            buffer.extend(samples)
            total_samples += len(samples)
            print(f"  game {g:2d}/{games}  moves={len(samples):3d}  buffer={len(buffer):,}")

        if len(buffer) < BATCH_SIZE:
            print("  buffer too small, skipping training\n")
            continue

        # ── Training ──
        pl_sum = vl_sum = 0.0
        for _ in range(epochs):
            pl, vl = train_epoch(model, optimizer, buffer, device)
            pl_sum += pl
            vl_sum += vl

        scheduler.step()
        print(f"  policy_loss={pl_sum/epochs:.4f}  value_loss={vl_sum/epochs:.4f}")
        torch.save(model.state_dict(), MODEL_PATH)
        print(f"  saved → {MODEL_PATH}\n")


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--iterations', type=int,   default=10)
    ap.add_argument('--games',      type=int,   default=20)
    ap.add_argument('--sims',       type=int,   default=50)
    ap.add_argument('--epochs',     type=int,   default=10)
    ap.add_argument('--lr',         type=float, default=1e-3)
    main(**vars(ap.parse_args()))
