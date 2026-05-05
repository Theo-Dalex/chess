"""Board state → tensor encoding (18 planes × 8 × 8).

Planes
------
 0- 5  white P N B R Q K
 6-11  black p n b r q k
12     side to move  (1 = white)
13     en-passant square
14-17  castling rights WK WQ BK BQ
"""

import chess
import numpy as np
import torch

N_PLANES    = 18
POLICY_SIZE = 4096   # 64 from-squares × 64 to-squares

_PIECE_TYPES = [
    chess.PAWN, chess.KNIGHT, chess.BISHOP,
    chess.ROOK, chess.QUEEN,  chess.KING,
]


def encode_board(board: chess.Board) -> torch.Tensor:
    planes = torch.zeros(N_PLANES, 8, 8)

    for i, pt in enumerate(_PIECE_TYPES):
        for sq in board.pieces(pt, chess.WHITE):
            planes[i,     sq >> 3, sq & 7] = 1.0
        for sq in board.pieces(pt, chess.BLACK):
            planes[i + 6, sq >> 3, sq & 7] = 1.0

    if board.turn == chess.WHITE:
        planes[12] = 1.0

    if board.ep_square is not None:
        planes[13, board.ep_square >> 3, board.ep_square & 7] = 1.0

    planes[14] = float(board.has_kingside_castling_rights(chess.WHITE))
    planes[15] = float(board.has_queenside_castling_rights(chess.WHITE))
    planes[16] = float(board.has_kingside_castling_rights(chess.BLACK))
    planes[17] = float(board.has_queenside_castling_rights(chess.BLACK))

    return planes


def move_to_idx(move: chess.Move) -> int:
    return move.from_square * 64 + move.to_square


def idx_to_move(idx: int, board: chess.Board) -> chess.Move:
    from_sq, to_sq = divmod(idx, 64)
    move = chess.Move(from_sq, to_sq)
    piece = board.piece_at(from_sq)
    if (piece and piece.piece_type == chess.PAWN
            and chess.square_rank(to_sq) in (0, 7)):
        move = chess.Move(from_sq, to_sq, promotion=chess.QUEEN)
    return move


def legal_mask(board: chess.Board) -> np.ndarray:
    mask = np.zeros(POLICY_SIZE, dtype=np.float32)
    for move in board.legal_moves:
        mask[move_to_idx(move)] = 1.0
    return mask
