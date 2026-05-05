import sys
import pygame
import chess
from typing import Optional

# ── Layout ────────────────────────────────────────────────────────────────────
SQ      = 90
MARGIN  = 45
INFO_H  = 56
W       = SQ * 8 + MARGIN * 2
H       = SQ * 8 + MARGIN * 2 + INFO_H

# ── Colors ────────────────────────────────────────────────────────────────────
C_LIGHT     = (240, 217, 181)
C_DARK      = (181, 136, 99)
C_SEL       = (246, 246, 105)
C_LAST_MOVE = (205, 210, 106)
C_BG        = ( 22,  21,  18)
C_INFO_BG   = ( 40,  38,  35)
C_WHITE_P   = (255, 255, 255)
C_BLACK_P   = ( 25,  25,  25)
C_TEXT      = (220, 220, 220)
C_CHECK     = (200,  60,  60)
C_STALE     = (180, 180,  60)
C_THINKING  = (120, 140, 255)

GLYPHS = {
    (chess.PAWN,   chess.WHITE): "♙",
    (chess.KNIGHT, chess.WHITE): "♘",
    (chess.BISHOP, chess.WHITE): "♗",
    (chess.ROOK,   chess.WHITE): "♖",
    (chess.QUEEN,  chess.WHITE): "♕",
    (chess.KING,   chess.WHITE): "♔",
    (chess.PAWN,   chess.BLACK): "♟",
    (chess.KNIGHT, chess.BLACK): "♞",
    (chess.BISHOP, chess.BLACK): "♝",
    (chess.ROOK,   chess.BLACK): "♜",
    (chess.QUEEN,  chess.BLACK): "♛",
    (chess.KING,   chess.BLACK): "♚",
}

PIECE_FONT_CANDIDATES = "segoeuisymbol,segoeui,freesans,dejavusans,symbola"
UI_FONT_CANDIDATES    = "segoeui,helvetica,arial,freesans,dejavusans"

AI_COLOR = chess.BLACK   # AI plays black


def load_fonts():
    piece_path = pygame.font.match_font(PIECE_FONT_CANDIDATES)
    ui_path    = pygame.font.match_font(UI_FONT_CANDIDATES)
    return (
        pygame.font.Font(piece_path, SQ - 8),
        pygame.font.Font(ui_path, 14),
        pygame.font.Font(ui_path, 20),
    )


class ChessGame:
    def __init__(self):
        self.board      : chess.Board            = chess.Board()
        self.selected   : Optional[chess.Square] = None
        self.valid_moves: list[chess.Move]       = []
        self.last_move  : Optional[chess.Move]   = None

    # ── Coordinate helpers ────────────────────────────────────────────────────

    def sq_to_px(self, sq: chess.Square) -> tuple[int, int]:
        return MARGIN + chess.square_file(sq) * SQ, MARGIN + (7 - chess.square_rank(sq)) * SQ

    def px_to_sq(self, px: int, py: int) -> Optional[chess.Square]:
        f = (px - MARGIN) // SQ
        r = 7 - (py - MARGIN) // SQ
        return chess.square(f, r) if 0 <= f <= 7 and 0 <= r <= 7 else None

    # ── Input ─────────────────────────────────────────────────────────────────

    def handle_click(self, px: int, py: int) -> bool:
        """Process a click; return True if a move was made."""
        sq = self.px_to_sq(px, py)
        if sq is None:
            return False

        if self.selected is not None:
            move = chess.Move(self.selected, sq)
            piece = self.board.piece_at(self.selected)
            if (piece and piece.piece_type == chess.PAWN
                    and chess.square_rank(sq) in (0, 7)):
                move = chess.Move(self.selected, sq, promotion=chess.QUEEN)

            if move in self.board.legal_moves:
                self.board.push(move)
                self.last_move   = move
                self.selected    = None
                self.valid_moves = []
                return True

            target = self.board.piece_at(sq)
            if target and target.color == self.board.turn:
                self._select(sq)
            else:
                self.selected    = None
                self.valid_moves = []
        else:
            piece = self.board.piece_at(sq)
            if piece and piece.color == self.board.turn:
                self._select(sq)
        return False

    def _select(self, sq: chess.Square) -> None:
        self.selected    = sq
        self.valid_moves = [m for m in self.board.legal_moves if m.from_square == sq]

    def undo(self) -> None:
        if self.board.move_stack:
            self.board.pop()
            self.last_move   = self.board.peek() if self.board.move_stack else None
            self.selected    = None
            self.valid_moves = []

    def apply_move(self, move: chess.Move) -> None:
        self.board.push(move)
        self.last_move   = move
        self.selected    = None
        self.valid_moves = []

    def reset(self) -> None:
        self.__init__()

    # ── Drawing ───────────────────────────────────────────────────────────────

    def draw_board(self, screen: pygame.Surface) -> None:
        screen.fill(C_BG)
        last_sqs = (
            {self.last_move.from_square, self.last_move.to_square}
            if self.last_move else set()
        )
        for sq in chess.SQUARES:
            f, r = chess.square_file(sq), chess.square_rank(sq)
            x, y = self.sq_to_px(sq)
            if sq == self.selected:
                color = C_SEL
            elif sq in last_sqs:
                color = C_LAST_MOVE
            else:
                color = C_LIGHT if (f + r) % 2 == 1 else C_DARK
            pygame.draw.rect(screen, color, (x, y, SQ, SQ))

    def draw_moves(self, screen: pygame.Surface) -> None:
        overlay = pygame.Surface((SQ, SQ), pygame.SRCALPHA)
        for move in self.valid_moves:
            sq   = move.to_square
            x, y = self.sq_to_px(sq)
            overlay.fill((0, 0, 0, 0))
            if self.board.piece_at(sq):
                pygame.draw.circle(overlay, (0, 0, 0, 90), (SQ // 2, SQ // 2), SQ // 2 - 3, 7)
            else:
                pygame.draw.circle(overlay, (0, 0, 0, 75), (SQ // 2, SQ // 2), SQ // 7)
            screen.blit(overlay, (x, y))

    def draw_pieces(self, screen: pygame.Surface, piece_font: pygame.font.Font) -> None:
        for sq in chess.SQUARES:
            piece = self.board.piece_at(sq)
            if not piece:
                continue
            glyph = GLYPHS[(piece.piece_type, piece.color)]
            x, y  = self.sq_to_px(sq)
            screen.blit(piece_font.render(glyph, True, (0, 0, 0)),   (x + 4, y + 4))
            c = C_WHITE_P if piece.color == chess.WHITE else C_BLACK_P
            screen.blit(piece_font.render(glyph, True, c),           (x + 2, y + 1))

    def draw_coordinates(self, screen: pygame.Surface,
                         coord_font: pygame.font.Font) -> None:
        for i in range(8):
            lbl = coord_font.render("abcdefgh"[i], True, C_LIGHT)
            screen.blit(lbl, (MARGIN + i * SQ + SQ - 16, MARGIN + 8 * SQ + 6))
            lbl = coord_font.render(str(8 - i), True, C_LIGHT)
            screen.blit(lbl, (10, MARGIN + i * SQ + 6))

    def draw_info(self, screen: pygame.Surface, info_font: pygame.font.Font,
                  ai_thinking: bool = False) -> None:
        info_y = MARGIN + 8 * SQ + MARGIN
        pygame.draw.rect(screen, C_INFO_BG, (0, info_y, W, INFO_H))

        if ai_thinking:
            msg, color = "L'IA réfléchit...", C_THINKING
        elif self.board.is_checkmate():
            winner = "Noirs" if self.board.turn == chess.WHITE else "Blancs"
            msg, color = f"Échec et mat — {winner} gagnent !", C_CHECK
        elif self.board.is_stalemate():
            msg, color = "Pat — Match nul", C_STALE
        elif self.board.is_insufficient_material():
            msg, color = "Matériel insuffisant — Nulle", C_STALE
        elif self.board.is_check():
            who = "Blancs" if self.board.turn == chess.WHITE else "Noirs"
            msg, color = f"{who} sont en échec !", C_CHECK
        else:
            who = "Blancs" if self.board.turn == chess.WHITE else "Noirs"
            msg, color = f"Au tour des {who}", C_TEXT

        hint = info_font.render("R = restart  •  U = annuler", True, (100, 100, 100))
        text = info_font.render(msg, True, color)
        cy   = info_y + INFO_H // 2
        screen.blit(text, (W // 2 - text.get_width()  // 2, cy - text.get_height()))
        screen.blit(hint, (W // 2 - hint.get_width()  // 2, cy + 2))


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    pygame.init()
    screen = pygame.display.set_mode((W, H))
    pygame.display.set_caption("Chess")
    clock  = pygame.time.Clock()

    piece_font, coord_font, info_font = load_fonts()

    # Optional AI — gracefully disabled if torch is missing
    try:
        from ai.agent import ChessAgent
        agent  = ChessAgent(n_simulations=100)
        has_ai = True
    except Exception as e:
        print(f"[main] AI disabled: {e}")
        agent  = None
        has_ai = False

    game = ChessGame()

    while True:
        # ── Events ────────────────────────────────────────────────────────────
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()

            human_turn = not has_ai or game.board.turn != AI_COLOR
            blocked    = has_ai and agent.is_thinking

            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                if not game.board.is_game_over() and human_turn and not blocked:
                    moved = game.handle_click(*event.pos)
                    if moved and has_ai and game.board.turn == AI_COLOR:
                        agent.request_move(game.board)

            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_r:
                    game.reset()
                    # AI goes first if needed (won't happen since AI=black)
                elif event.key == pygame.K_u and not blocked:
                    game.undo()           # undo AI move
                    if game.board.move_stack:
                        game.undo()       # undo human move too

        # ── Poll AI result ────────────────────────────────────────────────────
        if has_ai:
            move = agent.poll_move()
            if move and not game.board.is_game_over():
                game.apply_move(move)

        # ── Render ────────────────────────────────────────────────────────────
        game.draw_board(screen)
        game.draw_moves(screen)
        game.draw_pieces(screen, piece_font)
        game.draw_coordinates(screen, coord_font)
        game.draw_info(screen, info_font,
                       ai_thinking=has_ai and agent.is_thinking)

        pygame.display.flip()
        clock.tick(60)


if __name__ == "__main__":
    main()
