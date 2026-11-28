
"""Student agent: edit ONLY this file."""
from agents.agent import Agent
from store import register_agent
from helpers import get_valid_moves, execute_move, check_winner, check_endgame, copy_state
from constants import *
import time


WIN_SCORE = 1000000
PLAYER_ONE = 1
PLAYER_TWO = 2
TIME_MARGIN = 0.4  # Leave some time to return a move.


class SearchTimeout(Exception):
    """Raised when the search runs out of time."""


class SearchEngine:
    """Look ahead and pick a move."""

    def evaluate(self, board, reserves, current_player, root_player, deadline):
        """Score a one-move win for the side to move, as in the greedy agent."""
        for move in get_valid_moves(board, reserves, current_player):
            if time.perf_counter() >= deadline:
                raise SearchTimeout()

            next_board, next_reserves = copy_state(board, reserves)
            execute_move(next_board, next_reserves, current_player, move)
            if check_winner(next_board, current_player) == current_player:
                return 1 if current_player == root_player else -1

        return 0

    def terminal_score(self, winner, root_player, ply):
        """Give a score when the game is over."""
        if winner == root_player:
            return WIN_SCORE - ply  # Winning sooner is better.
        if winner == 0:
            return 0  # Draw.
        return -WIN_SCORE + ply  # Losing later is better.

    def minimax(self, board, reserves, current_player, root_player, depth, alpha, beta, ply, deadline):
        """Look at future moves and return a score.

        On our turn, pick the highest score.
        On the opponent's turn, expect them to pick the lowest score.
        """
        if time.perf_counter() >= deadline:
            raise SearchTimeout()

        is_over, winner, _ = check_endgame(board, reserves, current_player, ply)
        if is_over:
            return self.terminal_score(winner, root_player, ply)

        if depth == 0:
            return self.evaluate(board, reserves, current_player, root_player, deadline)

        moves = get_valid_moves(board, reserves, current_player)
        next_player = PLAYER_TWO if current_player == PLAYER_ONE else PLAYER_ONE

        if current_player == root_player:
            # Our turn: keep the highest score.
            best = float("-inf")
            for move in moves:
                if time.perf_counter() >= deadline:
                    raise SearchTimeout()

                next_board, next_reserves = copy_state(board, reserves)
                execute_move(next_board, next_reserves, current_player, move)
                score = self.minimax(next_board, next_reserves, next_player, root_player, depth - 1, alpha, beta, ply + 1, deadline)
                best = max(best, score)
                alpha = max(alpha, best)
                if alpha >= beta:
                    break  # No need to check the other moves here.
            return best

        # Opponent's turn: expect them to choose the lowest score.
        best = float("inf")
        for move in moves:
            if time.perf_counter() >= deadline:
                raise SearchTimeout()

            next_board, next_reserves = copy_state(board, reserves)
            execute_move(next_board, next_reserves, current_player, move)
            score = self.minimax(next_board, next_reserves, next_player, root_player, depth - 1, alpha, beta, ply + 1, deadline)
            best = min(best, score)
            beta = min(beta, best)
            if alpha >= beta:
                break  # No need to check the other moves here.
        return best

    def choose_move(self, board, reserves, player, opponent, ply, deadline):
        """Search deeper each time and return the best move from the last finished depth."""
        moves = get_valid_moves(board, reserves, player)
        if not moves:
            return None  # No legal moves left.

        best_move = moves[0]  # Keep one legal move in case time runs out.
        depth = 1

        while depth <= MAX_PLIES - ply and time.perf_counter() < deadline:
            current_best_move = moves[0]
            best_score = float("-inf")
            alpha = float("-inf")
            beta = float("inf")

            try:
                for move in moves:
                    if time.perf_counter() >= deadline:
                        raise SearchTimeout()

                    next_board, next_reserves = copy_state(board, reserves)
                    execute_move(next_board, next_reserves, player, move)

                    # If this move wins right away, play it.
                    if check_winner(next_board, player) == player:
                        return move

                    # Search one move deeper each time we finish a full depth.
                    score = self.minimax(next_board, next_reserves, opponent, player, depth - 1, alpha, beta, ply + 1, deadline)
                    if score > best_score:
                        best_score = score
                        current_best_move = move
                    alpha = max(alpha, best_score)
            except SearchTimeout:
                # Ignore this unfinished depth and keep the last result.
                break

            best_move = current_best_move
            depth += 1

        return best_move


@register_agent("student_agent")          # do not change this string
class StudentAgent(Agent):
    def __init__(self):
        """Set up your agent. This runs once per game, before the first move, and must finish
        within INIT_TIME_LIMIT seconds."""
        super().__init__()
        self.name = "StudentAgent"
        self.search = SearchEngine()
        self.turn_index = 0

    def step(self, board, reserves, player, opponent):
        """Return the Move you want to play.
        Takes: board, reserves - your own copies of the current position.
               player, opponent - your player number (1 or 2) and the other one.
        Agent.step in agents/agent.py explains each argument and the time limit.
        """
        deadline = time.perf_counter() + STEP_TIME_LIMIT - TIME_MARGIN

        # ALLOW_MOVES and WIN_LENGTH (from constants) are the rule flags of this game.
        # helpers.get_valid_moves / check_winner already respect them; your own
        # move generator and evaluation function must too.
        ply = 2 * self.turn_index + player - 1
        self.turn_index += 1

        return self.search.choose_move(board, reserves, player, opponent, ply, deadline)
