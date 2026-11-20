
"""Student agent: edit ONLY this file."""
from agents.agent import Agent
from store import register_agent
from helpers import (Move, get_valid_moves, execute_move, check_winner,
                     check_endgame, random_move, copy_state, top_view, LINES)
from constants import *
import numpy as np
import time

""" Copy Paste this into terminal to see how your agent performs against the agents. 
for opponent in random_agent greedy_agent student_agent; do
  printf '\n--- Student agent vs %s ---\n' "$opponent"
  python -B simulator.py --player_1 student_agent --player_2 "$opponent" \
    --autoplay --autoplay_runs 100 --seed 42 --strict || break
done
"""
WIN_SCORE = 1000000
PLAYER_ONE = 1
PLAYER_TWO = 2
TIME_MARGIN = 0.4  # Leave some time to return a move.

# Evaluation weights. A nearly complete line is worth much more than several
# unrelated pieces because the aim is to make one winning line.
LINE_WEIGHTS = {
    3: (0, 8, 100, 5000),
    4: (0, 4, 24, 220, 5000),
}
OPPONENT_LINE_WEIGHTS = {
    3: (0, 9, 130, 5000),
    4: (0, 5, 30, 280, 5000),
}
TOP_SIZE_WEIGHTS = (1, 3, 6)
RESERVE_WEIGHTS = (0, 1, 2)
COVER_BONUS = 5
SELF_STACK_PENALTY = 1


class SearchTimeout(Exception):
    """Raised when the search runs out of time."""


class SearchEngine:
    """Look ahead and pick a move."""

    def evaluate(self, board, reserves, root_player, opponent):
        """Estimate a non-terminal position from the root player's perspective.

        The score combines line potential, visible piece strength, remaining
        reserve pieces, and useful covers. Positive values favour root_player;
        negative values favour the opponent.
        """
        owners, sizes = top_view(board)
        score = 0

        # Open lines become increasingly valuable as they approach a win.
        # A line containing the obstacle can never win and is ignored.
        my_line_weights = LINE_WEIGHTS[WIN_LENGTH]
        their_line_weights = OPPONENT_LINE_WEIGHTS[WIN_LENGTH]
        for line in LINES[WIN_LENGTH]:
            line_owners = [int(owners[r, c]) for r, c in line]
            if OBSTACLE in line_owners:
                continue

            mine = line_owners.count(root_player)
            theirs = line_owners.count(opponent)
            if theirs == 0:
                score += my_line_weights[mine]
            if mine == 0:
                # Defensive weights are slightly larger so an opponent threat
                # is addressed before an equally advanced attacking line.
                score -= their_line_weights[theirs]

        # Larger top pieces control a square more securely because fewer pieces
        # can cover them. Covered enemy pieces are temporarily removed from play.
        for r in range(BOARD_SIZE):
            for c in range(BOARD_SIZE):
                top_owner = int(owners[r, c])
                top_size = int(sizes[r, c])
                if top_owner not in (root_player, opponent):
                    continue

                direction = 1 if top_owner == root_player else -1
                score += direction * TOP_SIZE_WEIGHTS[top_size]

                for lower_size in range(top_size):
                    lower_owner = int(board[r, c, lower_size])
                    if lower_owner == EMPTY:
                        continue
                    if lower_owner == top_owner:
                        # Two of one's pieces on one square provide only one
                        # visible contribution to a winning line.
                        score -= direction * SELF_STACK_PENALTY
                    else:
                        score += direction * COVER_BONUS

        # Reserve pieces preserve future placement and covering options. Larger
        # pieces receive a little more weight, but board threats remain dominant.
        for size in (SMALL, MEDIUM, LARGE):
            difference = int(reserves[root_player, size]) - int(reserves[opponent, size])
            score += difference * RESERVE_WEIGHTS[size]

        return int(score)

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
            opponent = PLAYER_TWO if root_player == PLAYER_ONE else PLAYER_ONE
            return self.evaluate(board, reserves, root_player, opponent)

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
