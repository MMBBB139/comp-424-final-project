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
TIME_MARGIN = 0.2  # Leave time to return a move.

# Give more points to lines close to winning.
LINE_WEIGHTS = (0, 4, 24, 220, 5000)
OPPONENT_LINE_WEIGHTS = (0, 5, 30, 280, 5000)
TOP_SIZE_WEIGHTS = (1, 3, 6)
RESERVE_WEIGHTS = (0, 1, 2)
COVER_BONUS = 5
SELF_STACK_PENALTY = 1

# Give fewer points to lines that need covers.
MIXED_LINE_DISCOUNT = 0.72
IMMEDIATE_THREAT_BONUS = 320
OPPONENT_IMMEDIATE_THREAT_BONUS = 400

# Score what happens when we move a top piece.
SAFE_POP_OUT_BONUS = 3
EXPOSURE_RISK_PENALTY = 3


class SearchTimeout(Exception):
    """The search ran out of time."""


class SearchEngine:
    """Look ahead and pick a move."""

    def line_features(self, owners, sizes, available_counts, line, player, opponent, weights):
        """Score a line and check if it is one move from winning."""
        mine = 0
        mine_by_size = [0, 0, 0]
        small_blockers = 0
        medium_blockers = 0

        for r, c in line:
            owner = int(owners[r, c])
            if owner == player:
                mine += 1
                if ALLOW_MOVES:
                    mine_by_size[int(sizes[r, c])] += 1
            elif owner == opponent:
                size = int(sizes[r, c])
                if size == LARGE:
                    return (0, False)  # Large pieces cannot be covered.
                if size == MEDIUM:
                    medium_blockers += 1
                else:
                    small_blockers += 1
            elif owner != EMPTY:
                return (0, False)  # An obstacle blocks the line.

        if mine == 0:
            return (0, False)

        # Do not count our pieces already on this line.
        small = available_counts[SMALL] - mine_by_size[SMALL]
        medium = available_counts[MEDIUM] - mine_by_size[MEDIUM]
        large = available_counts[LARGE] - mine_by_size[LARGE]
        cover_count = small_blockers + medium_blockers
        missing = len(line) - mine

        # Check if we have enough large pieces.
        if large < medium_blockers:
            return (0, False)

        # Check if we can cover all enemy pieces.
        if medium + large < cover_count:
            return (0, False)

        # Check if we can fill the whole line.
        if small + medium + large < missing:
            return (0, False)

        value = weights[mine] * (MIXED_LINE_DISCOUNT ** cover_count)
        return (int(round(value)), missing == 1)

    def evaluate(self, board, reserves, root_player, opponent):
        """Score the board from our side."""
        owners, sizes = top_view(board)
        score = 0

        # Count the reserve pieces for both players.
        available_counts = {}

        for player in (root_player, opponent):
            available_counts[player] = []

            for size in (SMALL, MEDIUM, LARGE):
                count = int(reserves[player, size])
                available_counts[player].append(count)

        # Count movable board pieces too.
        if ALLOW_MOVES:
            for r in range(BOARD_SIZE):
                for c in range(BOARD_SIZE):
                    owner = int(owners[r, c])
                    if owner in available_counts:
                        available_counts[owner][int(sizes[r, c])] += 1

        # Score lines for both players.
        my_line_weights = LINE_WEIGHTS
        their_line_weights = OPPONENT_LINE_WEIGHTS
        my_threats = 0
        their_threats = 0

        for line in LINES[WIN_LENGTH]:
            my_value, my_one_move = self.line_features(owners, sizes, available_counts[root_player], line, root_player, opponent, my_line_weights)

            their_value, their_one_move = self.line_features(owners, sizes, available_counts[opponent], line, opponent, root_player, their_line_weights)

            score += my_value - their_value
            my_threats += int(my_one_move)
            their_threats += int(their_one_move)

        # Score each one-move threat.
        score += my_threats * IMMEDIATE_THREAT_BONUS
        score -= their_threats * OPPONENT_IMMEDIATE_THREAT_BONUS

        # Score top pieces and covered pieces.
        for r in range(BOARD_SIZE):
            for c in range(BOARD_SIZE):
                top_owner = int(owners[r, c])
                top_size = int(sizes[r, c])

                if top_owner not in (root_player, opponent):
                    continue

                if top_owner == root_player:
                    direction = 1
                else:
                    direction = -1
                score += direction * TOP_SIZE_WEIGHTS[top_size]

                for lower_size in range(top_size):
                    lower_owner = int(board[r, c, lower_size])

                    if lower_owner == EMPTY:
                        continue

                    if lower_owner == top_owner:
                        # Penalize stacking our own pieces.
                        score -= direction * SELF_STACK_PENALTY
                    else:
                        score += direction * COVER_BONUS

                # Find which piece would show up if we move the top piece.
                revealed_owner = EMPTY

                for lower_size in range(top_size - 1, SMALL - 1, -1):
                    if int(board[r, c, lower_size]) != EMPTY:
                        revealed_owner = int(board[r, c, lower_size])
                        break

                if revealed_owner == top_owner:
                    score += direction * SAFE_POP_OUT_BONUS
                elif revealed_owner in (root_player, opponent):
                    score -= direction * EXPOSURE_RISK_PENALTY

        # Give some points for unused pieces.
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

    def order_moves(self, board, reserves, moves, current_player, root_player, deadline):
        """Try promising moves first."""
        if root_player == PLAYER_ONE:
            opponent = PLAYER_TWO
        else:
            opponent = PLAYER_ONE
        scored_moves = []

        for move in moves:
            if time.perf_counter() >= deadline:
                raise SearchTimeout()

            next_board, next_reserves = copy_state(board, reserves)
            execute_move(next_board, next_reserves, current_player, move)

            score = self.evaluate(next_board, next_reserves, root_player, opponent)
            scored_moves.append((score, move))

        # Sort by score, not by the move itself.
        def get_score(item):
            return item[0]

        # MAX goes high to low, MIN goes low to high.
        if current_player == root_player:
            scored_moves.sort(key=get_score, reverse=True)
        else:
            scored_moves.sort(key=get_score)

        ordered_moves = []

        for score, move in scored_moves:
            ordered_moves.append(move)

        return ordered_moves

    def minimax(self, board, reserves, current_player, root_player, depth, alpha, beta, ply, deadline):
        """Search future moves with minimax and alpha-beta."""
        if time.perf_counter() >= deadline:
            raise SearchTimeout()

        is_over, winner, _ = check_endgame(board, reserves, current_player, ply)

        if is_over:
            return self.terminal_score(winner, root_player, ply)

        if depth == 0:
            if root_player == PLAYER_ONE:
                opponent = PLAYER_TWO
            else:
                opponent = PLAYER_ONE
            return self.evaluate(board, reserves, root_player, opponent)

        moves = get_valid_moves(board, reserves, current_player)
        if current_player == PLAYER_ONE:
            next_player = PLAYER_TWO
        else:
            next_player = PLAYER_ONE

        # Skip sorting at depth 1 to avoid scoring twice.
        if depth > 1:
            moves = self.order_moves(board, reserves, moves, current_player, root_player, deadline)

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

        # Opponent's turn: keep the lowest score.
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
        """Keep searching deeper until time runs out."""
        moves = get_valid_moves(board, reserves, player)

        if not moves:
            return None  # No legal moves left.

        best_move = moves[0]  # Keep a legal backup move.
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

                    # Search the rest of this move.
                    score = self.minimax(next_board, next_reserves, opponent, player, depth - 1, alpha, beta, ply + 1, deadline)

                    if score > best_score:
                        best_score = score
                        current_best_move = move

                    alpha = max(alpha, best_score)

            except SearchTimeout:
                # Keep the last finished result.
                break

            best_move = current_best_move

            # Try the last best move first at the next depth.
            ordered_moves = [best_move]

            for move in moves:
                if move is not best_move:
                    ordered_moves.append(move)

            moves = ordered_moves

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