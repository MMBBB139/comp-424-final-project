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
TIME_MARGIN = 0.2  # Leave some time to return a move.

# Evaluation weights. A nearly complete line is worth much more than several
# unrelated pieces because the aim is to make one winning line.
LINE_WEIGHTS = (0, 4, 24, 220, 5000)
OPPONENT_LINE_WEIGHTS = (0, 5, 30, 280, 5000)
TOP_SIZE_WEIGHTS = (1, 3, 6)
RESERVE_WEIGHTS = (0, 1, 2)
COVER_BONUS = 5
SELF_STACK_PENALTY = 1

# A mixed line is still useful when every non-owned square can be taken with
# a distinct available piece. Covering an opponent is less flexible than
# playing on an empty square, so each required cover discounts the line.
MIXED_LINE_DISCOUNT = 0.72
IMMEDIATE_THREAT_BONUS = 320
OPPONENT_IMMEDIATE_THREAT_BONUS = 400

# Moving a top piece away can reveal the piece below it. Revealing another one
# of our pieces is a useful "pop-out"; revealing an opponent reduces mobility.
SAFE_POP_OUT_BONUS = 3
EXPOSURE_RISK_PENALTY = 3


class SearchTimeout(Exception):
    """Raised when the search runs out of time."""


class SearchEngine:
    """Look ahead and pick a move."""

    def line_features(self, owners, sizes, available_counts,
                      line, player, opponent, weights):
        """Return (line score, is one-move threat) for one player.

        Unlike ordinary tic-tac-toe evaluation, an opponent piece is not an
        automatic permanent blocker: a larger available piece may cover it.
        Empty cells and coverable opponent cells are therefore treated as
        resource requirements for completing the line.
        """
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
                    return (0, False)  # No piece can cover a large piece.
                if size == MEDIUM:
                    medium_blockers += 1
                else:
                    small_blockers += 1
            elif owner != EMPTY:
                return (0, False)  # The obstacle makes this line impossible.

        if mine == 0:
            return (0, False)

        # Moving an owned piece already on the line would free another square.
        small = available_counts[SMALL] - mine_by_size[SMALL]
        medium = available_counts[MEDIUM] - mine_by_size[MEDIUM]
        large = available_counts[LARGE] - mine_by_size[LARGE]
        cover_count = small_blockers + medium_blockers
        missing = len(line) - mine

        # Each stricter requirement is included in the next count, so the
        # same large piece cannot cover two blockers or also fill an empty.
        if (large < medium_blockers
                or medium + large < cover_count
                or small + medium + large < missing):
            return (0, False)

        value = weights[mine] * (MIXED_LINE_DISCOUNT ** cover_count)
        return (int(round(value)), missing == 1)

    def evaluate(self, board, reserves, root_player, opponent):
        """Estimate a non-terminal position from the root player's perspective.

        The score combines line potential, visible piece strength, remaining
        reserve pieces, and useful covers. Positive values favour root_player;
        negative values favour the opponent.
        """
        owners, sizes = top_view(board)
        score = 0

        # Count candidate pieces by owner and size once for all lines.
        available_counts = {
            player: [int(reserves[player, size]) for size in (SMALL, MEDIUM, LARGE)]
            for player in (root_player, opponent)
        }

        if ALLOW_MOVES:
            for r in range(BOARD_SIZE):
                for c in range(BOARD_SIZE):
                    owner = int(owners[r, c])
                    if owner in available_counts:
                        available_counts[owner][int(sizes[r, c])] += 1

        # Score both open and mixed lines. A mixed line remains live only when
        # the player has distinct pieces that can cover every enemy blocker and
        # fill every empty cell needed to complete it.
        my_line_weights = LINE_WEIGHTS
        their_line_weights = OPPONENT_LINE_WEIGHTS
        my_threats = 0
        their_threats = 0

        for line in LINES[WIN_LENGTH]:
            my_value, my_one_move = self.line_features(
                owners, sizes, available_counts[root_player], line,
                root_player, opponent, my_line_weights)

            their_value, their_one_move = self.line_features(
                owners, sizes, available_counts[opponent], line,
                opponent, root_player, their_line_weights)

            score += my_value - their_value
            my_threats += int(my_one_move)
            their_threats += int(their_one_move)

        # Reward each one-move threat without assuming the threats are independent.
        score += my_threats * IMMEDIATE_THREAT_BONUS
        score -= their_threats * OPPONENT_IMMEDIATE_THREAT_BONUS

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

                # Only the highest piece below the top would be revealed by a
                # board move. Keeping our colour visible is a useful pop-out;
                # revealing the opponent makes this top piece partly pinned.
                revealed_owner = EMPTY

                for lower_size in range(top_size - 1, SMALL - 1, -1):
                    if int(board[r, c, lower_size]) != EMPTY:
                        revealed_owner = int(board[r, c, lower_size])
                        break

                if revealed_owner == top_owner:
                    score += direction * SAFE_POP_OUT_BONUS
                elif revealed_owner in (root_player, opponent):
                    score -= direction * EXPOSURE_RISK_PENALTY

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

    def order_moves(self, board, reserves, moves, current_player, root_player, deadline):
        """Search the best-looking moves first to improve alpha-beta pruning."""
        opponent = PLAYER_TWO if root_player == PLAYER_ONE else PLAYER_ONE
        scored_moves = []

        for move in moves:
            if time.perf_counter() >= deadline:
                raise SearchTimeout()

            next_board, next_reserves = copy_state(board, reserves)
            execute_move(next_board, next_reserves, current_player, move)

            score = self.evaluate(next_board, next_reserves, root_player, opponent)
            scored_moves.append((score, move))

        # MAX searches higher scores first; MIN searches lower scores first.
        scored_moves.sort(key=lambda item: item[0], reverse=(current_player == root_player))

        return [move for score, move in scored_moves]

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

        # Skip ordering directly above the leaves to avoid evaluating them twice.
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

            # Search the best move from the completed depth first next time.
            moves = [best_move] + [move for move in moves if move is not best_move]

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