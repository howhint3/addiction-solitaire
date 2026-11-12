"""Conformance checks for the Addiction rules supplied in the screenshots.

Run from this directory: python -m unittest -v test_addiction_rules
CUDA comparisons run when a supported GPU and compiler are available;
all other rule and strategy checks work without CUDA.
"""
from collections import Counter
import itertools
import random
import tkinter as tk
import unittest
from unittest import mock

import addiction_visual as game


def board_with(placements):
    """Build a complete, unique 48-card board around specified fixture slots."""
    remaining = game.DECK.copy()
    board = [None] * 52
    for index, card in placements.items():
        remaining.remove(card)
        board[index] = card
    remainder = iter(remaining)
    for index in range(52):
        if index not in placements:
            board[index] = next(remainder)
    return board


def permitted(board, source, destination):
    """Literal single-card rule, independent of strategy scoring and history."""
    card = board[source]
    if source == destination or card is None or board[destination] is not None:
        return False
    if destination % 13 == 0:
        return card[1] == 2
    neighbor = board[destination - 1]
    return (neighbor is not None and neighbor[0] == card[0]
            and neighbor[1] + 1 == card[1])


def winning_board(suit_order=(0, 1, 2, 3)):
    return [card for suit in suit_order
            for card in [*[(suit, rank) for rank in range(2, 14)], None]]


class TestGameRules(unittest.TestCase):
    def test_setup_has_four_gaps_and_exactly_one_of_every_non_ace(self):
        self.assertEqual(len(game.DECK), 52)
        self.assertEqual(game.DECK.count(None), 4)
        self.assertEqual(Counter(card for card in game.DECK if card is not None),
                         Counter((suit, rank) for suit in range(4)
                                 for rank in range(2, 14)))
        # Shuffling four anonymous ace gaps is equivalent to dealing a full
        # shuffled deck and removing the four aces from their dealt slots.
        full_deck = [(suit, rank) for suit in range(4) for rank in range(1, 14)]
        random.Random(21).shuffle(full_deck)
        removed_aces = [None if rank == 1 else (suit, rank)
                        for suit, rank in full_deck]
        self.assertEqual(Counter(removed_aces), Counter(game.DECK))

    def test_only_twos_can_enter_a_first_column_gap(self):
        board = board_with({13: None})
        actual = {source for source, destination in game.legal_moves(board)
                  if destination == 13}
        expected = {board.index((suit, 2)) for suit in range(4)}
        self.assertEqual(actual, expected)

    def test_only_the_next_rank_of_the_same_suit_can_fill_a_gap(self):
        board = board_with({5: (2, 5), 6: None, 20: (2, 6)})
        into_gap = [move for move in game.legal_moves(board) if move[1] == 6]
        self.assertEqual(into_gap, [(20, 6)])
        self.assertNotIn((board.index((1, 6)), 6), game.legal_moves(board))
        self.assertNotIn((board.index((2, 7)), 6), game.legal_moves(board))

    def test_king_and_empty_left_neighbors_block_gaps(self):
        board = board_with({4: (2, 13), 5: None, 6: None, 7: None, 8: None})
        self.assertEqual(game.legal_moves(board), [])

    def test_legal_moves_agree_with_the_literal_rule_over_seeded_deals(self):
        for seed in range(12):
            with self.subTest(seed=seed):
                board = game.DECK.copy()
                random.Random(seed).shuffle(board)
                expected = {(source, destination) for source in range(52)
                            for destination in range(52)
                            if permitted(board, source, destination)}
                actual = game.legal_moves(board)
                self.assertEqual(set(actual), expected)
                self.assertEqual(len(actual), len(set(actual)))

    def test_a_move_only_transfers_one_card_and_preserves_the_original(self):
        board = board_with({5: (2, 5), 6: None, 20: (2, 6)})
        original = board.copy()
        result = game.moved(board, (20, 6))
        self.assertEqual(board, original)
        self.assertEqual(result[6], (2, 6))
        self.assertIsNone(result[20])
        self.assertEqual([i for i in range(52) if result[i] != board[i]], [6, 20])
        self.assertEqual(Counter(result), Counter(board))

    def test_any_row_can_hold_any_suit_and_a_win_needs_no_moves_or_shuffles(self):
        for order in itertools.permutations(range(4)):
            with self.subTest(order=order):
                board = winning_board(order)
                self.assertEqual(len(game.fixed_cards(board)), 48)
                self.assertTrue(all(board[row * 13 + 12] is None for row in range(4)))
                self.assertEqual(game.play(board, 'Priority', random.Random(0)),
                                 (True, 0, 0))

    def test_a_king_can_legally_complete_the_last_unfinished_row(self):
        board = winning_board()
        board[11], board[12] = board[12], board[11]
        self.assertEqual(len(game.fixed_cards(board)), 47)
        self.assertEqual(game.legal_moves(board), [(12, 11)])
        self.assertEqual(game.play(board, 'Priority', random.Random(0)),
                         (True, 1, 0))

    def test_correct_placement_requires_an_unbroken_prefix_starting_with_two(self):
        board = board_with({0: (0, 2), 1: (0, 3), 2: (0, 5), 3: (0, 6),
                            13: (1, 3), 14: (1, 4),
                            26: (2, 2), 27: (2, 3), 28: (3, 4), 39: None})
        self.assertEqual(game.fixed_cards(board), {0, 1, 26, 27})

    def test_full_games_obey_moves_preserve_cards_and_shuffle_only_unfixed_slots(self):
        observed_shuffles = 0
        observed_losses = 0
        for strategy in game.STRATEGIES:
            for seed in range(12):
                with self.subTest(strategy=strategy, seed=seed):
                    initial = game.DECK.copy()
                    random.Random(seed).shuffle(initial)
                    original = initial.copy()
                    previous = None
                    previous_moves = previous_redeals = 0

                    def observe(board, moves, redeals, move):
                        nonlocal previous, previous_moves, previous_redeals, observed_shuffles
                        self.assertEqual(Counter(board), Counter(game.DECK))
                        self.assertEqual(len(board), 52)
                        self.assertEqual(board.count(None), 4)
                        self.assertLessEqual(redeals, 3)
                        if previous is not None:
                            if move is not None:
                                source, destination = move
                                self.assertTrue(permitted(previous, source, destination))
                                self.assertEqual(board, game.moved(previous, move))
                                self.assertEqual(moves, previous_moves + 1)
                                self.assertEqual(redeals, previous_redeals)
                            else:
                                observed_shuffles += 1
                                self.assertEqual(redeals, previous_redeals + 1)
                                self.assertEqual(moves, previous_moves)
                                self.assertEqual(game.legal_moves(previous), [])
                                locked = game.fixed_cards(previous)
                                for index in locked:
                                    self.assertEqual(board[index], previous[index])
                                self.assertEqual(Counter(board[i] for i in range(52) if i not in locked),
                                                 Counter(previous[i] for i in range(52) if i not in locked))
                        previous = board.copy()
                        previous_moves, previous_redeals = moves, redeals

                    won, moves, redeals = game.play(initial, strategy, random.Random(seed + 1000), observe)
                    self.assertEqual(initial, original)
                    self.assertEqual(moves, previous_moves)
                    self.assertEqual(redeals, previous_redeals)
                    if won:
                        self.assertEqual(len(game.fixed_cards(previous)), 48)
                        self.assertTrue(all(previous[i] is None for i in (12, 25, 38, 51)))
                    else:
                        observed_losses += 1
                        self.assertEqual(redeals, 3)
                        self.assertEqual(game.legal_moves(previous), [])
        self.assertGreater(observed_shuffles, 0)
        self.assertGreater(observed_losses, 0)


class TestPostedStrategy(unittest.TestCase):
    def high_and_low_fixture(self):
        placements = {i: (2, i + 2) for i in range(9)}
        placements.update({9: None, 19: (3, 7), 20: None, 26: (1, 13),
                           30: (2, 11), 38: None, 41: (0, 9), 42: (3, 8), 51: None})
        board = board_with(placements)
        low, high = (42, 20), (30, 9)
        self.assertIn(low, game.legal_moves(board))
        self.assertIn(high, game.legal_moves(board))
        return board, low, high

    def test_low_cards_precede_even_a_jack_that_extends_a_long_correct_run(self):
        board, low, high = self.high_and_low_fixture()
        for strategy in ('Priority', 'Lookahead'):
            with self.subTest(strategy=strategy):
                self.assertEqual(game.choose_move(board, [high, low], strategy, random.Random(0)), low)

    def test_cards_right_of_kings_are_deferred_when_safer_moves_exist(self):
        # This deal exposed the old soft-score behavior: Priority moved a 5
        # from immediately right of a king, creating a permanently blocked gap.
        board = game.DECK.copy()
        random.Random(9).shuffle(board)
        old_bad_choice = (50, 41)
        self.assertEqual(board[49][1], 13)
        self.assertIn(old_bad_choice, game.legal_moves(board))
        for strategy in ('Priority', 'Lookahead'):
            with self.subTest(strategy=strategy):
                move = game.choose_move(board, game.legal_moves(board), strategy, random.Random(0))
                source = move[0]
                self.assertFalse(source % 13 != 0 and board[source - 1] is not None
                                 and board[source - 1][1] == 13)

    def test_a_safe_king_precedes_creating_a_new_gap_after_a_king(self):
        board = board_with({8: (2, 12), 9: None, 12: None, 25: None,
                            29: (1, 5), 30: (2, 13), 40: (3, 4), 41: None,
                            49: (0, 13), 50: (3, 5)})
        safe_king, blocked_low = (30, 9), (50, 41)
        for move in (safe_king, blocked_low):
            self.assertIn(move, game.legal_moves(board))
        for strategy in ('Priority', 'Lookahead'):
            with self.subTest(strategy=strategy):
                self.assertEqual(game.choose_move(board, [blocked_low, safe_king], strategy,
                                                  random.Random(0)), safe_king)

    def test_strategy_preferences_do_not_remove_legal_moves_from_random(self):
        board, low, high = self.high_and_low_fixture()

        class PickLast:
            def choice(self, values):
                return values[-1]

        self.assertEqual(game.choose_move(board, [low, high], 'Random', PickLast()), high)


class TestGpuRules(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import addiction_cuda
        try:
            addiction_cuda.probe_cuda()
        except addiction_cuda.CudaUnavailable as exc:
            raise unittest.SkipTest(str(exc)) from exc
        cls.cuda = addiction_cuda
        cls.backend = addiction_cuda.CudaSimulator()
        cls.addClassCleanup(cls.backend.close)

    def test_gpu_matches_all_three_cpu_strategies_on_identical_seeded_deals(self):
        seed, first, count = 0x123456789abcdef0, 17, 16
        expected = {name: [0, 0, 0] for name in game.STRATEGIES}
        expected_frame = None
        for index in range(first, first + count):
            result, expected_frame = self.cuda._cpu_deal(seed, index, 'Lookahead')
            for name in game.STRATEGIES:
                expected[name] = [a + b for a, b in zip(expected[name], result[name])]
        actual, frame = self.backend.run_batch(count, first, seed, 'Lookahead')
        self.assertEqual(actual, expected)
        self.assertEqual(frame, expected_frame)
        self.assertLess(self.backend.last_fallback_count, count)
        self.assertEqual(Counter(frame[0]), Counter(game.DECK))

    def test_gpu_batch_boundaries_and_preview_choice_do_not_change_game_results(self):
        seed, first = 20261112, 321
        whole, _ = self.backend.run_batch(5, first, seed, 'Priority')
        left, _ = self.backend.run_batch(2, first, seed, 'Random')
        right, frame = self.backend.run_batch(3, first + 2, seed, 'Lookahead')
        for name in game.STRATEGIES:
            self.assertEqual(whole[name], [a + b for a, b in zip(left[name], right[name])])
        self.assertEqual(frame[1], first + 5)
        self.assertEqual(frame[2], 'Lookahead')


class TestElapsedDisplay(unittest.TestCase):
    def setUp(self):
        try:
            self.app = game.Simulator()
        except tk.TclError as exc:
            self.skipTest(f'Tk display unavailable: {exc}')
        self.app.withdraw()
        self.app.after_cancel(self.app.poll_id)
        self.addCleanup(self.app.close)

    def test_watched_game_clock_resets_between_games(self):
        self.app.run_mode = 'watch'
        self.app.run_started_at = 100.0
        board = winning_board()
        with mock.patch.object(game.time, 'monotonic', return_value=105.0):
            self.app.display_board((board, 1, 'Priority', 0, 0, None))
        with mock.patch.object(game.time, 'monotonic', return_value=112.5):
            self.app.update_elapsed()
        self.assertEqual(self.app.elapsed.get(), 'Elapsed: 12.5s · This game: 7.5s')
        with mock.patch.object(game.time, 'monotonic', return_value=115.0):
            self.app.display_board((board, 2, 'Priority', 0, 0, None))
            self.app.update_elapsed()
        self.assertEqual(self.app.elapsed.get(), 'Elapsed: 15.0s · This game: 0.0s')

    def test_stopped_run_keeps_its_final_elapsed_time(self):
        self.app.running = True
        self.app.run_mode = 'watch'
        self.app.run_started_at = 100.0
        self.app.game_started_at = 105.0
        results = {name: [0, 0, 0] for name in game.STRATEGIES}
        results['Priority'] = [0, 1, 10]
        self.app.events.put(('done', results, True, 1, 3, 'watch', False, None))
        with mock.patch.object(game.time, 'monotonic', return_value=120.0):
            self.app.poll()
            self.app.after_cancel(self.app.poll_id)
        self.assertFalse(self.app.running)
        stopped_time = self.app.elapsed.get()
        with mock.patch.object(game.time, 'monotonic', return_value=130.0):
            self.app.poll()
            self.app.after_cancel(self.app.poll_id)
        self.assertEqual(self.app.elapsed.get(), stopped_time)
        self.assertEqual(stopped_time, 'Elapsed: 20.0s · This game: 15.0s')


if __name__ == '__main__':
    unittest.main()
