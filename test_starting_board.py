"""Tests for partial starting layouts and identical CPU/CUDA preset handling."""
from collections import Counter
import random
import unittest
from unittest import mock

import addiction_cuda as cuda
from starting_board import (BLANK_TEMPLATE, DECK, GAP, format_cell, make_deal,
                            normalize_template, parse_cell)


def preset_with(placements):
    result = [None] * 52
    for index, card in placements.items():
        result[index] = card
    return result


class TestStartingBoard(unittest.TestCase):
    def test_blank_layout_is_the_same_canonical_random_deal_as_before(self):
        self.assertEqual(normalize_template(), BLANK_TEMPLATE)
        for seed in range(12):
            expected = list(DECK)
            random.Random(seed).shuffle(expected)
            self.assertEqual(make_deal(None, random.Random(seed)), expected)
            expected = list(DECK)
            cuda.XorShift32(cuda._seed_state(seed, 17, 0)).shuffle(expected)
            self.assertEqual(cuda._make_deal(seed, 17), expected)

    def test_only_the_remainder_varies_and_the_deck_stays_complete(self):
        original = preset_with({0: (0, 2), 8: (1, 13), 16: GAP, 31: (3, 10), 51: GAP})
        snapshot = original.copy()
        boards = [make_deal(original, random.Random(seed)) for seed in range(20)]
        self.assertGreater(len({tuple(board) for board in boards}), 1)
        self.assertEqual(original, snapshot)
        for board in boards:
            self.assertEqual(Counter(board), Counter(DECK))
            self.assertEqual(board[0], (0, 2))
            self.assertEqual(board[8], (1, 13))
            self.assertEqual(board[31], (3, 10))
            self.assertIsNone(board[16])
            self.assertIsNone(board[51])
            self.assertEqual(board.count(None), 4)

    def test_a_completely_preset_board_is_unchanged_across_games(self):
        full = [(suit, rank) for suit in range(4) for rank in range(2, 14)] + [GAP] * 4
        for seed in range(5):
            self.assertEqual(make_deal(full, random.Random(seed)), list(DECK))
            self.assertEqual(cuda._make_deal(12345, seed, full), list(DECK))

    def test_nearly_complete_layout_draws_only_the_remaining_cards_and_gaps(self):
        full = [(suit, rank) for suit in range(4) for rank in range(2, 14)] + [GAP] * 4
        full[3], full[17], full[50] = None, None, None
        remaining = {(0, 5), (1, 7), None}
        for seed in range(10):
            result = make_deal(full, random.Random(seed))
            self.assertEqual({result[index] for index in (3, 17, 50)}, remaining)
            self.assertEqual(Counter(result), Counter(DECK))

    def test_normalization_is_immutable_and_rejects_impossible_layouts(self):
        raw = preset_with({3: [1, 9]})
        normal = normalize_template(raw)
        self.assertEqual(normal[3], (1, 9))
        raw[3][1] = 4
        self.assertEqual(normal[3], (1, 9))
        invalid = [[], [None] * 51, [None] * 53, 'x' * 52,
                   preset_with({1: (0, 1)}), preset_with({1: (4, 2)}),
                   preset_with({1: (True, 2)}), preset_with({1: (0, 14)}),
                   preset_with({1: (0, 2), 2: (0, 2)}),
                   preset_with({i: GAP for i in range(5)}),
                   preset_with({1: 'not a card'})]
        for layout in invalid:
            with self.subTest(layout=layout), self.assertRaises(ValueError):
                normalize_template(layout)
        self.assertEqual(normalize_template(preset_with({i: GAP for i in range(4)})).count(GAP), 4)

    def test_card_entry_and_formatting_distinguish_random_cells_and_gaps(self):
        cases = {'': None, ' ? ': None, 'random': None, 'blank': None,
                 '-': GAP, 'gap': GAP, 'empty': GAP,
                 '2s': (0, 2), 'S2': (0, 2), '10 H': (1, 10), 'TH': (1, 10),
                 'K♠': (0, 13), '♣Q': (3, 12), 'jD': (2, 11), '9♥️': (1, 9)}
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(parse_cell(text), expected)
        for card in [None, GAP, *DECK[:48]]:
            self.assertEqual(parse_cell(format_cell(card)), card)
        for text in ('AS', 'a♥', '1H', '14C', 'K', 'SS', 'hello'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_cell(text)

    def test_seed_and_game_index_control_only_the_unset_cells(self):
        template = preset_with({0: (0, 2), 13: (1, 2), 26: GAP})
        a = cuda._make_deal(1234, 0, template)
        self.assertEqual(cuda._make_deal(1234, 0, template), a)
        self.assertNotEqual(cuda._make_deal(1234, 1, template), a)
        self.assertNotEqual(cuda._make_deal(4567, 0, template), a)
        for board in (a, cuda._make_deal(1234, 1, template), cuda._make_deal(4567, 0, template)):
            self.assertEqual(board[0], (0, 2))
            self.assertEqual(board[13], (1, 2))
            self.assertIsNone(board[26])

    def test_a_preset_card_can_still_move_after_dealing(self):
        import addiction_visual as game
        winning = [card for suit in range(4)
                   for card in [*[(suit, rank) for rank in range(2, 14)], GAP]]
        winning[11], winning[12] = winning[12], winning[11]
        initial = make_deal(winning, random.Random(0))
        self.assertEqual(initial[12], (0, 13))
        self.assertIn((12, 11), game.legal_moves(initial))
        self.assertEqual(game.play(initial, 'Priority', random.Random(0)), (True, 1, 0))


class TestStartingBoardGpu(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cuda.probe_cuda()
        except cuda.CudaUnavailable as exc:
            raise unittest.SkipTest(str(exc)) from exc
        cls.backend = cuda.CudaSimulator()
        cls.addClassCleanup(cls.backend.close)

    def compare_to_cpu(self, template, first=9, count=4, seed=0xabcde123):
        expected = {name: [0, 0, 0] for name in cuda.STRATEGIES}
        expected_frame = None
        for index in range(first, first + count):
            result, expected_frame = cuda._cpu_deal(seed, index, 'Lookahead', starting_board=template)
            for name in cuda.STRATEGIES:
                expected[name] = [a + b for a, b in zip(expected[name], result[name])]
        actual, frame = self.backend.run_batch(count, first, seed, 'Lookahead', starting_board=template)
        self.assertEqual(actual, expected)
        self.assertEqual(frame, expected_frame)

    def test_partial_presets_match_cpu_for_all_strategies(self):
        self.compare_to_cpu(preset_with({0: (0, 2), 1: (0, 3), 8: GAP, 19: (2, 13), 40: GAP}))
        self.assertLess(self.backend.last_fallback_count, 4)

    def test_fully_preset_and_fully_random_layouts_match_cpu(self):
        winning = [card for suit in range(4)
                   for card in [*[(suit, rank) for rank in range(2, 14)], GAP]]
        self.compare_to_cpu(winning, count=2)
        self.compare_to_cpu(None, count=2)

    def test_overflow_replay_preserves_the_template(self):
        template = normalize_template(preset_with({0: (0, 2), 3: GAP, 17: (3, 12)}))
        seed, index = 4711, 3
        expected, expected_frame = cuda._cpu_deal(seed, index, 'Priority', starting_board=template)
        with mock.patch.object(self.backend, '_run_raw', return_value=([[(0, 0)] * 3], [1])):
            result, frame = self.backend.run_batch(1, index, seed, 'Priority', starting_board=template)
        self.assertEqual(result, expected)
        self.assertEqual(frame, expected_frame)
        self.assertEqual(self.backend.last_fallback_count, 1)


if __name__ == '__main__':
    unittest.main()
