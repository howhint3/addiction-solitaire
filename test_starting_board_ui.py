"""Starting presets reach watched and compared games through the desktop UI."""
from collections import Counter
import queue
import threading
from types import SimpleNamespace
import tkinter as tk
import unittest
from unittest import mock

import addiction_visual as game
from starting_board import GAP, normalize_template


class TestStartingDealRuns(unittest.TestCase):
    def simulate(self, template, mode, count):
        observed = []
        events, boards = queue.Queue(), queue.Queue(maxsize=1)

        def play(initial, strategy, rng, callback=None, stop=None):
            observed.append((strategy, tuple(initial)))
            if callback:
                callback(initial.copy(), 0, 0, None)
            return True, 0, 0

        with mock.patch.object(game, 'play', side_effect=play):
            game.run_simulation(count, 'Priority', mode, events, boards, threading.Event(),
                                SimpleNamespace(value=0), 'CPU', template)
        done = [event for event in list(events.queue) if event[0] == 'done'][0]
        self.assertIsNone(done[7], done)
        self.assertEqual(done[3], count)
        return observed

    def test_every_strategy_gets_the_same_new_deal_with_presets_preserved(self):
        template = [None] * 52
        template[0], template[17], template[38] = (0, 13), (1, 10), GAP
        original = template.copy()
        calls = self.simulate(template, 'compare', 8)
        deals = []
        for offset in range(0, len(calls), 3):
            group = calls[offset:offset + 3]
            self.assertEqual([strategy for strategy, _ in group], list(game.STRATEGIES))
            board = group[0][1]
            self.assertTrue(all(other == board for _, other in group))
            self.assertEqual(Counter(board), Counter(game.DECK))
            self.assertEqual(board[0], (0, 13))
            self.assertEqual(board[17], (1, 10))
            self.assertIsNone(board[38])
            deals.append(board)
        self.assertGreater(len(set(deals)), 1)
        self.assertEqual(template, original)

    def test_watched_games_use_the_same_presets_and_redraw_only_remaining_cards(self):
        template = [None] * 52
        template[7], template[25] = (2, 12), (3, 8)
        calls = self.simulate(template, 'watch', 4)
        self.assertEqual(len(calls), 4)
        for strategy, board in calls:
            self.assertEqual(strategy, 'Priority')
            self.assertEqual(board[7], (2, 12))
            self.assertEqual(board[25], (3, 8))
            self.assertEqual(Counter(board), Counter(game.DECK))
        self.assertGreater(len({board for _, board in calls}), 1)


class TestStartingBoardEditor(unittest.TestCase):
    def setUp(self):
        try:
            self.app = game.Simulator()
        except tk.TclError as exc:
            self.skipTest(f'Tk display unavailable: {exc}')
        self.app.withdraw()
        self.app.after_cancel(self.app.poll_id)
        self.addCleanup(self.app.close)

    def test_editor_opens_as_a_blank_4_by_13_matrix(self):
        self.assertEqual([cell.get() for cell in self.app.starting_cells], [''] * 52)
        self.assertEqual(self.app.requested_starting_board(), normalize_template())
        self.assertEqual(self.app.board_tabs.select(), str(self.app.starting_frame))
        self.assertEqual(len(self.app.starting_entries), 52)

    def test_card_and_gap_input_survives_game_updates_and_can_be_cleared(self):
        self.app.starting_cells[0].set('ks')
        self.app.starting_cells[51].set('Gap')
        self.app.format_starting_cell(0)
        template = self.app.requested_starting_board()
        self.assertEqual(template[0], (0, 13))
        self.assertEqual(template[51], GAP)
        self.app.display_board((game.DECK.copy(), 1, 'Priority', 0, 0, None))
        self.assertEqual(self.app.requested_starting_board(), template)
        self.app.clear_starting_board()
        self.assertEqual(self.app.requested_starting_board(), normalize_template())

    def test_invalid_or_duplicate_input_does_not_start_a_worker(self):
        for values in (('KS', 'ks'), ('ZZ', ''), ('A', '')):
            self.app.clear_starting_board()
            self.app.starting_cells[0].set(values[0])
            self.app.starting_cells[1].set(values[1])
            with mock.patch.object(self.app.process_context, 'Process') as process:
                self.app.begin_run(1, 'Priority', 'compare')
            process.assert_not_called()
            self.assertFalse(self.app.running)
            self.assertIn('Check starting board', self.app.status.get())
            self.assertEqual(self.app.board_tabs.select(), str(self.app.starting_frame))

    def test_a_run_takes_an_immutable_snapshot_and_locks_the_editor(self):
        self.app.starting_cells[10].set('10H')
        with mock.patch.object(self.app.process_context, 'Process') as process:
            process.return_value.start.side_effect = RuntimeError('Test avoids spawning a worker')
            self.app.begin_run(1, 'Priority', 'compare')
        snapshot = process.call_args.kwargs['args'][-1]
        self.assertIsInstance(snapshot, tuple)
        self.assertEqual(snapshot[10], (1, 10))
        self.app.starting_cells[10].set('QC')
        self.assertEqual(snapshot[10], (1, 10))
        self.app.set_controls(True)
        self.assertTrue(all(entry.instate(['disabled']) for entry in self.app.starting_entries))
        self.app.set_controls(False)
        self.assertTrue(all(not entry.instate(['disabled']) for entry in self.app.starting_entries))


if __name__ == '__main__':
    unittest.main()
