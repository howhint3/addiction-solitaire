"""Watch Addiction Solitaire or compare three strategies on identical deals.

Run: python addiction_visual.py
Uses only Python's standard library.
"""
import multiprocessing
import queue
import random
import secrets
import time
import tkinter as tk
from tkinter import ttk

from starting_board import GAP, format_cell, make_deal, normalize_template, parse_cell

DECK = [(s, r) for s in range(4) for r in range(2, 14)] + [None] * 4
SUITS = ('♠', '♥', '♦', '♣')
STRATEGIES = ('Random', 'Priority', 'Lookahead')
BG = '#101827'
PANEL = '#1b293d'
MUTED = '#a5b4cc'


def fixed_cards(board):
    fixed = set()
    for row in range(4):
        start = row * 13
        first = board[start]
        if first is None or first[1] != 2:
            continue
        suit = first[0]
        for col in range(12):
            if board[start + col] == (suit, col + 2):
                fixed.add(start + col)
            else:
                break
    return fixed


def legal_moves(board):
    positions = {card: i for i, card in enumerate(board) if card is not None}
    result = []
    for gap, card in enumerate(board):
        if card is not None:
            continue
        if gap % 13 == 0:
            result.extend((positions[(s, 2)], gap) for s in range(4))
        else:
            left = board[gap - 1]
            if left is not None and left[1] < 13:
                result.append((positions[(left[0], left[1] + 1)], gap))
    return result


def moved(board, move):
    copy = board.copy()
    src, dst = move
    copy[dst], copy[src] = copy[src], None
    return copy


def move_tier(board, move):
    """Strategy advice from the screenshots; it does not change move legality.

    Delay cards immediately right of a king until safer moves are exhausted.
    Within either group, play 2–10 before J/Q, and kings last.
    """
    src, _ = move
    rank = board[src][1]
    right_of_king = (src % 13 > 0 and board[src - 1] is not None
                     and board[src - 1][1] == 13)
    rank_tier = 0 if rank < 11 else 1 if rank < 13 else 2
    return int(right_of_king) * 3 + rank_tier


def choose_move(board, options, strategy, rng):
    if strategy == 'Random':
        return rng.choice(options)
    best_tier = min(move_tier(board, move) for move in options)
    options = [move for move in options if move_tier(board, move) == best_tier]
    fixed = fixed_cards(board)

    def score(move):
        src, dst = move
        rank = board[src][1]
        value = (100 if dst % 13 == 0 else 80 if dst - 1 in fixed else 0)
        value += (14 - rank) * 2
        if rank >= 11:
            value -= 50
        if rank == 13:
            value -= 100
        if src % 13 < 12 and board[src + 1] is None:
            value += 10
        if src in fixed:
            value -= 1000
        if strategy == 'Lookahead':
            next_board = moved(board, move)
            value += (len(fixed_cards(next_board)) - len(fixed)) * 35
            value += len(legal_moves(next_board)) * 2
        return value

    scores = [score(m) for m in options]
    best = max(scores)
    return rng.choice([m for m, s in zip(options, scores) if s == best])


def play(initial, strategy, rng, callback=None, stop=None):
    board = initial.copy()
    total_moves = 0
    redeals = 0

    def stopped():
        return stop is not None and stop.is_set()

    if stopped():
        return None, total_moves, redeals
    if callback:
        callback(board, total_moves, redeals, None)
    while True:
        seen = set()
        while True:
            if stopped():
                return None, total_moves, redeals
            if len(fixed_cards(board)) == 48:
                return True, total_moves, redeals
            state = tuple(board)
            if state in seen:
                break
            seen.add(state)
            options = legal_moves(board)
            # Avoid cycles when an alternative move exists.
            options = [m for m in options if tuple(moved(board, m)) not in seen]
            if not options:
                break
            move = choose_move(board, options, strategy, rng)
            board = moved(board, move)
            total_moves += 1
            if callback:
                callback(board, total_moves, redeals, move)
        if stopped():
            return None, total_moves, redeals
        if redeals == 3:
            return len(fixed_cards(board)) == 48, total_moves, redeals
        locked = fixed_cards(board)
        indices = [i for i in range(52) if i not in locked]
        cards = [board[i] for i in indices]
        rng.shuffle(cards)
        for i, card in zip(indices, cards):
            board[i] = card
        redeals += 1
        if callback:
            callback(board, total_moves, redeals, None)


def card_name(card):
    suit, rank = card
    return {11: 'J', 12: 'Q', 13: 'K'}.get(rank, str(rank)) + SUITS[suit]


def run_simulation(n, chosen, mode, events, board_updates, stop_event, delay_value, engine='Auto',
                   starting_board=None):
    """Run calculations in a child process; no Tk objects cross this boundary."""
    results = {s: [0, 0, 0] for s in STRATEGIES}
    completed = 0
    error = None
    last_won = None
    last_frame = None
    next_board_time = 0.0

    def publish_frame(frame):
        snapshot = (frame[0].copy(), *frame[1:])
        try:
            board_updates.put_nowait(snapshot)
        except queue.Full:
            # A multiprocessing queue's feeder may still be sending its item.
            # Dropping a preview is safe; the final frame also travels with done.
            try:
                board_updates.get_nowait()
            except queue.Empty:
                return
            try:
                board_updates.put_nowait(snapshot)
            except queue.Full:
                pass

    try:
        starting_board = normalize_template(starting_board)
        use_gpu = mode == 'compare' and (engine == 'GPU' or (engine == 'Auto' and n >= 512))
        if use_gpu:
            gpu = None
            try:
                events.put(('engine', 'GPU · starting…', None))
                from addiction_cuda import CudaSimulator
                gpu = CudaSimulator()
                events.put(('engine', f'GPU · {gpu.device_name}', None))
                batch_size = max(1, min(8192, getattr(gpu, 'batch_size', 1024)))
                seed = secrets.randbits(64)
                while completed < n and not stop_event.is_set():
                    count = min(batch_size, n - completed)
                    batch_results, frame = gpu.run_batch(count, completed, seed, chosen,
                                                        stop_event=stop_event,
                                                        starting_board=starting_board)
                    for strategy in STRATEGIES:
                        row = batch_results[strategy]
                        if len(row) != 3 or row[1] != count or not 0 <= row[0] <= count or row[2] < 0:
                            raise RuntimeError('GPU returned incomplete batch results')
                    for strategy in STRATEGIES:
                        for index in range(3):
                            results[strategy][index] += batch_results[strategy][index]
                    completed += count
                    last_frame = frame
                    if frame is not None:
                        publish_frame(frame)
                    events.put(('progress', completed, n, {s: x.copy() for s, x in results.items()}))
                return
            except Exception as exc:
                if stop_event.is_set():
                    return
                reason = str(exc).splitlines()[0][:140]
                if engine == 'GPU':
                    raise RuntimeError(f'GPU simulation failed: {reason}') from exc
                events.put(('engine', 'CPU (GPU unavailable)',
                            f'GPU unavailable; continuing on CPU. {reason}'))
            finally:
                if gpu is not None:
                    try:
                        gpu.close()
                    except Exception:
                        # Exiting the child also releases its CUDA context.
                        # Preserve the original failure or completed results.
                        pass
        else:
            events.put(('engine', 'CPU · animated playback' if mode == 'watch' else 'CPU', None))
        deal_rng = random.Random(secrets.randbits(128))
        strategy_rng = {s: random.Random(secrets.randbits(128)) for s in STRATEGIES}
        strategies = (chosen,) if mode == 'watch' else STRATEGIES
        last_progress_time = 0.0
        for game in range(completed, n):
            if stop_event.is_set():
                break
            initial = make_deal(starting_board, deal_rng)
            report_due = (game == 0 or game == n - 1 or
                          time.monotonic() - last_progress_time >= 0.1)
            finished = True
            for strategy in strategies:
                if stop_event.is_set():
                    finished = False
                    break
                capture = strategy == chosen and report_due

                def callback(board, steps, redeals, move):
                    nonlocal last_frame, next_board_time
                    last_frame = (board, game + 1, strategy, steps, redeals, move)
                    if mode == 'watch':
                        delay = delay_value.value / 1000
                        now = time.monotonic()
                        if delay > 0 or now >= next_board_time:
                            publish_frame(last_frame)
                            next_board_time = now + 1 / 30
                        if delay > 0:
                            stop_event.wait(delay)

                won, steps, _ = play(initial, strategy, strategy_rng[strategy],
                                     callback if mode == 'watch' or capture else None,
                                     stop_event)
                if won is None:
                    finished = False
                    break
                last_won = won
                results[strategy][0] += int(won)
                results[strategy][1] += 1
                results[strategy][2] += steps
            if not finished:
                break
            completed += 1
            if report_due:
                if mode != 'watch' and last_frame is not None:
                    publish_frame(last_frame)
                events.put(('progress', completed, n, {s: x.copy() for s, x in results.items()}))
                last_progress_time = time.monotonic()
    except Exception as exc:
        error = f'{type(exc).__name__}: {exc}'
    finally:
        events.put(('done', {s: x.copy() for s, x in results.items()},
                    stop_event.is_set(), completed, n, mode, last_won, error, last_frame))


class Simulator(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title('Addiction Solitaire — Watch & Compare')
        self.geometry(f'{min(1220, self.winfo_screenwidth() - 60)}x'
                      f'{min(920, self.winfo_screenheight() - 80)}')
        self.minsize(940, 820)
        self.configure(bg=BG)
        self.process_context = multiprocessing.get_context('spawn')
        self.events = queue.Queue()
        # Keep only the newest board when the user selects instant playback.
        self.board_updates = queue.Queue(maxsize=1)
        self.stop_event = self.process_context.Event()
        self.worker_process = None
        self.retired_workers = []
        self.worker_exited_at = None
        self.shared_delay = self.process_context.Value('d', 250.0)
        self.running = False
        self.closing = False
        self.results = {name: [0, 0, 0] for name in STRATEGIES}
        self.game_count = tk.StringVar(value='1')
        self.strategy = tk.StringVar(value='Priority')
        self.engine_choice = tk.StringVar(value='Auto')
        self.engine_info = tk.StringVar(value='Auto: GPU from 512 deals')
        self.starting_cells = [tk.StringVar(value='') for _ in range(52)]
        self.starting_entries = []
        self.starting_summary = tk.StringVar(value='All 52 cells random. Each new deal uses a fresh shuffle.')
        self.speed = tk.DoubleVar(value=250)
        self.delay_ms = 250.0
        self.speed.trace_add('write', self.update_delay)
        self.status = tk.StringVar(value='Choose 1 starting deal for one game, or a larger count for several. Watch games follows your selected strategy.')
        self.progress = tk.StringVar(value='No experiment running')
        self.elapsed = tk.StringVar(value='Elapsed: 0.0s')
        self.run_started_at = None
        self.game_started_at = None
        self.watched_game = None
        self.stats = tk.StringVar(value='The board will appear when a game starts.')
        self.move_text = tk.StringVar(value='Yellow highlights the latest move. Green marks an ordered run starting with a 2.')
        self.board_title = tk.StringVar(value='WATCH A GAME')
        self.results_title = tk.StringVar(value='RESULTS  /  Coloured = wins · red = losses · finished games only')
        self.board = None
        self.last_move = None
        self.run_mode = 'compare'
        self.build()
        self.protocol('WM_DELETE_WINDOW', self.close)
        self.poll_id = self.after(35, self.poll)

    def update_delay(self, *_):
        # Tk variables are read only on Tk's main thread.
        self.delay_ms = float(self.speed.get())
        self.shared_delay.value = self.delay_ms

    def build(self):
        style = ttk.Style(self)
        style.theme_use('clam')
        style.configure('TButton', padding=(10, 7))
        style.configure('Accent.TButton', background='#2b806f', foreground='white')
        style.map('Accent.TButton', background=[('active', '#359984')])
        style.configure('Horizontal.TProgressbar', background='#72d6c1',
                        troughcolor=PANEL, borderwidth=0)
        style.configure('TNotebook', background=BG, borderwidth=0)
        style.configure('TNotebook.Tab', padding=(16, 7), background=PANEL,
                        foreground=MUTED)
        style.map('TNotebook.Tab', background=[('selected', '#146247')],
                  foreground=[('selected', 'white')])
        style.configure('Starting.TEntry', fieldbackground='#f8fafc', foreground='#111827',
                        padding=(3, 6))
        style.configure('Invalid.Starting.TEntry', fieldbackground='#fee2e2', foreground='#991b1b')
        root = tk.Frame(self, bg=BG)
        root.pack(fill='both', expand=True, padx=20, pady=16)

        tk.Label(root, text='ADDICTION SOLITAIRE', font=('Segoe UI', 20, 'bold'),
                 fg='white', bg=BG).pack(anchor='w')
        tk.Label(root, text='Watch the chosen number of games, or compare three strategies on the same starting deals.',
                 font=('Segoe UI', 10), fg=MUTED, bg=BG).pack(anchor='w', pady=(0, 12))

        controls = tk.Frame(root, bg=PANEL, padx=12, pady=10)
        controls.pack(fill='x')
        controls.columnconfigure(4, weight=1)
        tk.Label(controls, text='Watch strategy', bg=PANEL, fg='white').grid(row=1, column=0, sticky='w', pady=(7, 0))
        self.strategy_box = ttk.Combobox(controls, textvariable=self.strategy, values=STRATEGIES,
                                        state='readonly', width=12)
        self.strategy_box.grid(row=1, column=1, padx=(8, 12), pady=(7, 0))
        self.watch_button = ttk.Button(controls, text='Watch games',
                                       command=self.start_watch)
        self.watch_button.grid(row=1, column=2, sticky='w', pady=(7, 0))
        tk.Label(controls, text='Playback delay (ms)', bg=PANEL, fg=MUTED).grid(row=1, column=3, padx=(18, 8), pady=(7, 0))
        self.speed_scale = tk.Scale(controls, variable=self.speed, from_=0, to=600,
                                   orient='horizontal', resolution=25, showvalue=True, length=165,
                                   bg=PANEL, fg='white', highlightthickness=0, troughcolor='#415675')
        self.speed_scale.grid(row=1, column=4, sticky='w', pady=(7, 0))
        self.stop_button = ttk.Button(controls, text='Stop', command=self.request_stop, state='disabled')
        self.stop_button.grid(row=0, column=5, rowspan=2, padx=(12, 0), sticky='e')

        tk.Label(controls, text='Starting deals', bg=PANEL, fg='white').grid(row=0, column=0, sticky='w')
        self.deals_box = ttk.Combobox(controls, textvariable=self.game_count,
                                     values=['1', '10', '100', '1000', '10000', '100000'], width=12)
        self.deals_box.grid(row=0, column=1, padx=(8, 12))
        self.deals_box.bind('<Return>', self.run_from_keyboard)
        self.bind('<Control-Return>', self.run_from_keyboard)
        self.compare_button = ttk.Button(controls, text='▶ Run simulation', style='Accent.TButton', command=self.start_run)
        self.compare_button.grid(row=0, column=2, sticky='w')
        compute_controls = tk.Frame(controls, bg=PANEL)
        compute_controls.grid(row=0, column=3, columnspan=2, sticky='w', padx=(18, 0))
        tk.Label(compute_controls, text='Compute', bg=PANEL, fg='white').pack(side='left')
        self.engine_box = ttk.Combobox(compute_controls, textvariable=self.engine_choice,
                                       values=['Auto', 'GPU', 'CPU'], state='readonly', width=6)
        self.engine_box.pack(side='left', padx=(7, 9))
        tk.Label(compute_controls, textvariable=self.engine_info, bg=PANEL, fg=MUTED).pack(side='left')

        self.status_label = tk.Label(root, textvariable=self.status, fg='#e2e8f0', bg=BG,
                                     font=('Segoe UI', 10), anchor='w', justify='left')
        self.status_label.pack(fill='x', pady=(12, 3))
        self.status_label.bind('<Configure>', lambda event: self.status_label.configure(wraplength=event.width))
        progress_row = tk.Frame(root, bg=BG)
        progress_row.pack(fill='x')
        tk.Label(progress_row, textvariable=self.progress, fg='#72d6c1', bg=BG).pack(side='left')
        self.progress_bar = ttk.Progressbar(progress_row, mode='determinate', length=200)
        self.progress_bar.pack(side='right')
        tk.Label(progress_row, textvariable=self.elapsed, fg=MUTED, bg=BG).pack(side='right', padx=12)

        self.board_tabs = ttk.Notebook(root)
        self.board_tabs.pack(fill='both', expand=True, pady=(12, 8))
        self.starting_frame = tk.Frame(self.board_tabs, bg=PANEL, padx=12, pady=10)
        self.game_frame = tk.Frame(self.board_tabs, bg=BG)
        self.board_tabs.add(self.starting_frame, text='Starting board')
        self.board_tabs.add(self.game_frame, text='Game')
        self.build_starting_board()
        board_header = tk.Frame(self.game_frame, bg=BG)
        board_header.pack(fill='x', pady=(8, 5))
        tk.Label(board_header, textvariable=self.board_title, fg='white', bg=BG,
                 font=('Segoe UI', 11, 'bold')).pack(side='left')
        tk.Label(board_header, textvariable=self.stats, fg=MUTED, bg=BG).pack(side='right')
        self.canvas = tk.Canvas(self.game_frame, bg='#146247', height=180, highlightthickness=0)
        self.canvas.pack(fill='both', expand=True)
        self.canvas.bind('<Configure>', lambda event: self.draw_board())
        self.move_label = tk.Label(self.game_frame, textvariable=self.move_text, fg='#fde68a', bg=BG,
                                   anchor='w', justify='left', font=('Segoe UI', 10))
        self.move_label.pack(fill='x', pady=(6, 8))
        self.move_label.bind('<Configure>', lambda event: self.move_label.configure(wraplength=event.width))

        rules = ('Goal: four rows of 2 → K, each in one suit, with a final empty space. '
                 'Fill a gap with the next card of the same suit as its left neighbor; '
                 'a first-column gap takes any 2. Gaps after kings or other gaps are blocked. '
                 'Up to 3 reshuffles keep the green runs in place.')
        self.rules_label = tk.Label(root, text=rules, fg=MUTED, bg=BG, anchor='w', justify='left',
                                    font=('Segoe UI', 9))
        self.rules_label.pack(fill='x', pady=(0, 10))
        self.rules_label.bind('<Configure>', lambda event: self.rules_label.configure(wraplength=event.width))

        tk.Label(root, textvariable=self.results_title, fg='white', bg=BG,
                 font=('Segoe UI', 10, 'bold')).pack(anchor='w')
        self.graph = tk.Canvas(root, bg=PANEL, height=135, highlightthickness=0)
        self.graph.pack(fill='x', pady=(6, 0))
        self.graph.bind('<Configure>', lambda event: self.draw_graph())
        tk.Label(root, text='Random: any legal move   ·   Priority: low cards first, king neighbours last   ·   Lookahead: Priority + next board',
                 fg=MUTED, bg=BG, font=('Segoe UI', 9)).pack(anchor='w', pady=(7, 0))
        self.draw_board()
        self.draw_graph()

    def build_starting_board(self):
        parent = self.starting_frame
        heading = tk.Frame(parent, bg=PANEL)
        heading.pack(fill='x')
        tk.Label(heading, text='STARTING BOARD FOR EVERY GAME', fg='white', bg=PANEL,
                 font=('Segoe UI', 11, 'bold')).pack(side='left')
        self.clear_starting_button = ttk.Button(heading, text='Clear presets',
                                                command=self.clear_starting_board)
        self.clear_starting_button.pack(side='right')
        help_label = tk.Label(parent,
                             text='Enter cards in any cells. Blank cells draw from the remaining deck, freshly shuffled each game.',
                             fg=MUTED, bg=PANEL, anchor='w', justify='left')
        help_label.pack(fill='x', pady=(4, 7))
        help_label.bind('<Configure>', lambda event: help_label.configure(wraplength=event.width))
        grid = tk.Frame(parent, bg=PANEL)
        grid.pack(fill='x', pady=(0, 7))
        for col in range(13):
            grid.columnconfigure(col + 1, weight=1, uniform='cards')
            tk.Label(grid, text=str(col + 1), bg=PANEL, fg=MUTED,
                     font=('Segoe UI', 9)).grid(row=0, column=col + 1, pady=(0, 4))
        for row in range(4):
            tk.Label(grid, text=str(row + 1), bg=PANEL, fg='white',
                     font=('Segoe UI', 10, 'bold')).grid(row=row + 1, column=0, padx=(0, 7))
            for col in range(13):
                index = row * 13 + col
                entry = ttk.Entry(grid, textvariable=self.starting_cells[index], width=4,
                                  justify='center', font=('Segoe UI', 12, 'bold'),
                                  style='Starting.TEntry')
                entry.grid(row=row + 1, column=col + 1, padx=2, pady=3, sticky='ew')
                entry.bind('<FocusOut>', lambda event, i=index: self.format_starting_cell(i))
                entry.bind('<Return>', lambda event, i=index: self.next_starting_cell(i))
                self.starting_cells[index].trace_add('write', self.starting_board_changed)
                self.starting_entries.append(entry)
        legend = ('S = spades   H = hearts   D = diamonds   C = clubs   |   '
                  'Cards: 2–10, J, Q, K (e.g. KS, 10H)   |   Gap = a preset empty slot')
        label = tk.Label(parent, text=legend, fg=MUTED, bg=PANEL, anchor='w', justify='left',
                         font=('Segoe UI', 9))
        label.pack(fill='x')
        label.bind('<Configure>', lambda event: label.configure(wraplength=event.width))
        tk.Label(parent, textvariable=self.starting_summary, fg='#72d6c1', bg=PANEL,
                 anchor='w', font=('Segoe UI', 10)).pack(fill='x', pady=(7, 0))

    def starting_board_changed(self, *_):
        for entry in self.starting_entries:
            entry.configure(style='Starting.TEntry')
        values = []
        try:
            values = [parse_cell(var.get()) for var in self.starting_cells]
            normalize_template(values)
        except ValueError:
            self.starting_summary.set('Use each card once; up to 4 preset gaps. Invalid entries are highlighted when you start.')
            return
        cards = sum(value is not None and value != GAP for value in values)
        gaps = values.count(GAP)
        if not cards and not gaps:
            self.starting_summary.set('All 52 cells random. Each new deal uses a fresh shuffle.')
        else:
            self.starting_summary.set(f'{cards} preset cards · {gaps} preset gaps · '
                                      f'{values.count(None)} random cells. Presets apply to every starting deal.')

    def clear_starting_board(self):
        if self.running:
            return
        for var in self.starting_cells:
            var.set('')
        self.starting_entries[0].focus_set()

    def format_starting_cell(self, index):
        if self.running:
            return
        try:
            value = parse_cell(self.starting_cells[index].get())
        except ValueError:
            return
        self.starting_cells[index].set(format_cell(value))

    def next_starting_cell(self, index):
        self.format_starting_cell(index)
        self.starting_entries[(index + 1) % 52].focus_set()
        return 'break'

    def requested_starting_board(self):
        values, bad = [], []
        positions = {}
        gaps = []
        for index, var in enumerate(self.starting_cells):
            self.starting_entries[index].configure(style='Starting.TEntry')
            try:
                value = parse_cell(var.get())
            except ValueError:
                value = None
                bad.append(index)
            values.append(value)
            if value == GAP:
                gaps.append(index)
            elif value is not None:
                positions.setdefault(value, []).append(index)
        for indices in positions.values():
            if len(indices) > 1:
                bad.extend(indices)
        if len(gaps) > 4:
            bad.extend(gaps)
        if bad:
            for index in bad:
                self.starting_entries[index].configure(style='Invalid.Starting.TEntry')
            self.board_tabs.select(self.starting_frame)
            index = min(bad)
            self.starting_entries[index].focus_set()
            row, col = divmod(index, 13)
            self.status.set(f'Check starting board row {row + 1}, column {col + 1}. '
                            'Use cards such as KS or 10H once each, and no more than 4 Gap cells.')
            return None
        return normalize_template(values)

    def draw_board(self):
        c = self.canvas
        c.delete('all')
        width = c.winfo_width()
        height = c.winfo_height()
        if width < 2:
            return
        if self.board is None:
            c.create_text(width / 2, height * 0.42, text='Ready to simulate', fill='white',
                          font=('Segoe UI', 19, 'bold'))
            c.create_text(width / 2, height * 0.55, text='Set Starting deals to 1 for a single deal, or choose a larger number.',
                          fill='#d5f6e6', font=('Segoe UI', 11))
            c.create_text(width / 2, height * 0.67, text='Watch games follows your strategy. Run simulation compares all 3.',
                          fill='#d5f6e6', font=('Segoe UI', 10))
            return

        left, right, gap = 35, 14, 5
        cell_w = (width - left - right - 12 * gap) / 13
        row_pitch = max(30, (height - 52) / 4)
        cell_h = row_pitch - 10
        fixed = fixed_cards(self.board)
        for col in range(13):
            c.create_text(left + col * (cell_w + gap) + cell_w / 2, 14,
                          text=str(col + 1), fill='#c5e8d6', font=('Segoe UI', 8))
        for row in range(4):
            c.create_text(16, 29 + cell_h / 2 + row * row_pitch, text=str(row + 1), fill='#c5e8d6',
                          font=('Segoe UI', 10, 'bold'))
        for i, card in enumerate(self.board):
            row, col = divmod(i, 13)
            x = left + col * (cell_w + gap)
            y = 29 + row * row_pitch
            if card is None:
                old_place = self.last_move is not None and i == self.last_move[0]
                c.create_rectangle(x, y, x + cell_w, y + cell_h,
                                   outline='#fbbf24' if old_place else '#8ac3a9',
                                   width=3 if old_place else 1, dash=(5, 4))
                continue
            latest = self.last_move is not None and i == self.last_move[1]
            c.create_rectangle(x, y, x + cell_w, y + cell_h,
                               fill='#fff1b8' if latest else '#dcfce7' if i in fixed else '#ffffff',
                               outline='#fbbf24' if latest else '#b7c7be', width=3 if latest else 1)
            c.create_text(x + cell_w / 2, y + cell_h / 2, text=card_name(card),
                          font=('Segoe UI', max(11, min(19, int(cell_w / 3.1), int(cell_h / 2.4))), 'bold'),
                          fill='#b91c1c' if card[0] in (1, 2) else '#111827')
        c.create_text(width / 2, height - 14, text='Green: ordered run from 2     Yellow: latest card and the gap it left',
                      fill='#d5f6e6', font=('Segoe UI', 9))

    def draw_graph(self):
        c = self.graph
        c.delete('all')
        width = c.winfo_width()
        if width < 2:
            return
        bar_start = 120
        available = max(30, width - bar_start - 315)
        for i, name in enumerate(STRATEGIES):
            y = 8 + i * 36
            wins, count, moves = self.results[name]
            losses = count - wins
            rate = 100 * wins / count if count else 0
            c.create_text(14, y + 11, text=name, anchor='w', fill='white', font=('Segoe UI', 10))
            c.create_rectangle(bar_start, y, bar_start + available, y + 23,
                               fill='#804452' if count else '#32445e', outline='')
            if rate:
                c.create_rectangle(bar_start, y, bar_start + available * rate / 100, y + 23,
                                   fill=('#60a5fa', '#fbbf24', '#34d399')[i], outline='')
            text = (f'{rate:.1f}% won · {wins:,} {"win" if wins == 1 else "wins"} · '
                    f'{losses:,} {"loss" if losses == 1 else "losses"}'
                    if count else '—  No completed games')
            c.create_text(bar_start + available + 12, y + 11, text=text, anchor='w',
                          fill='white' if count else MUTED, font=('Segoe UI', 9))
        for percent in (0, 25, 50, 75, 100):
            x = bar_start + available * percent / 100
            c.create_line(x, 110, x, 114, fill=MUTED)
            c.create_text(x, 124, text=f'{percent}%', fill=MUTED, font=('Segoe UI', 8))

    def start_watch(self):
        if self.running:
            return
        n = self.requested_deals()
        if n is not None:
            self.begin_run(n, self.strategy.get(), 'watch')

    def run_from_keyboard(self, event):
        self.start_run()
        return 'break'

    def start_run(self):
        if self.running:
            return
        n = self.requested_deals()
        if n is not None:
            self.begin_run(n, self.strategy.get(), 'compare')

    def requested_deals(self):
        try:
            n = int(self.game_count.get().replace(',', ''))
            if not 1 <= n <= 1000000:
                raise ValueError()
        except ValueError:
            self.status.set('Enter a whole number from 1 to 1,000,000 in Starting deals.')
            return None
        return n

    def begin_run(self, n, chosen, mode):
        if self.running:
            return
        starting_board = self.requested_starting_board()
        if starting_board is None:
            return
        self.close_channels((self.events, self.board_updates))
        self.events = self.process_context.Queue()
        self.board_updates = self.process_context.Queue(maxsize=1)
        self.stop_event = self.process_context.Event()
        self.worker_exited_at = None
        self.requested_count = n
        self.running = True
        self.run_mode = mode
        self.run_started_at = time.monotonic()
        self.game_started_at = None
        self.watched_game = None
        self.elapsed.set('Elapsed: 0.0s')
        self.set_controls(True)
        self.results = {name: [0, 0, 0] for name in STRATEGIES}
        self.board = None
        self.last_move = None
        self.board_tabs.select(self.game_frame)
        self.progress_bar.configure(maximum=n, value=0)
        unit = 'game' if n == 1 else 'games'
        self.progress.set(f'0 / {n:,} {unit} completed' if mode == 'watch'
                          else f'0 / {n:,} starting deals compared')
        self.board_title.set(f'LIVE {unit.upper()}  /  {chosen}' if mode == 'watch'
                             else f'BATCH PREVIEW  /  Latest finished {chosen} game')
        self.status.set(f'Watching {n:,} {unit} using {chosen}. Playback delay controls the animation; 0 runs instantly.'
                        if mode == 'watch' else
                        f'Comparing Random, Priority and Lookahead on {n:,} identical starting deals each.')
        self.stats.set('Dealing cards…')
        self.engine_info.set('CPU · animated playback' if mode == 'watch' else 'Starting…')
        self.move_text.set('Dealing the starting board: preset cards stay in place; blank cells draw at random.' if mode == 'watch'
                           else 'Fast comparison: the board updates with a finished game, not with every move.')
        self.results_title.set(f'WATCH RESULTS  /  {chosen} only · coloured = wins · red = losses' if mode == 'watch'
                               else 'COMPARISON RESULTS  /  Coloured = wins · red = losses · finished games only')
        self.draw_board()
        self.draw_graph()
        process = self.process_context.Process(
            target=run_simulation,
            args=(n, chosen, mode, self.events, self.board_updates,
                  self.stop_event, self.shared_delay, self.engine_choice.get(), starting_board),
            daemon=True,
        )
        try:
            process.start()
        except Exception as exc:
            self.running = False
            self.set_controls(False)
            self.status.set(f'Could not start the simulation: {exc}')
        else:
            self.worker_process = process

    def set_controls(self, running):
        state = 'disabled' if running else 'normal'
        self.watch_button.configure(state=state)
        self.compare_button.configure(state=state)
        self.strategy_box.configure(state='disabled' if running else 'readonly')
        self.deals_box.configure(state=state)
        self.engine_box.configure(state='disabled' if running else 'readonly')
        for entry in self.starting_entries:
            entry.configure(state=state)
        self.clear_starting_button.configure(state=state)
        self.stop_button.configure(state='normal' if running else 'disabled')

    def request_stop(self):
        if self.running:
            self.stop_event.set()
            self.stop_button.configure(state='disabled')
            self.status.set('Stopping… keeping results from completed games.')

    @staticmethod
    def close_channels(channels):
        for channel in channels:
            if hasattr(channel, 'close'):
                channel.cancel_join_thread()
                channel.close()

    def retire_worker(self):
        if self.worker_process is not None:
            self.retired_workers.append(
                (self.worker_process, (self.events, self.board_updates)))
            self.worker_process = None
            # Finished runs cannot leave stale events for the next run.
            self.events = queue.Queue()
            self.board_updates = queue.Queue(maxsize=1)

    def reap_workers(self):
        pending = []
        for process, channels in self.retired_workers:
            if process.is_alive():
                pending.append((process, channels))
            else:
                process.join(timeout=0)
                process.close()
                self.close_channels(channels)
        self.retired_workers = pending

    def display_board(self, event):
        board, game, strategy, steps, redeals, move = event
        if self.run_mode == 'watch' and game != self.watched_game:
            self.watched_game = game
            self.game_started_at = time.monotonic()
        self.board = board
        self.last_move = move
        self.stats.set(f'Game {game:,}  ·  {steps} moves  ·  {redeals}/3 reshuffles  ·  '
                       f'{len(fixed_cards(board))}/48 ordered cards')
        if move is None:
            self.move_text.set('New deal. A 2 can fill any empty space in column 1.'
                               if redeals == 0 else
                               f'Reshuffle {redeals}/3: ordered green runs stayed in place; the other cards were mixed.')
        else:
            src, dst = move
            sr, sc = divmod(src, 13)
            dr, dc = divmod(dst, 13)
            reason = ('A 2 starts a row.' if dc == 0 else
                      f'It follows {card_name(board[dst - 1])} in the same suit.')
            self.move_text.set(f'{card_name(board[dst])}: row {sr + 1}, column {sc + 1} → '
                               f'row {dr + 1}, column {dc + 1}.  {reason}')
        self.draw_board()

    def update_elapsed(self):
        if self.run_started_at is None:
            return
        now = time.monotonic()
        text = f'Elapsed: {now - self.run_started_at:.1f}s'
        if self.run_mode == 'watch' and self.game_started_at is not None:
            text += f' · This game: {now - self.game_started_at:.1f}s'
        if text != self.elapsed.get():
            self.elapsed.set(text)

    def poll(self):
        if self.closing:
            return
        self.reap_workers()
        if self.running:
            self.update_elapsed()
        latest_progress = None
        done = None
        # Bound work per UI tick even during a fast experiment.
        for _ in range(250):
            try:
                event = self.events.get_nowait()
            except queue.Empty:
                break
            if event[0] == 'progress':
                latest_progress = event
            elif event[0] == 'done':
                done = event
            elif event[0] == 'engine':
                self.engine_info.set(event[1])
                if event[2]:
                    self.status.set(event[2])
        if self.running:
            try:
                self.display_board(self.board_updates.get_nowait())
            except queue.Empty:
                pass
        process = self.worker_process
        if done is None and self.running and process is not None and process.exitcode is not None:
            now = time.monotonic()
            if self.worker_exited_at is None:
                self.worker_exited_at = now
            elif now - self.worker_exited_at >= 0.25:
                done = ('done', self.results, self.stop_event.is_set(),
                        int(self.progress_bar['value']), self.requested_count,
                        self.run_mode, None,
                        f'Simulation process exited unexpectedly (code {process.exitcode})', None)
        if latest_progress:
            _, completed, n, results = latest_progress
            self.results = results
            self.progress_bar.configure(value=completed)
            unit = 'game' if n == 1 else 'games'
            self.progress.set(f'{completed:,} / {n:,} {unit} completed' if self.run_mode == 'watch'
                              else f'{completed:,} / {n:,} starting deals compared')
            self.draw_graph()
        # Final results always override an older progress snapshot.
        if done:
            _, results, stopped, completed, n, mode, won, error, *final_frame = done
            if final_frame and final_frame[0] is not None:
                self.display_board(final_frame[0])
            self.update_elapsed()
            self.results = results
            self.running = False
            self.retire_worker()
            self.set_controls(False)
            self.progress_bar.configure(value=completed)
            if mode == 'watch':
                unit = 'game' if n == 1 else 'games'
                self.progress.set(f'{completed:,} / {n:,} {unit} completed')
            else:
                self.progress.set(f'{completed:,} / {n:,} starting deals compared')
            if error:
                self.status.set(f'Run failed: {error}. You can start another run.')
            elif stopped:
                count = sum(x[1] for x in results.values())
                self.status.set(f'Stopped. Kept {count:,} completed game results; the unfinished game was not counted.')
            elif mode == 'watch':
                if n == 1:
                    self.status.set('Game won! All 48 cards form ordered rows.' if won else
                                    'Game over: no more moves after 3 reshuffles. Try another deal or strategy.')
                else:
                    chosen = self.strategy.get()
                    wins = results[chosen][0]
                    self.status.set(f'Complete. Watched {completed:,} games using {chosen}: '
                                    f'{wins:,} wins, {completed - wins:,} losses.')
            else:
                self.status.set(f'Complete. Compared {n:,} starting deals × 3 strategies = {3 * n:,} games.')
            self.draw_graph()
        self.poll_id = self.after(35, self.poll)

    def close(self):
        if self.closing:
            return
        self.closing = True
        self.stop_event.set()
        self.after_cancel(self.poll_id)
        self.withdraw()
        self.retire_worker()
        self.close_deadline = time.monotonic() + 1.0
        self.finish_close()

    def finish_close(self):
        # Let cancellation finish without blocking Tk or leaving an orphan.
        for process, _ in self.retired_workers:
            if process.is_alive() and time.monotonic() >= self.close_deadline:
                process.terminate()
        self.reap_workers()
        if self.retired_workers:
            self.after(25, self.finish_close)
        else:
            self.close_channels((self.events, self.board_updates))
            self.destroy()


if __name__ == '__main__':
    multiprocessing.freeze_support()
    Simulator().mainloop()
