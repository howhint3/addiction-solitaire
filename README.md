# Addiction Solitaire

Watch a game of Addiction Solitaire or compare three strategies on identical starting deals. The desktop interface shows each move, completed-game wins and losses, and elapsed time. Batch comparisons can use an NVIDIA GPU.

## Run

Use Python 3 with Tkinter and a desktop display. Tested with Python 3.13. CPU mode uses only the standard library.

Keep the application Python files in the same folder, then run:

```sh
python addiction_visual.py
```

## Set the starting board

The **Starting board** tab opens as a blank 4×13 grid. Enter any cards you want to preset, such as `2S`, `10H`, `QD`, or `KC`. Suits are `S` (spades), `H` (hearts), `D` (diamonds), and `C` (clubs); suit symbols also work. Use **Gap** to preset one of the four empty spaces.

Leave any cell blank to draw randomly from the remaining deck. Every new game shuffles the unused cards and remaining gaps, while your preset cards keep their starting positions. All three strategies receive the same completed starting board for each comparison. Presets work in watched games and CPU/GPU simulations, and stay in the editor until you choose **Clear presets**.

Each card can appear only once, with at most four preset gaps. Invalid entries are highlighted before a run starts. Presets set the opening deal; normal moves and reshuffle rules apply during play.

## Choose a run

- **Starting deals** sets the count. Choose `1` for one starting deal or a larger number for repeated games.
- **Watch games** animates only the selected strategy. A count of `1` watches exactly one game. Adjust **Playback delay**; `0` runs without the delay.
- **Run simulation** compares Random, Priority, and Lookahead on the same starting deals. A count of `1` runs one game per strategy: three games total.
- **Stop** keeps completed results and excludes the unfinished game.

The coloured part of each result bar shows wins; red shows losses. Percentages use completed games as the denominator. Each strategy solves solitaire independently.

## CPU and GPU

The **Compute** selector applies to batch comparisons:

| Setting | Behaviour |
| --- | --- |
| Auto | Attempts CUDA for at least 512 starting deals; otherwise uses the CPU. Falls back to the CPU if CUDA is unavailable. |
| GPU | Uses CUDA and reports an error if it cannot start. |
| CPU | Uses the Python simulation engine. |

Watched games use the CPU so playback remains controllable. Calculations run in a separate process to keep the window responsive.

The optional CUDA backend currently supports **Windows with an NVIDIA GPU**, a compatible NVIDIA driver, and existing NVRTC compiler DLLs. It searches these PyTorch library locations:

- `Lib/site-packages/torch/lib` under the active Python environment
- `~/anaconda3/Lib/site-packages/torch/lib`
- `~/miniconda3/Lib/site-packages/torch/lib`

The backend loads the NVIDIA DLLs directly; it does not import PyTorch or install packages. DLLs are not included in this repository. Compiled CUDA kernels are cached in the system temporary folder.

The GPU follows the same game rules and strategy choices as the CPU. If a deal exceeds the GPU's stored-state capacity, that deal is replayed exactly on the CPU instead of being truncated or discarded.

## Rules and strategies

- Deal 48 non-ace cards and four gaps into four rows of 13 slots.
- Win by arranging each row from 2 through K in one suit, with the final slot empty. Any row can hold any suit.
- Fill a gap with the next rank of the same suit as the card immediately to its left. Only a 2 can enter a first-column gap. Gaps after kings or other gaps are blocked.
- Up to three shuffles keep correctly placed runs beginning with a first-column 2 in place. All remaining cards and gaps are shuffled together.

**Random** chooses any available legal move. **Priority** postpones cards immediately right of kings, plays 2–10 before J/Q, and leaves kings until later within each group. **Lookahead** uses the same priorities and also scores the next board. These strategy preferences do not change which moves are legal.

## Tests

```sh
python -m unittest -v
```

The 35 checks cover setup, legal moves, winning layouts, shuffle preservation and limits, strategy priorities, elapsed-time display, starting-board input and validation, fresh random fills with preset preservation, and CPU/GPU agreement. CUDA checks are skipped when a supported GPU or compiler is unavailable.

## Files

- `addiction_visual.py` — interface, CPU rules, strategies, and process management
- `addiction_cuda.py` — optional CUDA compiler and batch engine
- `starting_board.py` — shared preset validation, card input, and deal generation
- `test_addiction_rules.py` — rule and strategy conformance tests
- `test_starting_board.py` — preset dealing and CPU/GPU conformance tests
- `test_starting_board_ui.py` — editor and watched/comparison run checks
