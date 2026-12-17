"""Optional CUDA batch engine for Addiction Solitaire.

Uses Python's standard library and existing NVIDIA NVRTC/driver DLLs.
The animated viewer remains in addiction_visual.py.
"""
from __future__ import annotations

import ctypes as C
import hashlib
import importlib
import os
from pathlib import Path
import sys
import tempfile
import time

from starting_board import GAP, make_deal, normalize_template

STRATEGIES = ('Random', 'Priority', 'Lookahead')
MASK32 = 0xffffffff
HISTORY_CAPACITY = 512


def _mix32(value):
    value &= MASK32
    value ^= value >> 16
    value = (value * 0x7feb352d) & MASK32
    value ^= value >> 15
    value = (value * 0x846ca68b) & MASK32
    return (value ^ (value >> 16)) & MASK32


def _seed_state(seed, deal_index, stream):
    return _mix32((seed & MASK32) ^ _mix32((seed >> 32) & MASK32) ^
                  _mix32(deal_index & MASK32) ^
                  (((stream + 1) * 0x9e3779b9) & MASK32))


class XorShift32:
    """Portable RNG with unbiased bounded draws, shared by CPU and CUDA."""
    def __init__(self, state):
        self.state = (int(state) & MASK32) or 0x9e3779b9

    def next_u32(self):
        value = self.state
        value ^= (value << 13) & MASK32
        value ^= value >> 17
        value ^= (value << 5) & MASK32
        self.state = value & MASK32
        return self.state

    def randbelow(self, bound):
        if bound <= 0:
            raise ValueError('Random bound must be positive')
        threshold = ((-bound) & MASK32) % bound
        while True:
            value = self.next_u32()
            if value >= threshold:
                return value % bound

    def choice(self, values):
        return values[self.randbelow(len(values))]

    def shuffle(self, values):
        for index in range(len(values) - 1, 0, -1):
            other = self.randbelow(index + 1)
            values[index], values[other] = values[other], values[index]


def _make_deal(seed, deal_index, starting_board=None):
    return make_deal(starting_board, XorShift32(_seed_state(seed, deal_index, 0)))


def _check_stopped(stop_event):
    if stop_event is not None and stop_event.is_set():
        raise InterruptedError('Simulation stopped')


def _cpu_deal(seed, deal_index, chosen='Priority', preview=True, stop_event=None,
              starting_board=None):
    """Exact replay with the original Python engine; also handles GPU overflow."""
    reference = importlib.import_module('addiction_visual')
    initial = _make_deal(seed, deal_index, starting_board)
    results = {}
    frame = None
    for strategy_index, strategy in enumerate(STRATEGIES):
        _check_stopped(stop_event)
        def callback(board, steps, redeals, move):
            nonlocal frame
            frame = (board.copy(), deal_index + 1, strategy, steps, redeals, move)
        won, steps, _ = reference.play(
            initial, strategy, XorShift32(_seed_state(seed, deal_index, strategy_index + 1)),
            callback if preview and strategy == chosen else None, stop=stop_event)
        if won is None:
            raise InterruptedError('Simulation stopped')
        results[strategy] = [int(won), 1, steps]
    return results, frame


def _preview_deal(seed, deal_index, chosen, stop_event=None, starting_board=None):
    reference = importlib.import_module('addiction_visual')
    strategy_index = STRATEGIES.index(chosen)
    frame = None
    def callback(board, steps, redeals, move):
        nonlocal frame
        frame = (board.copy(), deal_index + 1, chosen, steps, redeals, move)
    won, _, _ = reference.play(_make_deal(seed, deal_index, starting_board), chosen,
                              XorShift32(_seed_state(seed, deal_index, strategy_index + 1)),
                              callback, stop=stop_event)
    if won is None:
        raise InterruptedError('Simulation stopped')
    return frame


CUDA_SOURCE = r"""
#define GAP 255
#define RANDOM_CELL 254
#define HISTORY_CAPACITY 512
typedef unsigned int u32;
typedef unsigned long long u64;
typedef unsigned char u8;

__device__ __forceinline__ u32 mix32(u32 x) {
    x ^= x >> 16; x *= 0x7feb352dU;
    x ^= x >> 15; x *= 0x846ca68bU;
    return x ^ (x >> 16);
}
__device__ __forceinline__ u32 seed_state(u64 seed, u32 deal, u32 stream) {
    return mix32((u32)seed ^ mix32((u32)(seed >> 32)) ^
                 mix32(deal) ^ ((stream + 1U) * 0x9e3779b9U));
}
__device__ __forceinline__ u32 next_u32(u32 *state) {
    u32 x = *state;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    *state = x;
    return x;
}
__device__ __forceinline__ u32 randbelow(u32 *state, u32 n) {
    u32 threshold = (0U - n) % n;
    u32 value;
    do { value = next_u32(state); } while (value < threshold);
    return value % n;
}
__device__ __forceinline__ u32 nonzero(u32 state) {
    return state ? state : 0x9e3779b9U;
}
__device__ __forceinline__ u8 virtual_card(const u8 *board, int index, int src, int dst) {
    return index == dst ? board[src] : (index == src ? GAP : board[index]);
}
__device__ __forceinline__ u32 token(int position, u8 card) {
    return mix32(((u32)position + 1U) * 0x9e3779b9U ^
                 ((u32)card + 1U) * 0x85ebca6bU);
}
__device__ u32 board_hash(const u8 *board) {
    u32 value = 0;
    for (int i = 0; i < 52; ++i) value ^= token(i, board[i]);
    return value;
}
__device__ bool was_seen(const u8 *history, const u32 *hashes, const int *table, int used,
                         u32 hash, const u8 *board, int src, int dst) {
    int slot = hash % (HISTORY_CAPACITY * 2);
    for (int probe = 0; probe < HISTORY_CAPACITY * 2; ++probe) {
        int state = table[slot];
        if (state < 0) return false;
        if (hashes[state] == hash) {
            bool same = true;
            for (int i = 0; i < 52; ++i) {
                u8 value = src < 0 ? board[i] : virtual_card(board, i, src, dst);
                if (history[state * 52 + i] != value) { same = false; break; }
            }
            if (same) return true;
        }
        slot = (slot + 1) % (HISTORY_CAPACITY * 2);
    }
    return false;
}
__device__ int fixed_cards(const u8 *board, u8 *fixed) {
    for (int i = 0; i < 52; ++i) fixed[i] = 0;
    int count = 0;
    for (int row = 0; row < 4; ++row) {
        int start = row * 13;
        u8 first = board[start];
        if (first == GAP || first % 12 != 0) continue;
        int suit = first / 12;
        for (int col = 0; col < 12; ++col) {
            if (board[start + col] != suit * 12 + col) break;
            fixed[start + col] = 1;
            ++count;
        }
    }
    return count;
}
__device__ int fixed_after(const u8 *board, int src, int dst) {
    int count = 0;
    for (int row = 0; row < 4; ++row) {
        int start = row * 13;
        u8 first = virtual_card(board, start, src, dst);
        if (first == GAP || first % 12 != 0) continue;
        int suit = first / 12;
        for (int col = 0; col < 12; ++col) {
            if (virtual_card(board, start + col, src, dst) != suit * 12 + col) break;
            ++count;
        }
    }
    return count;
}
__device__ int mobility_after(const u8 *board, int src, int dst) {
    int count = 0;
    for (int gap = 0; gap < 52; ++gap) {
        if (virtual_card(board, gap, src, dst) != GAP) continue;
        if (gap % 13 == 0) count += 4;
        else {
            u8 left = virtual_card(board, gap - 1, src, dst);
            if (left != GAP && left % 12 < 11) ++count;
        }
    }
    return count;
}
__device__ int play_game(const u8 *initial, int strategy, u32 rng,
                         u32 *won, u32 *moves) {
    u8 board[52], positions[48], fixed[52];
    u8 history[HISTORY_CAPACITY * 52];
    u32 hashes[HISTORY_CAPACITY];
    int table[HISTORY_CAPACITY * 2];
    int sources[16], destinations[16], scores[16];
    *moves = 0; *won = 0;
    for (int i = 0; i < 52; ++i) {
        board[i] = initial[i];
        if (board[i] != GAP) positions[board[i]] = i;
    }
    u32 hash = board_hash(board);
    for (int phase = 0; phase < 4; ++phase) {
        int used = 0;
        for (int i = 0; i < HISTORY_CAPACITY * 2; ++i) table[i] = -1;
        while (true) {
            int locked_count = fixed_cards(board, fixed);
            if (locked_count == 48) { *won = 1; return 0; }
            if (was_seen(history, hashes, table, used, hash, board, -1, -1)) break;
            if (used == HISTORY_CAPACITY) return 1;
            hashes[used] = hash;
            for (int i = 0; i < 52; ++i) history[used * 52 + i] = board[i];
            int slot = hash % (HISTORY_CAPACITY * 2);
            while (table[slot] >= 0) slot = (slot + 1) % (HISTORY_CAPACITY * 2);
            table[slot] = used;
            ++used;
            int count = 0;
            for (int gap = 0; gap < 52; ++gap) {
                if (board[gap] != GAP) continue;
                if (gap % 13 == 0) {
                    for (int suit = 0; suit < 4; ++suit) {
                        int src = positions[suit * 12];
                        u8 card = board[src];
                        u32 candidate = hash ^ token(src, card) ^ token(src, GAP) ^
                                        token(gap, GAP) ^ token(gap, card);
                        if (!was_seen(history, hashes, table, used, candidate, board, src, gap)) {
                            sources[count] = src; destinations[count] = gap; ++count;
                        }
                    }
                } else {
                    u8 left = board[gap - 1];
                    if (left != GAP && left % 12 < 11) {
                        int src = positions[left + 1];
                        u8 card = board[src];
                        u32 candidate = hash ^ token(src, card) ^ token(src, GAP) ^
                                        token(gap, GAP) ^ token(gap, card);
                        if (!was_seen(history, hashes, table, used, candidate, board, src, gap)) {
                            sources[count] = src; destinations[count] = gap; ++count;
                        }
                    }
                }
            }
            if (!count) break;
            if (strategy != 0) {
                int best_tier = 6;
                for (int option = 0; option < count; ++option) {
                    int src = sources[option];
                    int rank = board[src] % 12 + 2;
                    bool right_of_king = src % 13 != 0 && board[src - 1] != GAP &&
                                         board[src - 1] % 12 == 11;
                    int tier = (right_of_king ? 3 : 0) +
                               (rank < 11 ? 0 : (rank < 13 ? 1 : 2));
                    if (tier < best_tier) best_tier = tier;
                }
                int preferred = 0;
                for (int option = 0; option < count; ++option) {
                    int src = sources[option];
                    int rank = board[src] % 12 + 2;
                    bool right_of_king = src % 13 != 0 && board[src - 1] != GAP &&
                                         board[src - 1] % 12 == 11;
                    int tier = (right_of_king ? 3 : 0) +
                               (rank < 11 ? 0 : (rank < 13 ? 1 : 2));
                    if (tier == best_tier) {
                        sources[preferred] = sources[option];
                        destinations[preferred] = destinations[option];
                        ++preferred;
                    }
                }
                count = preferred;
            }
            int selected;
            if (strategy == 0) selected = randbelow(&rng, count);
            else {
                int best = -2147483647, ties = 0;
                for (int option = 0; option < count; ++option) {
                    int src = sources[option], dst = destinations[option];
                    int rank = board[src] % 12 + 2;
                    int value = dst % 13 == 0 ? 100 : (fixed[dst - 1] ? 80 : 0);
                    value += (14 - rank) * 2;
                    if (rank >= 11) value -= 50;
                    if (rank == 13) value -= 100;
                    if (src % 13 < 12 && board[src + 1] == GAP) value += 10;
                    if (fixed[src]) value -= 1000;
                    if (strategy == 2) {
                        value += (fixed_after(board, src, dst) - locked_count) * 35;
                        value += mobility_after(board, src, dst) * 2;
                    }
                    scores[option] = value;
                    if (value > best) { best = value; ties = 1; }
                    else if (value == best) ++ties;
                }
                int tie = randbelow(&rng, ties);
                selected = 0;
                for (int option = 0; option < count; ++option) {
                    if (scores[option] == best && tie-- == 0) { selected = option; break; }
                }
            }
            int src = sources[selected], dst = destinations[selected];
            u8 card = board[src];
            hash ^= token(src, card) ^ token(src, GAP) ^ token(dst, GAP) ^ token(dst, card);
            board[dst] = card; board[src] = GAP; positions[card] = dst;
            ++*moves;
        }
        if (phase == 3) return 0;
        fixed_cards(board, fixed);
        u8 indices[52], cards[52];
        int unlocked = 0;
        for (int i = 0; i < 52; ++i) {
            if (!fixed[i]) { indices[unlocked] = i; cards[unlocked] = board[i]; ++unlocked; }
        }
        for (int i = unlocked - 1; i > 0; --i) {
            int other = randbelow(&rng, i + 1);
            u8 temp = cards[i]; cards[i] = cards[other]; cards[other] = temp;
        }
        for (int i = 0; i < unlocked; ++i) {
            int position = indices[i];
            board[position] = cards[i];
            if (cards[i] != GAP) positions[cards[i]] = position;
        }
        hash = board_hash(board);
    }
    return 0;
}
extern "C" __global__ void simulate_deals(u32 count, u32 first_deal, u64 seed,
                                         const u8 *starting_board, u32 *output, u8 *overflow) {
    u32 index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count) return;
    u32 deal = first_deal + index;
    u8 initial[52], remaining[52];
    bool preset[48] = {false};
    int preset_gaps = 0;
    for (int i = 0; i < 52; ++i) {
        u8 card = starting_board[i];
        if (card == GAP) ++preset_gaps;
        else if (card != RANDOM_CELL) preset[card] = true;
    }
    // The same canonical pool order as starting_board.make_deal on the CPU.
    int remaining_count = 0;
    for (int i = 0; i < 48; ++i) if (!preset[i]) remaining[remaining_count++] = (u8)i;
    for (int i = preset_gaps; i < 4; ++i) remaining[remaining_count++] = GAP;
    u32 rng = nonzero(seed_state(seed, deal, 0));
    for (int i = remaining_count - 1; i > 0; --i) {
        int other = randbelow(&rng, i + 1);
        u8 temp = remaining[i]; remaining[i] = remaining[other]; remaining[other] = temp;
    }
    int next = 0;
    for (int i = 0; i < 52; ++i) {
        u8 card = starting_board[i];
        initial[i] = card == RANDOM_CELL ? remaining[next++] : card;
    }
    overflow[index] = 0;
    for (int strategy = 0; strategy < 3; ++strategy) {
        u32 won, moves;
        int flag = play_game(initial, strategy,
                             nonzero(seed_state(seed, deal, strategy + 1)), &won, &moves);
        output[index * 6 + strategy * 2] = won;
        output[index * 6 + strategy * 2 + 1] = moves;
        if (flag) { overflow[index] = 1; return; }
    }
}
"""


class CudaUnavailable(RuntimeError):
    pass


def _nvrtc_directory():
    candidates = [
        Path(sys.prefix) / 'Lib/site-packages/torch/lib',
        Path.home() / 'anaconda3/Lib/site-packages/torch/lib',
        Path.home() / 'miniconda3/Lib/site-packages/torch/lib',
    ]
    for folder in candidates:
        if folder.is_dir():
            matches = sorted(folder.glob('nvrtc64_*_0.dll'), reverse=True)
            if matches:
                return folder, matches[0]
    raise CudaUnavailable('An NVIDIA NVRTC compiler DLL was not found')


def probe_cuda():
    """Return the available device name without compiling or importing Torch."""
    if os.name != 'nt':
        raise CudaUnavailable('This optional CUDA backend currently supports Windows')
    _nvrtc_directory()
    try:
        driver = C.WinDLL('nvcuda.dll')
        driver.cuInit.argtypes = [C.c_uint]
        driver.cuDeviceGetCount.argtypes = [C.POINTER(C.c_int)]
        driver.cuDeviceGetName.argtypes = [C.c_void_p, C.c_int, C.c_int]
        code = driver.cuInit(0)
        if code:
            raise CudaUnavailable(f'CUDA driver initialization failed ({code})')
        count = C.c_int()
        if driver.cuDeviceGetCount(C.byref(count)) or not count.value:
            raise CudaUnavailable('No CUDA GPU is available')
        name = C.create_string_buffer(256)
        if driver.cuDeviceGetName(name, 256, 0):
            raise CudaUnavailable('Could not read CUDA device name')
        return name.value.decode('utf-8', errors='replace')
    except OSError as exc:
        raise CudaUnavailable(str(exc)) from exc


class CudaSimulator:
    batch_size = 256
    recommended_batch_size = 256
    MAX_BATCH_SIZE = 4096

    def __init__(self):
        self.context = C.c_void_p()
        self.module = C.c_void_p()
        self.function = C.c_void_p()
        self.last_fallback_count = 0
        self.last_kernel_seconds = 0.0
        self.device_name = probe_cuda()
        self.directory, compiler_path = _nvrtc_directory()
        self.dll_search = os.add_dll_directory(str(self.directory))
        self.driver = C.WinDLL('nvcuda.dll')
        self.nvrtc = C.WinDLL(str(compiler_path))
        self._configure_driver()
        self._configure_compiler()
        try:
            self._check(self.driver.cuInit(0), 'initialize CUDA')
            self._check(self.driver.cuCtxCreate_v2(C.byref(self.context), 0, 0), 'create CUDA context')
            major, minor = C.c_int(), C.c_int()
            self._check(self.driver.cuDeviceComputeCapability(C.byref(major), C.byref(minor), 0),
                        'read GPU architecture')
            self.architecture = f'sm_{major.value}{minor.value}'
            cubin = self._compile(self.architecture)
            image = C.create_string_buffer(cubin)
            self._check(self.driver.cuModuleLoadData(C.byref(self.module), image), 'load CUDA kernel')
            self._check(self.driver.cuModuleGetFunction(C.byref(self.function), self.module,
                                                       b'simulate_deals'), 'find CUDA kernel')
        except BaseException:
            self.close()
            raise

    def _configure_driver(self):
        signatures = {
            'cuInit': [C.c_uint],
            'cuCtxCreate_v2': [C.POINTER(C.c_void_p), C.c_uint, C.c_int],
            'cuCtxSetCurrent': [C.c_void_p],
            'cuCtxDestroy_v2': [C.c_void_p],
            'cuCtxSynchronize': [],
            'cuDeviceComputeCapability': [C.POINTER(C.c_int), C.POINTER(C.c_int), C.c_int],
            'cuModuleLoadData': [C.POINTER(C.c_void_p), C.c_void_p],
            'cuModuleGetFunction': [C.POINTER(C.c_void_p), C.c_void_p, C.c_char_p],
            'cuModuleUnload': [C.c_void_p],
            'cuMemAlloc_v2': [C.POINTER(C.c_ulonglong), C.c_size_t],
            'cuMemFree_v2': [C.c_ulonglong],
            'cuMemcpyDtoH_v2': [C.c_void_p, C.c_ulonglong, C.c_size_t],
            'cuMemcpyHtoD_v2': [C.c_ulonglong, C.c_void_p, C.c_size_t],
            'cuLaunchKernel': [C.c_void_p, C.c_uint, C.c_uint, C.c_uint,
                               C.c_uint, C.c_uint, C.c_uint, C.c_uint,
                               C.c_void_p, C.c_void_p, C.c_void_p],
            'cuGetErrorName': [C.c_int, C.POINTER(C.c_char_p)],
            'cuGetErrorString': [C.c_int, C.POINTER(C.c_char_p)],
        }
        for name, args in signatures.items():
            function = getattr(self.driver, name)
            function.argtypes = args
            function.restype = C.c_int

    def _configure_compiler(self):
        signatures = {
            'nvrtcCreateProgram': [C.POINTER(C.c_void_p), C.c_char_p, C.c_char_p,
                                   C.c_int, C.c_void_p, C.c_void_p],
            'nvrtcCompileProgram': [C.c_void_p, C.c_int, C.POINTER(C.c_char_p)],
            'nvrtcGetProgramLogSize': [C.c_void_p, C.POINTER(C.c_size_t)],
            'nvrtcGetProgramLog': [C.c_void_p, C.c_void_p],
            'nvrtcGetCUBINSize': [C.c_void_p, C.POINTER(C.c_size_t)],
            'nvrtcGetCUBIN': [C.c_void_p, C.c_void_p],
            'nvrtcDestroyProgram': [C.POINTER(C.c_void_p)],
        }
        for name, args in signatures.items():
            function = getattr(self.nvrtc, name)
            function.argtypes = args
            function.restype = C.c_int

    def _check(self, code, action):
        if code:
            name, detail = C.c_char_p(), C.c_char_p()
            self.driver.cuGetErrorName(code, C.byref(name))
            self.driver.cuGetErrorString(code, C.byref(detail))
            message = (detail.value or name.value or str(code).encode()).decode(errors='replace')
            raise RuntimeError(f'Could not {action}: {message} ({code})')

    def _compile(self, architecture):
        options = [f'--gpu-architecture={architecture}'.encode(), b'--std=c++11']
        digest = hashlib.sha256(CUDA_SOURCE.encode() + b'\0'.join(options)).hexdigest()[:20]
        cache = Path(tempfile.gettempdir()) / f'addiction-cuda-{digest}.cubin'
        try:
            cached = cache.read_bytes()
            if cached:
                return cached
        except OSError:
            pass
        program = C.c_void_p()
        result = self.nvrtc.nvrtcCreateProgram(C.byref(program), CUDA_SOURCE.encode(),
                                              b'addiction_solitaire.cu', 0, None, None)
        if result:
            raise CudaUnavailable(f'Could not create the CUDA program ({result})')
        try:
            option_array = (C.c_char_p * len(options))(*options)
            result = self.nvrtc.nvrtcCompileProgram(program, len(options), option_array)
            if result:
                size = C.c_size_t()
                self.nvrtc.nvrtcGetProgramLogSize(program, C.byref(size))
                log = C.create_string_buffer(max(1, size.value))
                self.nvrtc.nvrtcGetProgramLog(program, log)
                raise RuntimeError(f'CUDA compilation failed ({result}): {log.value.decode(errors="replace")}')
            size = C.c_size_t()
            result = self.nvrtc.nvrtcGetCUBINSize(program, C.byref(size))
            if result:
                raise RuntimeError(f'Could not read the CUDA program size ({result})')
            image = C.create_string_buffer(size.value)
            result = self.nvrtc.nvrtcGetCUBIN(program, image)
            if result:
                raise RuntimeError(f'Could not read the CUDA program ({result})')
            cubin = image.raw
            try:
                cache.write_bytes(cubin)
            except OSError:
                pass
            return cubin
        finally:
            self.nvrtc.nvrtcDestroyProgram(C.byref(program))

    def _run_raw(self, count, first_deal, seed, starting_board=None):
        if not self.context.value:
            raise RuntimeError('The CUDA simulator is closed')
        if not 1 <= count <= self.MAX_BATCH_SIZE:
            raise ValueError(f'CUDA batch size must be between 1 and {self.MAX_BATCH_SIZE}')
        if not 0 <= first_deal <= MASK32 - count + 1:
            raise ValueError('Deal index is outside the supported range')
        template = normalize_template(starting_board)
        encoded_template = (C.c_ubyte * 52)(*(
            254 if cell is None else 255 if cell == GAP else cell[0] * 12 + cell[1] - 2
            for cell in template))
        self._check(self.driver.cuCtxSetCurrent(self.context), 'select CUDA context')
        output = (C.c_uint * (count * 6))()
        flags = (C.c_ubyte * count)()
        device_output, device_flags, device_template = C.c_ulonglong(), C.c_ulonglong(), C.c_ulonglong()
        try:
            self._check(self.driver.cuMemAlloc_v2(C.byref(device_output), C.sizeof(output)), 'allocate GPU results')
            self._check(self.driver.cuMemAlloc_v2(C.byref(device_flags), C.sizeof(flags)), 'allocate GPU flags')
            self._check(self.driver.cuMemAlloc_v2(C.byref(device_template), C.sizeof(encoded_template)),
                        'allocate GPU starting board')
            self._check(self.driver.cuMemcpyHtoD_v2(device_template, encoded_template, C.sizeof(encoded_template)),
                        'copy the starting board to the GPU')
            count_arg, first_arg = C.c_uint(count), C.c_uint(first_deal)
            seed_arg = C.c_ulonglong(seed & 0xffffffffffffffff)
            args = (C.c_void_p * 6)(
                C.cast(C.byref(count_arg), C.c_void_p), C.cast(C.byref(first_arg), C.c_void_p),
                C.cast(C.byref(seed_arg), C.c_void_p), C.cast(C.byref(device_template), C.c_void_p),
                C.cast(C.byref(device_output), C.c_void_p),
                C.cast(C.byref(device_flags), C.c_void_p))
            started = time.perf_counter()
            self._check(self.driver.cuLaunchKernel(self.function, (count + 127) // 128, 1, 1,
                                                   128, 1, 1, 0, None, args, None), 'launch CUDA simulation')
            self._check(self.driver.cuCtxSynchronize(), 'finish CUDA simulation')
            self.last_kernel_seconds = time.perf_counter() - started
            self._check(self.driver.cuMemcpyDtoH_v2(output, device_output, C.sizeof(output)), 'read GPU results')
            self._check(self.driver.cuMemcpyDtoH_v2(flags, device_flags, C.sizeof(flags)), 'read GPU flags')
            values = [[(int(output[i * 6 + s * 2]), int(output[i * 6 + s * 2 + 1]))
                       for s in range(3)] for i in range(count)]
            return values, list(flags)
        finally:
            if device_template.value:
                self.driver.cuMemFree_v2(device_template)
            if device_flags.value:
                self.driver.cuMemFree_v2(device_flags)
            if device_output.value:
                self.driver.cuMemFree_v2(device_output)

    def run_batch(self, count, first_deal, seed, chosen='Priority', stop_event=None,
                  starting_board=None):
        if chosen not in STRATEGIES:
            raise ValueError(f'Unknown strategy: {chosen}')
        count, first_deal, seed = int(count), int(first_deal), int(seed)
        template = normalize_template(starting_board)
        _check_stopped(stop_event)
        values, flags = self._run_raw(count, first_deal, seed, template)
        results = {strategy: [0, 0, 0] for strategy in STRATEGIES}
        self.last_fallback_count = sum(bool(flag) for flag in flags)
        for index, flag in enumerate(flags):
            _check_stopped(stop_event)
            if flag:
                replay, _ = _cpu_deal(seed, first_deal + index, chosen, preview=False,
                                      stop_event=stop_event, starting_board=template)
                for strategy in STRATEGIES:
                    for field in range(3):
                        results[strategy][field] += replay[strategy][field]
            else:
                for strategy_index, strategy in enumerate(STRATEGIES):
                    won, moves = values[index][strategy_index]
                    results[strategy][0] += won
                    results[strategy][1] += 1
                    results[strategy][2] += moves
        _check_stopped(stop_event)
        preview = _preview_deal(seed, first_deal + count - 1, chosen, stop_event=stop_event,
                                starting_board=template)
        return results, preview

    def close(self):
        context = getattr(self, 'context', None)
        if context is not None and context.value:
            self.driver.cuCtxSetCurrent(context)
            if self.module.value:
                self.driver.cuModuleUnload(self.module)
                self.module = C.c_void_p()
            self.driver.cuCtxDestroy_v2(context)
            self.context = C.c_void_p()
        search = getattr(self, 'dll_search', None)
        if search is not None:
            search.close()
            self.dll_search = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
