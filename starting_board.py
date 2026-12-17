"""Starting-board presets shared by the viewer and CPU/CUDA deal generators.

None means an unspecified cell to fill from the remaining deck. GAP presets an
actual empty space. Presets apply to the deal only, not to later legal moves.
"""
import re

GAP = 'gap'
BLANK_TEMPLATE = (None,) * 52
DECK = tuple((suit, rank) for suit in range(4) for rank in range(2, 14)) + (None,) * 4
SUITS = 'SHDC'
SYMBOL_SUITS = {'♠': 0, '♥': 1, '♦': 2, '♣': 3}


def normalize_template(template=None):
    """Return an immutable 52-cell preset, rejecting impossible decks."""
    if template is None:
        return BLANK_TEMPLATE
    if isinstance(template, (str, bytes)):
        raise ValueError('The starting board must contain 52 cells (4 rows of 13).')
    try:
        cells = tuple(template)
    except TypeError as exc:
        raise ValueError('The starting board must contain 52 cells (4 rows of 13).') from exc
    if len(cells) != 52:
        raise ValueError('The starting board must contain 52 cells (4 rows of 13).')
    result, used = [], set()
    gaps = 0
    for index, cell in enumerate(cells):
        where = f'row {index // 13 + 1}, column {index % 13 + 1}'
        if cell is None:
            result.append(None)
        elif isinstance(cell, str) and cell == GAP:
            gaps += 1
            if gaps > 4:
                raise ValueError('The starting board can contain at most four preset gaps.')
            result.append(GAP)
        elif isinstance(cell, (list, tuple)) and len(cell) == 2:
            suit, rank = cell
            if (type(suit) is not int or type(rank) is not int or
                    not 0 <= suit < 4 or not 2 <= rank <= 13):
                raise ValueError(f'Invalid card in {where}; use a suit and a rank from 2 through K.')
            card = (suit, rank)
            if card in used:
                raise ValueError(f'{format_cell(card)} appears more than once (at {where}).')
            used.add(card)
            result.append(card)
        else:
            raise ValueError(f'Invalid preset in {where}; use a card, Gap, or leave it blank.')
    return tuple(result)


def make_deal(template, rng):
    """Keep preset positions and freshly shuffle every unspecified position."""
    cells = normalize_template(template)
    preset_cards = {cell for cell in cells if isinstance(cell, tuple)}
    preset_gaps = cells.count(GAP)
    remaining = [card for card in DECK if card is not None and card not in preset_cards]
    remaining.extend([None] * (4 - preset_gaps))
    rng.shuffle(remaining)
    cards = iter(remaining)
    return [next(cards) if cell is None else (None if cell == GAP else cell) for cell in cells]


def parse_cell(text):
    """Read a card such as 10H/K♠; blank is random, Gap/-/empty is a gap.

    Aces are deliberately rejected: this game uses the 48 non-ace cards and
    four anonymous gaps. Users can select Gap to preset one of those gaps.
    """
    value = ''.join(str(text).strip().upper().replace('\ufe0f', '').split())
    if value in ('', '?', 'RANDOM', 'BLANK'):
        return None
    if value in ('GAP', '-', 'EMPTY'):
        return GAP
    match = re.fullmatch(r'(10|[2-9TJQKA])([SHDC♠♥♦♣])', value)
    if match:
        rank, suit = match.groups()
    else:
        match = re.fullmatch(r'([SHDC♠♥♦♣])(10|[2-9TJQKA])', value)
        if not match:
            raise ValueError('Enter a card such as 2S, 10H or K♣; Gap for an empty space; or leave blank for random.')
        suit, rank = match.groups()
    if rank == 'A':
        raise ValueError('Aces are removed in Addiction. Enter Gap to preset an empty space.')
    number = {'T': 10, 'J': 11, 'Q': 12, 'K': 13}.get(rank)
    if number is None:
        number = int(rank)
    suit_number = SYMBOL_SUITS[suit] if suit in SYMBOL_SUITS else SUITS.index(suit)
    return (suit_number, number)


def format_cell(value):
    """Return an editable ASCII card label; unspecified cells stay blank."""
    if value is None:
        return ''
    if value == GAP:
        return 'Gap'
    suit, rank = value
    name = {11: 'J', 12: 'Q', 13: 'K'}.get(rank, str(rank))
    return name + SUITS[suit]
