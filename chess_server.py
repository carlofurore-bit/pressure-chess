"""
chess_server.py v6 - Pressure Chess engine server.
Changes from v5:
  - FIX: _pending_turn now properly declared global (eval bar no longer flips)
  - NEW: Tension computation — hanging piece values per side
  - NEW: Sacrifice detection — lines with temporary material deficit get bonus ranking
  - NEW: compute_risk now boosts sacrifice lines in ranking
"""
import json, re, subprocess, sys, threading, time, math
import chess
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

SCRIPT_DIR = Path(__file__).parent.resolve()
SF_EXE     = SCRIPT_DIR / "stockfish.exe"
PORT       = 8765
MULTIPV    = 12   # more lines = more gambit candidates in the pool
TOP_LINES    = 6    # max lines fed into metric computation
EVAL_TOL_CP  = 50   # centipawns tolerance for top-N line selection (settable from frontend)
CENTER_WEIGHT = 2.0  # bonus multiplier for center squares in activity metric
MIN_ENGINE_DEPTH  = 16

# ── shared state ──────────────────────────────────────────────────────────────
state_lock    = threading.Lock()
sse_lock      = threading.Lock()
sse_clients   = set()
current_state = dict(depth=0, evalCp=0, lines=[], sfLines=[], riskScore=0,
                     pressureLevel=0, rankedLines=[], status="idle",
                     tensionScore=0, whiteHanging=0, blackHanging=0,
                     recommendations={"activity":{},"siege":{},"drawish":{}})

def push_sse():
    with state_lock:
        payload = json.dumps(current_state)
    msg = ("data: " + payload + "\n\n").encode()
    dead = []
    with sse_lock:
        clients = list(sse_clients)
    for c in clients:
        try:
            c.wfile.write(msg); c.wfile.flush()
        except Exception:
            dead.append(c)
    with sse_lock:
        for d in dead: sse_clients.discard(d)


# ═══════════════════════════════════════════════════════════════════════════════
# BOARD UTILITIES — lightweight Python chess board for tension + sacrifice math
# ═══════════════════════════════════════════════════════════════════════════════

FILES_STR  = 'abcdefgh'
PIECE_VAL  = {'P': 1, 'N': 3, 'B': 3, 'R': 5, 'Q': 9, 'K': 0}
SLIDE_DIRS = {
    'R': [(1,0),(-1,0),(0,1),(0,-1)],
    'B': [(1,1),(1,-1),(-1,1),(-1,-1)],
    'Q': [(1,0),(-1,0),(0,1),(0,-1),(1,1),(1,-1),(-1,1),(-1,-1)],
}
KNIGHT_HOPS = [(2,1),(2,-1),(-2,1),(-2,-1),(1,2),(1,-2),(-1,2),(-1,-2)]
KING_STEPS  = [(1,0),(-1,0),(0,1),(0,-1),(1,1),(1,-1),(-1,1),(-1,-1)]


def parse_board_fen(fen):
    """Parse FEN string → dict {(file,rank): (color,ptype)}."""
    board = {}
    rows = fen.split()[0].split('/')
    for rank_idx, row in enumerate(reversed(rows)):
        file_idx = 0
        for ch in row:
            if ch.isdigit():
                file_idx += int(ch)
            else:
                color = 'w' if ch.isupper() else 'b'
                ptype = ch.upper()
                board[(file_idx, rank_idx)] = (color, ptype)
                file_idx += 1
    return board


def get_attackers(board, target_sq, by_color):
    """
    Return list of (from_sq, piece_val) for every piece of `by_color`
    that attacks `target_sq`.  Correctly handles sliding piece blocking.
    """
    attackers = []
    tx, ty = target_sq

    for sq, (c, p) in board.items():
        if c != by_color:
            continue
        x, y = sq
        val = PIECE_VAL.get(p, 0)

        if p == 'P':
            d = 1 if c == 'w' else -1
            if abs(x - tx) == 1 and y + d == ty:
                attackers.append((sq, val))

        elif p == 'N':
            if sorted([abs(x-tx), abs(y-ty)]) == [1, 2]:
                attackers.append((sq, val))

        elif p == 'K':
            if abs(x-tx) <= 1 and abs(y-ty) <= 1:
                attackers.append((sq, val))

        elif p in ('R', 'B', 'Q'):
            for dx, dy in SLIDE_DIRS[p]:
                nx, ny = x + dx, y + dy
                while 0 <= nx < 8 and 0 <= ny < 8:
                    if (nx, ny) == target_sq:
                        attackers.append((sq, val))
                        break
                    if (nx, ny) in board:
                        break   # blocked
                    nx += dx; ny += dy

    return attackers


def king_attack_score(board, mover_color):
    """
    Measure how aggressively mover's pieces bear toward the enemy king.
    Returns 0-100.  Used to reward moves that open lines toward the king
    or plant pieces in the enemy king zone.

    Counts:
      - Sliding pieces (B/R/Q) with line-of-sight into the enemy king's 5x5 zone
        (X-rays through pawns so battery attacks still register)
      - Knights/pawns that attack squares in the 3x3 king zone
      - Piece proximity bonus (Chebyshev distance ≤ 3)
      - Pieces already on the enemy half of the board
    """
    opp_color = 'b' if mover_color == 'w' else 'w'
    king_sq   = None
    for sq, (c, p) in board.items():
        if c == opp_color and p == 'K':
            king_sq = sq
            break
    if king_sq is None:
        return 0

    kf, kr = king_sq
    # 5×5 king zone (Chebyshev ≤ 2)
    king_zone = set()
    for df in range(-2, 3):
        for dr in range(-2, 3):
            nf, nr = kf + df, kr + dr
            if 0 <= nf < 8 and 0 <= nr < 8:
                king_zone.add((nf, nr))

    score      = 0
    enemy_half = range(4, 8) if mover_color == 'w' else range(0, 4)

    for sq, (c, p) in board.items():
        if c != mover_color:
            continue
        f, r = sq

        # Bonus for being on enemy half
        if r in enemy_half:
            score += 3

        if p == 'N':
            for df, dr in KNIGHT_HOPS:
                if (f + df, r + dr) in king_zone:
                    score += 8
                    break

        elif p == 'P':
            d = 1 if c == 'w' else -1
            for df in (-1, 1):
                if (f + df, r + d) in king_zone:
                    score += 4
                    break

        elif p in ('B', 'R', 'Q'):
            for df, dr in SLIDE_DIRS[p]:
                nf, nr = f + df, r + dr
                while 0 <= nf < 8 and 0 <= nr < 8:
                    if (nf, nr) in king_zone:
                        score += 6
                        break
                    if (nf, nr) in board:
                        # X-ray through pawns only
                        if board[(nf, nr)][1] == 'P':
                            nf += df; nr += dr
                            continue
                        break
                    nf += df; nr += dr

        # Proximity bonus
        cheby = max(abs(f - kf), abs(r - kr))
        if cheby <= 3:
            score += (4 - cheby) * 2

    return min(100, score)


def piece_penetration_score(board, mover_color):
    """
    Reward pieces PHYSICALLY INSIDE the enemy king zone.
    Bxf7 siege model: a bishop on f7 next to Kf8 is categorically
    different from a bishop on c4 pointing at f7.

    Per piece in 5×5 king zone:
      base = piece_value × 4
      defended (by own piece, non-king) × 1.4
      safely entombed (undefended but cheapest opp attacker > piece_val) × 1.2
      otherwise × 0.6
      + adj_bonus +8 if Chebyshev ≤ 1 (touching king)
      + fork +6 per additional enemy piece attacked from that square

    Position bonuses:
      + 15 if ≤ 2 own pawns in king 3×3 (exposed king)
      + 20 if opponent king has left start square (castling permanently gone)
    Returns [0, 150].
    """
    opp_color = 'b' if mover_color == 'w' else 'w'
    king_sq = None
    for sq, (c, p) in board.items():
        if c == opp_color and p == 'K':
            king_sq = sq; break
    if king_sq is None:
        return 0

    kf, kr = king_sq
    king_zone_1 = set()
    for df in range(-1, 2):
        for dr in range(-1, 2):
            nf, nr = kf + df, kr + dr
            if 0 <= nf < 8 and 0 <= nr < 8:
                king_zone_1.add((nf, nr))

    score = 0
    shelter_pawns = sum(1 for sq2,(c2,p2) in board.items()
                        if c2 == opp_color and p2 == 'P' and sq2 in king_zone_1)
    if shelter_pawns <= 2:
        score += 15

    opp_king_start = (4, 0) if opp_color == 'w' else (4, 7)
    if king_sq != opp_king_start:
        score += 20   # king moved — castling rights gone permanently

    for sq, (c, p) in board.items():
        if c != mover_color or p == 'K':
            continue
        f, r = sq
        cheby = max(abs(f - kf), abs(r - kr))
        if cheby > 2:
            continue
        piece_val = PIECE_VAL.get(p, 0)
        if piece_val == 0:
            continue

        base = piece_val * 4
        defenders = [d for d in get_attackers(board, sq, mover_color)
                     if board.get(d[0]) and board[d[0]][1] != 'K']
        defended = len(defenders) > 0
        opp_attackers = get_attackers(board, sq, opp_color)
        min_att_val = min((v for _, v in opp_attackers), default=999)
        safely_entombed = (not defended) and (min_att_val > piece_val or not opp_attackers)

        def_mult = 1.4 if defended else (1.2 if safely_entombed else 0.6)
        adj_bonus = 8 if cheby <= 1 and sq != king_sq else 0

        fork_count = 0
        if p == 'N':
            for df2, dr2 in KNIGHT_HOPS:
                occ = board.get((f+df2, r+dr2))
                if occ and occ[0] == opp_color and occ[1] != 'K':
                    fork_count += 1
        elif p in ('B', 'R', 'Q'):
            for dx, dy in SLIDE_DIRS[p]:
                nf2, nr2 = f+dx, r+dy
                while 0 <= nf2 < 8 and 0 <= nr2 < 8:
                    occ = board.get((nf2, nr2))
                    if occ:
                        if occ[0] == opp_color and occ[1] != 'K':
                            fork_count += 1
                        break
                    nf2 += dx; nr2 += dy

        score += int((base + adj_bonus + fork_count * 6) * def_mult)

    return min(150, score)


def offside_tempo_debt(board, mover_color):
    """
    Tempi opponent must spend just to normalise their position.
    Scoring (per offside non-king, non-pawn piece):
      edge file (a/h) + wrong half  → +20  (Na5 equivalent: 3 moves minimum)
      edge file only                → +14  (still bad for minor pieces)
      near-edge (b/g) + wrong half  → +8
      wrong half only               → +5
    Returns [0, 60].
    """
    opp_color = 'b' if mover_color == 'w' else 'w'
    opp_useful_ranks = range(4, 8) if opp_color == 'b' else range(0, 4)

    debt = 0
    for sq, (c, p) in board.items():
        if c != opp_color or p in ('K', 'P'):
            continue
        f, r = sq
        on_useful_rank = r in opp_useful_ranks
        on_edge_file   = f in (0, 7)
        on_near_edge   = f in (1, 6)

        if on_edge_file and not on_useful_rank:
            debt += 20
        elif on_edge_file:
            debt += 14
        elif not on_useful_rank and on_near_edge:
            debt += 8
        elif not on_useful_rank:
            debt += 5

    return min(60, debt)


def apply_uci_to_board(board, uci):
    board = dict(board)
    if len(uci) < 4:
        return board
    try:
        ff = FILES_STR.index(uci[0]); fr = int(uci[1]) - 1
        tf = FILES_STR.index(uci[2]); tr = int(uci[3]) - 1
    except (ValueError, IndexError):
        return board
    from_sq = (ff, fr); to_sq = (tf, tr)
    if from_sq not in board:
        return board
    piece = board.pop(from_sq)
    board.pop(to_sq, None)
    if len(uci) == 5:
        pm = {'q': 'Q', 'r': 'R', 'b': 'B', 'n': 'N'}
        piece = (piece[0], pm.get(uci[4].lower(), piece[1]))
    board[to_sq] = piece
    # En-passant
    if piece[1] == 'P' and abs(ff - tf) == 1 and to_sq not in board:
        board.pop((tf, fr), None)
    return board


def compute_tension(board):
    """
    Tension = sum of piece values that are attacked by the opponent.
    Two values returned:
      white_hanging: total value of White pieces that Black can capture in one move
      black_hanging: total value of Black pieces that White can capture in one move

    Note: this counts *all* attacked pieces regardless of defenders —
    it's the raw "pieces in the firing line" count the user asked for.
    (1 pawn + 1 knight + 1 queen all attackable = 13 points of tension)
    """
    white_hanging = 0
    black_hanging = 0

    for sq, (color, ptype) in board.items():
        val = PIECE_VAL.get(ptype, 0)
        if val == 0:
            continue   # kings not counted
        opp = 'b' if color == 'w' else 'w'
        if get_attackers(board, sq, opp):
            if color == 'w':
                white_hanging += val
            else:
                black_hanging += val

    return white_hanging, black_hanging


def piece_pressure(board, target_sq, by_color):
    """
    Count of pieces of `by_color` that attack `target_sq`.
    Used for: outpost validity, battery detection, overloading detection.
    """
    return len(get_attackers(board, target_sq, by_color))


def outpost_score(board, color):
    """
    Outpost = a square where:
      1. Mover has a Knight (or Bishop) sitting there
      2. Opponent has NO pawns that can attack that square (truly unreachable)
      3. The square is on rank 4-6 for White (3-5 for Black), i.e. advanced
      4. Optionally: supported by own pawn (extra bonus)

    Knights on outposts are "almost unattackable" and extremely powerful.
    Returns a bonus in [0, 40] to be added to activity.
    """
    opp   = 'b' if color == 'w' else 'w'
    score = 0
    adv_ranks = range(3, 6) if color == 'w' else range(2, 5)  # ranks 4-6 / 3-5 (0-indexed)
    pawn_dir  = -1 if opp == 'w' else 1                        # direction opp pawns attack from

    for sq, (c, p) in board.items():
        if c != color or p not in ('N', 'B'):
            continue
        f, r = sq
        if r not in adv_ranks:
            continue

        # Is sq attackable by any opponent pawn?
        attacked_by_opp_pawn = False
        for df in (-1, 1):
            pawn_sq = (f + df, r + pawn_dir)
            if pawn_sq in board:
                pc, pp = board[pawn_sq]
                if pc == opp and pp == 'P':
                    attacked_by_opp_pawn = True
                    break

        if attacked_by_opp_pawn:
            continue   # not an outpost — opp can chase the piece

        # It's a genuine outpost. Base bonus.
        base = 12 if p == 'N' else 7   # knights are the classic outpost piece

        # Extra: supported by own pawn?
        own_pawn_dir = 1 if color == 'w' else -1
        pawn_supported = any(
            board.get((f + df, r - own_pawn_dir)) == (color, 'P')
            for df in (-1, 1)
        )
        if pawn_supported:
            base += 8

        # Extra: multiple own pieces converge on this square (coordination)
        attackers_on = piece_pressure(board, sq, color)
        if attackers_on >= 2:
            base += 4

        score += base

    return min(40, score)


def battery_score(board, color):
    """
    Battery / coordination bonus: count squares attacked by 2+ pieces of `color`.
    Doubled attacks on the SAME square = real pressure; an opponent piece
    sitting there is effectively lost.  Measures the global coordination of
    the mover's army.

    Returns a score in [0, 30].
    """
    from collections import defaultdict
    attack_count = defaultdict(int)

    for sq, (c, p) in board.items():
        if c != color:
            continue
        f, r = sq

        def mark(targets):
            for t in targets:
                attack_count[t] += 1

        if p == 'P':
            d = 1 if c == 'w' else -1
            mark([(f-1, r+d), (f+1, r+d)])

        elif p == 'N':
            mark([(f+df, r+dr) for df, dr in KNIGHT_HOPS
                  if 0 <= f+df < 8 and 0 <= r+dr < 8])

        elif p == 'K':
            mark([(f+df, r+dr) for df, dr in KING_STEPS
                  if 0 <= f+df < 8 and 0 <= r+dr < 8])

        elif p in ('R', 'B', 'Q'):
            for df, dr in SLIDE_DIRS[p]:
                nf, nr = f+df, r+dr
                while 0 <= nf < 8 and 0 <= nr < 8:
                    mark([(nf, nr)])
                    if (nf, nr) in board:
                        break
                    nf += df; nr += dr

    # Count squares attacked by 2+ own pieces
    doubled = sum(1 for cnt in attack_count.values() if cnt >= 2)
    # Extra weight for squares attacked by 3+
    tripled = sum(1 for cnt in attack_count.values() if cnt >= 3)
    return min(30, doubled * 2 + tripled * 3)


def open_file_score(board, color):
    """
    Reward Rooks and Queens on (semi-)open files, especially those pointing
    toward the enemy king's file or adjacent files.

    Open file    = no pawns on that file at all
    Semi-open    = no OWN pawns (but opponent may have one)
    King-file    = same file (or ±1) as enemy king = extra bonus

    Returns score in [0, 25].
    """
    opp   = 'b' if color == 'w' else 'w'
    score = 0

    # Find enemy king file
    king_file = None
    for sq, (c, p) in board.items():
        if c == opp and p == 'K':
            king_file = sq[0]
            break

    for sq, (c, p) in board.items():
        if c != color or p not in ('R', 'Q'):
            continue
        f = sq[0]

        # Check if file is open or semi-open
        own_pawns_on_file = any(
            board.get((f, r)) == (color, 'P') for r in range(8)
        )
        opp_pawns_on_file = any(
            board.get((f, r)) == (opp, 'P') for r in range(8)
        )

        if own_pawns_on_file:
            continue  # Blocked by own pawn — not active

        file_bonus = 5 if opp_pawns_on_file else 8  # semi-open vs fully open

        # King file proximity bonus
        if king_file is not None and abs(f - king_file) <= 1:
            file_bonus += 6

        score += file_bonus

    return min(25, score)


def global_control_score(board):
    """
    WHITE-PERSPECTIVE positional advantage score.  Range approximately [-50, +50].
    This is the value displayed as the "Risk Balance" panel.

    It is computed from the POSITION itself, never from whose turn it is,
    so it does NOT flip each move.  Positive = White is positionally better.

    Components (all White − Black):
      • Piece mobility: squares each side's pieces attack
      • Piece restriction: net cramping advantage (from opponent_restriction_score)
      • Space domination: key squares exclusively controlled
      • Outpost bonus: pawn-supported advanced knights/bishops
      • Battery coordination: squares attacked by 2+ own pieces
      • Open file pressure: rooks/queens on open files toward enemy king
    Range: [-100, +100].
    """
    def mobility(color):
        total = 0
        for sq, (c, p) in board.items():
            if c != color:
                continue
            f, r = sq
            if p == 'P':
                d = 1 if c == 'w' else -1
                total += sum(1 for df in (-1,1) if 0<=f+df<8 and 0<=r+d<8)
            elif p == 'N':
                total += sum(1 for df,dr in KNIGHT_HOPS if 0<=f+df<8 and 0<=r+dr<8)
            elif p == 'K':
                total += sum(1 for df,dr in KING_STEPS if 0<=f+df<8 and 0<=r+dr<8)
            elif p in ('R','B','Q'):
                for df,dr in SLIDE_DIRS[p]:
                    nf,nr = f+df, r+dr
                    while 0<=nf<8 and 0<=nr<8:
                        total += 1
                        if (nf,nr) in board: break
                        nf+=df; nr+=dr
        return total

    w_mob   = mobility('w')
    b_mob   = mobility('b')
    mob_adv = (w_mob - b_mob) * 0.4

    out_adv  = outpost_score(board, 'w')     - outpost_score(board, 'b')
    bat_adv  = battery_score(board, 'w')     - battery_score(board, 'b')
    fil_adv  = open_file_score(board, 'w')   - open_file_score(board, 'b')

    # Net restriction: positive = White is freer, negative = Black is freer.
    # opponent_restriction_score(board, 'w') = White cramping Black minus White cramped.
    # We want White-perspective, so this is already correct.
    rest_adv  = opponent_restriction_score(board, 'w') * 0.5
    space_adv = space_domination_score(board, 'w') - space_domination_score(board, 'b')

    raw = mob_adv + out_adv + bat_adv * 0.8 + fil_adv + rest_adv + space_adv * 0.6
    return max(-100, min(100, round(raw)))


def material_balance(board):
    """White material minus Black material (positive = White is ahead). Kings excluded."""
    w = sum(PIECE_VAL.get(p, 0) for (c, p) in board.values() if c == 'w')
    b = sum(PIECE_VAL.get(p, 0) for (c, p) in board.values() if c == 'b')
    return w - b


def bishop_pair_bonus(board, color):
    """
    Return a small bonus (0–15cp) when the mover has the bishop pair
    and the opponent does NOT.  The bishop pair is a concrete long-term asset
    in open/semi-open positions and we want to avoid lines that trade it away.
    Bonus is deliberately small — we don't want to obsess over it, just tip
    the scale slightly when all else is equal.
    """
    opp   = 'b' if color == 'w' else 'w'
    my_b  = sum(1 for (c,p) in board.values() if c == color and p == 'B')
    opp_b = sum(1 for (c,p) in board.values() if c == opp   and p == 'B')
    if my_b >= 2 and opp_b < 2:
        return 12   # we have the pair, opponent doesn't
    if my_b < 2 and opp_b >= 2:
        return -6   # opponent has the pair (mild negative — don't over-penalise)
    return 0


def piece_count(board):
    """Return total number of non-pawn, non-king pieces on the board."""
    return sum(1 for (c,p) in board.values() if p not in ('P','K'))


def opponent_restriction_score(board, mover_color):
    """
    Net restriction advantage: how much MORE cramped the opponent is vs us.

    Positive = we are freer than them (good).
    Negative = we are more cramped than them (bad — penalise in composite).
    Clamped to [-40, 60].

    Each piece:
      ≤2 available squares → imprisoned  (+12 for them, -12 for us)
      ≤4 available squares → cramped     (+5  for them, -5  for us)
      On back rank undeveloped           (+6  for them, -6  for us)
    """
    opp_color = 'b' if mover_color == 'w' else 'w'

    def piece_mobility(sq, color, ptype):
        f, r = sq
        squares = 0
        if ptype == 'N':
            for df, dr in KNIGHT_HOPS:
                nf, nr = f+df, r+dr
                if 0 <= nf < 8 and 0 <= nr < 8:
                    occupant = board.get((nf, nr))
                    if occupant is None or occupant[0] != color:
                        squares += 1
        elif ptype == 'K':
            for df, dr in KING_STEPS:
                nf, nr = f+df, r+dr
                if 0 <= nf < 8 and 0 <= nr < 8:
                    occupant = board.get((nf, nr))
                    if occupant is None or occupant[0] != color:
                        squares += 1
        elif ptype == 'P':
            d = 1 if color == 'w' else -1
            if 0 <= r+d < 8 and (f, r+d) not in board:
                squares += 1
            for df in (-1, 1):
                nf, nr = f+df, r+d
                if 0 <= nf < 8 and 0 <= nr < 8:
                    occ = board.get((nf, nr))
                    if occ and occ[0] != color:
                        squares += 1
        elif ptype in ('R', 'B', 'Q'):
            for dx, dy in SLIDE_DIRS[ptype]:
                nf, nr = f+dx, r+dy
                while 0 <= nf < 8 and 0 <= nr < 8:
                    occupant = board.get((nf, nr))
                    if occupant is None:
                        squares += 1
                    elif occupant[0] != color:
                        squares += 1
                        break
                    else:
                        break
                    nf += dx; nr += dy
        return squares

    def restriction_for(color):
        home_rank = 0 if color == 'w' else 7
        total = 0
        for sq, (c, p) in board.items():
            if c != color or p == 'K':
                continue
            mob = piece_mobility(sq, color, p)
            f, r = sq
            if mob <= 2:
                total += 12
            elif mob <= 4:
                total += 5
            if r == home_rank and p in ('N', 'B', 'Q', 'R'):
                total += 6
        return total

    opp_restriction = restriction_for(opp_color)
    own_restriction = restriction_for(mover_color)
    # Return SIGNED net: positive = opponent more cramped (good), negative = we are cramped (bad)
    return max(-40, min(60, opp_restriction - own_restriction))


def space_domination_score(board, mover_color):
    """
    Measure how many of the KEY squares (central + opponent's half)
    are controlled by mover but NOT safely reachable by opponent pieces.

    A square is "dominated" if:
      - Mover attacks it
      - Opponent cannot safely land any piece there (they'd be captured)

    This directly measures how little room the opponent has to activate.
    Returns [0, 40].
    """
    opp_color = 'b' if mover_color == 'w' else 'w'

    # Key squares: d4/d5/e4/e5 + full opponent half
    opp_ranks = range(4, 8) if mover_color == 'w' else range(0, 4)
    key_squares = set()
    for f in range(8):
        for r in opp_ranks:
            key_squares.add((f, r))
    # Central four get double weight — tracked separately
    central_4 = {(3,3),(3,4),(4,3),(4,4)}

    def attacked_by(color):
        """All squares attacked by `color`."""
        att = set()
        for sq, (c, p) in board.items():
            if c != color:
                continue
            f, r = sq
            if p == 'P':
                d = 1 if color == 'w' else -1
                for df in (-1, 1):
                    nf, nr = f+df, r+d
                    if 0 <= nf < 8 and 0 <= nr < 8:
                        att.add((nf, nr))
            elif p == 'N':
                for df, dr in KNIGHT_HOPS:
                    nf, nr = f+df, r+dr
                    if 0 <= nf < 8 and 0 <= nr < 8:
                        att.add((nf, nr))
            elif p == 'K':
                for df, dr in KING_STEPS:
                    nf, nr = f+df, r+dr
                    if 0 <= nf < 8 and 0 <= nr < 8:
                        att.add((nf, nr))
            elif p in ('R', 'B', 'Q'):
                for dx, dy in SLIDE_DIRS[p]:
                    nf, nr = f+dx, r+dy
                    while 0 <= nf < 8 and 0 <= nr < 8:
                        att.add((nf, nr))
                        if (nf, nr) in board:
                            break
                        nf += dx; nr += dy
        return att

    mover_attacks = attacked_by(mover_color)
    opp_attacks   = attacked_by(opp_color)

    score = 0
    for sq in key_squares:
        if sq in mover_attacks and sq not in opp_attacks:
            w = 3 if sq in central_4 else 1
            score += w

    return min(40, score)


def passed_pawn_rook_score(board, color):
    """
    Bonus for passed pawns supported by a rook from behind (Tarrasch's Rule).

    Passed pawn = no opposing pawns on the same file or adjacent files AHEAD of it.
    Rook behind = own rook on the same file, further from promotion than the pawn
                  (i.e. the rook pushes the pawn forward).

    The combination is the strongest endgame / middlegame static asset:
    the pawn can advance shielded by the rook and the opponent can only stop it
    with their own rook, conceding activity.

    Returns [0, 30].
    """
    opp      = 'b' if color == 'w' else 'w'
    adv_dir  = 1   if color == 'w' else -1   # direction of pawn advance
    score    = 0

    for sq, (c, p) in board.items():
        if c != color or p != 'P':
            continue
        f, r = sq

        # Check if pawn is passed: no opposing pawn on same or adjacent files ahead
        is_passed = True
        for df in (-1, 0, 1):
            nf = f + df
            if not (0 <= nf < 8):
                continue
            # "Ahead" = toward promotion rank
            r_start = r + adv_dir
            r_end   = 8 if adv_dir == 1 else -1
            for nr in range(r_start, r_end, adv_dir):
                if board.get((nf, nr)) == (opp, 'P'):
                    is_passed = False
                    break
            if not is_passed:
                break

        if not is_passed:
            continue

        # Advancement bonus: further along = more dangerous
        advancement = r if color == 'w' else (7 - r)  # 0–7 scale
        base = 8 + advancement * 2   # 8 (starting) to 22 (7th rank)

        # Check for rook behind the pawn on the same file
        rook_behind = False
        r_check = r - adv_dir
        while 0 <= r_check < 8:
            piece = board.get((f, r_check))
            if piece == (color, 'R'):
                rook_behind = True
                break
            if piece is not None:
                break   # blocked by something else
            r_check -= adv_dir

        if rook_behind:
            base += 10   # Tarrasch bonus: rook actively supporting

        score += base

    return min(30, score)


def hanging_multi_attack(board, mover_color):
    """
    TIER 1 TACTICAL: Count distinct OPPONENT pieces the mover can capture
    in a single move RIGHT NOW (before any moves in the PV).

    This measures the density of tactical threats — the "multiple pieces
    can be taken in one turn" signal the user asked for as Tier 1.

    Also awards a CENTRAL PAWN bonus: opponent pawns on e4/d4/e5/d5
    that are attacked contribute extra, because central pawn tension
    is the core of open-game tactics.

    Returns (count, value_sum, central_bonus) tuple.
      count        = number of distinct capturable opponent pieces
      value_sum    = total cp value of what can be captured
      central_bonus = extra bonus for central pawn targets (0–20)
    """
    opp         = 'b' if mover_color == 'w' else 'w'
    center_sqs  = {(3,3),(4,3),(3,4),(4,4)}   # d4,e4,d5,e5 (0-indexed)
    count       = 0
    value_sum   = 0
    central_bonus = 0

    for sq, (c, p) in board.items():
        if c != opp:
            continue
        val = PIECE_VAL.get(p, 0)
        if val == 0:
            continue
        # Can the mover capture this piece?
        if get_attackers(board, sq, mover_color):
            count     += 1
            value_sum += val
            if sq in center_sqs:
                central_bonus += 10 if p == 'P' else 5   # central pawn = top priority

    return count, value_sum, central_bonus


def hanging_piece_trap(board, mover_color):
    """
    TIER 2 PRESSURE: Detect whether after a hypothetical move, the mover
    would have a piece 'hanging' (attacked by opponent, not defended or
    under-defended) BUT taking it would be bad for the opponent due to the
    eval context.  This is the 'leave a knight or higher piece hanging'
    pattern the user asked for.

    Simplified: count own pieces that are attacked but not defended —
    if we're LEAVING such a piece en prise intentionally, it's a sac trap.

    Returns own_hanging_value (0 = none hanging, >0 = piece left en prise).
    """
    opp = 'b' if mover_color == 'w' else 'w'
    trap_value = 0
    for sq, (c, p) in board.items():
        if c != mover_color:
            continue
        val = PIECE_VAL.get(p, 0)
        if val < 3:   # ignore pawns for this signal
            continue
        attackers = get_attackers(board, sq, opp)
        defenders = get_attackers(board, sq, mover_color)
        if attackers and len(defenders) < len(attackers):
            trap_value += val
    return min(15, trap_value)   # cap at 15 to prevent dominating the composite


def sacrifice_quality(mat_deficit, eval_cp_mover, opp_retreats, tension_duration):
    """
    Score HOW WELL a material sacrifice is compensated by position / attack.
    Returns [0, 100].  This replaces the old gambit_score with a far richer
    model that handles everything from pawn gambits to Nakhmanson-type sacs.

    Arguments:
      mat_deficit       Positive = mover is behind in material RIGHT NOW
                        (computed from the board before any PV moves).
      eval_cp_mover     Stockfish eval from mover's perspective (cp).
                        Positive means mover is positionally AHEAD despite deficit.
      opp_retreats      Forced opponent retreats in the PV (locked in = good).
      tension_duration  Half-moves in PV before mover first recovers any material.
                        Large = sacrifice is sustained, not immediately returned.

    The key insight — POSITIONAL PROFIT:
      positional_profit = mat_deficit + eval_pawns
      e.g. deficit=3pts, eval=-100cp  → profit=2  (gave 3, only −1 by eval = won 2pts of activity)
      e.g. deficit=1pt,  eval=-100cp  → profit=0  (gave 1, down 1 = nothing gained)
      e.g. deficit=6pts, eval=-200cp  → profit=4  (Nakhmanson: gave 6, only −2 = won 4pts!)

    Large sacrifices (rook+, double-piece) require SUSTAINED tension:
      A queen sacrifice that resolves in 1 move is just a blunder.
      A queen sacrifice where the opponent can't simplify for 4+ moves = brilliant.

    Score landmarks:
       0 = sacrifice is uncompensated (pure loss)
      30 = acceptable pawn gambit (minor positional edge)
      55 = good piece sacrifice (real attacking compensation)
      75 = excellent (Nakhmanson-level: large sac, still −1 by eval)
      90+ = extraordinary (sac + sustained tension + forced retreats)
    """
    if mat_deficit <= 0:
        return 0   # not behind in material — nothing to score

    eval_pawns       = eval_cp_mover / 100.0
    positional_profit = mat_deficit + eval_pawns   # deficit compensated by position

    if positional_profit <= 0:
        return 0   # gave material AND position is bad — uncompensated

    # Base from positional profit (nonlinear, diminishing returns past 3)
    base = min(80, positional_profit * 28)

    # Temporal requirement for large sacrifices — they need SUSTAINED tension:
    if mat_deficit >= 8:           # queen or more
        temporal = min(1.0, max(0.12, tension_duration / 4.0))
        base *= temporal
    elif mat_deficit >= 5:         # rook, or B+N (Nakhmanson range)
        temporal = min(1.0, 0.35 + tension_duration / 6.0)
        base *= temporal
    elif mat_deficit >= 3:         # minor piece alone
        temporal = min(1.0, 0.55 + tension_duration / 8.0)
        base *= temporal
    # pawn sacrifices: no temporal requirement

    # Opponent locked in = real attacking pressure
    base += opp_retreats * 6

    return min(100, int(base))


    """
    Walk through PV moves, tracking material balance after each move.
    Returns list of dicts with keys: uci, captured, mat_delta (white−black vs start)
    """
    board = parse_board_fen(fen)

    def mat_balance(b):
        w  = sum(PIECE_VAL.get(p, 0) for (c, p) in b.values() if c == 'w')
        bl = sum(PIECE_VAL.get(p, 0) for (c, p) in b.values() if c == 'b')
        return w - bl

    start_bal = mat_balance(board)
    results   = []

    for uci in pv[:max_moves]:
        if len(uci) < 4:
            break
        try:
            ff = FILES_STR.index(uci[0]);  fr = int(uci[1]) - 1
            tf = FILES_STR.index(uci[2]);  tr = int(uci[3]) - 1
        except (ValueError, IndexError):
            break

        from_sq = (ff, fr)
        to_sq   = (tf, tr)

        if from_sq not in board:
            break

        piece    = board.pop(from_sq)
        captured = board.pop(to_sq, None)

        # Promotion
        if len(uci) == 5:
            promo_map = {'q': 'Q', 'r': 'R', 'b': 'B', 'n': 'N'}
            ptype = promo_map.get(uci[4].lower(), piece[1])
            piece = (piece[0], ptype)

        board[to_sq] = piece

        # En-passant: pawn moved diagonally to empty square — remove captured pawn
        if piece[1] == 'P' and abs(ff - tf) == 1 and captured is None:
            ep_sq = (tf, fr)
            captured = board.pop(ep_sq, None)

        results.append({
            'uci':      uci,
            'captured': captured,
            'mat_delta': mat_balance(board) - start_bal,
        })

    return results


def analyze_pv_gambit(pv, board_dict, turn, max_moves=10):
    """
    Walk the PV, extract quality signals.

    Key signals:
      min_deficit_during_pv — the MAXIMUM net material given by mover at any point in PV.
                               If it never exceeds 0.5 pawns, no material was ever at risk.
      is_compositional_exchange — net_given == 0 BUT different piece types traded
                               (e.g. N+R+P for Q; N+B for R+P; N for 3P).
                               This is a true "unequal exchange" — notable if tensioned.
      exchange_is_tensioned — the compositional exchange was NOT immediately resolved
                               (at least 4 half-moves passed before the trade balanced).
      forced_trade_pen      — penalty when opponent can force exchanges of major pieces
                               early in the line (lines where they just trade everything off).
      immediate_queen_trade — queen trade resolved in ≤1 move after we play it: NOT a sac.
    """
    board      = dict(board_dict)
    mover_home = 0 if turn == 'w' else 7

    mover_dev            = 0
    mover_center         = 0
    mover_took           = 0
    opp_took             = 0
    opp_retreats         = 0
    rim_pen              = 0
    passive_pen          = 0
    queen_trade          = False
    immediate_queen_trade = False
    center_simplify      = 0
    clean_trades         = 0
    last_cap_sq          = None
    tension_after        = 0
    outpost_bonus        = 0
    battery_bonus        = 0
    open_file_bonus      = 0
    ka_delta             = 0
    tension_duration     = max_moves

    running_mover_given  = 0
    min_deficit_during_pv = 0
    forced_major_trades  = 0
    queen_given_at       = None

    # ── DISCRETE EXCHANGE TRACKING ────────────────────────────────────────────
    # Each exchange is defined by a single square: a run of consecutive captures
    # on the same square.  When the square changes (or a non-capture move is made)
    # the previous exchange is "closed" and stored.  This prevents a pawn swap at
    # move 5 and a knight swap at move 8 from being merged into one N+P:N+P label.
    #
    # Each stored exchange: {'mover': [piece_types], 'opp': [piece_types],
    #                         'sq': (f,r), 'tension_start': i}
    active_exc_sq      = None   # square where current exchange is happening
    active_mover_given = []     # pieces opponent took from mover (on active_exc_sq)
    active_opp_given   = []     # pieces mover took from opponent  (on active_exc_sq)
    active_tension_i   = None   # PV index when the active exchange started
    closed_exchanges   = []     # all resolved exchanges (for classify_exchange)

    # Legacy cumulative lists — still used for sac detection (net_given, min_deficit)
    mover_pieces_given   = []
    opp_pieces_given     = []

    exchange_first_imbalance = None

    ka_before       = king_attack_score(board, turn)
    opp_restriction = 0
    space_dom       = 0
    penetration     = 0
    tempo_debt      = 0

    for i, uci in enumerate(pv[:max_moves]):
        if len(uci) < 4:
            break
        try:
            ff = FILES_STR.index(uci[0]); fr = int(uci[1]) - 1
            tf = FILES_STR.index(uci[2]); tr = int(uci[3]) - 1
        except (ValueError, IndexError):
            break
        from_sq = (ff, fr); to_sq = (tf, tr)
        if from_sq not in board:
            break

        color, ptype = board[from_sq]
        captured     = board.get(to_sq)
        is_mover     = (i % 2 == 0)

        if captured:
            val = PIECE_VAL.get(captured[1], 0)

            # ── Discrete exchange tracking ──────────────────────────────────
            # If this capture is on a NEW square, close the previous exchange.
            if active_exc_sq is not None and to_sq != active_exc_sq:
                closed_exchanges.append({
                    'mover':   list(active_mover_given),
                    'opp':     list(active_opp_given),
                    'tension_start': active_tension_i,
                    'tension_end':   i,
                })
                active_exc_sq      = None
                active_mover_given = []
                active_opp_given   = []
                active_tension_i   = None

            if active_exc_sq is None:
                active_exc_sq    = to_sq
                active_tension_i = i

            if is_mover:
                active_opp_given.append(captured[1])
            else:
                active_mover_given.append(captured[1])
            # ────────────────────────────────────────────────────────────────

            if is_mover:
                mover_took += val
                opp_pieces_given.append(captured[1])
                running_mover_given = opp_took - mover_took
                last_cap_sq = to_sq
                if ptype == 'Q' and captured[1] == 'Q':
                    queen_trade = True
                if i > 0 and tension_duration == max_moves:
                    tension_duration = i
            else:
                opp_took += val
                mover_pieces_given.append(captured[1])
                running_mover_given = opp_took - mover_took
                if to_sq == last_cap_sq:
                    clean_trades += 1
                    if abs(tf - 3.5) + abs(tr - 3.5) < 2.5:
                        center_simplify += 1
                    if val >= 3:
                        forced_major_trades += 1
                last_cap_sq = None
                if ptype == 'Q' and captured[1] == 'Q':
                    queen_trade = True
                opp_color = 'b' if turn == 'w' else 'w'
                if captured[1] == 'Q' and color == opp_color:
                    queen_given_at = i

            if running_mover_given > min_deficit_during_pv:
                min_deficit_during_pv = running_mover_given

        else:
            # Non-capture move — close any open exchange
            if active_exc_sq is not None:
                closed_exchanges.append({
                    'mover':   list(active_mover_given),
                    'opp':     list(active_opp_given),
                    'tension_start': active_tension_i,
                    'tension_end':   i,
                })
                active_exc_sq      = None
                active_mover_given = []
                active_opp_given   = []
                active_tension_i   = None
            if not is_mover:
                last_cap_sq = None

        if is_mover:
            if ptype in ('N', 'B') and fr == mover_home:
                mover_dev    += 1
            if abs(tf - 3.5) + abs(tr - 3.5) < 4:
                mover_center += 1
            if ptype == 'N' and tf in (0, 7):
                rim_pen      += 1
            if ptype == 'P' and tf in (0, 7) and not captured:
                passive_pen  += 1
            if queen_given_at is not None and ptype == 'Q' and i - queen_given_at <= 2:
                immediate_queen_trade = True
        else:
            is_opp_white = (color == 'w')
            retreating   = (tr < fr) if is_opp_white else (tr > fr)
            if retreating and not captured:
                opp_retreats += 1

        piece = board.pop(from_sq)
        board.pop(to_sq, None)
        if len(uci) == 5:
            pm    = {'q': 'Q', 'r': 'R', 'b': 'B', 'n': 'N'}
            piece = (piece[0], pm.get(uci[4].lower(), piece[1]))
        board[to_sq] = piece
        if piece[1] == 'P' and abs(ff - tf) == 1 and captured is None:
            board.pop((tf, fr), None)

        if i == 0:
            wh, bh          = compute_tension(board)
            tension_after   = wh + bh
            ka_after        = king_attack_score(board, turn)
            ka_delta        = ka_after - ka_before
            outpost_bonus   = outpost_score(board, turn)
            battery_bonus   = battery_score(board, turn)
            open_file_bonus = open_file_score(board, turn)
            t1_count, t1_value, t1_central = hanging_multi_attack(board, turn)
            t2_trap         = hanging_piece_trap(board, turn)
            t3_pawn_rook    = passed_pawn_rook_score(board, turn)
            opp_restriction = opponent_restriction_score(board, turn)
            space_dom       = space_domination_score(board, turn)
            penetration     = piece_penetration_score(board, turn)
            tempo_debt      = offside_tempo_debt(board, turn)

    net_given = opp_took - mover_took

    # Close any exchange still open at end of PV
    if active_exc_sq is not None:
        closed_exchanges.append({
            'mover':   list(active_mover_given),
            'opp':     list(active_opp_given),
            'tension_start': active_tension_i,
            'tension_end':   len(pv[:max_moves]),
        })

    # ── DISCRETE EXCHANGE CLASSIFICATION ─────────────────────────────────────
    # Each closed exchange is classified independently.
    # The most SIGNIFICANT one (highest absolute rank) wins for the line label.
    # This prevents "P trade at move 5 + N trade at move 8" from merging into N+P:N+P.
    def classify_single_exchange(exc, tension_dur):
        """Classify one discrete exchange event."""
        m_given = exc['mover']   # piece types opponent took from mover
        o_given = exc['opp']     # piece types mover took from opponent
        if not m_given and not o_given:
            return 'none', 0
        m_val = sum(PIECE_VAL.get(p, 0) for p in m_given)
        o_val = sum(PIECE_VAL.get(p, 0) for p in o_given)
        net   = m_val - o_val   # positive = mover gave more (sacrifice)
        is_t  = tension_dur >= 3
        any_qm = 'Q' in m_given
        any_qo = 'Q' in o_given
        total_per_side = min(m_val, o_val) if (m_val > 0 and o_val > 0) else 0
        same_types = sorted(m_given) == sorted(o_given)

        # Sacrifice (unrecovered)
        if net >= 8:  return 'sacrifice_large',  9
        if net >= 5:  return 'sacrifice_medium', 8
        if net >= 1:  return 'sacrifice_small',  7

        # Speculative sac (gave piece, recovered differently, stayed in deficit ≥3 half-moves)
        if abs(net) < 0.5 and min_deficit_during_pv >= 3 and not any_qm and not any_qo:
            return ('tensioned_mini_sacrifice', 6) if is_t else ('mini_sacrifice', 5)

        if not m_given or not o_given:
            return 'none', 0

        # Queen trades
        if any_qm and any_qo:
            ms = sorted(m_given); os = sorted(o_given)
            if (ms == ['Q'] and os == ['R','R']) or (os == ['Q'] and ms == ['R','R']):
                return 'advanced_imbalance', -1
            if total_per_side >= 9 and not (ms == ['Q'] and os == ['Q']):
                return 'advanced_imbalance', -1
            return 'queen_trade', -7

        if total_per_side >= 9:
            return ('tensioned_rapid_streak', 1) if is_t else ('rapid_streak', -6)
        if total_per_side >= 7:
            return 'advanced_imbalance', -1
        if same_types:
            return ('tensioned_simple_rapid', 2) if is_t else ('simple_rapid', -5)

        mm = (len(m_given) == 1 and m_given[0] in ('N','B'))
        om = (len(o_given) == 1 and o_given[0] in ('N','B'))
        if mm and om:
            return ('tensioned_basic_imbalance', 3) if is_t else ('basic_imbalance', -4)

        return ('tensioned_simple_imbalance', 4) if is_t else ('simple_imbalance', -3)

    # Classify each discrete exchange, pick the one with highest absolute influence
    exc_results = []
    for exc in closed_exchanges:
        tdur = exc['tension_end'] - exc['tension_start']
        exc_results.append(classify_single_exchange(exc, tdur))

    # Best exchange = highest positive rank, or least negative if all bad
    if exc_results:
        best_exc = max(exc_results, key=lambda x: x[1])
        # Use cumulative piece lists for the display string (unchanged behaviour)
        # but tension_duration and classification come from the dominant exchange
    else:
        best_exc = ('none', 0)

    # For backward compatibility with classify_exchange callers below,
    # build synthetic mover/opp piece lists from the dominant exchange
    if closed_exchanges:
        dom_idx = max(range(len(exc_results)), key=lambda k: exc_results[k][1])
        dom_exc  = closed_exchanges[dom_idx]
        mover_pieces_given_display = dom_exc['mover']
        opp_pieces_given_display   = dom_exc['opp']
    else:
        mover_pieces_given_display = mover_pieces_given
        opp_pieces_given_display   = opp_pieces_given

    # is_compositional_exchange: dominant exchange has different piece types on each side
    def piece_type_counts(lst):
        d = {}
        for p in lst:
            d[p] = d.get(p, 0) + 1
        return d

    value_balanced    = abs(net_given) < 0.5
    both_sides_traded = len(mover_pieces_given_display) > 0 and len(opp_pieces_given_display) > 0
    diff_composition  = (piece_type_counts(mover_pieces_given_display) !=
                         piece_type_counts(opp_pieces_given_display))
    not_trivial = not (len(mover_pieces_given_display) == 1 and len(opp_pieces_given_display) == 1
                       and mover_pieces_given_display == opp_pieces_given_display)

    is_compositional_exchange = (
        value_balanced and both_sides_traded
        and diff_composition and not_trivial
        and not queen_trade
    )
    exchange_is_tensioned = (tension_duration >= 4)

    # ── FORCED TRADE PENALTY ─────────────────────────────────────────────────
    forced_trade_pen = min(50, forced_major_trades * 14)

    # ── QUEEN TRADE RULES ────────────────────────────────────────────────────
    if immediate_queen_trade:
        queen_trade_pen = 70
    else:
        queen_trade_pen = 60 if queen_trade else 0

    blunder_signal   = (net_given >= 2 and opp_retreats == 0)
    is_gambit        = (net_given >= 1) and (opp_retreats >= 1) and (not blunder_signal)

    blunder_penalty  = 30 if blunder_signal else 0
    center_trade_pen = center_simplify * 12
    clean_trade_pen  = clean_trades * 10
    tension_bonus    = min(15, tension_after * 2)

    tier1_bonus = min(30,
        t1_count   * 8
        + t1_central
        + (t1_value // 2)
    )

    tier2_bonus = min(20,
        t2_trap * 2
        + opp_retreats * 3
    )

    tactical_complexity = min(25,
        (tension_after // 2) * 3
        + opp_retreats * 4
        + ka_delta * 3
    )

    activity = max(0, min(100,
        50
        + tier1_bonus
        + tier2_bonus
        + mover_dev          *  8
        + mover_center       *  3
        + opp_retreats       *  6
        + tension_bonus
        + tactical_complexity
        + ka_delta           *  4
        + outpost_bonus      *  0.4
        + battery_bonus      *  0.3
        + open_file_bonus    *  0.3
        + t3_pawn_rook       *  0.4
        + opp_restriction    *  0.6   # cramping opponent pieces = strong positional signal
        + space_dom          *  0.5   # controlling squares opponent can't safely enter
        + penetration        *  0.8   # physical pieces inside enemy king zone (Bxf7 siege)
        + tempo_debt         *  0.7   # opponent pieces requiring 2+ moves to normalise
        - rim_pen            * 18
        - passive_pen        * 10
        - blunder_penalty
        - (queen_trade_pen * 0.4)     # reduced: exchange_bonus handles most of QT penalty
        - center_trade_pen * 0.5      # reduced: activity signal only
        - clean_trade_pen  * 0.4      # reduced: exchange_bonus handles the ranking
        - forced_trade_pen * 0.3      # reduced
    ))

    sharpness = int(
          tension_after    * 5
        + opp_retreats     * 12
        + ka_delta         *  6
        + tier1_bonus      *  1.2
        + outpost_bonus    *  0.3
        + open_file_bonus  *  0.4
        + tactical_complexity * 1.2
        - clean_trades     *  8
        - forced_major_trades * 6
        - (30 if queen_trade else 0)
    )
    sharpness = max(-50, min(50, sharpness))

    return {
        'activity':                  activity,
        'sharpness':                 sharpness,
        'is_gambit':                 is_gambit,
        'net_given':                 net_given,
        'min_deficit_during_pv':     min_deficit_during_pv,
        'opp_retreats':              opp_retreats,
        'mover_dev':                 mover_dev,
        'blunder_signal':            blunder_signal,
        'tension_after':             tension_after,
        'tension_duration':          tension_duration,
        'ka_delta':                  ka_delta,
        'queen_trade':               queen_trade,
        'immediate_queen_trade':     immediate_queen_trade,
        'clean_trades':              clean_trades,
        'forced_major_trades':       forced_major_trades,
        'outpost_bonus':             outpost_bonus,
        'battery_bonus':             battery_bonus,
        'open_file_bonus':           open_file_bonus,
        'tactical_complexity':       tactical_complexity,
        'tier1_bonus':               tier1_bonus,
        'tier2_bonus':               tier2_bonus,
        't3_pawn_rook':              t3_pawn_rook,
        'opp_restriction':           opp_restriction,
        'space_dom':                 space_dom,
        'penetration':               penetration,
        'tempo_debt':                tempo_debt,
        'best_exc':                  best_exc,           # (class, rank) from discrete tracking
        'n_exchanges':               len(closed_exchanges),
        'is_compositional_exchange': is_compositional_exchange,
        'exchange_is_tensioned':     exchange_is_tensioned,
        'mover_pieces_given':        mover_pieces_given_display,
        'opp_pieces_given':          opp_pieces_given_display,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# EXCHANGE TAXONOMY
# ═══════════════════════════════════════════════════════════════════════════════

def classify_exchange(mover_pieces_given, opp_pieces_given, net_given,
                      tension_duration, min_deficit_during_pv):
    """
    Full ranked taxonomy of exchanges and sacrifices.

    Philosophy:
      Everything below 'tensioned_simple_rapid' is TRASH and gets a large
      negative composite bonus.  The engine should actively avoid:
        - queen trades (worst of all)
        - mass exchanges (especially in opening/middlegame)
        - same-type swaps (N-N, B-B, R-R)
        - minor piece swaps (N-B)
        - any untensioned equal exchange
      The neutral baseline is NOW 'tensioned_simple_rapid' (+2).
      Below it gets increasingly punished.  Above it gets rewarded.

    Ranking:
      -7  queen_trade                — Q-Q swap. ABSOLUTE WORST.
      -6  rapid_streak               — 9+pts/side in ≤4 half-moves
      -5  simple_rapid               — N-N, B-B, R-R, untensioned
      -4  basic_imbalance            — N-B, untensioned
      -3  simple_imbalance           — R+P for N+B etc., untensioned
      -1  advanced_imbalance         — Q for 2R or ~9pt complex (slightly bad — too much simplification)
      +1  tensioned_rapid_streak     — mass exchange, tension ≥ 3 half-moves
      +2  tensioned_simple_rapid     — ← NEW ZERO / BASELINE (same-type swap, tensioned)
      +3  tensioned_basic_imbalance  — N-B, tensioned
      +4  tensioned_simple_imbalance — R+P for N+B, tensioned
      +5  mini_sacrifice             — piece given, recovered as different material
      +6  tensioned_mini_sacrifice   — mini-sac, mover in deficit ≥ 3 half-moves
      +7  sacrifice_small            — net 1-4pts unrecovered
      +8  sacrifice_medium           — net 5-7pts unrecovered (rook+)
      +9  sacrifice_large            — net 8+pts unrecovered (queen+)

    tension_duration = half-moves before mover first recovers any material.
    Tensioned means tension_duration >= 3.
    """
    if not mover_pieces_given and not opp_pieces_given:
        return 'none', 0

    mover_val    = sum(PIECE_VAL.get(p, 0) for p in mover_pieces_given)
    opp_val      = sum(PIECE_VAL.get(p, 0) for p in opp_pieces_given)
    is_tensioned = (tension_duration >= 3)
    any_queen_mv = 'Q' in mover_pieces_given
    any_queen_op = 'Q' in opp_pieces_given
    total_per_side = min(mover_val, opp_val) if (mover_val > 0 and opp_val > 0) else 0

    # ── TRUE UNRECOVERED SACRIFICE ───────────────────────────────────────────
    if net_given >= 1:
        if net_given >= 8:
            return 'sacrifice_large',  9
        elif net_given >= 5:
            return 'sacrifice_medium', 8
        else:
            return 'sacrifice_small',  7

    # ── SPECULATIVE SACRIFICE (gave piece, recovered as different material) ──
    is_equal = (abs(net_given) < 0.5)
    if is_equal and min_deficit_during_pv >= 3 and not any_queen_mv and not any_queen_op:
        if is_tensioned:
            return 'tensioned_mini_sacrifice', 6
        return 'mini_sacrifice', 5

    # No exchange on either side
    if not mover_pieces_given or not opp_pieces_given:
        return 'none', 0

    # ── QUEEN TRADE — checked FIRST before anything else ─────────────────────
    # Q-Q is the absolute worst regardless of what else is traded alongside.
    # Fix: check for pure Q-Q (both sides gave exactly a queen, possibly + smaller pieces)
    # before checking total_per_side thresholds.
    if any_queen_mv and any_queen_op:
        # Q for 2R: structurally interesting (Q gone, both rooks gone, open lines)
        mv_sorted = sorted(mover_pieces_given)
        op_sorted = sorted(opp_pieces_given)
        if (mv_sorted == ['Q'] and op_sorted == ['R', 'R']) or \
           (op_sorted == ['Q'] and mv_sorted == ['R', 'R']):
            return 'advanced_imbalance', -1   # Q for 2R: acceptable but not preferred
        # Q for N+R+P (~9pt, rich structural complexity) — advanced imbalance
        if total_per_side >= 9 and \
           not (mv_sorted == ['Q'] and op_sorted == ['Q']) and \
           not (any_queen_mv and any_queen_op and mover_val <= 9 and opp_val <= 9 and
                len(mover_pieces_given) == 1 and len(opp_pieces_given) == 1):
            return 'advanced_imbalance', -1
        # Everything else with BOTH queens involved = queen trade. WORST.
        return 'queen_trade', -7

    same_types = sorted(mover_pieces_given) == sorted(opp_pieces_given)

    # ── RAPID STREAK (mass exchange, ≥9pts/side) ─────────────────────────────
    if total_per_side >= 9:
        if is_tensioned:
            return 'tensioned_rapid_streak', 1
        return 'rapid_streak', -6

    # ── ADVANCED IMBALANCE (7-9pt complex, no queen) ─────────────────────────
    if total_per_side >= 7:
        return 'advanced_imbalance', -1   # slightly negative: still a lot of pieces off

    # ── SAME-TYPE SWAP (N-N, B-B, R-R) ──────────────────────────────────────
    if same_types:
        if is_tensioned:
            return 'tensioned_simple_rapid', 2
        return 'simple_rapid', -5

    # ── BASIC IMBALANCE (N-B) ────────────────────────────────────────────────
    mover_is_minor = (len(mover_pieces_given) == 1 and mover_pieces_given[0] in ('N', 'B'))
    opp_is_minor   = (len(opp_pieces_given)   == 1 and opp_pieces_given[0]   in ('N', 'B'))
    if mover_is_minor and opp_is_minor:
        if is_tensioned:
            return 'tensioned_basic_imbalance', 3
        return 'basic_imbalance', -4

    # ── SIMPLE IMBALANCE (R+P for N+B, etc.) ─────────────────────────────────
    if is_tensioned:
        return 'tensioned_simple_imbalance', 4
    return 'simple_imbalance', -3


# Exchange rank → composite bonus/penalty (cp).
# Non-linear: below +2 the penalty grows steeply to ensure the engine
# genuinely avoids these lines rather than picking them for small eval gains.
EXCHANGE_RANK_CP = {
    'none':                        0,
    'queen_trade':               -180,   # absolute veto
    'rapid_streak':              -140,   # filtered out + massive penalty
    'simple_rapid':               -90,   # same-type swap = activity suicide
    'basic_imbalance':            -60,   # N-B = mildly bad (bishop pair matters)
    'simple_imbalance':           -40,   # untensioned complex swap = bad
    'advanced_imbalance':         -20,   # Q for 2R etc: slightly negative
    'tensioned_rapid_streak':     +15,   # messy but complex
    'tensioned_simple_rapid':     +30,   # ← effective zero/baseline
    'tensioned_basic_imbalance':  +50,
    'tensioned_simple_imbalance': +70,
    'mini_sacrifice':             +90,
    'tensioned_mini_sacrifice':  +120,
    'sacrifice_small':           +150,
    'sacrifice_medium':          +200,
    'sacrifice_large':           +260,
}


# ═══════════════════════════════════════════════════════════════════════════════
# RISK / PRESSURE / RANKING
# ═══════════════════════════════════════════════════════════════════════════════

# ── Eval filter constants ────────────────────────────────────────────────────
# NORMAL: 65cp — very tight. The engine must have a concrete reason (high-quality
#   sac OR high tactical complexity) to stray from Stockfish's top eval.
#   This directly prevents "gave f5 pawn for −1" lines from ranking.
# SAC:    200cp — only for lines with sac_quality ≥ 40 (genuine compensation).
#   isGambit flag alone is NOT enough — must have real positional profit.
# HARD:   −250cp — absolute floor, tighter than before.
HARD_FLOOR_CP     = -250  # absolute veto — never play a move losing 2.5+ pawns cold


def dynamic_eval_floor(fullmove):
    """
    Eval tolerance grows with game progress — piecewise linear.

      move  1 →  15cp  (opening: very tight, stay close to SF best)
      move 20 →  30cp  (middlegame: allow more complex positions)
      move 30 →  70cp  (late middlegame/endgame: rich compensation acceptable)
      move 30+→  70cp  (stable, no further increase)

    Phase 1 (1–20):  15 + (15/19)*(m-1)   — slow rise ~0.8cp/move
    Phase 2 (20–30): 30 + 4*(m-20)         — fast rise 4cp/move
    Phase 3 (30+):   70                    — flat
    """
    m = max(1, min(int(fullmove), 999))
    if m <= 20:
        return 15.0 + (15.0 / 19.0) * (m - 1)
    elif m <= 30:
        return 30.0 + 4.0 * (m - 20)
    else:
        return 70.0

# Eval contribution weight in composite.
EVAL_WEIGHT  = 0.75

# When already ahead by this many cp, suppress sacrifice bonuses.
WIN_THRESHOLD_CP = 200   # 2 pawns — play accurately when winning

MIN_ENGINE_DEPTH = 16


# ══════════════════════════════════════════════════════════════════════════════
# METRIC ENGINE — Activity, King Siege, Drawish
# Uses python-chess for position evaluation.
# ══════════════════════════════════════════════════════════════════════════════

# ── Geometry constants ────────────────────────────────────────────────────
# Center box: c3-f3-f6-c6 (files c-f=2-5, ranks 3-6=2-5 in 0-indexed)
CENTER_SQUARES = frozenset(
    chess.square(f, r) for f in range(2, 6) for r in range(2, 6)
)

def _sq_set(files, ranks):
    return frozenset(chess.square(f, r) for f in files for r in ranks)

def kingside_zone(attacker):
    # White attacking Black: e5-h8 | Black attacking White: e1-h4
    return _sq_set(range(4, 8), range(4, 8) if attacker == chess.WHITE else range(0, 4))

def queenside_zone(attacker):
    # White attacking Black: a5-d8 | Black: a1-d4
    return _sq_set(range(0, 4), range(4, 8) if attacker == chess.WHITE else range(0, 4))

def center_king_zone(attacker):
    # White: d5-f8 | Black: d1-f4
    return _sq_set(range(3, 6), range(4, 8) if attacker == chess.WHITE else range(0, 4))


def _king_sq(board, color):
    for sq in chess.SQUARES:
        p = board.piece_at(sq)
        if p and p.piece_type == chess.KING and p.color == color:
            return sq
    return None

def _piece_count(board):
    return sum(1 for sq in chess.SQUARES if board.piece_at(sq))

def _determine_target_zone(board_states, attacker, fullmove_at_start):
    """
    Choose target rectangle for king siege based on defender's castling.
    board_states: list of chess.Board from start to end of line.
    """
    defender = not attacker
    start_king_rank = 7 if defender == chess.BLACK else 0
    start_king_sq   = chess.square(4, start_king_rank)   # e8 or e1

    def king_file(board):
        sq = _king_sq(board, defender)
        return chess.square_file(sq) if sq is not None else 4

    initial_kf = king_file(board_states[0])

    # King already not on e-file → castled
    if initial_kf != 4:
        if initial_kf >= 5:  return kingside_zone(attacker)
        if initial_kf <= 2:  return queenside_zone(attacker)
        return center_king_zone(attacker)

    # Before move 10: look ahead in line for early castling (within 3 full moves = 6 plies)
    if fullmove_at_start < 10:
        for b in board_states[1:7]:
            kf = king_file(b)
            if kf != 4:
                if kf >= 5: return kingside_zone(attacker)
                if kf <= 2: return queenside_zone(attacker)
        # No castle predicted → center rectangle
        return center_king_zone(attacker)

    # After move 10 with king still on e-file → treat as uncastled → center
    return center_king_zone(attacker)


def compute_activity(board, color, center_weight):
    """Weighted attack count for color's pieces."""
    total = 0.0
    for sq in chess.SQUARES:
        p = board.piece_at(sq)
        if p and p.color == color:
            for atk in board.attacks(sq):
                total += center_weight if atk in CENTER_SQUARES else 1.0
    return total


def compute_siege(board, attacker, target_zone):
    """Count attacker's attacks landing in target_zone."""
    total = 0
    for sq in chess.SQUARES:
        p = board.piece_at(sq)
        if p and p.color == attacker:
            for atk in board.attacks(sq):
                if atk in target_zone:
                    total += 1
    return total


STARTPOS_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"

def compute_ideal_squares(candidates, fen, attacker_chess, defender_chess):
    """
    Scan all candidate PVs to find where the DEFENDER's pieces tend to end up.
    These are the "ideal squares" for the defender in this opening/position.
    A move that places a piece on one of these squares at the WRONG time
    (before the position calls for it) is a natural bait — it LOOKS like
    correct development but is premature.

    Returns: dict {chess.Square -> float weight}
    High weight = many/all lines show a piece ending up here.
    """
    from collections import Counter
    square_visits = Counter()   # how many lines place a defender piece here
    total_lines = 0

    for line in candidates:
        pv = line.get('pv', [])
        if not pv: continue
        try:
            b = chess.Board(fen)
        except Exception:
            continue
        total_lines += 1
        visited = set()
        for i, uci in enumerate(pv[:14]):
            try:
                mv = chess.Move.from_uci(uci)
                if mv not in b.legal_moves: break
                # Track where DEFENDER's pieces land (defender is 'b' when attacker is White)
                p = b.piece_at(mv.from_square)
                if p and p.color == defender_chess:
                    # Only track meaningful pieces (not pawns for ideal-square purposes)
                    if p.piece_type in (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN):
                        visited.add(mv.to_square)
                b.push(mv)
            except Exception:
                break
        for sq in visited:
            square_visits[sq] += 1

    if not total_lines:
        return {}

    # Normalise: squares visited by ≥ half the lines are "ideal"
    threshold = total_lines * 0.4
    return {sq: count / total_lines for sq, count in square_visits.items()
            if count >= threshold}


def enrich_lines_with_metrics(lines, fen, human_color_str, center_weight, eval_tol):
    """
    Powered-up metric engine.  Uses the full board-utility stack:
      - Activity  : global_control_score (mobility+outposts+batteries+open files+restriction+space)
                    + piece-penetration into enemy half, weighted by center_weight
      - King Siege: king_attack_score + piece_penetration_score with dynamic target zone
                    + offside_tempo_debt (how awkward opponent must become to defend)
      - Drawish   : material balance stability + eval variance across line + exchange count
      - Trickster : REAL eval differential (scoreCp after nat-move vs SF best-move),
                    not activity proxy.  Classifies bait type accurately.

    All metrics are per-ply averages over the PV, then aggregated across top lines.
    """
    attacker_chess = chess.WHITE if human_color_str == 'w' else chess.BLACK
    attacker_str   = 'w' if human_color_str == 'w' else 'b'
    defender_chess = not attacker_chess

    # Normalise FEN
    if not fen or fen.strip().lower() == "startpos":
        fen = STARTPOS_FEN

    try:
        board0 = chess.Board(fen)
        board0_dict = parse_board_fen(fen)
    except Exception:
        return lines, {}

    # ── Mover-aware eval tolerance filter ─────────────────────────────────
    mover = board0.turn
    if mover == chess.WHITE:
        best_cp = max((l['scoreCp'] for l in lines), default=0)
        candidates = [l for l in lines if best_cp - l['scoreCp'] <= eval_tol][:TOP_LINES]
    else:
        best_cp = min((l['scoreCp'] for l in lines), default=0)
        candidates = [l for l in lines if l['scoreCp'] - best_cp <= eval_tol][:TOP_LINES]
        candidates.sort(key=lambda l: l['scoreCp'])
    if not candidates:
        candidates = lines[:TOP_LINES]

    fullmove = board0.fullmove_number

    # ══════════════════════════════════════════════════════════════════════
    # Per-line evaluation — one board walk, all metrics computed together
    # ══════════════════════════════════════════════════════════════════════
    for line in candidates:
        pv = line.get('pv', [])
        b = chess.Board(fen)
        bd = parse_board_fen(fen)       # dict board for our utility functions
        board_states_chess = [b.copy()]
        board_states_dict  = [dict(bd)]
        played = 0

        for uci in pv:
            try:
                mv = chess.Move.from_uci(uci)
                if mv not in b.legal_moves:
                    break
                b.push(mv)
                bd = apply_uci_to_board(bd, uci)
                board_states_chess.append(b.copy())
                board_states_dict.append(dict(bd))
                played += 1
            except Exception:
                break

        if played == 0:
            line['activityScore']   = 0.0
            line['siegeScore']      = 0.0
            line['piecesExchanged'] = 0
            line['lineDepth']       = 0
            continue

        # Determine king-siege target zone once per line (dynamic castling detection)
        target_zone_chess = _determine_target_zone(board_states_chess, attacker_chess, fullmove)

        # ── Accumulate metrics across PV plies ─────────────────────────────
        act_total   = 0.0
        siege_total = 0.0
        pc_start = _piece_count(board_states_chess[0])

        for bs_chess, bs_dict in zip(board_states_chess[1:], board_states_dict[1:]):
            # ── Activity: global control (uses our full board utilities) ────
            # global_control_score is always White-perspective;
            # flip for Black attackers so it measures OUR control advantage.
            raw_control = global_control_score(bs_dict)  # +ve = White better
            if attacker_str == 'w':
                control_adv = raw_control
            else:
                control_adv = -raw_control

            # Add piece-penetration bonus: pieces physically in enemy half
            pen = piece_penetration_score(bs_dict, attacker_str)

            # Center weight bonus: extra reward for controlling center squares
            # using python-chess attack maps (more accurate than dict approach)
            cw_bonus = 0.0
            if center_weight > 1.0:
                extra_center = sum(
                    (center_weight - 1.0)
                    for sq in chess.SQUARES
                    if bs_chess.piece_at(sq) and bs_chess.piece_at(sq).color == attacker_chess
                    for atk in bs_chess.attacks(sq)
                    if atk in CENTER_SQUARES
                )
                cw_bonus = extra_center * 0.5

            act_total += control_adv + pen * 0.4 + cw_bonus

            # ── Siege: king attack strength + penetration + tempo debt ──────
            ka    = king_attack_score(bs_dict, attacker_str)
            pp    = piece_penetration_score(bs_dict, attacker_str)
            td    = offside_tempo_debt(bs_dict, attacker_str)
            # Also count direct attacks on king-zone squares (fine-grained)
            zone_attacks = compute_siege(bs_chess, attacker_chess, target_zone_chess)
            siege_total += ka * 1.0 + pp * 1.2 + td * 0.5 + zone_attacks * 0.8

        line['activityScore']   = round(act_total   / played, 2)
        line['siegeScore']      = round(siege_total / played, 2)
        line['piecesExchanged'] = pc_start - _piece_count(board_states_chess[-1])
        line['lineDepth']       = played

    # ── Null-out lines not in candidates ──────────────────────────────────
    cand_keys = {tuple((l.get('pv') or [''])[0:1]) for l in candidates}
    for line in lines:
        if tuple((line.get('pv') or [''])[0:1]) not in cand_keys:
            line['activityScore']   = None
            line['siegeScore']      = None
            line['piecesExchanged'] = None
            line['lineDepth']       = None

    valid = [l for l in candidates if l.get('activityScore') is not None]
    if not valid:
        return lines, {}

    # ══════════════════════════════════════════════════════════════════════
    # Trickster — real eval-differential approach
    # ══════════════════════════════════════════════════════════════════════
    defender_str = 'b' if attacker_str == 'w' else 'w'

    _PVAL_TRICK = {
        chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3,
        chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 100
    }
    TRUE_CENTER_T = {chess.D4, chess.D5, chess.E4, chess.E5}
    TRICK_MIN_NATURAL = 20.0

    # Compute ideal squares for this position from deep PV lines
    _ideal_squares = compute_ideal_squares(candidates, fen, attacker_chess, defender_chess)

    def _is_hanging_trick(board, sq, color):
        opp = not color
        atks = list(board.attackers(opp, sq))
        if not atks: return False
        defs = list(board.attackers(color, sq))
        if not defs: return True
        p = board.piece_at(sq)
        pv_ = _PVAL_TRICK.get(p.piece_type, 0) if p else 0
        return min(_PVAL_TRICK.get(board.piece_at(a).piece_type, 99) for a in atks) <= pv_

    def _natural_score_trick(board_before, move, defender_color):
        """Score how tempting a move looks to a human. Returns 0 if not natural."""
        piece = board_before.piece_at(move.from_square)
        if not piece: return 0.0
        pt = piece.piece_type
        to_f = chess.square_file(move.to_square)
        to_r = chess.square_rank(move.to_square)
        to_r_rel = to_r if defender_color == chess.WHITE else 7 - to_r
        b2 = board_before.copy(); b2.push(move)

        # ── Hard disqualifiers ─────────────────────────────────────────────
        # King moves in opening unless capture, check, or forced
        if pt == chess.KING:
            kc = board_before.piece_at(move.to_square)
            if not (kc and kc.color != defender_color):
                if not b2.is_check() and not board_before.is_check() and not board_before.is_castling(move):
                    return 0.0
        # Rim moves unless capture or check
        if to_f in (0, 7) or to_r in (0, 7):
            if not board_before.piece_at(move.to_square) and not b2.is_check():
                return 0.0
        # 3+ point piece landing undefended (blunder) — unless check or capture
        ov = _PVAL_TRICK.get(pt, 0)
        if ov >= 3:
            cp_pre = board_before.piece_at(move.to_square)
            is_cap = cp_pre and cp_pre.color != defender_color
            if not is_cap and not b2.is_check():
                imm = list(b2.attackers(not defender_color, move.to_square))
                if imm:
                    cheap = min(_PVAL_TRICK.get(b2.piece_at(a).piece_type, 99) for a in imm)
                    dfs = list(b2.attackers(defender_color, move.to_square))
                    if not dfs: return 0.0
                    if cheap < ov and min(_PVAL_TRICK.get(b2.piece_at(d).piece_type, 99) for d in dfs) >= ov:
                        return 0.0

        score = 0.0

        # ── A) PIECE THREATS — ranked by threatened piece value (top priority) ─
        # Moves that directly attack an enemy piece score highest.
        # Already covered in E (pseudo-threats) and G (kicks), but we boost
        # them here based on the value of the threatened piece.
        # (Actual scoring happens in E/G below — see there for details.)
        # This comment block is a reminder that E/G implement the #1 priority.

        # ── A2) Centralization (strict for pawns) ──────────────────────────
        if pt == chess.PAWN:
            if move.to_square in TRUE_CENTER_T: score += 20.0
            elif to_f in (2, 3, 4, 5) and 2 <= to_r_rel <= 4: score += 8.0
        else:
            if move.to_square in TRUE_CENTER_T: score += 20.0
            elif move.to_square in CENTER_SQUARES: score += 10.0
            if 2 <= to_r_rel <= 5: score += 5.0

        # ── A3) CASTLING — highly natural (second tier after threats) ─────
        # Castling is one of the most instinctive moves.
        # EXCEPTION: avoid if it immediately allows mate in 1 against us.
        # We require at least mate-in-2 for castling to be a bait.
        if board_before.is_castling(move):
            # Check: does castling allow opponent to mate in 1?
            mate_in_1_after_castle = False
            for opp_reply in list(b2.legal_moves)[:80]:
                b_test = b2.copy()
                b_test.push(opp_reply)
                if b_test.is_checkmate():
                    mate_in_1_after_castle = True
                    break
            if not mate_in_1_after_castle:
                score += 30.0   # castling is very natural and tempting

        # ── A4) ROOK TO OPEN FILE — active and natural ─────────────────────
        # Placing a rook on an open or semi-open file (especially central)
        # is one of the most natural "good-looking" moves.
        # Knights making a 2-square maneuver are EXCLUDED (strategic retreat/jump).
        if pt == chess.ROOK and not board_before.is_castling(move):
            # Is the destination file open or semi-open?
            dest_file = to_f
            own_pawn_on_file = any(
                b2.piece_at(chess.square(dest_file, r)) ==
                chess.Piece(chess.PAWN, defender_color)
                for r in range(8)
            )
            opp_pawn_on_file = any(
                b2.piece_at(chess.square(dest_file, r)) is not None and
                b2.piece_at(chess.square(dest_file, r)).piece_type == chess.PAWN and
                b2.piece_at(chess.square(dest_file, r)).color != defender_color
                for r in range(8)
            )
            if not own_pawn_on_file:
                # Open file (no own pawn) = very natural rook activation
                file_score = 18.0 if not opp_pawn_on_file else 10.0
                # Extra bonus if central file (d or e)
                if dest_file in (3, 4):
                    file_score += 8.0
                score += file_score

        # ── A5) KNIGHT 2-MOVE MANEUVER EXCLUSION ──────────────────────────
        # Knights making a "retreat and jump" maneuver (Nd2-f1-e3, Na5-c4, etc.)
        # are STRATEGIC moves, not naive bait. We exclude them from high scores.
        # (They may still score from other sections if they genuinely threaten.)
        if pt == chess.KNIGHT:
            # Rim knights (a/h/1/8 files/ranks) moving inward = maneuver, lower score
            from_f = chess.square_file(move.from_square)
            from_r_abs = chess.square_rank(move.from_square)
            if from_f in (0, 7) or from_r_abs in (0, 7):
                # Knight coming from the rim — this is likely a retreat/redeploy
                # Give minimal score (don't classify as "bait")
                score *= 0.3

        # ── B) Saving a hanging piece ──────────────────────────────────────
        if _is_hanging_trick(board_before, move.from_square, defender_color):
            score += _PVAL_TRICK.get(pt, 0) * 6.0
        # Saving a different piece
        for sq in chess.SQUARES:
            p2 = board_before.piece_at(sq)
            if p2 and p2.color == defender_color and p2.piece_type != chess.KING:
                if _is_hanging_trick(board_before, sq, defender_color) and \
                   not _is_hanging_trick(b2, sq, defender_color):
                    score += _PVAL_TRICK.get(p2.piece_type, 0) * 4.0

        # ── C) Captures (with self-defender exclusion fix) ────────────────
        cap = board_before.piece_at(move.to_square)
        if cap and cap.color != defender_color:
            cv   = _PVAL_TRICK.get(cap.piece_type, 0)
            ov2  = cv if pt == chess.KING else _PVAL_TRICK.get(pt, 0)
            dfs2 = [d for d in board_before.attackers(defender_color, move.to_square)
                    if d != move.from_square]
            if not dfs2: score += cv * 8.0
            elif cv > ov2: score += (cv - ov2) * 5.0
            else: score += 4.0

        # ── D) Checks ─────────────────────────────────────────────────────
        if b2.is_check():
            # Opening queen-check filter (before move 10):
            # A queen giving check by wandering to a central square is NOT a
            # natural trap — any piece blocking the check just kicks the queen,
            # gaining tempo. Only count the check if:
            #   a) It's NOT the queen moving to a central square, OR
            #   b) The check cannot be simply blocked by any piece (it's a
            #      discovered check, double check, or check with no interposers)
            is_queen_central_check = (
                pt == chess.QUEEN
                and move.to_square in CENTER_SQUARES
                and fullmove <= 10
            )
            if is_queen_central_check:
                # Count how many interposer squares exist (squares between king and queen)
                # If opponent has a cheap piece that can block AND that piece doesn't
                # hang after the block, the check is easily parried — not a trap.
                checkers = list(b2.checkers())
                interposable = False
                if checkers and not b2.is_double_check():
                    checker_sq = checkers[0]
                    # Between checker and king
                    interpose_sqs = chess.SquareSet(
                        chess.between(checker_sq, b2.king(not defender_color))
                    )
                    for isq in interpose_sqs:
                        # Can any of defender's pieces (not king) block here
                        # without immediately being taken for free?
                        for bsq in chess.SQUARES:
                            bp2 = b2.piece_at(bsq)  # defender's piece
                            if bp2 and bp2.color == defender_color and \
                               bp2.piece_type != chess.KING:
                                # Check if it can legally move to interpose
                                block_mv = chess.Move(bsq, isq)
                                if block_mv in b2.legal_moves:
                                    # Is the blocking piece safe after blocking?
                                    b3_t = b2.copy(); b3_t.push(block_mv)
                                    still_atk = list(b3_t.attackers(
                                        not defender_color, isq))
                                    if not still_atk or \
                                       min(_PVAL_TRICK.get(b3_t.piece_at(a).piece_type, 99)
                                           for a in still_atk) >= \
                                       _PVAL_TRICK.get(bp2.piece_type, 0):
                                        interposable = True
                                        break
                        if interposable:
                            break
                # Only award check bonus if the check can't be easily blocked
                if not interposable:
                    score += 15.0
                # (If interposable, give no bonus — it's a useless queen sortie)
            else:
                score += 15.0

        # ── E) Pseudo-threats — attacks high-value enemy pieces ───────────
        for atk_sq in b2.attacks(move.to_square):
            t = b2.piece_at(atk_sq)
            if t and t.color != defender_color:
                tv = _PVAL_TRICK.get(t.piece_type, 0)
                # Opening queen-threat filter: queen threatening a piece from
                # a central square before move 10 — but the queen can simply
                # be kicked by the threatened piece's neighbor pawn/piece,
                # OR the threat is covered → not a natural bait.
                if (pt == chess.QUEEN and move.to_square in CENTER_SQUARES
                        and fullmove <= 10 and tv < 9):
                    # Check if our queen landing square is itself attacked by
                    # a cheap defender piece — if so, the "threat" resolves
                    # with the queen being chased away (not a real trap)
                    queen_chasers = [
                        a for a in b2.attackers(not defender_color, move.to_square)
                        if _PVAL_TRICK.get(b2.piece_at(a).piece_type, 99) < _PVAL_TRICK.get(chess.QUEEN, 9)
                    ]
                    if queen_chasers:
                        continue   # queen gets kicked — not a bait
                if tv >= 9: score += 18.0
                elif tv >= 5: score += 10.0
                elif tv >= 3: score += 4.0
                if not list(board_before.attackers(defender_color, atk_sq)):
                    score += tv * 3.0

        # ── F) Discovered threats via slider unblock ──────────────────────
        for sl_sq in chess.SQUARES:
            sl = board_before.piece_at(sl_sq)
            if not sl or sl.color != defender_color: continue
            if sl.piece_type not in (chess.BISHOP, chess.ROOK, chess.QUEEN): continue
            if move.from_square not in board_before.attacks(sl_sq): continue
            for ray_sq in b2.attacks(sl_sq):
                rt = b2.piece_at(ray_sq)
                if rt and rt.color != defender_color and \
                   _PVAL_TRICK.get(rt.piece_type, 0) >= 5:
                    score += _PVAL_TRICK.get(rt.piece_type, 0) * 2.0

        # ── G) Kicking our pieces (hierarchy-based) ───────────────────────
        our_val_g = _PVAL_TRICK.get(pt, 0)
        for atk_sq in b2.attacks(move.to_square):
            tgt = b2.piece_at(atk_sq)
            if not tgt or tgt.color == defender_color: continue
            tv = _PVAL_TRICK.get(tgt.piece_type, 0)
            quality_gain = tv - our_val_g
            if quality_gain <= 0: continue
            dfs_g  = list(b2.attackers(defender_color, move.to_square))
            atks_g = list(b2.attackers(not defender_color, move.to_square))
            safe   = (not atks_g) or min(_PVAL_TRICK.get(b2.piece_at(a).piece_type,99)
                                         for a in atks_g) >= our_val_g
            if not safe: continue
            kb = quality_gain * 7.0
            esc = sum(1 for esq in b2.attacks(atk_sq)
                      if not b2.piece_at(esq) or b2.piece_at(esq).color != defender_color)
            if esc == 0: kb *= 1.8
            elif esc <= 2: kb *= 1.3
            score += kb

        # ── H) Mate threats ───────────────────────────────────────────────
        ak_sq = _king_sq(b2, not defender_color)
        if ak_sq is not None:
            kf2, kr2 = chess.square_file(ak_sq), chess.square_rank(ak_sq)
            danger = sum(1 for df in range(-1,2) for dr in range(-1,2)
                         if b2.is_attacked_by(defender_color,
                                              chess.square(kf2+df, kr2+dr))
                         if 0<=kf2+df<8 and 0<=kr2+dr<8)
            if danger >= 2:
                for resp in list(b2.legal_moves)[:60]:
                    b3 = b2.copy(); b3.push(resp)
                    if b3.is_checkmate():
                        score += 60.0; break

        # ── I) Fork threats ───────────────────────────────────────────────
        our_attacked = [_PVAL_TRICK.get(b2.piece_at(sq).piece_type, 0)
                        for sq in b2.attacks(move.to_square)
                        if b2.piece_at(sq) and b2.piece_at(sq).color != defender_color
                        and b2.piece_at(sq).piece_type != chess.KING]
        if len(our_attacked) >= 2:
            our_attacked.sort(reverse=True)
            score += our_attacked[0] * 3.0 + our_attacked[1] * 1.5

        # ── J) IDEAL SQUARE PLACEMENT — based on PV analysis ─────────────
        # If the move places a piece on a square that appears frequently
        # across all top lines (an "ideal development square" for this opening),
        # it looks like correct play — and is a bait if done at the wrong time.
        # Lower priority than piece threats and castling.
        # Knight 2-move maneuvers already discounted above.
        if pt != chess.PAWN and move.to_square in _ideal_squares:
            ideal_weight = _ideal_squares[move.to_square]   # 0.4–1.0
            # Only score if this is not already scoring high from other sections
            # (avoid double-counting with E/G which cover threats)
            if score < 15.0:
                score += ideal_weight * 12.0   # max +12 for fully consistent ideal square

        if move.from_square in CENTER_SQUARES and move.to_square not in CENTER_SQUARES:
            score -= 5.0

        return score

    def _eval_adv_after(board_dict_after, attacker_s):
        """White-perspective positional advantage using our full board utilities."""
        return global_control_score(board_dict_after) * (1 if attacker_s == 'w' else -1)

    for line in candidates:
        pv = line.get('pv', [])
        if not pv:
            line['trickScore'] = 0; line['trapWidth'] = 0
            line['trapMove'] = ''; line['trapMoveUCI'] = ''
            line['trapNatScore'] = 0; line['trapType'] = ''
            line['trapRetreat'] = False
            continue

        # Apply our first move
        b0_chess = chess.Board(fen)
        b0_dict  = parse_board_fen(fen)
        try:
            mv0 = chess.Move.from_uci(pv[0])
            if mv0 not in b0_chess.legal_moves: raise ValueError
            b0_chess.push(mv0)
            b0_dict = apply_uci_to_board(b0_dict, pv[0])
        except Exception:
            line['trickScore'] = 0; line['trapWidth'] = 0
            line['trapMove'] = ''; line['trapMoveUCI'] = ''
            line['trapNatScore'] = 0; line['trapType'] = ''
            line['trapRetreat'] = False
            continue

        sf_best_uci = pv[1] if len(pv) > 1 else None

        # Positional advantage after SF's best response (our baseline)
        adv_after_sf = 0.0
        sf_best_cp   = None   # approx cp after SF response (use line scoreCp as proxy)
        is_retreat   = False
        if sf_best_uci:
            try:
                sf_mv    = chess.Move.from_uci(sf_best_uci)
                sf_piece = b0_chess.piece_at(sf_mv.from_square)
                b_sf_c   = b0_chess.copy(); b_sf_c.push(sf_mv)
                b_sf_d   = apply_uci_to_board(dict(b0_dict), sf_best_uci)
                adv_after_sf = _eval_adv_after(b_sf_d, attacker_str)
                sf_best_cp   = line['scoreCp']   # SF already computed this

                # Retreat detection: is SF's best move backward?
                if sf_piece and sf_piece.color == defender_chess:
                    from_r = chess.square_rank(sf_mv.from_square)
                    to_r   = chess.square_rank(sf_mv.to_square)
                    backward = (to_r < from_r) if defender_chess == chess.WHITE else (to_r > from_r)
                    is_retreat = backward and sf_piece.piece_type in (
                        chess.KNIGHT, chess.QUEEN, chess.BISHOP, chess.ROOK)
            except Exception:
                pass

        # Score all opponent legal moves by naturalness
        opp_moves  = list(b0_chess.legal_moves)
        opp_scored = [(s, m) for m in opp_moves
                      if (s := _natural_score_trick(b0_chess, m, defender_chess)) >= TRICK_MIN_NATURAL]
        opp_scored.sort(key=lambda x: -x[0])

        natural_top   = opp_scored[:5]
        trap_count    = 0
        best_trick    = 0.0
        best_trap_uci = ''
        best_trap_nat = 0.0
        best_trap_type = ''
        best_trap_cp_delta = 0.0   # real eval delta (key new signal)

        # ── 4-PLY TRAP EVALUATOR ─────────────────────────────────────────
        # For each natural opponent move, we simulate the full exchange:
        #   ply 1: opponent plays bait
        #   ply 2: WE reply (best capture / pv[2])
        #   ply 3: opponent replies to our reply (best recapture on same sq)
        #   ply 4: WE reply again (best capture on same sq)
        #
        # We track MATERIAL BALANCE across all 4 plies.
        # A genuine trap: after 4 plies, we are materially or positionally better.
        # A blunder:      after 4 plies, we are materially worse.
        # An exchange:    after 4 plies, material is roughly equal — low trap score.
        #
        # Material balance is in centipawns (pawn=100 for this calc).
        # After the 4-ply line, we also check positional advantage.
        # The trap score requires BOTH: material not worse AND positional better.

        MAT_CP = {chess.PAWN:100, chess.KNIGHT:305, chess.BISHOP:333,
                  chess.ROOK:563, chess.QUEEN:950, chess.KING:0}

        def mat_balance_cp(board, attacker_color):
            """Material balance from attacker's perspective (cp)."""
            w = sum(MAT_CP.get(p.piece_type,0) for sq in chess.SQUARES
                    for p in [board.piece_at(sq)] if p and p.color == attacker_color)
            b_ = sum(MAT_CP.get(p.piece_type,0) for sq in chess.SQUARES
                     for p in [board.piece_at(sq)] if p and p.color != attacker_color)
            return w - b_

        def best_capture_on(board, sq, moving_color):
            """Find the cheapest piece of moving_color that can capture on sq."""
            candidates = list(board.attackers(moving_color, sq))
            if not candidates:
                return None
            # Sort by piece value ascending (cheapest first = MVV-LVA)
            candidates.sort(key=lambda a: MAT_CP.get(
                board.piece_at(a).piece_type if board.piece_at(a) else chess.KING, 9999))
            for atk_sq in candidates:
                mv = chess.Move(atk_sq, sq)
                if mv in board.legal_moves:
                    return mv
                # Try promotion
                if board.piece_at(atk_sq) and board.piece_at(atk_sq).piece_type == chess.PAWN:
                    mvq = chess.Move(atk_sq, sq, promotion=chess.QUEEN)
                    if mvq in board.legal_moves:
                        return mvq
            return None

        def find_best_reply(board, color, hint_uci, capture_sq=None):
            """
            Find the best move for `color` on this board.
            Priority:
              1. hint_uci (from Stockfish PV) if legal
              2. Free capture of an undefended valuable piece
              3. Capture on capture_sq (continuation of exchange)
              4. First legal move
            """
            # Try hint first
            if hint_uci:
                try:
                    hmv = chess.Move.from_uci(hint_uci)
                    if hmv in board.legal_moves:
                        return hmv
                except Exception:
                    pass
            # Free captures (highest value first)
            best_mv = None
            best_sc = -9999
            for mv in board.legal_moves:
                p = board.piece_at(mv.from_square)
                if not p or p.color != color:
                    continue
                sc = 0
                cap = board.piece_at(mv.to_square)
                if cap:
                    cv = MAT_CP.get(cap.piece_type, 0)
                    pv2 = MAT_CP.get(p.piece_type, 0)
                    defenders = list(board.attackers(not color, mv.to_square))
                    if not defenders:
                        sc = cv * 2   # free capture
                    elif cv > pv2:
                        sc = cv - pv2  # winning exchange
                    else:
                        sc = cv // 4  # losing/even exchange — low priority
                if capture_sq is not None and mv.to_square == capture_sq:
                    sc += 50  # strongly prefer continuing exchange on same square
                if mv.to_square in CENTER_SQUARES:
                    sc += 10
                if sc > best_sc:
                    best_sc = sc
                    best_mv = mv
            return best_mv

        mat_start = mat_balance_cp(b0_chess, attacker_chess)

        for nat_score, nat_mv in natural_top:
            # ── Ply 1: opponent plays bait ─────────────────────────────────
            b1 = b0_chess.copy()
            b1.push(nat_mv)
            exchange_sq = nat_mv.to_square  # track where exchanges happen

            # ── Ply 2: WE reply ────────────────────────────────────────────
            hint2 = pv[2] if len(pv) > 2 else None
            mv2 = find_best_reply(b1, attacker_chess, hint2, capture_sq=exchange_sq)
            b2 = b1.copy()
            our_reply_san_str = ''
            if mv2 and mv2 in b1.legal_moves:
                our_reply_san_str = b1.san(mv2)
                b2.push(mv2)
            else:
                mv2 = None

            # ── Ply 3: opponent replies ─────────────────────────────────────
            # Opponent tries to recapture on exchange_sq if possible, else best move
            hint3 = pv[3] if len(pv) > 3 else None
            recap_sq3 = exchange_sq if (mv2 and mv2.to_square == exchange_sq) else None
            mv3 = find_best_reply(b2, defender_chess, hint3, capture_sq=recap_sq3)
            b3 = b2.copy()
            if mv3 and mv3 in b2.legal_moves:
                b3.push(mv3)
            else:
                mv3 = None

            # ── Ply 4: WE reply again ───────────────────────────────────────
            hint4 = pv[4] if len(pv) > 4 else None
            recap_sq4 = exchange_sq if (mv3 and mv3.to_square == exchange_sq) else None
            mv4 = find_best_reply(b3, attacker_chess, hint4, capture_sq=recap_sq4)
            b4 = b3.copy()
            if mv4 and mv4 in b3.legal_moves:
                b4.push(mv4)
            else:
                mv4 = None

            # ── Evaluate after 4 plies ─────────────────────────────────────
            # 1. Material balance change (primary — hard signal)
            mat_after = mat_balance_cp(b4, attacker_chess)
            mat_delta_cp = mat_after - mat_start   # positive = we gained material

            # 2. Positional advantage (secondary — soft signal)
            b4d = parse_board_fen(b4.fen())
            pos_adv = _eval_adv_after(b4d, attacker_str)

            # 3. Are we still materially safe? (any of our pieces hanging after 4 plies?)
            still_hanging_cp = 0
            for sq in chess.SQUARES:
                p = b4.piece_at(sq)
                if not p or p.color != attacker_chess or p.piece_type == chess.KING:
                    continue
                pval = MAT_CP.get(p.piece_type, 0)
                if pval < 100: continue  # ignore pawns for hanging check
                takers = list(b4.attackers(defender_chess, sq))
                if takers:
                    cheapest = min(MAT_CP.get(b4.piece_at(a).piece_type,9999) for a in takers)
                    our_defs = list(b4.attackers(attacker_chess, sq))
                    # Undefended, or cheapest attacker can take profitably
                    if not our_defs or cheapest < pval:
                        still_hanging_cp += pval

            # ── TRAP SCORE FORMULA ─────────────────────────────────────────
            # Genuine trap: material_delta > 0 OR (delta == 0 AND positional >> 0)
            # Exchange: material_delta ≈ 0 and positional ≈ 0
            # Blunder: material_delta < 0 (we LOST material)
            # Still hanging: our piece is still en prise — not resolved

            # Convert material delta to our scoring units (roughly 0-20 range)
            mat_score = mat_delta_cp / 50.0   # 100cp (1 pawn) → 2.0 units

            # Penalise still-hanging pieces heavily
            hanging_penalty = still_hanging_cp / 30.0

            # Positional advantage contributes only when material is roughly equal
            pos_contribution = pos_adv * 0.3 if abs(mat_delta_cp) < 200 else 0.0

            eval_delta = mat_score + pos_contribution - hanging_penalty

            # Simple exchange: both sides traded roughly equal material, no check
            # Count as near-zero score
            bait_cap = b0_chess.piece_at(nat_mv.to_square)
            is_exchange = (
                bait_cap is not None
                and abs(mat_delta_cp) < 150
                and not b1.is_check()
                and still_hanging_cp == 0
            )
            if is_exchange:
                eval_delta = min(eval_delta, 1.0)  # cap exchanges at near-zero

            # ── SECONDARY: nat move ≠ SF best (divergence) ─────────────────
            divergence_bonus = 3.0 if (sf_best_uci and nat_mv.uci() != sf_best_uci) else 0.0

            # Weight by naturalness
            naturalness_w = min(2.5, nat_score / 20.0)
            trap_weighted = eval_delta * naturalness_w + divergence_bonus

            if trap_weighted > 0:
                trap_count += 1
            if trap_weighted > best_trick:
                best_trick          = trap_weighted
                best_trap_uci       = nat_mv.uci()
                best_trap_nat       = nat_score
                best_trap_cp_delta  = mat_delta_cp / 100.0  # in pawns
                _our_reply_san      = our_reply_san_str

                # Classify bait type
                cap = bait_cap
                if b1.is_checkmate():
                    best_trap_type = 'checkmate'
                elif b1.is_check():
                    best_trap_type = 'check'
                elif cap and MAT_CP.get(cap.piece_type,0) >                              MAT_CP.get(b0_chess.piece_at(nat_mv.from_square).piece_type
                                        if b0_chess.piece_at(nat_mv.from_square) else chess.PAWN, 9999):
                    best_trap_type = 'winning capture'
                elif cap and not is_exchange:
                    best_trap_type = 'recapture'
                elif nat_score >= 30:
                    best_trap_type = 'kick'
                else:
                    best_trap_type = ''

        _best_our_reply_san = locals().get('_our_reply_san', '')

        # ── Retreat bonus: opponent's ONLY good move is backward ──────────
        retreat_bonus = 0.0
        if is_retreat:
            sign_adv = 1 if human_color_str == 'w' else -1
            our_adv  = line['scoreCp'] * sign_adv
            if our_adv >= 20:   retreat_bonus = 10.0
            elif our_adv >= 0:  retreat_bonus = 5.0
        best_trick += retreat_bonus

        # Convert best_trap_uci → SAN (only for meaningful trap types)
        MEANINGFUL = {'checkmate', 'check', 'winning capture', 'recapture', 'kick'}
        best_trap_san  = ''
        best_trap_line = []   # mini-line shown in UI: [our_move_san, bait_san, our_reply_san, ...]
        if best_trap_uci and best_trap_type in MEANINGFUL:
            try:
                tmv = chess.Move.from_uci(best_trap_uci)
                if tmv in b0_chess.legal_moves:
                    best_trap_san = b0_chess.san(tmv)

                    # Build mini continuation after the bait move:
                    # position BEFORE our move:  board0
                    # after our move (pv[0]):    b0_chess
                    # after bait (trap move):    b_after_bait
                    b_after_bait = b0_chess.copy()
                    b_after_bait.push(tmv)

                    # Our best response after the bait — use pv[2] if it's legal
                    # (pv[2] is our move after the SF best reply; may differ but
                    # gives good directional context).  Try it, fall back to first
                    # legal move that's not a blunder.
                    # Use the reply we already computed during trap evaluation
                    our_reply_san = _best_our_reply_san if _best_our_reply_san else ''
                    if not our_reply_san:
                        our_reply_uci = pv[2] if len(pv) > 2 else ''
                        if our_reply_uci:
                            try:
                                rmv = chess.Move.from_uci(our_reply_uci)
                                if rmv in b_after_bait.legal_moves:
                                    our_reply_san = b_after_bait.san(rmv)
                            except Exception:
                                pass

                    # Build the mini-line as SAN strings with colors
                    # [our_move, bait, our_reply]  — we show all 3 (or 2 if no reply)
                    our_move_san = ''
                    try:
                        our_move_san = chess.Board(fen).san(chess.Move.from_uci(pv[0]))
                    except Exception:
                        our_move_san = pv[0] if pv else ''

                    best_trap_line = [
                        {'san': our_move_san,   'ours': True},
                        {'san': best_trap_san,  'ours': False},
                    ]
                    if our_reply_san:
                        best_trap_line.append({'san': our_reply_san, 'ours': True})

            except Exception:
                best_trap_san = best_trap_uci
        else:
            best_trap_uci  = ''
            best_trap_type = ''

        # Normalise: activity-advantage units → 0–100
        trick_norm = max(0.0, min(100.0, best_trick * 4.0))
        line['trickScore']    = round(trick_norm, 2)
        line['trapWidth']     = trap_count
        line['trapMove']      = best_trap_san
        line['trapMoveUCI']   = best_trap_uci
        line['trapNatScore']  = round(best_trap_nat, 1)
        line['trapType']      = best_trap_type
        line['trapRetreat']   = is_retreat and retreat_bonus > 0
        line['trapLine']      = best_trap_line   # [{san, ours}, ...]

    # ══════════════════════════════════════════════════════════════════════
    # Build recommendation lists
    # ══════════════════════════════════════════════════════════════════════
    by_act   = sorted(valid, key=lambda x: -(x.get('activityScore')  or 0))
    by_siege = sorted(valid, key=lambda x: -(x.get('siegeScore')     or 0))

    def drawish_score(l):
        ep  = abs(l['scoreCp']) / 100.0          # penalise eval imbalance
        ex  = max(0, l.get('piecesExchanged', 0)) # reward simplification
        # Reward lines with low absolute eval (close to 0 = drawish)
        stab = max(0, 100 - abs(l['scoreCp'])) / 100.0
        return ex * 8 + stab * 12 - ep * 2

    by_draw  = sorted(valid, key=lambda x: -drawish_score(x))
    by_trick = sorted(valid, key=lambda x: -(x.get('trickScore') or 0))

    def make_line(l, key):
        return {
            'move':            (l.get('pv') or [''])[0],
            'pv':              l.get('pv', [])[:14],
            'scoreCp':         l['scoreCp'],
            key:               l.get(key, 0),
            'piecesExchanged': l.get('piecesExchanged', 0),
            'lineDepth':       l.get('lineDepth', 0),
        }

    def rec(lst, key, n=3):
        if not lst: return []
        top = lst[:n]
        out = [make_line(l, key) for l in top]
        if len(out) > 1:
            out[0]['delta'] = round(out[0][key] - out[1][key], 2)
        else:
            out[0]['delta'] = 0
        return out

    def draw_line(l):
        return {
            'move':            (l.get('pv') or [''])[0],
            'pv':              l.get('pv', [])[:14],
            'scoreCp':         l['scoreCp'],
            'piecesExchanged': l.get('piecesExchanged', 0),
            'evalStable':      max(0, 50 - abs(l['scoreCp'])),
            'drawishScore':    round(drawish_score(l), 2),
        }

    def trick_line(l):
        return {
            'move':         (l.get('pv') or [''])[0],
            'pv':           l.get('pv', [])[:14],
            'scoreCp':      l['scoreCp'],
            'trickScore':   l.get('trickScore', 0),
            'trapWidth':    l.get('trapWidth', 0),
            'trapMove':     l.get('trapMove', ''),
            'trapMoveUCI':  l.get('trapMoveUCI', ''),
            'trapNatScore': l.get('trapNatScore', 0),
            'trapType':     l.get('trapType', ''),
            'trapRetreat':  l.get('trapRetreat', False),
            'trapLine':     l.get('trapLine', []),
            'piecesExchanged': l.get('piecesExchanged', 0),
        }

    trick_lines = [trick_line(l) for l in by_trick[:3]]
    if len(trick_lines) > 1:
        trick_lines[0]['delta'] = round(
            trick_lines[0]['trickScore'] - trick_lines[1]['trickScore'], 2)
    elif trick_lines:
        trick_lines[0]['delta'] = 0

    return lines, {
        'activity':  rec(by_act,   'activityScore'),
        'siege':     rec(by_siege, 'siegeScore'),
        'drawish':   [draw_line(l) for l in by_draw[:3]],
        'trickster': trick_lines,
    }



def compute_risk(lines, depth, fen, turn):
    """
    Composite ranking — what makes this engine different from Stockfish:

    1. SACRIFICE QUALITY (replaces old gambit_score)
       Uses sacrifice_quality(mat_deficit, eval_cp_mover, opp_retreats, tension_duration).
       This is the Nakhmanson model: gave B+N, only -2 by eval → 92/100 quality.
       Scale in composite: up to +90cp for a wonderful sacrifice.

    2. TACTICAL PREFERENCE
       activity × 1.5 (was 1.4).
       tactical_complexity from analyze_pv_gambit adds its own bonus in activity.
       Sharp, messy positions are rewarded. Quiet/positional are not penalised per
       se, but receive no bonus — they just get eval weight, which is fair.

    3. QUEEN TRADE NEAR-BAN
       queen_trade_pen = 60 in activity (was 35). A queen-trade line scores near 0
       in activity, meaning only a huge eval gap can save it — and we don't play
       huge eval gaps voluntarily.

    4. GAMBIT SUPPRESSION WHEN WINNING
       At +200cp (2 pawns ahead): full sac bonus.
       At +500cp (+5 pawns): sac bonus fades to 0, sharpness to 30%.
       No gambling when you're already crushing.

    5. RISK SCORE = GLOBAL CONTROL (White-persp, never flips with turn)
       Positional quality: mobility + outposts + batteries + open files.
    """
    if not lines:
        return 0, 0, []

    # Parse fullmove number from FEN (field 6, 1-based) for dynamic eval tolerance
    try:
        fen_parts = fen.split()
        fullmove  = int(fen_parts[5]) if len(fen_parts) >= 6 else 1
    except (ValueError, IndexError):
        fullmove = 1
    eval_floor = dynamic_eval_floor(fullmove)

    sign         = 1 if turn == 'w' else -1
    mover_scores = [sign * l["scoreCp"] for l in lines]
    best_mover   = mover_scores[0]

    depth_trust = min(1.0, max(0.0, (depth - 8) / 10.0))

    def logistic(x, scale):
        return 100.0 / (1.0 + math.exp(-x / scale))

    spread   = max(0, best_mover - min(mover_scores))
    avg_drop = spread / max(1, len(mover_scores) - 1)
    mf_raw   = max(0.0, min(100.0,
                 (logistic(best_mover, 150) - 50) * 2 * 0.4
               + min(100.0, spread / 2.5) * 0.6))
    og_raw   = max(0.0, min(100.0,
                 (logistic(-best_mover, 150) - 50) * 2 * 0.4
               + min(100.0, avg_drop / 2.5) * 0.6))
    mf_base  = 50 + (mf_raw - 50) * depth_trust
    og_base  = 50 + (og_raw - 50) * depth_trust

    try:
        board_dict = parse_board_fen(fen)
    except Exception:
        board_dict = {}

    # Global positional control (White-perspective, never flips)
    try:
        pos_control = global_control_score(board_dict)
    except Exception:
        pos_control = 0

    # Material deficit for the mover right now (before any PV moves)
    try:
        mat_bal = material_balance(board_dict)
        # Positive mat_bal = White ahead; mover deficit = how much mover is behind
        mover_mat_deficit = max(0, -mat_bal if turn == 'w' else mat_bal)
    except Exception:
        mover_mat_deficit = 0

    ann = []
    for i, l in enumerate(lines):
        ms        = mover_scores[i]
        line_drop = max(0, best_mover - ms)

        wf = max(0.0, min(100.0, mf_base - line_drop * 0.15))
        bg = max(0.0, min(100.0, og_base + line_drop * 0.08))
        pl = round((wf + bg) / 2)

        pv_data = analyze_pv_gambit(l.get("pv", []), board_dict, turn, max_moves=999)

        # ── SACRIFICE QUALITY ────────────────────────────────────────────────
        # Bug fix: mover_mat_deficit is the board-level deficit (before this move).
        # But this specific line may ALSO give up material inside the PV (net_given).
        # We use the combined deficit so a pawn sac from an equal position is judged
        # by how much material disappears in THIS line, not just the baseline.
        #
        # Example:  board is equal (deficit=0), line gives f5 pawn (net_given=1)
        #   → total_deficit=1, eval=−100cp → profit=0 → sac_quality=0 → no bonus,
        #     line stays within tight 65cp normal window.
        #
        # Nakhmanson: board deficit=6 (B+N gone), eval=−150cp
        #   → total_deficit=6, profit=4.5 → sac_quality=92 → wide filter + big bonus.
        total_sac_deficit = mover_mat_deficit + max(0, pv_data['net_given'])
        sac_quality = sacrifice_quality(
            mat_deficit      = total_sac_deficit,
            eval_cp_mover    = ms,
            opp_retreats     = pv_data['opp_retreats'],
            tension_duration = pv_data['tension_duration'],
        )

        # ── EXCHANGE CLASSIFICATION ───────────────────────────────────────────
        # Use the discrete per-square exchange result (best_exc) returned from
        # analyze_pv_gambit. This correctly treats a pawn trade at move 5 and a
        # knight trade at move 8 as two separate events, not one "N+P:N+P" label.
        exc_class, exc_rank = pv_data['best_exc']
        exchange_bonus = EXCHANGE_RANK_CP.get(exc_class, 0)

        # ── GAME PHASE — penalise simplifying lines extra hard in opening/middlegame ──
        # Piece count proxy: ≥10 non-pawn pieces = early middlegame or opening.
        # Mass exchanges and queen trades in this phase forfeit the entire game plan.
        try:
            n_pieces = piece_count(board_dict)
        except Exception:
            n_pieces = 0
        is_early_game = (n_pieces >= 10)
        if is_early_game and exc_class in ('rapid_streak', 'queen_trade',
                                            'simple_rapid', 'basic_imbalance'):
            exchange_bonus = int(exchange_bonus * 1.6)   # amplify the penalty in early game

        # ── BISHOP PAIR PRESERVATION ─────────────────────────────────────────
        # Small bonus for keeping / gaining bishop pair, penalty for trading it away.
        # The bishop_pair_bonus on the CURRENT board rewards lines that keep piece diversity.
        try:
            bp_bonus = bishop_pair_bonus(board_dict, turn)
        except Exception:
            bp_bonus = 0
        # If this line trades a bishop for a knight (basic_imbalance, mover gave B),
        # apply an extra penalty for losing the bishop pair potential.
        bishop_pair_lost = (exc_class in ('basic_imbalance', 'tensioned_basic_imbalance')
                            and 'B' in pv_data['mover_pieces_given']
                            and bp_bonus > 0)   # we currently have pair advantage
        bishop_pair_pen = 18 if bishop_pair_lost else 0

        # Uncompensated material loss penalty (for lines with net loss but no sac label)
        if pv_data['net_given'] > 0 and sac_quality < 30 and exc_rank < 5:
            uncomp_pen = pv_data['net_given'] * (30 - sac_quality) * 0.8
        else:
            uncomp_pen = 0

        # ── GAMBIT/SAC SUPPRESSION WHEN WINNING ─────────────────────────────
        if ms > WIN_THRESHOLD_CP:
            sac_fade   = max(0.0,  1.0 - (ms - WIN_THRESHOLD_CP) / 300.0)
            sharp_fade = max(0.3,  1.0 - (ms - WIN_THRESHOLD_CP) / 500.0)
        else:
            sac_fade   = 1.0
            sharp_fade = 1.0

        # ── COMPOSITE ────────────────────────────────────────────────────────
        # exchange_bonus is now the dominant signal.  The non-linear lookup table
        # ensures queen trades / mass simplifications are so negative they can
        # never win even with a big eval advantage in the line.
        # ── FIRST-MOVE QUALITY PENALTY ───────────────────────────────────────
        # Punish flank and passive pawn moves (a4,h4,a3,h3,Na3,Nh3 etc.) hard in
        # the opening/middlegame. Activity's passive_pen is scaled via activity
        # (~-12cp) which is far too weak. We apply a direct composite penalty here.
        first_move_pen = 0
        if is_early_game:
            pv_list = l.get("pv", [])
            if pv_list:
                fm = pv_list[0]
                if len(fm) >= 4:
                    try:
                        fm_ff = FILES_STR.index(fm[0])
                        fm_fr = int(fm[1]) - 1
                        fm_tf = FILES_STR.index(fm[2])
                        fm_tr = int(fm[3]) - 1
                        fm_piece = board_dict.get((fm_ff, fm_fr))
                        fm_ptype = fm_piece[1] if fm_piece else None
                        # Rook-file pawn advance (a or h file) — classic useless move
                        if fm_ptype == 'P' and fm_tf in (0, 7):
                            first_move_pen = 80  # −80cp direct penalty
                        # Knight to rim (a or h file) in opening
                        elif fm_ptype == 'N' and fm_tf in (0, 7):
                            first_move_pen = 60
                        # Any pawn that doesn't advance toward centre (files c-f = 2-5)
                        elif fm_ptype == 'P' and fm_tf not in (2, 3, 4, 5):
                            first_move_pen = 40  # b or g pawn, not terrible but not ideal
                    except (ValueError, IndexError):
                        pass

        if ms < HARD_FLOOR_CP:
            composite = -9999.0
        else:
            composite = (
                ms * EVAL_WEIGHT
                # Exchange taxonomy (dominant signal)
                + exchange_bonus
                + bp_bonus * 1.5                         # bishop pair preservation
                # Opponent restriction — signed: positive = we're freer, negative = we're cramped
                + pv_data['opp_restriction'] * 2.5       # full signal both directions
                + pv_data['space_dom']       * 1.5       # squares they can't safely enter
                # Piece siege / offside debt — the Bxf7 / Na5 signals
                + pv_data['penetration']     * 3.0       # physical piece inside enemy king zone
                + pv_data['tempo_debt']      * 2.0       # tempi opponent must waste to normalise
                # Tactical density
                + pv_data['tier1_bonus']         * 2.8
                + pv_data['tactical_complexity']  * 2.2
                # Pressure / sac traps
                + pv_data['tier2_bonus']          * 1.8
                # Sacrifice compensation quality
                + sac_quality * 0.9 * sac_fade
                + pv_data['sharpness'] * 0.8 * sharp_fade
                # Activity
                + (pv_data['activity'] - 50)  * 1.2
                # Penalties
                - uncomp_pen
                - bishop_pair_pen
                - first_move_pen            # direct penalty for flank/rim opening moves
            )

        # ── IS_SAC / IS_EXCHANGE labels ───────────────────────────────────────
        SAC_CLASSES      = {'mini_sacrifice', 'tensioned_mini_sacrifice',
                            'sacrifice_small', 'sacrifice_medium', 'sacrifice_large'}
        EXCHANGE_CLASSES = {'tensioned_simple_rapid', 'tensioned_basic_imbalance',
                            'tensioned_simple_imbalance', 'tensioned_rapid_streak',
                            'advanced_imbalance'}

        is_sac      = exc_class in SAC_CLASSES and sac_quality >= 20
        is_exchange = exc_class in EXCHANGE_CLASSES

        ann.append({
            **l,
            "whiteForcing":      round(wf),
            "blackGrip":         round(bg),
            "riskScore":         pos_control,
            "pressureLevel":     pl,
            "sacrificeScore":    sac_quality,
            "isSacrifice":       is_sac,
            "isExchange":        is_exchange,
            "exchangeClass":     exc_class,
            "exchangeRank":      exc_rank,
            "maxDeficit":        mover_mat_deficit,
            "peakDeficit":       pv_data['min_deficit_during_pv'],
            "isGambit":          pv_data['is_gambit'],
            "tensionAfter":      pv_data['tension_after'],
            "tensionDuration":   pv_data['tension_duration'],
            "queenTrade":        pv_data['queen_trade'],
            "immediateQTrade":   pv_data['immediate_queen_trade'],
            "forcedTrades":      pv_data['forced_major_trades'],
            "kaDelta":           pv_data['ka_delta'],
            "outpostBonus":      pv_data['outpost_bonus'],
            "batteryBonus":      pv_data['battery_bonus'],
            "openFileBonus":     pv_data['open_file_bonus'],
            "oppRestriction":    pv_data['opp_restriction'],
            "spaceDom":          pv_data['space_dom'],
            "penetration":       pv_data['penetration'],
            "tempoDebt":         pv_data['tempo_debt'],
            "moverPiecesGiven":  pv_data['mover_pieces_given'],
            "oppPiecesGiven":    pv_data['opp_pieces_given'],
            "_moverScore":       ms,
            "_line_drop":        line_drop,
            "_composite":        composite,
        })


    # ── EVAL FILTER — HARD CEILING ──────────────────────────────────────────
    # eval_floor is ABSOLUTE. No exceptions, no sacrifice bonus, no fallback
    # reranking. If a line is more than eval_floor cp below SF's best, it is
    # invisible to the engine regardless of how exciting its taxonomy looks.
    #
    # Sacrificial plans still emerge: a sacrifice line WITHIN the eval window
    # gets a large composite bonus and ranks #1 over plain developing moves.
    # But it must enter through the eval gate first — it cannot jump in.
    #
    # The fallback (all lines fail) uses the single best-eval line only.
    def keep_line(x):
        if x["_moverScore"] < HARD_FLOOR_CP:
            return False
        if x["exchangeClass"] in ('queen_trade', 'rapid_streak'):
            return False
        if x["forcedTrades"] >= 3:
            return False
        return x["_line_drop"] <= eval_floor   # hard ceiling, no exceptions

    valid = [x for x in ann if keep_line(x)]
    if not valid:
        # True fallback: nothing within tolerance — take the single best SF line.
        best_sf = min(ann, key=lambda x: x["_line_drop"], default=None)
        valid = [best_sf] if best_sf else ann[:1]
    valid.sort(key=lambda x: -x["_composite"])

    # ── QUEEN TRADE SUPPRESSION ───────────────────────────────────────────────
    non_qt  = [x for x in valid if x["exchangeClass"] != 'queen_trade']
    qt_only = [x for x in valid if x["exchangeClass"] == 'queen_trade']
    valid   = non_qt + qt_only

    # ── MIXED PV: alternating engine logic ───────────────────────────────────
    # Our moves (even index 0,2,4,6) → pressure engine picks the line with highest
    # composite whose PV prefix matches where we are in the line.
    # Opponent moves (odd index 1,3,5) → Stockfish's best response, taken from
    # whichever ann line starts with our accumulated prefix.
    #
    # This means the displayed line shows realistic alternating play:
    # "if we play X (our logic), SF says opponent plays Y (their best), then
    #  our engine picks Z from the available continuations, etc."
    def build_mixed_pv(root_line, all_lines, max_depth=999):
        result = []
        prefix = []
        sf_pv  = root_line.get('pv', [])

        for depth in range(max_depth):
            is_our_move = (depth % 2 == 0)

            if is_our_move:
                # Pressure engine: find highest composite line matching current prefix
                best_move = None
                best_comp = -1e9
                for x in all_lines:
                    xpv = x.get('pv', [])
                    if len(xpv) > depth and list(xpv[:depth]) == prefix:
                        comp = x.get('_composite_keep', -1e9)
                        if comp > best_comp:
                            best_comp = comp
                            best_move = xpv[depth]
                if best_move is None:
                    best_move = sf_pv[depth] if depth < len(sf_pv) else None
            else:
                # Stockfish: best SF response — first ann line matching prefix
                sf_move = None
                for x in all_lines:
                    xpv = x.get('pv', [])
                    if len(xpv) > depth and list(xpv[:depth]) == prefix:
                        sf_move = xpv[depth]
                        break
                best_move = sf_move or (sf_pv[depth] if depth < len(sf_pv) else None)

            if best_move is None:
                break
            result.append(best_move)
            prefix.append(best_move)

        return result

    # Stash composite before popping so build_mixed_pv can use it
    for x in ann:
        x['_composite_keep'] = x.get('_composite', 0)
    for x in valid:
        x['mixedPv'] = build_mixed_pv(x, ann, max_depth=999)

    for x in valid:
        x.pop("_moverScore",      None)
        x.pop("_composite",       None)
        x.pop("_composite_keep",  None)
        x.pop("_line_drop",       None)

    return (
        pos_control,
        round(sum(x["pressureLevel"] for x in valid[:3]) / max(1, len(valid[:3]))),
        valid,
    )



# ═══════════════════════════════════════════════════════════════════════════════
# STOCKFISH UCI PARSING
# ═══════════════════════════════════════════════════════════════════════════════

def parse_info(line):
    if "depth" not in line or "multipv" not in line:
        return None
    dm  = re.search(r'\bdepth (\d+)\b',         line)
    pm  = re.search(r'\bmultipv (\d+)\b',        line)
    sm  = re.search(r'\bscore cp ([+-]?\d+)\b',  line)
    mm  = re.search(r'\bscore mate ([+-]?\d+)\b',line)
    pvm = re.search(r'\bpv (.+)',                 line)
    if not dm or not pm:
        return None
    if sm:
        scp = int(sm.group(1))
    elif mm:
        scp = 30000 if int(mm.group(1)) > 0 else -30000
    else:
        return None
    return dict(depth=int(dm.group(1)), pvIdx=int(pm.group(1)),
                scoreCp=scp, pv=(pvm.group(1).strip().split() if pvm else []))


# ═══════════════════════════════════════════════════════════════════════════════
# ANALYSIS WORKER
# ═══════════════════════════════════════════════════════════════════════════════

_current_fen  = None
_pending_fen      = None
_pending_turn     = "w"
_pending_human    = "w"    # which side the human is playing (for metrics)
_pending_eval_tol = 50
_pending_center_w = 2.0
_worker_event = threading.Event()


def analysis_worker():
    global current_state, _current_fen, _pending_fen
    while True:
        _worker_event.wait()
        _worker_event.clear()

        with state_lock:
            fen       = _pending_fen
            turn      = _pending_turn
            human     = _pending_human
            eval_tol  = _pending_eval_tol
            center_w  = _pending_center_w
            _pending_fen = None

        if not fen:
            continue

        print(f"[analysis] Starting: {fen[:70]}", file=sys.stderr)

        with state_lock:
            current_state = dict(depth=0, evalCp=0, lines=[], sfLines=[], riskScore=0,
                                 pressureLevel=0, rankedLines=[], status="searching",
                                 tensionScore=0, whiteHanging=0, blackHanging=0,
                                 recommendations={"activity":{},"siege":{},"drawish":{}})
        push_sse()

        try:
            _run_stockfish(fen, turn, human, eval_tol, center_w)
        except Exception as e:
            print(f"[analysis] error: {e}", file=sys.stderr)
            import traceback; traceback.print_exc(file=sys.stderr)

        with state_lock:
            if _pending_fen:
                _worker_event.set()


def _run_stockfish(fen, turn="w", human="w", eval_tol=50, center_w=2.0):
    global current_state

    cmd = [str(SF_EXE)]
    uci_input = "\n".join([
        "uci",
        f"setoption name MultiPV value {MULTIPV}",
        "setoption name Hash value 512",
        "setoption name Threads value 4",
        "isready",
        f"position fen {fen}" if fen != "startpos" else "position startpos",
        "go infinite",
    ]) + "\n"

    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        creationflags=subprocess.CREATE_NO_WINDOW if hasattr(subprocess, 'CREATE_NO_WINDOW') else 0,
    )

    output_lines = []
    output_lock  = threading.Lock()
    done_event   = threading.Event()

    def feeder():
        try:
            proc.stdin.write(uci_input.encode())
            proc.stdin.flush()
        except Exception as e:
            print(f"[feeder] {e}", file=sys.stderr)

    def collector():
        try:
            for raw in iter(proc.stdout.readline, b''):
                line = raw.decode('utf-8', errors='replace').strip()
                if not line:
                    continue
                with output_lock:
                    output_lines.append(line)
                if line.startswith('bestmove'):
                    done_event.set()
                    return
        except Exception as e:
            print(f"[collector] {e}", file=sys.stderr)
        done_event.set()

    threading.Thread(target=feeder,    daemon=True).start()
    threading.Thread(target=collector, daemon=True).start()

    # Pre-compute tension from the starting position of this analysis
    try:
        board_dict     = parse_board_fen(fen)
        wh, bh         = compute_tension(board_dict)
        tension_total  = wh + bh
    except Exception:
        wh = bh = tension_total = 0

    pv_acc     = {}
    last_depth = 0
    last_pv_fingerprint = None   # track when PVs actually change
    risk_cache = {}              # fingerprint → (rs, pl, ranked)

    while not done_event.is_set():
        # Abort check
        with state_lock:
            if _pending_fen and _pending_fen != fen:
                print("[analysis] Aborting for new position", file=sys.stderr)
                try:
                    proc.stdin.write(b'stop\nquit\n')
                    proc.stdin.flush()
                except Exception:
                    pass
                proc.kill()
                return

        # Process new lines
        with output_lock:
            new_lines = list(output_lines)
            output_lines.clear()

        for line in new_lines:
            print(f"[sf] {line[:110]}", file=sys.stderr)
            parsed = parse_info(line)
            if not parsed:
                continue

            pv_acc[parsed["pvIdx"]] = parsed

            if parsed["pvIdx"] == 1 and parsed["depth"] > last_depth:
                last_depth = parsed["depth"]
                raw_lines = [pv_acc[i] for i in sorted(pv_acc)]

                # ── Absolute White-perspective normalisation ──────────────────
                # `lines` is White-normalised (used for display and our engine ranking).
                # `sf_lines` preserves original SF order: index 0 is ALWAYS SF's true
                # best move regardless of colour.  Used only for SF move selection.
                if turn == 'b':
                    lines = [{**l, 'scoreCp': -l['scoreCp']} for l in raw_lines]
                else:
                    lines = [{**l} for l in raw_lines]

                sf_lines = [{**l} for l in raw_lines]   # original SF order, index 0 = SF best

                white_eval = lines[0]["scoreCp"]

                # ── PV fingerprint — skip expensive compute_risk if PVs unchanged ──
                # Build a short fingerprint from the first move of every MultiPV line
                # plus the eval of line 1. If it's the same as last depth, the position
                # hasn't changed meaningfully; push eval/depth but reuse cached risk.
                fingerprint = tuple(
                    (l.get("pv", ["?"])[0], l["scoreCp"])
                    for l in lines[:6]
                )
                if fingerprint == last_pv_fingerprint and fingerprint in risk_cache:
                    rs, pl, ranked = risk_cache[fingerprint]
                else:
                    rs, pl, ranked = compute_risk(lines, depth=last_depth, fen=fen, turn=turn)
                    last_pv_fingerprint = fingerprint
                    risk_cache[fingerprint] = (rs, pl, ranked)

                ranked_out = ranked if last_depth >= MIN_ENGINE_DEPTH else []

                # ── Metric enrichment (activity/siege/drawish) ────────────
                if last_depth >= 12:
                    try:
                        enriched, recs = enrich_lines_with_metrics(
                            lines, fen, human, center_w, eval_tol)
                        act_list = recs.get('activity', [])
                        act_move = act_list[0].get('move','?') if act_list else '?'
                        print(f"[metrics] depth={last_depth} act={act_move} lines_in={len(lines)} recs_sizes=act:{len(act_list)}", file=sys.stderr)
                    except Exception as me:
                        import traceback
                        print(f"[metrics ERROR] {me}", file=sys.stderr)
                        traceback.print_exc(file=sys.stderr)
                        enriched, recs = lines, {}
                else:
                    enriched, recs = lines, {}

                with state_lock:
                    current_state.update(
                        depth         = parsed["depth"],
                        evalCp        = white_eval,
                        turn          = turn,
                        lines         = enriched,
                        sfLines       = sf_lines,
                        riskScore     = rs,
                        pressureLevel = pl,
                        rankedLines   = ranked_out,
                        status        = "searching",
                        tensionScore  = tension_total,
                        whiteHanging  = wh,
                        blackHanging  = bh,
                        recommendations = recs,
                    )
                push_sse()
                print(f"[update] depth={parsed['depth']} eval(W)={white_eval} "
                      f"turn={turn} risk={rs} tension={tension_total}", file=sys.stderr)

        time.sleep(0.05)

    # Final status
    with state_lock:
        current_state["status"] = "complete"
    push_sse()
    print("[analysis] Done.", file=sys.stderr)

    try:
        proc.kill()
    except Exception:
        pass


# ═══════════════════════════════════════════════════════════════════════════════
# HTTP HANDLER
# ═══════════════════════════════════════════════════════════════════════════════

HTML_FILE = SCRIPT_DIR / "chess_app.html"


class SilentServer(ThreadingHTTPServer):
    def handle_error(self, request, client_address):
        pass


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def _cors(self):
        self.send_header("Access-Control-Allow-Origin",  "*")
        self.send_header("Access-Control-Allow-Methods", "GET,POST,OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")

    def do_OPTIONS(self):
        self.send_response(200); self._cors(); self.end_headers()

    def do_GET(self):
        if   self.path == "/events":             self._sse()
        elif self.path == "/poll":               self._poll()
        elif self.path == "/bestmove":           self._bestmove()
        elif self.path == "/debug":              self._debug()
        elif self.path in ("/", "/index.html"):  self._html()
        else:
            self.send_response(404); self.end_headers()

    def _debug(self):
        with state_lock:
            recs  = current_state.get("recommendations", {})
            depth = current_state.get("depth", 0)
            lines = current_state.get("lines", [])
        # Print full recs to stderr too
        print(f"[DEBUG] depth={depth} lines={len(lines)} recs_keys={list(recs.keys()) if recs else 'NONE'}", file=sys.stderr)
        if recs:
            for k, v in recs.items():
                print(f"[DEBUG]   {k}: {type(v).__name__} len={len(v) if isinstance(v,list) else 'dict'} first={str(v[0] if isinstance(v,list) and v else v)[:120]}", file=sys.stderr)
        info = {"depth": depth, "n_lines": len(lines),
                "recs_act":   recs.get("activity",  [])[:1],
                "recs_siege": recs.get("siege",     [])[:1],
                "recs_draw":  recs.get("drawish",   [])[:1]}
        payload = json.dumps(info, indent=2).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self._cors(); self.end_headers()
        self.wfile.write(payload)

    def _poll(self):
        with state_lock:
            payload = json.dumps(current_state).encode()
        self.send_response(200)
        self.send_header("Content-Type",   "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self._cors(); self.end_headers()
        self.wfile.write(payload)

    def do_POST(self):
        if self.path == "/position":
            self._position()
        else:
            self.send_response(404); self.end_headers()

    def _bestmove(self):
        with state_lock:
            ranked = current_state.get("rankedLines", [])
            depth  = current_state.get("depth", 0)
        move = ranked[0]["pv"][0] if ranked and ranked[0].get("pv") else ""
        payload = json.dumps({"move": move, "depth": depth}).encode()
        self.send_response(200)
        self.send_header("Content-Type",   "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self._cors(); self.end_headers()
        self.wfile.write(payload)

    def _html(self):
        try:
            data = HTML_FILE.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type",   "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self._cors(); self.end_headers()
            self.wfile.write(data)
        except FileNotFoundError:
            self.send_response(404); self.end_headers()
            self.wfile.write(b"chess_app.html not found next to chess_server.py")

    def _position(self):
        global _pending_fen, _pending_turn, _pending_human, _pending_eval_tol, _pending_center_w
        try:
            n    = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(n)
            data = json.loads(body)
            fen  = data.get("fen", "startpos")
            turn = data.get("turn", "w")
            human    = data.get("human", "w")
            eval_tol = int(data.get("evalTol", 50))
            center_w = float(data.get("centerWeight", 2.0))
            print(f"[server] New position (turn={turn} human={human} tol={eval_tol}): {fen[:70]}", file=sys.stderr)
        except Exception as e:
            print(f"[server] bad request: {e}", file=sys.stderr)
            self.send_response(400); self.end_headers()
            return

        with state_lock:
            _pending_fen     = fen
            _pending_turn    = turn
            _pending_human   = human
            _pending_eval_tol= eval_tol
            _pending_center_w= center_w
        _worker_event.set()

        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self._cors(); self.end_headers()
        self.wfile.write(b'{"ok":true}')

    def _sse(self):
        self.send_response(200)
        self.send_header("Content-Type",  "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection",    "keep-alive")
        self._cors(); self.end_headers()

        with sse_lock:
            sse_clients.add(self)
        try:
            with state_lock:
                payload = json.dumps(current_state)
            self.wfile.write(f"data: {payload}\n\n".encode())
            self.wfile.flush()
        except Exception:
            with sse_lock:
                sse_clients.discard(self)
            return

        try:
            while True:
                time.sleep(15)
                self.wfile.write(b": ping\n\n"); self.wfile.flush()
        except Exception:
            pass
        finally:
            with sse_lock:
                sse_clients.discard(self)


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    if not SF_EXE.exists():
        print(f"ERROR: {SF_EXE} not found", file=sys.stderr)
        input("Press Enter…"); sys.exit(1)

    print(f"[server] Stockfish: {SF_EXE}", file=sys.stderr)
    test = subprocess.run([str(SF_EXE), "--version"], capture_output=True, timeout=5)
    print(f"[server] Stockfish check OK", file=sys.stderr)

    wt = threading.Thread(target=analysis_worker, daemon=True)
    wt.start()

    server = SilentServer(("127.0.0.1", PORT), Handler)
    print(f"\n{'='*50}", file=sys.stderr)
    print(f"  Pressure Chess v6 running!", file=sys.stderr)
    print(f"  Open: http://localhost:{PORT}", file=sys.stderr)
    print(f"  Depth=∞  MultiPV={MULTIPV}  Tension+Sacrifice ON", file=sys.stderr)
    print(f"{'='*50}\n", file=sys.stderr)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Bye.", file=sys.stderr)


if __name__ == "__main__":
    main()
