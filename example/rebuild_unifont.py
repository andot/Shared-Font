#!/usr/bin/env python3
"""Build unifont.bcfnt from scratch -- fully standalone, no source font needed.

All inputs live next to this script (fontools/): the charset definition
(charset.txt), the official unifont bitmap PCF (unifont-18.0.02.pcf, fixed
16 px strike), the WenQuanYi bitmap PCF (wenquanyi_11pt.pcf, 15 px) and the
hand-edited glyph dirs (glyphs_manual/, nintendo_fonts/15px/).
Running `python fontools/rebuild_unifont.py` with no arguments rebuilds
romfs/unifont.bcfnt.gz completely from those files.

The charset is whatever charset.txt lists (plus optional --add-range /
--remove-range modifiers), in sorted order; glyph indices are the sorted
positions, which keeps the CMAP globally-sorted invariant Fontendo validates.
The M table is generated from scratch: one type-1 lookup node covers the sparse
Han/Hangul window (U+3400-U+D7A3, 0xFFFF holes for unmapped slots), every other
maximal contiguous run becomes a type-0 node. The CFNT header/N1 template is
embedded below; only dynamic fields are patched at runtime.

Every glyph -- half-width or full-width -- lives in a strict 16x16 cell on the
32x256 sheet: grid is 2 cols x 16 rows = 32 slots/sheet, and unifont's native
16x16 cells fit without any glyph surgery.

Glyph source priority chain (first match wins):
  1. hand-edited PNGs from --manual-glyphs (named 0xXXXX.png)
  2. hand-drawn PUA icons from --nintendo-dir (0xE0xx.png)
  3. all Han (U+4E00-9FFF) and CJK Ext-A (U+3400-4DBF) rendered from --pcf
     (WenQuanYi bitmap PCF, size 15); codepoints the PCF lacks fall through
     to the unifont glyph below
  4. oversize FULLWIDTH symbols that --pcf covers within the cell (symbol
     fixes). Halfwidth/ambiguous oversize glyphs are never replaced by
     fullwidth WQY versions; they keep their unifont bitmap and are exported
     as raw PNGs (--export-dir) for manual correction.
  5. official-unifont PCF glyph -- now also covers ALL Hangul: every syllable
     fits a 15x15 ink extent inside the designed [1..15]x[1..15] window, so
     no Korean TTF dependency is needed at all
  6. blank unifont glyph -> blank glyph with the legacy space bearings (only
     U+0020/U+00A0/U+3000 reach this rule; their bitmaps are empty)

Control/format characters and unassigned codepoints are dropped from the
charset entirely (they would render as blank anyway, so keeping them out of
the M table saves sheet space). --max-size caps the uncompressed font size
(Shared_Font budget per 3dbrew: ~0x332000-0x80 = 3350400).

Both hand-edited PNG dirs use the SAME polarity: BLACK ink on WHITE background
(the nintendo icons were one-time-inverted to match, so new hand-drawn glyphs
follow one standard everywhere).

Placement is strictly monospace and never crops side bearings:
  * PCF font glyphs are drawn with anchor='ls' -- pen-based placement, so the
    left-side bearing survives -- and their natural em window (canvas cols
    [32..46], rows [RENDER_BASELINE_Y-BASE_ROW .. +CELL_H-1]) is copied into
    the cell verbatim; baseline y=RENDER_BASELINE_Y lands on cell row BASE_ROW
    (13). This keeps fullwidth glyphs like 日/（ at their designed monospace
    position instead of shifting them left.
  * Unifont halfwidth glyphs: official unifont draws them LEFT-ALIGNED in cols
    [0..7], so those columns are copied verbatim to cell cols [0..7].
    Classification policy (user): East Asian Width W/F -> fullwidth; otherwise
    the font's ink distribution decides -- ink beyond col 7 means fullwidth
    (e.g. circled numbers U+2460+, which unifont draws wide despite EAW=A).
  * Unifont Hangul syllables (U+AC00-D7A3): unifont designs them on a fixed
    [1..15]x[1..15] window inside the 16px cell (1px top/left margin), so that
    window is copied verbatim -- never crop to the ink bbox, which would eat
    the designed margins and jitter glyphs against each other.
  * Unifont fullwidth glyphs: source [0..14]x[0..14] copied verbatim; descenders
    (ink reaching source row 15, e.g. p g j q y ,) shift the row window down
    by one ([1..15]) so tails are not truncated; ink at col 15 with a non-zero
    left bearing slides the column window to [1..15].
  * PNG-sourced glyphs (manual/nintendo) are stored AS-IS to preserve the
    user's hand-tuned positioning, with K = {bearing 0, rightmost_ink_col+1,
    PITCH_X} -- a full-cell monospace advance.

Advance widths are then normalized for monospaced display (unifont.bcfnt only;
the source wqy.bcfnt stays proportional): half-width characters advance 8 px,
full-width advance 16 px. The classification reads the unifont font's OWN
per-glyph advance width via getlength() -- a clean 8/16 binary encoding the
designer's intent (no ink guessing needed); two safety nets remain: ink wider
than 8 columns forces full-width (overlap protection), and the hand-drawn PUA
icon range E000-E1FF is uniformly full-width.

Layout notes: CWDH before K, CMAP marker on EVERY record incl. rec0, TGLP size
formula, absolute next pointers. Sheet origins are strict tiling with a 1px
margin at x%16==0 / y%16==0 (see put()).

Usage (all arguments optional -- defaults resolve next to this script):
    python fontools/rebuild_unifont.py [-o romfs/unifont.bcfnt.gz]
"""

import argparse
import gzip
import math
import os
import struct
import sys
import unicodedata

try:
    from PIL import Image, ImageDraw, ImageFont
    Image.MAX_IMAGE_PIXELS = None
except ImportError:                    # pragma: no cover
    print("error: this tool requires Pillow", file=sys.stderr)
    raise

# --- CFNT format helpers (inlined; this tool is fully standalone) -----------
#
# Sheet pixel data lives in PICA GPU texture order: the 32x256 sheet is cut
# into 8x8 blocks laid out ROW-MAJOR (block = (y//8)*4 + x//8); inside a block
# pixels follow a Z-order (Morton) curve with X at even bit positions. Memory
# index m addresses byte m>>1: EVEN m -> LOW nibble, ODD m -> HIGH nibble.
# Ink = 0xF, blank = 0x0 (A4 format).
#
# K table: single range node {u16 first, u16 last, u32 next@+4}; entries start
# at node+8, 3 bytes per GLYPH INDEX: byte0 s8 bearing (draw offset),
# byte1 u8 ink width (columns sampled from the cell origin), byte2 u8 advance.
#
# M table (CMAP): linked list via u32 next@+8; node {u16 start_cp, u16 end_cp,
# u16 type}: type 0 = contiguous range with u16 base glyph @+12 (glyph =
# base + cp - start); type 1 = direct u16 lookup table @+12 (0xFFFF = hole);
# type 2 = fallback pair list {u16 cp, u16 glyph} from +14 (first match wins).

SHEET_W = 32


def _build_lut():
    """LUT[x][y] = Z-order index inside one 8x8 block (X at even bits)."""
    lut = [[0] * 8 for _ in range(8)]
    for x in range(8):
        for y in range(8):
            m = 0
            for i in range(3):
                if (x >> i) & 1:
                    m |= 1 << (2 * i)
                if (y >> i) & 1:
                    m |= 1 << (2 * i + 1)
            lut[x][y] = m
    return lut


_LW = _build_lut()


def pix_m(x, y):
    """Sheet pixel (x, y) -> memory index in PICA texture order."""
    return ((y // 8) * (SHEET_W // 8) + (x // 8)) * 64 + _LW[x % 8][y % 8]


def parse_m_table(buf, m_head):
    """Return {codepoint: glyph_index} following first-match-wins list order."""
    cp2idx = {}
    off = m_head
    seen = set()
    while off and off not in seen:
        seen.add(off)
        start = struct.unpack_from('<H', buf, off)[0]
        end   = struct.unpack_from('<H', buf, off + 2)[0]
        typ   = struct.unpack_from('<H', buf, off + 4)[0]
        nxt   = struct.unpack_from('<I', buf, off + 8)[0]

        if typ == 0:                                   # contiguous range
            base = struct.unpack_from('<H', buf, off + 12)[0]
            for cp in range(start, end + 1):
                cp2idx[cp] = base + (cp - start)
        elif typ == 1:                                # direct u16 table
            tbl = off + 12
            for i, cp in enumerate(range(start, end + 1)):
                g = struct.unpack_from('<H', buf, tbl + i * 2)[0]
                if g != 0xFFFF:
                    cp2idx[cp] = g
        elif typ == 2:                                # fallback pair list
            count = struct.unpack_from('<H', buf, off + 12)[0]
            p = off + 14
            for _ in range(count):
                cp = struct.unpack_from('<H', buf, p)[0]
                g = struct.unpack_from('<H', buf, p + 2)[0]
                p += 4
                if cp not in cp2idx:
                    cp2idx[cp] = g
        else:
            raise ValueError('unknown M node type %d at %#x' % (typ, off))
        off = nxt
    return cp2idx


# Codepoints that are "filler" glyphs and must never be rendered: HANGUL
# JUNGSEONG FILLER x2 + HANGUL FILLER (solid black boxes in unifont) and
# HALFWIDTH HANGUL FILLER (blank in unifont). They carry a name and Lo
# category, so neither the control-category filter nor the marker-box pattern
# catches them -- exclude them explicitly.
FILLER_CPS = {0x115F, 0x1160, 0x3164, 0xFFA0}


# The unifont PCF carries a single fixed 16 px strike -- PIL/FreeType rejects
# other sizes for it ("invalid pixel size"). The WenQuanYi PCF is rendered at
# its own 15 px separately; the two sizes must not be confused.
UNI_PCF_SIZE = 16


def make_uni_cell_fn(pcf_path):
    """Official unifont bitmap-PCF access (unifont-18.0.02.pcf, 16 px strike).

    Each codepoint is rendered alone with anchor='ls' at pen (PX, PY) on a
    scratch canvas; the glyph's design cell then occupies canvas columns
    [PX..PX+15] and rows [PY-ASCENT..PY+DESCENT] (ascent=14, descent=2 for
    this strike). The bitmaps match the official unifont grid exactly --
    verified against the PNG sheet for Latin/CJK/Hangul samples -- but without
    the sheet's annotation artifacts (e.g. the 6-dot marks some sheet
    renderings add under combining glyphs), so the PCF is the cleaner source.
    Ink polarity: white-on-black, same as the WenQuanYi renders.

    The font is NOT blank for missing glyphs, so markers must be filtered:
      * unassigned codepoints render as a black-filled box with white hex
        digits, inset by a 1px white margin on all four sides;
      * control characters render as a dotted frame.
    Detection strategy (hybrid, robust in both directions):
      * control/format/separator/surrogate categories and the filler set -> None;
      * if unicodedata knows the name -> real glyph, bitmap used as-is. This
        avoids false positives on genuinely box-like glyphs such as U+2B1B
        BLACK LARGE SQUARE, which is drawn exactly like an unassigned marker;
      * PUA codepoints are app-specific: unifont shows markers/blanks for them,
        so return None (the hand-drawn PNG dirs supply the real icons);
      * otherwise (unassigned in this Python's Unicode data) apply the marker
        pattern test; cells that fail it AND carry ink are glyphs assigned in
        newer Unicode versions than this Python build knows about (e.g.
        U+20C1/U+2B96 in unifont 18), kept as real bitmaps; blank ones are
        unassigned -> None.

    Results are memoized: the build queries each codepoint several times
    (source filter + placement rules) and PCF rendering is far costlier than
    a raw pixel read.

    Returns (cell, adv): cell(cp) -> 16x16 grid or None; adv(cp) -> the font's
    per-glyph advance width (unifont stores a clean 8 = half-width / 16 =
    full-width binary), used by the monospace normalization pass.
    """
    fnt = ImageFont.truetype(pcf_path, UNI_PCF_SIZE)
    ascent, _descent = fnt.getmetrics()     # (14, 2) for the 16 px strike
    CANVAS, PX, PY = 64, 24, 28            # pen origin; cell rows [PY-asc..]

    def _marker_box(g):
        """Unassigned-codepoint marker: 1px white margin on all four sides and
        the inner 14x14 area mostly ink (the hex digits are white pixels inside
        the black box). Real glyphs never have margins on ALL four sides."""
        if any(g[0]) or any(g[15]):
            return False
        for y in range(16):
            if g[y][0] or g[y][15]:
                return False
        inner = sum(sum(row[1:15]) for row in g[1:15])
        return inner > 0.6 * 196

    def _compute(cp):
        if cp > 0xFFFF:
            return None                      # BMP only (the M table stores u16)
        if cp in FILLER_CPS:
            return None
        ch = chr(cp)
        if unicodedata.category(ch) in ('Cc', 'Cf', 'Zl', 'Zp', 'Cs'):
            return None                      # never displayed; font shows a frame
        img = Image.new('L', (CANVAS, CANVAS), 0)
        ImageDraw.Draw(img).text((PX, PY), ch, font=fnt, fill=255, anchor='ls')
        px = img.load()
        y0 = PY - ascent                     # first canvas row of the design cell
        g = [[1 if px[PX + c, y0 + r] >= 128 else 0 for c in range(16)]
             for r in range(16)]
        try:
            unicodedata.name(ch)
            if not (0xE000 <= cp <= 0xF8FF):
                return g                     # assigned -> real glyph, as-is
        except ValueError:
            pass
        if 0xE000 <= cp <= 0xF8FF:
            return None                      # PUA: app-specific, PNG dirs cover it
        if _marker_box(g):
            return None                      # unassigned hex-box marker
        if not any(any(row) for row in g):
            return None                      # blank + no name = unassigned; keep ink only
        return g                             # newer-Unicode assignment: keep

    cache = {}

    def cell(cp):
        """16x16 list-of-lists (1 = ink) for a codepoint, or None when there is
        no usable glyph (out of range / control / filler / unassigned / PUA)."""
        if cp not in cache:
            cache[cp] = _compute(cp)
        return cache[cp]

    def adv(cp):
        """Font-designer advance width for a codepoint (8 = half-width,
        16 = full-width for unifont); falls back to half-width on error."""
        try:
            return fnt.getlength(chr(cp))
        except Exception:
            return 8.0
    return cell, adv


def ink_bbox(cell):
    """Ink bounding box (minx, miny, maxx, maxy) of a cell, or None if blank."""
    minx = miny = 99
    maxx = maxy = -1
    for y, row in enumerate(cell):
        for x, v in enumerate(row):
            if v:
                minx = min(minx, x); maxx = max(maxx, x)
                miny = min(miny, y); maxy = max(maxy, y)
    return None if maxx < 0 else (minx, miny, maxx, maxy)


SHEET_BYTES = 4096
# CFNT mandates a 1px transparent border between glyph cells: NintyFont's
# extractor uses startX = col*(cellWidth+1), startY = row*(cellHeight+1)
# (binarycitrusfont.cpp), and validators reject cols*(cellWidth+1) > sheetW.
# So strict tiling is impossible; the largest cell on a 32x256 sheet with
# the mandatory 1px separator is 15x15 (pitch 16x16 -> 2 cols x 16 rows =
# 32 slots). Separator column at x%16==15 and row at y%16==15 stay blank.
CELL_W, CELL_H = 15, 15
PITCH_X, PITCH_Y = CELL_W + 1, CELL_H + 1     # 16 x 16 -> 2 cols x 16 rows
COLS, ROWS = 2, 16
# Baseline row for PCF-rendered glyphs. Official-unifont Latin/Greek/Cyrillic
# ink bottoms sit on row 13 and the original wqy.bcfnt placed Han ink at rows
# ~0..13 / 1..13, so anchoring font glyphs' baseline here keeps mixed-script
# lines aligned and reproduces the original CJK placement.
BASE_ROW = 13
RENDER_BASELINE_Y = 40   # canvas y used for anchor='ls' (headroom above)
SLOTS_PER_SHEET = COLS * ROWS         # 32 glyphs/sheet (+2 over wqy's 30)
# Glyphs whose ink is 16 px tall/wide (8309 + 59 cps in the charset) bleed
# their extra pixel into the transparent separator column/row; extraction
# reads (cell+1)x(cell+1) so the bleed is captured and never touches a
# neighbour cell (neighbours start at the next pitch).


def align4(n):
    return (n + 3) & ~3


# Static CFNT header + N1 node template: the first 0x80 bytes of a known-good
# build. Only dynamic fields are patched at runtime (file size @0x0C, K/M
# offsets @0x28/@0x2C, TGLP size @0x38, FINF width @0x31, N1 sheet count and
# grid/cell metrics); every other byte is static across builds.
HDR_TEMPLATE = bytes.fromhex(
    '43464e54fffe140000000003dfb03200'
    '1600000046494e462000000001100000'
    '000e0e013c00000088303000af513100'
    '100f0a0054474c504c3030000f0f0a0f'
    '0010000003030b000200100020000001'
    '80000000000000000000000000000000'
    '00000000000000000000000000000000'
    '00000000000000000000000000000000'
)


# All default inputs resolve next to this script so the fontools/ directory is
# fully self-contained: `python fontools/rebuild_unifont.py` just works.
_HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--charset', default=os.path.join(_HERE, 'charset.txt'),
                    help='charset definition file: one inclusive hex range per '
                         'line (0xXXXX-0xYYYY or single 0xXXXX), # comments')
    ap.add_argument('--unifont-pcf', default=os.path.join(_HERE, 'unifont-18.0.02.pcf'),
                    help='official unifont bitmap PCF (fixed 16 px strike) -- main '
                         'glyph source for symbols/Latin/Greek/Cyrillic/Hangul')
    ap.add_argument('--pcf', default=os.path.join(_HERE, 'wenquanyi_11pt.pcf'),
                    help='WenQuanYi bitmap PCF font (rendered at size 15) for all '
                         'Han/Ext-A glyphs and for unifont-oversize symbol fixes')
    ap.add_argument('--manual-glyphs', default=os.path.join(_HERE, 'glyphs_manual'),
                    help='dir of hand-edited 16x16 PNG glyphs named 0xXXXX.png, '
                         'BLACK ink on WHITE background (highest priority)')
    ap.add_argument('--nintendo-dir', default=os.path.join(_HERE, 'nintendo_fonts', '15px'),
                    help='dir of hand-drawn PUA icon PNGs named 0xEXXX.png (16x16), '
                         'BLACK ink on WHITE background (same polarity as --manual-glyphs)')
    ap.add_argument('--export-dir', default=os.path.join(_HERE, 'glyphs_oversize'),
                    help='dir where raw unifont glyphs that do not fit the 15x15 '
                         'cell are exported as 0xXXXX.png for manual correction; '
                         'corrected glyphs go into --manual-glyphs to be merged')
    ap.add_argument('--add-range', default=None,
                    help='comma-separated hex ranges of EXTRA codepoints to add on '
                         'top of the charset file (e.g. 0x3400-0x4DBF); control/'
                         'format/separator categories are skipped automatically')
    ap.add_argument('--remove-range', default=None,
                    help='comma-separated hex codepoints/ranges to DROP from the '
                         'charset (e.g. 0x7F,0xAD)')
    ap.add_argument('--max-size', type=int, default=3350400,
                    help='hard cap on the uncompressed font size in bytes; per 3dbrew '
                         'wiki/System_Font the Shared_Font budget is ~0x332000-0x80 = '
                         '3350400; the build fails if exceeded')
    ap.add_argument('-o', '--output',
                    default=os.path.join(os.path.dirname(_HERE), 'romfs', 'unifont.bcfnt.gz'),
                    help='output .bcfnt.gz path (default: <repo>/romfs/unifont.bcfnt.gz)')
    args = ap.parse_args()

    # --- charset definition --------------------------------------------------
    base_cps = set()
    with open(args.charset, 'r', encoding='utf-8') as f:
        for lineno, line in enumerate(f, 1):
            line = line.split('#', 1)[0].strip()
            if not line:
                continue
            lo_s, _, hi_s = line.partition('-')
            try:
                lo = int(lo_s.strip(), 16)
                hi = int(hi_s.strip() or lo_s.strip(), 16)
            except ValueError:
                raise SystemExit('error: %s:%d bad range %r'
                                 % (args.charset, lineno, line))
            if lo > hi or hi > 0xFFFF:
                raise SystemExit('error: %s:%d invalid range %r (BMP only: the '
                                 'M table stores u16 codepoints)'
                                 % (args.charset, lineno, line))
            base_cps.update(range(lo, hi + 1))
    print('charset file: %d codepoints from %s' % (len(base_cps), args.charset))

    uni_cell, uni_adv = make_uni_cell_fn(args.unifont_pcf)

    # Legacy wqy K bearings for the blank space glyphs (U+0020/U+00A0/U+3000 --
    # the only codepoints that reach the blank fallback). Their bitmaps were
    # empty in wqy.bcfnt; keeping the historical bearing values makes the K
    # records identical to previous builds.
    SPACE_BEARINGS = {0x20: 4, 0xA0: 6, 0x3000: 13}

    # Optional charset modifiers on top of the charset file.
    added_cps = []
    if args.add_range:
        have = set(base_cps)
        for part in args.add_range.split(','):
            lo_s, _, hi_s = part.strip().partition('-')
            lo = int(lo_s, 16)
            hi = int(hi_s or lo_s, 16)
            if lo > hi or hi > 0xFFFF:
                raise SystemExit('bad --add-range part %r' % part)
            for cp in range(lo, hi + 1):
                if cp in have:
                    continue
                # Control / format / separator characters are never displayed;
                # keep them out of the charset entirely (same policy as the
                # force-blanked U+007F / U+00AD / U+3164).
                if unicodedata.category(chr(cp)) in ('Cc', 'Cf', 'Zl', 'Zp'):
                    continue
                c = uni_cell(cp)
                bb = ink_bbox(c) if c else None
                if bb is not None:
                    added_cps.append(cp)
                    have.add(cp)
        print('adding %d new codepoints from --add-range' % len(added_cps))

    # Optional charset removal: codepoints dropped from the M table entirely.
    removed_set = set()
    if args.remove_range:
        for part in args.remove_range.split(','):
            lo_s, _, hi_s = part.strip().partition('-')
            lo = int(lo_s, 16)
            hi = int(hi_s or lo_s, 16)
            if lo > hi or hi > 0xFFFF:
                raise SystemExit('bad --remove-range part %r' % part)
            removed_set.update(range(lo, hi + 1))
        print('removing %d codepoints from the charset' % len(removed_set))

    cps = sorted((base_cps | set(added_cps)) - removed_set)

    # Drop codepoints that have no glyph source at all -- control/format
    # characters, unassigned slots and filler glyphs render as blank anyway,
    # so keeping them out of the M table saves sheet space (user policy).
    def has_glyph_source(cp):
        for d in (args.manual_glyphs, args.nintendo_dir):
            if d and os.path.exists(os.path.join(d, '0x%04X.png' % cp)):
                return True
        return uni_cell(cp) is not None

    dropped_cps = [cp for cp in cps if not has_glyph_source(cp)]
    if dropped_cps:
        cps = [cp for cp in cps if has_glyph_source(cp)]
        print('dropped %d sourceless codepoints (control/unassigned/filler): '
              '%s' % (len(dropped_cps),
                      ['U+%04X' % c for c in dropped_cps[:12]]))

    N = len(cps)
    nidx = {cp: i for i, cp in enumerate(cps)}          # glyph index = sorted position
    sheets_new = math.ceil(N / SLOTS_PER_SHEET)
    print('charset %d cps -> %d sheets (%d slots/sheet)' % (N, sheets_new, SLOTS_PER_SHEET))

    def _ink_bbox(img, thresh):
        """Ink bounding box of an image (used by font_glyph)."""
        px = img.load()
        w_, h_ = img.size
        minx = miny = 1 << 30
        maxx = maxy = -1
        for y in range(h_):
            for x in range(w_):
                if px[x, y] >= thresh:
                    if x < minx: minx = x
                    if x > maxx: maxx = x
                    if y < miny: miny = y
                    if y > maxy: maxy = y
        return (minx, miny, maxx, maxy)

    # --- new glyph sources: hand-edited PNGs and baseline-aligned font renders ---
    pcf_font = ImageFont.truetype(args.pcf, 15) if args.pcf else None

    def png_glyph(cp):
        """Load a 16x16 B/W PNG glyph (manual dir first, then nintendo dir).
        BOTH dirs use the same polarity -- BLACK ink on WHITE background
        (dark = ink); the nintendo icons were one-time-inverted to match, so
        new hand-drawn glyphs follow one standard everywhere. Returns
        (grid16, k_width): k_width = rightmost ink column + 1. None if no
        file/blank."""
        for d in (args.manual_glyphs, args.nintendo_dir):
            if not d:
                continue
            p = os.path.join(d, '0x%04X.png' % cp)
            if not os.path.exists(p):
                continue
            im = Image.open(p).convert('L')
            if im.size != (16, 16):
                print('warn: %s is %dx%d, expected 16x16 -- skipped'
                      % (p, im.width, im.height))
                return None
            px = im.load()
            grid = [[1 if px[x, y] < 128 else 0 for x in range(16)]
                    for y in range(16)]
            bb = ink_bbox(grid)
            if bb is None:
                print('warn: %s is blank -- skipped' % p)
                return None
            if bb[2] > CELL_W - 1 or bb[3] > CELL_H - 1:
                print('warn: %s ink reaches col/row %d (separator bleed)'
                      % (os.path.basename(p), max(bb[2], bb[3])))
            return (grid, bb[2] + 1)
        return None

    def font_glyph(fnt, cp):
        """Render a glyph with anchor='ls' -- pen-based placement preserves the
        left-side bearing -- and copy its natural em window into the cell at
        the natural position (NO ink cropping, so monospace side bearings of
        fullwidth glyphs like 日/（ survive). Window: canvas cols [32..46] ->
        cell cols [0..14]; canvas rows [RENDER_BASELINE_Y-BASE_ROW .. +CELL_H-1]
        -> cell rows [0..14], i.e. baseline y=40 lands on cell row 13.
        Returns (grid CELL_W-wide, k_width = rightmost ink col + 1, warn) or
        None when blank."""
        img = Image.new('L', (64, 64), 0)
        ImageDraw.Draw(img).text((32, RENDER_BASELINE_Y), chr(cp),
                                 font=fnt, fill=255, anchor='ls')
        minx, miny, maxx, maxy = _ink_bbox(img, 128)
        if maxx < 0:
            return None
        px = img.load()
        wy0 = RENDER_BASELINE_Y - BASE_ROW          # first canvas row of window
        grid = [[1 if px[32 + c, wy0 + r] >= 128 else 0 for c in range(CELL_W)]
                for r in range(CELL_H)]
        warn = []
        if minx < 32 or maxx > 46:
            warn.append('ink col outside em window')
        if miny < wy0 or maxy > wy0 + CELL_H - 1:
            warn.append('ink row outside cell')
        cols_ink = [c for c in range(CELL_W)
                    if any(grid[r][c] for r in range(CELL_H))]
        k_width = (cols_ink[-1] + 1) if cols_ink else CELL_W
        return (grid, k_width, warn)

    def place_grid(idx, grid, ink_w):
        for r in range(len(grid)):
            row = grid[r]
            for c in range(ink_w):
                put(idx, r, c, 0xF if (c < len(row) and row[c]) else 0x0)

    def place_full_grid(idx, grid):
        """Write a 16x16 grid verbatim (all rows/cols) -- for PNG glyphs whose
        hand-tuned positioning inside the cell must be preserved exactly."""
        for r in range(16):
            row = grid[r]
            for c in range(16):
                put(idx, r, c, 0xF if row[c] else 0x0)

    new_sheets = bytearray(sheets_new * SHEET_BYTES)

    def put(idx, r, c, v):
        # Glyph ink starts at cell coordinate (1,1) inside each pitch block:
        # libctru's fontCalcGlyphPos samples from (col*(cellW+1)+1, row*(cellH+1)+1),
        # so the pixel at block offset +0/+0 is an unsampled margin and ink must
        # begin at +1. Writes to cell row/col 15 are skipped: they would land in
        # the NEXT block's margin (or past the sheet edge) -- bleed pixels there
        # are truncated on device, acceptable for descender tails.
        if r >= CELL_H or c >= CELL_W:
            return
        sheet_n, slot = divmod(idx, SLOTS_PER_SHEET)
        x0, y0 = (slot % COLS) * PITCH_X + 1, (slot // COLS) * PITCH_Y + 1
        m = pix_m(x0 + c, y0 + r)
        p = sheet_n * SHEET_BYTES + (m >> 1)
        b = new_sheets[p]
        new_sheets[p] = ((b & 0x0F) | (v << 4)) if (m & 1) else ((b & 0xF0) | v)

    # Oversized UnifontEX cells are exported as raw reference PNGs (ink=black
    # on white) so the user can hand-correct them; corrected glyphs go into the
    # --manual-glyphs dir to be merged with rule-1 priority. Existing files are
    # never overwritten.
    exported_cps = []

    def export_oversize_png(cp, cell):
        if not args.export_dir:
            return
        p = os.path.join(args.export_dir, '0x%04X.png' % cp)
        if os.path.exists(p):
            return
        os.makedirs(args.export_dir, exist_ok=True)
        im = Image.new('L', (16, 16), 255)
        px = im.load()
        for y in range(16):
            row = cell[y]
            for x in range(16):
                if row[x]:
                    px[x, y] = 0
        im.save(p)
        exported_cps.append(cp)

    k_body = bytearray(struct.pack('<HHI', 0, N - 1, 0))
    n_uni_half = n_uni_win = n_uni_slide = n_fallback = 0
    n_png_manual = n_png_nintendo = n_pcf_han = n_pcf_sym = 0
    fallback_cps = []
    warn_oo = []       # font glyphs whose ink fell outside the cell (clipped)
    warn_colclip = []      # unifont glyphs with ink at col 15 (truncated)
    warn_fullheight = []   # descender-shifted glyphs that also had row-0 ink
    skip_pcf_sym = []      # symbol-fix candidates whose PCF render left the window
    for cp in cps:
        idx = nidx[cp]
        done = False

        # 1) hand-edited / hand-drawn PNG glyphs (manual dir first, then PUA dir).
        #    Manual corrections are normally stored AS-IS at their drawn position
        #    (halfwidth files were one-time-shifted to the left-aligned [0..7]
        #    convention). The legacy centered-box branch below still box-maps any
        #    unshifted file whose ink fits cols [4..11] (EAW not W/F) to cell
        #    cols [0..7], so old hand-edits keep working. Nintendo PUA icons are
        #    always stored exactly as drawn (hand-tuned).
        if args.manual_glyphs or args.nintendo_dir:
            g = png_glyph(cp)
            if g is not None:
                grid, k_width = g
                bb1 = ink_bbox(grid)
                eaw_m = unicodedata.east_asian_width(chr(cp)) if cp > 0x7F else 'Na'
                if bb1[0] >= 4 and bb1[2] <= 11 \
                        and eaw_m not in ('W', 'F'):
                    for r in range(CELL_H):
                        row = grid[r]
                        for c in range(8):
                            put(idx, r, c, 0xF if row[4 + c] else 0x0)
                    k_body += bytes([0, 8, 9])
                else:
                    place_full_grid(idx, grid)
                    k_body += bytes([0, k_width, PITCH_X])
                if args.manual_glyphs and os.path.exists(
                        os.path.join(args.manual_glyphs, '0x%04X.png' % cp)):
                    n_png_manual += 1
                else:
                    n_png_nintendo += 1
                done = True

        # 2) all Han -> WQY PCF bitmap font (natural-position em window).
        #    Covers CJK Ext-A (U+3400-4DBF, ~99% present in the PCF) plus the
        #    main U+4E00-9FFF block; whether they enter the charset is decided
        #    by --add-range.
        if not done and pcf_font is not None \
                and (0x3400 <= cp <= 0x4DBF or 0x4E00 <= cp <= 0x9FFF):
            r = font_glyph(pcf_font, cp)
            if r is not None:
                grid, k_width, warn = r
                place_grid(idx, grid, CELL_W)
                k_body += bytes([0, k_width, k_width + 1])
                n_pcf_han += 1
                if warn:
                    warn_oo.append((cp, warn))
                done = True

        # 3) unifont-oversize FULLWIDTH symbols that WQY PCF covers within the
        #    cell -> fix. Halfwidth/ambiguous glyphs (box drawing, block elements,
        #    quadrant shades, ...) must NOT be replaced by fullwidth WQY versions:
        #    they keep their unifont bitmap (best effort) and are exported as PNGs
        #    for manual correction instead.
        if not done and pcf_font is not None:
            eaw5 = unicodedata.east_asian_width(chr(cp)) if cp > 0x7F else 'Na'
            cell0 = uni_cell(cp)
            bb0 = ink_bbox(cell0) if cell0 else None
            if (eaw5 in ('W', 'F') and bb0 is not None
                    and (bb0[2] - bb0[0] + 1 > CELL_W
                         or bb0[3] - bb0[1] + 1 > CELL_H)):
                r = font_glyph(pcf_font, cp)
                if r is not None:
                    grid, k_width, warn = r
                    if not warn:            # PCF version fits the cell cleanly
                        place_grid(idx, grid, CELL_W)
                        k_body += bytes([0, k_width, k_width + 1])
                        n_pcf_sym += 1
                        done = True
                    else:
                        skip_pcf_sym.append((cp, warn))

        # 4) official-unifont PCF glyph -- monospace placement (no crop):
        #    classification policy: East Asian Width W/F -> fullwidth; otherwise
        #    the font's ink distribution decides (official unifont draws
        #    halfwidth glyphs left-aligned in cols [0..7], so ink beyond col 7
        #    means fullwidth, e.g. circled numbers U+2460+ with EAW=A).
        #      * Hangul syllables: fixed designed window [1..15]x[1..15] copied
        #        verbatim (never crop to the ink bbox -- that would eat unifont's
        #        1px top/left margin and jitter glyphs against each other);
        #      * halfwidth: source cols [0..7] copied verbatim to cell cols [0..7];
        #      * fullwidth: source [0..14]x[0..14] window; descenders (ink at row
        #        15) shift the row window down by one ([1..15]); ink at col 15 with
        #        a non-zero left bearing slides the column window to [1..15].
        # 5) blank unifont glyph -> blank glyph (only spaces reach this rule)
        if not done:
            cell = uni_cell(cp)
            bb = ink_bbox(cell) if cell else None
            if bb is not None:
                hangul_syl = 0xAC00 <= cp <= 0xD7A3
                eaw6 = unicodedata.east_asian_width(chr(cp)) if cp > 0x7F else 'Na'
                # Ink that cannot fit the 15x15 cell is exported as a raw PNG
                # for manual correction (see export_oversize_png).
                if (bb[2] - bb[0] + 1 > CELL_W or bb[3] - bb[1] + 1 > CELL_H):
                    export_oversize_png(cp, cell)
                if hangul_syl:
                    # Fixed [1..15]x[1..15] design window -> cell [0..14].
                    for cr in range(CELL_H):
                        row = cell[cr + 1]
                        for c in range(CELL_W):
                            put(idx, cr, c, 0xF if row[c + 1] else 0x0)
                    k_body += bytes([0, min(bb[2], CELL_W), bb[2]])
                    n_uni_win += 1
                elif eaw6 in ('W', 'F') or bb[2] > 7:
                    # fullwidth window with descender/slide adjustments
                    r_off = 1 if bb[3] == 15 else 0     # descender row shift
                    if r_off and bb[1] == 0:
                        warn_fullheight.append(cp)      # row-0 ink lost to shift
                    # If ink reaches col 15 but starts at col >= 1, slide the
                    # window one column left so nothing is truncated (a clipped
                    # circle like 〇 would be far more visible than a 1px shift).
                    c_off = 1 if (bb[2] == 15 and bb[0] >= 1) else 0
                    if bb[2] == 15 and not c_off:
                        warn_colclip.append((cp, True))     # col-15 ink cut
                    elif c_off:
                        n_uni_slide += 1
                    for cr in range(CELL_H):
                        sr = r_off + cr
                        if sr > 15:
                            break
                        row = cell[sr]
                        for c in range(CELL_W):
                            put(idx, cr, c, 0xF if row[c + c_off] else 0x0)
                    k_body += bytes([0, min(bb[2] + 1 - c_off, CELL_W),
                                     bb[2] + 1])
                    n_uni_win += 1
                else:
                    # halfwidth: sheet is already left-aligned -- copy cols [0..7]
                    r_off = 1 if bb[3] == 15 else 0     # descender row shift
                    if r_off and bb[1] == 0:
                        warn_fullheight.append(cp)
                    for cr in range(CELL_H):
                        sr = r_off + cr
                        if sr > 15:
                            break
                        row = cell[sr]
                        for c in range(8):
                            put(idx, cr, c, 0xF if row[c] else 0x0)
                    k_body += bytes([0, bb[2] + 1, 9])
                    n_uni_half += 1
                done = True
            else:
                # Blank in unifont and no other source: emit a blank glyph.
                # Only the space characters reach this rule; their legacy wqy
                # bearings are kept for K-record fidelity (bitmap was empty).
                k_body += bytes([SPACE_BEARINGS.get(cp, 0), 0, 1])
                n_fallback += 1
                fallback_cps.append(cp)

    # --- monospace advance normalization (unifont.bcfnt only) ---
    # half-width -> advance 8, full-width -> advance 16 so text aligns in
    # monospaced columns. The classification reads the unifont font's OWN
    # per-glyph advance width (a clean 8/16 binary -- authoritative designer
    # intent, no ink guessing), with two safety nets: ink wider than 8 columns
    # forces full-width (overlap protection), and the PUA icon set is uniformly
    # full-width.
    HALF_ADV, FULL_ADV = 8, 16
    n_half_adv = n_full_adv = 0
    for i, cp in enumerate(cps):
        off = 8 + i * 3                  # k_body: 8-byte header, then 3 bytes per glyph index
        ink_w = k_body[off + 1]
        if 0xE000 <= cp <= 0xE1FF:
            adv = FULL_ADV              # hand-drawn icon set (currently
                                        # E000-E152): uniform full-width
        else:
            adv = FULL_ADV if (uni_adv(cp) > HALF_ADV or ink_w > HALF_ADV) else HALF_ADV
        k_body[off + 2] = adv
        n_half_adv += (adv == HALF_ADV)
        n_full_adv += (adv == FULL_ADV)
    print('monospace advance: half(8)=%d full(16)=%d' % (n_half_adv, n_full_adv))

    print('sources: manual-png=%d nintendo-png=%d pcf-han=%d '
          'pcf-symbol-fix=%d unifont-half=%d unifont-win=%d (slid=%d) '
          'blank-fallback=%d'
          % (n_png_manual, n_png_nintendo, n_pcf_han, n_pcf_sym,
             n_uni_half, n_uni_win, n_uni_slide, n_fallback))
    if exported_cps:
        print('oversize PNGs exported: %d -> %s/ (correct them into the '
              '--manual-glyphs dir to merge)' % (len(exported_cps), args.export_dir))
    if warn_colclip:
        print('warn: %d unifont glyphs have ink at col 15 (truncated by the '
              '[0..14] window): %s'
              % (len(warn_colclip),
                 ['U+%04X' % cp for cp, _ in warn_colclip]))
    if warn_fullheight:
        print('warn: %d descender-shifted glyphs also had row-0 ink (lost), '
              'e.g. %s'
              % (len(warn_fullheight), ['U+%04X' % c for c in warn_fullheight[:8]]))
    if warn_oo:
        print('warn: %d font glyphs had ink outside the cell (clipped), e.g. %s'
              % (len(warn_oo), ['U+%04X' % c for c, _ in warn_oo[:8]]))
    if skip_pcf_sym:
        print('symbol-fix skips (PCF ink outside window): %s'
              % [('U+%04X' % cp, w) for cp, w in skip_pcf_sym])
    if fallback_cps:
        print('blank fallback (no unifont glyph): %s'
              % ['U+%04X' % c for c in fallback_cps])

    # --- M table generated from scratch --------------------------------------
    # The sparse Han/Hangul window becomes ONE type-1 lookup node (0xFFFF for
    # unmapped slots); every other maximal contiguous run of the charset becomes
    # a type-0 node. Records are emitted sorted by start codepoint and never
    # overlap, so first-match-wins lookup is unambiguous.
    SPARSE_LO, SPARSE_HI = 0x3400, 0xD7A3   # CJK Ext-A + Han + Hangul syllables
    new_recs = []
    sparse_cps = [cp for cp in cps if SPARSE_LO <= cp <= SPARSE_HI]
    if sparse_cps:
        lo, hi = sparse_cps[0], sparse_cps[-1]
        mapped = set(sparse_cps)
        vals = [nidx[cp] if cp in mapped else 0xFFFF for cp in range(lo, hi + 1)]
        new_recs.append((lo, hi, 1, ('t1', vals)))
    run_start = prev = None
    for cp in cps:
        if SPARSE_LO <= cp <= SPARSE_HI:
            continue
        if prev is not None and cp == prev + 1:
            prev = cp
            continue
        if run_start is not None:
            new_recs.append((run_start, prev, 0, ('t0', nidx[run_start])))
        run_start = prev = cp
    if run_start is not None:
        new_recs.append((run_start, prev, 0, ('t0', nidx[run_start])))
    new_recs.sort(key=lambda r: r[0])

    sizes = []
    for start, end, typ, payload in new_recs:
        kind, data = payload
        plen = 2 if kind == 't0' else (2 * len(data) if kind == 't1' else 2 + 4 * len(data))
        sizes.append(align4(12 + plen))
    rec_starts = []
    cur = 0
    for i, sz in enumerate(sizes):
        rec_starts.append(cur + (8 if i > 0 else 0))
        cur += sz + (8 if i > 0 else 0)

    m_block = bytearray()
    for i, (start, end, typ, payload) in enumerate(new_recs):
        kind, data = payload
        if i > 0:
            m_block += b'CMAP' + struct.pack('<I', 8 + sizes[i])
        nxt_rel = rec_starts[i + 1] if i + 1 < len(new_recs) else 0
        body = bytearray(struct.pack('<HHII', start, end, typ, nxt_rel))
        if kind == 't0':
            body += struct.pack('<H', data) + b'\x00\x00'
        elif kind == 't1':
            for v in data:
                body += struct.pack('<H', v)
        else:
            body += struct.pack('<H', len(data))
            for cp_, g in data:
                body += struct.pack('<HH', cp_, g)
        while len(body) < sizes[i]:
            body += b'\x00'
        m_block += body

    # --- assemble (header/N1 from the embedded static template) ---
    hdr = bytearray(HDR_TEMPLATE[:0x3C])
    n1_node = bytearray(HDR_TEMPLATE[0x3C:0x80])
    struct.pack_into('<H', n1_node, 0x08, sheets_new)     # sheet count
    struct.pack_into('<H', n1_node, 0x0C, COLS)           # cellsPerRow
    struct.pack_into('<H', n1_node, 0x0E, ROWS)           # cellsPerColumn
    n1_node[0] = CELL_W                                 # TGLP cellWidth (was 14)
    n1_node[1] = CELL_H                                 # TGLP cellHeight
    n1_node[2] = 10                                     # TGLP baselinePos (legacy, kept)
    n1_node[3] = CELL_W                                 # TGLP maxCharWidth
    k_off = 0x80 + sheets_new * SHEET_BYTES + 8
    m_off = k_off + len(k_body) + 8

    pos = 0; i = 0
    while pos < len(m_block):
        if i > 0:
            pos += 8
        nxt_rel = struct.unpack_from('<I', m_block, pos + 8)[0]
        if nxt_rel != 0:
            struct.pack_into('<I', m_block, pos + 8, m_off + rec_starts[i + 1])
        pos += sizes[i]; i += 1

    # header metric tuple at 0x30..0x32: {height/linefeed, width, ascent/baseline}.
    # NintyFont reads Width from here (not N1) and Fontendo validates
    # cols*width against the sheet width -> must match the strict tiling.
    hdr[0x31] = CELL_W                                 # FINF Width field
    out = bytearray(hdr)
    out += n1_node
    assert len(out) == 0x80
    struct.pack_into('<I', out, 0x38, (0x80 - 0x34) + sheets_new * SHEET_BYTES)  # TGLP
    out += new_sheets
    out += b'CWDH' + struct.pack('<I', 8 + len(k_body))
    out += k_body
    out += b'CMAP' + struct.pack('<I', 8 + sizes[0])
    out += m_block
    struct.pack_into('<I', out, 0x0C, len(out))
    struct.pack_into('<I', out, 0x28, k_off)
    struct.pack_into('<I', out, 0x2C, m_off)

    if len(out) > args.max_size:
        raise SystemExit('error: uncompressed font is %d bytes, exceeds --max-size '
                         '%d; reduce --add-range' % (len(out), args.max_size))

    # --- audits ---
    cp2idx_new = parse_m_table(out, m_off)
    assert cp2idx_new == {cp: nidx[cp] for cp in cps}, 'M mapping mismatch'
    items = sorted(cp2idx_new.items())
    assert all(items[i][1] < items[i + 1][1] for i in range(len(items) - 1)), 'not sorted'
    cwdh = out.find(b'CWDH')
    p = cwdh + struct.unpack_from('<I', out, cwdh + 4)[0]
    assert out[p:p + 4] == b'CMAP', 'CWDH walk broken'
    while True:
        u32 = struct.unpack_from('<I', out, p + 4)[0]
        if p + u32 >= len(out):
            break
        p += u32
        assert out[p:p + 4] == b'CMAP', 'CMAP chain broken'
    # blank-fallback glyphs must really be blank (there is no source font anymore)
    def get_cell(buf_, idx):
        sheet_n, slot = divmod(idx, SLOTS_PER_SHEET)
        # same shifted origin as put(): cell coord (r,c) lives at pixel (+1+r,+1+c)
        x0, y0 = (slot % COLS) * PITCH_X + 1, (slot // COLS) * PITCH_Y + 1
        b0 = 0x80 + sheet_n * SHEET_BYTES
        rows = []
        for r in range(CELL_H):
            row = []
            for c in range(CELL_W):
                m = pix_m(x0 + c, y0 + r)
                bb = buf_[b0 + (m >> 1)]
                row.append(((bb >> 4) & 0xF) if (m & 1) else (bb & 0xF))
            rows.append(row)
        return rows
    for cp in fallback_cps:
        rows = get_cell(out, nidx[cp])
        assert not any(any(row) for row in rows), \
            'blank-fallback U+%04X is not blank' % cp
    print('audits ok; font is %d bytes (sheets %d)' % (len(out), sheets_new))

    data = gzip.compress(bytes(out), compresslevel=9, mtime=0)
    with open(args.output, 'wb') as f:
        f.write(data)
    print('wrote %s (%d bytes gz)' % (args.output, len(data)))


if __name__ == '__main__':
    main()