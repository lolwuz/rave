"""The drums of a learned song: where its kicks, snares and hi-hats are.

Learning stores the spectrum 100 times a second. The live detector that runs while a song plays has to
decide on the spot, with no look ahead, and it fires on a bass note or a guitar chord as easily as on a
drum. Here the whole song is known, so a hit is taken from the shape of what came up in the spectrum
at that instant, measured against the rest of the song:

    hi-hat  only the very top comes up (5.6 kHz and higher)
    kick    the bottom comes up (30 - 110 Hz) more than the rest
    snare   the band above the kick (110 - 320 Hz), the middle and the top come up more (a clap, and
            a snare or clap that lands on a kick, count as a snare: it is what is heard there)

Kick and snare are told apart per song: every song has its own drum sounds, so its hits are split in
the two groups that differ most in shape, and the one with more bottom is the kick. One hit alone is a
noisy thing to go by (a guitar chord or a bass note on top of it changes its shape), but a drummer
plays a pattern: the same place in the bar is the same drum most of the time. So a hit is judged
together with the other hits at its place in the bar, in the same kind of part of the song, and how
often that place is hit at all says how regular a hit is (a weak hit on a place that is hit in most
bars is a drum; a weak hit somewhere else is more likely something else). Where the shape leaves it
open, the place decides the way it does in most music in four: the snare on beats 2 and 4, the kick
on 1 and 3.

The pad game combines these peaks with the recorded drum events when available.
"""
from __future__ import annotations

import numpy as np

from .analysis import HOP_RATE

KICK, SNARE, HAT, CRASH = 0, 1, 2, 3
ONE_DRUM = 0.3              # a part of the song whose hits differ this little in shape has one drum sound
LOW, BODY, MID, UP, AIR = slice(0, 5), slice(5, 9), slice(9, 17), slice(17, 21), slice(20, 24)


def _peaks(x: np.ndarray, reach: int, floor: float) -> np.ndarray:
    """Hops where x is the highest within `reach` hops either side, above `floor` and above what is
    around it (the middle value of the second around it, and a share of the loudest there)."""
    n = len(x)
    if n < 2 * reach + 3:
        return np.zeros(0, int)
    top = x.copy()
    for o in range(1, reach + 1):
        top[o:] = np.maximum(top[o:], x[:-o])
        top[:-o] = np.maximum(top[:-o], x[o:])
    k = HOP_RATE                                          # a second around it, in steps of 10 hops
    pad = np.pad(x, (k // 2, k // 2), mode="edge")
    idx = np.arange(0, n, 10)
    win = np.lib.stride_tricks.sliding_window_view(pad, k)[idx]
    med = np.repeat(np.median(win, axis=1), 10)[:n]
    loud = np.repeat(np.percentile(win, 97, axis=1), 10)[:n]
    ok = (x >= top) & (x > floor) & (x > med + 0.3 * (loud - med)) & (x > 2.0 * med)
    out = np.flatnonzero(ok)
    return out[np.concatenate([[True], np.diff(out) > reach])] if len(out) else out


def _scale(x: np.ndarray, at: np.ndarray) -> float:
    """What a strong hit of this kind measures in this song."""
    return max(1e-4, float(np.percentile(x[at], 85))) if len(at) else 1.0


def _split(shape: np.ndarray, weight: np.ndarray):
    """Two groups among shapes (weighted 2-means, started from the two ends of the bottom-against-rest
    axis so the same song always gives the same groups). Returns (the two centres: more bottom first,
    how far they are apart against the spread around them)."""
    axis = shape[:, 0] - shape[:, 1:].mean(axis=1)                      # the bottom against body, middle and top
    lo, hi = np.percentile(axis, [20, 80])
    cen = np.stack([shape[axis >= hi].mean(axis=0), shape[axis <= lo].mean(axis=0)])
    lab = np.zeros(len(shape), int)
    for it in range(16):
        new = ((shape[:, None, :] - cen[None, :, :]) ** 2).sum(axis=2).argmin(axis=1)
        if it and (new == lab).all():
            break
        lab = new
        for k in (0, 1):
            if weight[lab == k].sum() > 0:
                cen[k] = np.average(shape[lab == k], axis=0, weights=weight[lab == k])
    spread = float(np.sqrt(np.average(((shape - cen[lab]) ** 2).sum(axis=1), weights=weight))) + 1e-6
    if cen[0][0] - cen[0][1:].mean() < cen[1][0] - cen[1][1:].mean():
        cen = cen[::-1]
    return cen, float(np.sqrt(((cen[0] - cen[1]) ** 2).sum())) / spread


def bar_places(song, t: np.ndarray):
    """Return bar, sixteenth, section group, group size for each hit, and seconds per bar."""
    t = np.asarray(t, np.float64)
    beats = np.unique(np.asarray(song.beats, np.float64))
    db = np.unique(np.asarray(song.downbeats, np.float64))
    meter = max(1, int(song.meta.get("beats_per_bar") or 4))
    beat = float(np.median(np.diff(beats))) if len(beats) > 1 else 60 / max(30., song.meta.get("bpm") or 120.)
    if not len(beats):
        beats = db[:1] if len(db) else np.array([song.pos0])
    if len(db) < 2:
        first = int(np.argmin(abs(beats - db[0]))) % meter if len(db) else 0
        db = beats[first::meter]
    # Pickups and untracked endings need their own density budgets too. Use
    # the local tempo at each end, without changing the times of the hits.
    before = db[1] - db[0] if len(db) > 1 else meter * beat
    after = db[-1] - db[-2] if len(db) > 1 else meter * beat
    lead = int(max(0., db[0] - song.pos0) / before) + 1
    tail = int(max(0., song.end - db[-1]) / after) + 2
    db = np.concatenate([db[0] - before * np.arange(lead, 0, -1), db,
                         db[-1] + after * np.arange(1, tail + 1)])

    def quarter(x):                                                      # quarter beats from the first beat on
        x = np.asarray(x, np.float64)
        inside = np.interp(x, beats, np.arange(len(beats)))
        return np.where(x < beats[0], (x - beats[0]) / beat, np.where(x > beats[-1], len(beats) - 1 + (x - beats[-1]) / beat, inside)) * 4.0
    q = np.round(quarter(t)).astype(int)
    q0 = np.round(quarter(db)).astype(int)
    bar = np.clip(np.searchsorted(q0, q, side="right") - 1, 0, len(db) - 2)
    place = np.clip(q - q0[bar], 0, 31)
    parts = ([(a, g) for a, _b, g, _s in getattr(song, "movements", ())]
             or [(a, r) for a, _b, r in song.sections] or [(0.0, 0)])
    names = {g: i for i, g in enumerate(dict.fromkeys(g for _a, g in parts))}
    starts = np.array([a for a, _g in parts])
    bgroup = np.array([names[parts[p][1]] for p in np.clip(np.searchsorted(starts, db + 0.05, side="right") - 1, 0, len(parts) - 1)])
    used = np.zeros(len(db), bool)
    used[bar] = True
    nbars = np.bincount(bgroup[used], minlength=len(names))
    return bar, place, bgroup[bar], np.maximum(1, nbars[bgroup[bar]]), np.diff(db)


def drum_hits(song):
    """Every drum hit of the song, in time order: (time in seconds, kind, strength, regular, bright).
    strength: 1.0 is a strong hit of its kind in this song; regular: the share of the bars of this kind
    of part of the song that have a strong hit at the same place in the bar (0..1); bright: how much the
    very top came up with it (a hi-hat or a cymbal struck together with the drum), 1.0 is a lot."""
    lvl = (song.bands.astype(np.float32) / 255.0) ** (1.0 / 1.6)         # back to a dB scale (0..1 is 30 dB)
    n = len(lvl)
    none = (np.zeros(0), np.zeros(0, int), np.zeros(0), np.zeros(0), np.zeros(0))
    if n < 11:
        return none
    d = np.zeros_like(lvl)
    d[2:] = np.clip(lvl[2:] - lvl[:-2], 0.0, None)                       # what came up in 20 ms
    low, body, mid, up, air = (d[:, s].mean(axis=1) for s in (LOW, BODY, MID, UP, AIR))
    sub = d[:, 1:4].mean(axis=1)                                         # the kick's own bands

    def fine(at, x):                                                     # the top of the rise, between two hops
        a, b, c = x[at - 1], x[at], x[at + 1]
        den = a - 2 * b + c
        return at + np.clip(np.where(den < -1e-9, 0.5 * (a - c) / np.minimum(den, -1e-9), 0.0), -0.5, 0.5)
    # a drum: the spectrum comes up from the bottom to the top at once (every region counts the same,
    # so a kick shows as well as a snare)
    main = (low + body + mid + up) / 4.0
    at = _peaks(main, 4, 0.02)
    at = at[(at > 0) & (at < n - 1)]
    # The upper and air bands overlap. Let an isolated high-frequency
    # attack reach the hat detector instead of claiming it as a snare.
    at = at[air[at] <= 2 * np.maximum.reduce([low[at], body[at], mid[at]])]
    taken = np.zeros(n, bool)
    for i in at:
        taken[max(0, i - 4): i + 5] = True
    hat_at = _peaks(air, 3, 0.03)                                        # hi-hat: the very top alone
    hat_at = hat_at[(hat_at > 0) & (hat_at < n - 1)]
    hat_at = hat_at[~taken[hat_at] & (air[hat_at] > 1.5 * mid[hat_at])]
    if len(at) + len(hat_at) == 0:
        return none
    hop = np.concatenate([fine(at, main), fine(hat_at, air)])
    strength = np.concatenate([main[at] / _scale(main, at), air[hat_at] / _scale(air, hat_at)])
    kind = np.concatenate([np.zeros(len(at), int), np.full(len(hat_at), HAT)])
    top = np.maximum(air[at - 1], np.maximum(air[at], air[at + 1]))
    bright = np.concatenate([top / _scale(top, np.arange(len(at))), air[hat_at] / _scale(air, hat_at)])
    # A two-hop difference measures the rise one hop after its midpoint.
    hop -= 1.
    peaks = np.r_[at, hat_at]
    if hasattr(song, "vol") and hasattr(song, "flags"):
        # Analyzer waits for four loud hops to reopen the silence gate.
        # A flagged drum on that first frame has already started decaying.
        opening = ((song.vol[peaks-1] == 0) & (song.vol[peaks] > 0)
                   & ((song.flags[peaks] & 14) != 0))
        hop[opening] = peaks[opening] - 3
    else:
        opening = np.zeros(len(hop), bool)
    t = song.pos0 + np.maximum(0., hop) / HOP_RATE
    bar, place, group, nbars, _ = bar_places(song, t)
    cell = group * 32 + place                                            # a place in the bar, in one kind of part
    is_hat = kind == HAT
    regular = np.zeros(len(t))
    for sel in (~is_hat, is_hat):
        strong = sel & (strength >= 0.5)
        seen = np.unique(np.stack([cell[strong], bar[strong]]), axis=1)[0] if strong.any() else np.zeros(0, int)
        count = np.bincount(seen, minlength=int(cell.max()) + 1) if len(seen) else np.zeros(int(cell.max()) + 1)
        regular[sel] = count[cell[sel]] / (nbars[sel] + 1.0)
    # kick or snare: the hit's own shape together with the shape its place in the bar has on average
    m = len(at)
    if 0 < m < 16:
        # Too little material to learn two clusters. Keep distinct drums
        # in a short fill, even where we have no beat map.
        kind[:m] = np.where(sub[at] > (body[at] + mid[at] + up[at]) / 3, KICK, SNARE)
    elif m >= 16:
        grp = np.stack([np.maximum(x[at - 1], np.maximum(x[at], x[at + 1])) for x in (sub, body, mid, up)], axis=1)
        shape = np.log(grp + 0.01)
        shape -= shape.mean(axis=1, keepdims=True)
        w = np.minimum(1.5, strength[:m])
        cells, inv = np.unique(cell[:m], return_inverse=True)
        wsum = np.bincount(inv, weights=w, minlength=len(cells))
        mean = np.stack([np.bincount(inv, weights=w * shape[:, k], minlength=len(cells)) for k in range(4)], axis=1) / wsum[:, None]
        cen, apart = _split(mean, wsum)
        share = (0.75 * wsum / (wsum + 2.0))[inv][:, None]               # a place that is hit often says more
        mix = share * mean[inv] + (1.0 - share) * shape
        if apart >= 1.0:
            far = float(((cen[0] - cen[1]) ** 2).sum())
            lean = (((mix - cen[0]) ** 2).sum(axis=1) - ((mix - cen[1]) ** 2).sum(axis=1)) / far     # above 0: a snare
            four = len(song.beats) >= 4 and int(song.meta.get("beats_per_bar", 4) or 4) == 4
            pl = place[:m] % 16
            tilt = 0.7 * (np.isin(pl, (4, 12)).astype(float) - (pl % 8 == 0)) if four else np.zeros(m)
            for g in np.unique(group[:m]):
                sel = np.flatnonzero(group[:m] == g)
                clear = sel[strength[sel] >= 0.5]
                if len(clear) >= 8 and float(lean[clear].std()) < ONE_DRUM:
                    # one drum sound all through this part (a kick on every beat): one pad, not two in turn
                    kind[sel] = SNARE if float(lean[clear].mean()) > 0.5 else KICK
                else:
                    kind[sel] = np.where(lean[sel] + tilt[sel] > 0, SNARE, KICK)
        else:                                             # one drum sound all the way: by its shape alone
            kind[:m] = SNARE if cen.mean(axis=0)[0] < cen.mean(axis=0)[1:].mean() else KICK
    for k in (KICK, SNARE):                            # a strong hit of its own kind is 1.0
        sel = np.flatnonzero(kind[:m] == k)
        if len(sel):
            strength[sel] = main[at[sel]] / _scale(main, at[sel])
    strength[opening] = np.maximum(strength[opening], .65)
    # A sustained note starting from silence can have the largest rise
    # in the song. Require some decay in the bands that actually rose.
    p = peaks[peaks + 8 < n]
    peak = np.maximum(lvl[p], lvl[p+1])
    tail = np.minimum(lvl[p+6], lvl[p+8])
    decay = np.sum(np.maximum(peak-tail, 0) * d[p], axis=1)
    sustained = decay < .10 * np.sum(peak * d[p], axis=1)
    strength[np.flatnonzero(peaks + 8 < n)[sustained]] = 0.
    # A solo tone changing pitch or cutting off abruptly splashes energy
    # across the spectrum for a few hops. Reject those clicks when both
    # sides are narrow and the preceding tone is exceptionally clear.
    clarity = getattr(song, "tclr", None)
    if clarity is not None and len(clarity) >= n:
        before, after = np.maximum(0, peaks - 5), np.minimum(n - 1, peaks + 5)
        narrow = ((np.count_nonzero(song.bands[before] > 12, axis=1) <= 3)
                  & (np.count_nonzero(song.bands[after] > 12, axis=1) <= 3))
        strength[narrow & (clarity[before] >= 220)] = 0.
    o = np.argsort(t, kind="stable")
    return t[o], kind[o], strength[o], regular[o], bright[o]


def nearest_onsets(times, targets):
    """Indices into the nonempty sorted array times closest to each target."""
    right = np.searchsorted(times, targets).clip(max=len(times)-1)
    left = np.maximum(0, right-1)
    return np.where(abs(targets-times[left]) < abs(targets-times[right]), left, right)


def drum_candidates(song):
    """Merge spectrum peaks and offline drum attacks before thinning for difficulty.

    A stem may contain a clear kick that was masked by the bass in the mix.
    Conversely a strong guitar attack in a drum break can fool the spectrum.
    Both sources use player seconds here, including for partial recordings.
    """
    t, kind, st, reg, _ = drum_hits(song)
    line = getattr(song, "timeline", None)
    events = line.drums.events if line else ()
    levels = getattr(line, "stem_levels", None)
    keep = np.where(kind == HAT, (st >= .7) | ((st >= .4) & (reg >= .5)),
                    (st >= .6) | ((st >= .3) & (reg >= .5)))
    if events:
        # A tom can corroborate an attack in the spectrum. There is no
        # dedicated tom lane, so it never supplies a scored note by itself.
        lanes = {"kick": KICK, "snare": SNARE, "hi-hat": HAT, "crash": CRASH}
        stamps = np.array([e.start for e in events])
        labels = np.array([lanes.get(e.label, -1) for e in events])
        confidence = np.array([e.confidence for e in events])
        accept = (labels >= 0) & (confidence >= .65)
        strength = 2 * confidence - .6      # recover the relative attack strength from song_rhythm
        repeat = np.zeros(len(stamps))
        if len(t):
            j = nearest_onsets(t, stamps)
            matched = abs(stamps - t[j]) <= .035
            agree = kind[j] == labels
            # A quieter attack needs a matching rise in the recording.
            accept |= matched & (labels >= 0) & (confidence >= .45) & (st[j] >= .3) & (agree | (confidence >= .56))
            repeat[matched] = reg[j[matched]]
            strength[matched] += .35 * np.minimum(1., st[j[matched]])
            supported = np.zeros(len(t), bool)
            supported[j[matched]] = True
            if levels and levels.events:
                # With a separate drum track, an unconfirmed mix peak has
                # to be particularly clear or a regular part of the groove.
                keep &= supported | (st >= 1.15) | ((st >= .75) & (reg >= .5))
            keep[j[matched & accept]] = False
        strength[(labels < HAT) & (confidence >= .65)] += .55
        t = np.r_[t[keep], stamps[accept]]
        kind = np.r_[kind[keep], labels[accept]]
        st = np.r_[st[keep], strength[accept]]
        reg = np.r_[reg[keep], repeat[accept]]
        keep = np.ones(len(t), bool)
    if levels and levels.events:
        # Match the audibility test in song_data._refine. Unanalysed sections
        # still have a spectrum fallback.
        for i, stamp in enumerate(t):
            ev = levels.at(stamp)
            if ev and ev.levels and ev.levels[2] <= max(-60., max(ev.levels)-23):
                keep[i] = False
    keep &= (t >= song.pos0) & (t < song.end)
    order = np.flatnonzero(keep)[np.argsort(t[keep], kind="stable")]
    return t[order], kind[order], st[order], reg[order]
