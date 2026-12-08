#!/usr/bin/env python3
"""Exact 0/1 knapsack solver for make.fun's "0/1 Knapsack Blitz" bounty.

Reads one batch from /input/<id>.in, writes one answer per case to
/output/<id>.out. Standard library only, deterministic, no network.

Method dispatch per case (n = usable items, W = capacity, V = total value):
  * every usable item fits            -> sum of values
  * n <= 30 and neither DP bound holds -> guarded Pareto, fallback meet-in-the-middle
  * n*W <= 2,000,000                  -> capacity route
  * n*V <= 2,000,000                  -> value route
Capacity route: tiny -> plain array DP; else same-weight class pruning,
then guarded Pareto frontier (falls back to a SWAR bit-parallel DP).
Value route: tiny -> plain array DP over values; else SWAR DP over values.
SWAR = SIMD-within-a-register: 64-bit lanes packed into Python big ints,
giving a whole DP row per big-int operation.
"""

import os

# ---------------------------------------------------------------------------
# Plain array DPs (textbook, reversed loops)
# ---------------------------------------------------------------------------

def _array_cap(items, W):
    dp = [0] * (W + 1)
    for wi, vi in items:
        for w in range(W, wi - 1, -1):
            nv = dp[w - wi] + vi
            if nv > dp[w]:
                dp[w] = nv
    return dp[W]


def _array_val(items, W):
    V = 0
    for _, v in items:
        V += v
    INF = 1 << 62
    dp = [INF] * (V + 1)
    dp[0] = 0
    for wi, vi in items:
        for v in range(V, vi - 1, -1):
            nw = dp[v - vi] + wi
            if nw < dp[v]:
                dp[v] = nw
    for v in range(V, -1, -1):
        if dp[v] <= W:
            return v
    return 0


# ---------------------------------------------------------------------------
# Same-weight class pruning (exact): for weight w, at most W//w items of
# that weight can be taken, so only the W//w most valuable ones can matter.
# ---------------------------------------------------------------------------

def _class_prune(items, W):
    groups = {}
    for w, v in items:
        g = groups.get(w)
        if g is None:
            groups[w] = [v]
        else:
            g.append(v)
    out = []
    for w, vals in groups.items():
        k = W // w
        if k <= 0:
            continue
        if len(vals) > k:
            vals.sort(reverse=True)
            vals = vals[:k]
        for v in vals:
            out.append((w, v))
    return out


# ---------------------------------------------------------------------------
# Pareto frontier DP over (weight, value), guarded: aborts by raising
# _GuardTrip when the frontier grows past _GUARD (the frontier explodes
# when value is nearly a function of weight; the caller then falls back).
# ---------------------------------------------------------------------------

_GUARD_FRONTIER = 512
_GUARD_STEPS = 60000


class _GuardTrip(Exception):
    pass


def _pareto_guarded(items, W):
    ws = [0]
    vs = [0]
    steps = 0
    for wi, vi in items:
        cw = []
        cv = []
        for w, v in zip(ws, vs):
            nw = w + wi
            if nw <= W:
                cw.append(nw)
                cv.append(v + vi)
            else:
                break
        if not cw:
            continue
        steps += len(ws) + len(cw)
        if steps > _GUARD_STEPS:
            raise _GuardTrip()
        nw_ws = []
        nw_vs = []
        i = 0
        j = 0
        n1 = len(ws)
        n2 = len(cw)
        best = -1
        while i < n1 or j < n2:
            if j >= n2 or (i < n1 and ws[i] <= cw[j]):
                w = ws[i]
                v = vs[i]
                i += 1
            else:
                w = cw[j]
                v = cv[j]
                j += 1
            if v > best:
                if nw_ws and nw_ws[-1] == w:
                    if v > nw_vs[-1]:
                        nw_vs[-1] = v
                        best = v
                    continue
                nw_ws.append(w)
                nw_vs.append(v)
                best = v
        ws = nw_ws
        vs = nw_vs
        if len(ws) > _GUARD_FRONTIER:
            raise _GuardTrip()
    return vs[-1] if vs else 0


# ---------------------------------------------------------------------------
# Meet in the middle (exact, n <= ~34)
# ---------------------------------------------------------------------------

def _mitm(items, W):
    import bisect
    n = len(items)
    h = n // 2
    left = items[:h]
    right = items[h:]

    def enum_part(part):
        res = [(0, 0)]
        for wi, vi in part:
            res += [(w + wi, v + vi) for w, v in res if w + wi <= W]
        res.sort()
        out = []
        best = -1
        for w, v in res:
            if v > best:
                out.append((w, v))
                best = v
        return out

    la = enum_part(left)
    lb = enum_part(right)
    bw = [w for w, _ in lb]
    bv = [v for _, v in lb]
    ans = 0
    for w, v in la:
        i = bisect.bisect_right(bw, W - w) - 1
        if i >= 0:
            tot = v + bv[i]
            if tot > ans:
                ans = tot
    return ans


# ---------------------------------------------------------------------------
# SWAR bit-parallel DPs: 64-bit lanes packed into Python big ints.
# Lane values stay < 2**63 (top bit is the SWAR flag bit).
# ---------------------------------------------------------------------------

def _lane_masks(nlanes):
    ALL = (1 << (64 * nlanes)) - 1
    rep = ALL // ((1 << 64) - 1)  # 1 in every lane
    H = rep << 63  # top bit of every lane
    return ALL, H, rep


def _lane_max(a, b, ALL, H):
    flag = ((a | H) - (b & (ALL ^ H))) & H
    m = flag - (flag >> 63)
    return (a & m) | (b & (ALL ^ m))


def _lane_min(a, b, ALL, H):
    flag = ((a | H) - (b & (ALL ^ H))) & H
    m = flag - (flag >> 63)
    return (a & (ALL ^ m)) | (b & m)


def _swar_cap(items, W):
    """dp[w] = max value with total weight <= w. Answer dp[W]."""
    nlanes = W + 1
    ALL, H, ONES = _lane_masks(nlanes)
    dp = 0
    for wi, vi in items:
        s = (dp << (64 * wi)) & ALL
        b = (s + vi * ONES) & ALL
        # lanes w < wi cannot take this item: force them to 0
        b &= ALL ^ ((1 << (64 * wi)) - 1)
        dp = _lane_max(dp, b, ALL, H)
    return (dp >> (64 * W)) & ((1 << 64) - 1)


def _swar_val(items, W):
    """dp[v] = min weight for total value exactly v. Answer: max v with dp[v] <= W."""
    V = 0
    for _, v in items:
        V += v
    nlanes = V + 1
    ALL, H, ONES = _lane_masks(nlanes)
    INF = 1 << 62
    dp = INF * ONES
    dp &= ALL
    dp ^= INF  # lane 0 = 0 (empty set), the rest INF (unreachable)
    repunit = (1 << 64) - 1
    for wi, vi in items:
        s = (dp << (64 * vi)) & ALL
        # lanes v < vi cannot take this item: force them to INF
        lowinf = INF * (((1 << (64 * vi)) - 1) // repunit)
        s |= lowinf
        b = (s + wi * ONES) & ALL
        dp = _lane_min(dp, b, ALL, H)
    # highest lane v with dp[v] <= W
    c1 = (W + 1) * ONES
    ge = ((dp | H) - (c1 & (ALL ^ H))) & H  # top bit set where dp >= W+1
    le = H ^ ge  # top bit set where dp <= W
    if le == 0:
        return 0
    return (le.bit_length() - 1 - 63) // 64


# ---------------------------------------------------------------------------
# Per-case dispatch
# ---------------------------------------------------------------------------

def _solve_cap(items, W):
    n = len(items)
    if n * W <= 60000:
        return _array_cap(items, W)
    pruned = _class_prune(items, W)
    if len(pruned) * W <= 60000:
        return _array_cap(pruned, W)
    if W <= 1000:
        # Dense small capacity: the Pareto frontier saturates near W and
        # the SWAR row is tiny, so the bit-parallel DP wins outright.
        return _swar_cap(pruned, W)
    try:
        return _pareto_guarded(pruned, W)
    except _GuardTrip:
        return _swar_cap(pruned, W)


def _solve_val(items, W):
    n = len(items)
    V = 0
    for _, v in items:
        V += v
    if n * V <= 60000:
        return _array_val(items, W)
    return _swar_val(items, W)


def solve_case(use, W, tot_w, tot_v):
    """use: usable items (w <= W, v > 0); tot_w/tot_v: their sums."""
    if not use:
        return 0
    if tot_w <= W:
        return tot_v  # bound 4: everything fits
    n = len(use)
    if n <= 30 and n * W > 2000000 and n * tot_v > 2000000:
        # bound 3 only: Pareto is far faster on ordinary data, MITM is the
        # safe fallback when value tracks weight and the frontier explodes.
        try:
            return _pareto_guarded(use, W)
        except _GuardTrip:
            return _mitm(use, W)
    cap_cost = n * W
    val_cost = n * tot_v
    if cap_cost <= 2000000 and (val_cost > 2000000 or cap_cost <= val_cost):
        return _solve_cap(use, W)
    if val_cost <= 2000000:
        return _solve_val(use, W)
    # Unreachable under the competition's four bounds; best effort.
    try:
        return _pareto_guarded(use, W)
    except _GuardTrip:
        return _mitm(use, W) if n <= 34 else _swar_cap(use, W)


# ---------------------------------------------------------------------------
# Entry point: /input/<id>.in -> /output/<id>.out
# ---------------------------------------------------------------------------

def main():
    in_dir = "/input"
    out_dir = "/output"
    names = [f for f in os.listdir(in_dir) if f.endswith(".in")]
    if not names:
        names = os.listdir(in_dir)
    names.sort()
    in_path = os.path.join(in_dir, names[0])
    case_id = names[0][:-3] if names[0].endswith(".in") else names[0]

    with open(in_path, "rb") as fh:
        data = fh.read()
    nums = list(map(int, data.split()))
    pos = 0
    t = nums[0] if nums else 0
    pos = 1
    out_lines = []
    for _ in range(t):
        n_items = nums[pos]
        W = nums[pos + 1]
        pos += 2
        use = []
        tot_w = 0
        tot_v = 0
        for _ in range(n_items):
            w = nums[pos]
            v = nums[pos + 1]
            pos += 2
            if w <= W and v > 0:
                use.append((w, v))
                tot_w += w
                tot_v += v
        out_lines.append(str(solve_case(use, W, tot_w, tot_v)))

    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, case_id + ".out"), "w") as fh:
        fh.write("\n".join(out_lines))
        if out_lines:
            fh.write("\n")


if __name__ == "__main__":
    main()
