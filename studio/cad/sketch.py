"""A sketch's geometry and its CAD edits (numpy only): lines [x0, y0, x1, y1] and arcs [cx, cy, r, a0, a1] (degrees,
counter-clockwise from a0 to a1; a circle is 0 -> 360), in metres.

    intersections(lines, arcs)            every crossing point (for snapping)
    trim(lines, arcs, p)                  remove the piece of the entity nearest p between its crossings with others
    extend(lines, arcs, p)                move the line end nearest p out to the first line or arc it meets
    erase(lines, arcs, p)                 remove the entity nearest p
    flatten(arcs, step_deg=3)             arcs as line pieces (for drawing and snapping on them)

Each edit returns (lines, arcs, what happened) and leaves the inputs untouched.
"""

from __future__ import annotations

import math

import numpy as np

EPS = 1e-9


def _ang(a: float) -> float:
    return a % 360.0


def _sweep(arc) -> float:
    s = (arc[4] - arc[3]) % 360.0
    return 360.0 if s < 1e-9 else s


def _on_arc(arc, deg: float) -> float | None:
    """Where an angle lies along the arc, 0..1, or None if outside it."""
    u = ((deg - arc[3]) % 360.0) / _sweep(arc)
    return u if u <= 1 + 1e-9 else None


def flatten(arcs, step_deg: float = 3.0) -> list[list[float]]:
    out = []
    for cx, cy, r, a0, a1 in arcs:
        sw = _sweep((cx, cy, r, a0, a1))
        n = max(2, int(math.ceil(sw / step_deg)))
        ts = [math.radians(a0 + sw * k / n) for k in range(n + 1)]
        out += [[cx + r * math.cos(ts[k]), cy + r * math.sin(ts[k]), cx + r * math.cos(ts[k + 1]), cy + r * math.sin(ts[k + 1])]
                for k in range(n)]
    return out


def _seg_seg(a, b):
    """(t, u) where segments a and b cross (each 0..1 along it), or None."""
    p, r = np.array(a[:2]), np.array(a[2:]) - np.array(a[:2])
    q, s = np.array(b[:2]), np.array(b[2:]) - np.array(b[:2])
    den = r[0] * s[1] - r[1] * s[0]
    if abs(den) < EPS:
        return None
    w = q - p
    t = (w[0] * s[1] - w[1] * s[0]) / den
    u = (w[0] * r[1] - w[1] * r[0]) / den
    if -1e-9 <= t <= 1 + 1e-9 and -1e-9 <= u <= 1 + 1e-9:
        return t, u
    return None


def _line_circle(line, arc, ray: bool = False):
    """Parameters t along the line (0..1, or >= 0 for a ray) where it meets the arc, and the arc position 0..1."""
    p, d = np.array(line[:2], float), np.array(line[2:], float) - np.array(line[:2], float)
    c, r = np.array(arc[:2], float), arc[2]
    f = p - c
    A, B, C = d @ d, 2 * f @ d, f @ f - r * r
    disc = B * B - 4 * A * C
    if A < EPS or disc < 0:
        return []
    out = []
    for t in {(-B - math.sqrt(disc)) / (2 * A), (-B + math.sqrt(disc)) / (2 * A)}:
        if (t >= -1e-9 if ray else -1e-9 <= t <= 1 + 1e-9):
            x = p + t * d
            u = _on_arc(arc, math.degrees(math.atan2(x[1] - c[1], x[0] - c[0])))
            if u is not None:
                out.append((t, u))
    return out


def _circle_circle(a, b):
    """Positions along a and along b (0..1) where the arcs meet."""
    c0, c1 = np.array(a[:2], float), np.array(b[:2], float)
    d = float(np.linalg.norm(c1 - c0))
    r0, r1 = a[2], b[2]
    if d < EPS or d > r0 + r1 or d < abs(r0 - r1):
        return []
    x = (d * d + r0 * r0 - r1 * r1) / (2 * d)
    h = math.sqrt(max(r0 * r0 - x * x, 0.0))
    e = (c1 - c0) / d
    m = c0 + x * e
    out = []
    for pt in {tuple(m + h * np.array([-e[1], e[0]])), tuple(m - h * np.array([-e[1], e[0]]))}:
        ua = _on_arc(a, math.degrees(math.atan2(pt[1] - c0[1], pt[0] - c0[0])))
        ub = _on_arc(b, math.degrees(math.atan2(pt[1] - c1[1], pt[0] - c1[0])))
        if ua is not None and ub is not None:
            out.append((ua, ub))
    return out


def _arc_point(arc, u: float):
    a = math.radians(arc[3] + _sweep(arc) * u)
    return [arc[0] + arc[2] * math.cos(a), arc[1] + arc[2] * math.sin(a)]


def intersections(lines, arcs) -> list[list[float]]:
    pts = []
    for i, a in enumerate(lines):
        for b in lines[i + 1:]:
            hit = _seg_seg(a, b)
            if hit:
                t = hit[0]
                pts.append([a[0] + t * (a[2] - a[0]), a[1] + t * (a[3] - a[1])])
        for arc in arcs:
            for t, _ in _line_circle(a, arc):
                pts.append([a[0] + t * (a[2] - a[0]), a[1] + t * (a[3] - a[1])])
    for i, a in enumerate(arcs):
        for b in arcs[i + 1:]:
            for u, _ in _circle_circle(a, b):
                pts.append(_arc_point(a, u))
    return pts


def _dist_line(p, line) -> float:
    a, b = np.array(line[:2], float), np.array(line[2:], float)
    ab = b - a
    t = np.clip((p - a) @ ab / max(ab @ ab, EPS), 0, 1)
    return float(np.linalg.norm(a + t * ab - p))


def _dist_arc(p, arc) -> float:
    c = np.array(arc[:2], float)
    ang = math.degrees(math.atan2(p[1] - c[1], p[0] - c[0]))
    if _on_arc(arc, ang) is not None:
        return abs(float(np.linalg.norm(p - c)) - arc[2])
    return min(float(np.linalg.norm(p - np.array(_arc_point(arc, u)))) for u in (0.0, 1.0))


def nearest(lines, arcs, p, radius: float):
    """("line" | "arc", index) of the entity nearest p within radius, or None."""
    p = np.asarray(p, float)
    best = None
    for k, line in enumerate(lines):
        d = _dist_line(p, line)
        if d <= radius and (best is None or d < best[0]):
            best = (d, "line", k)
    for k, arc in enumerate(arcs):
        d = _dist_arc(p, arc)
        if d <= radius and (best is None or d < best[0]):
            best = (d, "arc", k)
    return None if best is None else best[1:]


def erase(lines, arcs, p, radius: float = 0.1):
    hit = nearest(lines, arcs, p, radius)
    lines, arcs = [list(x) for x in lines], [list(x) for x in arcs]
    if hit is None:
        return lines, arcs, "nothing there"
    kind, k = hit
    (lines if kind == "line" else arcs).pop(k)
    return lines, arcs, f"erased a {kind}"


def trim(lines, arcs, p, radius: float = 0.1):
    """Cut the entity nearest p at its crossings with the others and remove the piece under p."""
    hit = nearest(lines, arcs, p, radius)
    lines, arcs = [list(x) for x in lines], [list(x) for x in arcs]
    if hit is None:
        return lines, arcs, "nothing there"
    kind, k = hit
    p = np.asarray(p, float)
    if kind == "line":
        a = lines[k]
        cuts = [h[0] for j, b in enumerate(lines) if j != k for h in [_seg_seg(a, b)] if h]
        cuts += [t for arc in arcs for t, _ in _line_circle(a, arc)]
        cuts = sorted({round(t, 9) for t in cuts if 1e-6 < t < 1 - 1e-6})
        if not cuts:
            return lines, arcs, "it crosses nothing: nothing to trim (Erase removes it)"
        d = np.array(a[2:]) - np.array(a[:2])
        tp = float(np.clip((p - np.array(a[:2])) @ d / max(d @ d, EPS), 0, 1))
        bounds = [0.0, *cuts, 1.0]
        i = max(j for j in range(len(bounds) - 1) if bounds[j] <= tp)
        pt = lambda t: [a[0] + t * d[0], a[1] + t * d[1]]  # noqa: E731
        pieces = [[*pt(bounds[j]), *pt(bounds[j + 1])] for j in range(len(bounds) - 1) if j != i]
        lines.pop(k)
        lines += [piece for piece in pieces if np.hypot(piece[2] - piece[0], piece[3] - piece[1]) > 1e-6]
        return lines, arcs, "trimmed a line"
    arc = arcs[k]
    cuts = [u for line in lines for _, u in _line_circle(line, arc)]
    cuts += [ua for j, b in enumerate(arcs) if j != k for ua, _ in _circle_circle(arc, b)]
    full = _sweep(arc) >= 360 - 1e-6
    cuts = sorted({round(u % 1.0 if full else u, 9) for u in cuts if (full or 1e-6 < u < 1 - 1e-6)})
    if not cuts or (full and len(cuts) < 2):
        return lines, arcs, "it crosses nothing to trim against (Erase removes it)"
    c = np.array(arc[:2])
    up = _on_arc(arc, math.degrees(math.atan2(p[1] - c[1], p[0] - c[0]))) or 0.0
    sw = _sweep(arc)
    arcs.pop(k)
    if full:  # a circle: keep the rest of it, from the cut after p round to the cut before p
        after = min((u for u in cuts if u > up), default=cuts[0])
        before = max((u for u in cuts if u < up), default=cuts[-1])
        arcs.append([arc[0], arc[1], arc[2], _ang(arc[3] + sw * after), _ang(arc[3] + sw * before)])
    else:
        bounds = [0.0, *cuts, 1.0]
        i = max(j for j in range(len(bounds) - 1) if bounds[j] <= up)
        for j in range(len(bounds) - 1):
            if j != i:
                arcs.append([arc[0], arc[1], arc[2], _ang(arc[3] + sw * bounds[j]), _ang(arc[3] + sw * bounds[j + 1])])
    return lines, arcs, "trimmed an arc"


def extend(lines, arcs, p, radius: float = 0.1):
    """Move the end of the line nearest p (the end nearer p) out along the line to the first line or arc it meets."""
    lines, arcs = [list(x) for x in lines], [list(x) for x in arcs]
    hit = nearest(lines, [], p, radius)
    if hit is None:
        return lines, arcs, "no line there"
    k = hit[1]
    a = lines[k]
    p = np.asarray(p, float)
    start_end = np.linalg.norm(p - np.array(a[:2])) < np.linalg.norm(p - np.array(a[2:]))
    if start_end:
        a = [a[2], a[3], a[0], a[1]]  # extend the start: work on it reversed
    o, d = np.array(a[2:], float), np.array(a[2:], float) - np.array(a[:2], float)
    d /= max(np.linalg.norm(d), EPS)
    best = None
    far = [*o, *(o + d * 1e4)]
    for j, b in enumerate(lines):
        if j == k:
            continue
        h = _seg_seg(far, b)
        if h and h[0] * 1e4 > 1e-6 and (best is None or h[0] < best):
            best = h[0]
    for arc in arcs:
        for t, _ in _line_circle(far, arc):
            if t * 1e4 > 1e-6 and (best is None or t < best):
                best = t
    if best is None:
        return lines, arcs, "it meets nothing ahead"
    end = o + d * best * 1e4
    a = [a[0], a[1], float(end[0]), float(end[1])]
    lines[k] = [a[2], a[3], a[0], a[1]] if start_end else a
    return lines, arcs, f"extended by {best * 1e4:.3f} m"
