import json
import math
from collections import deque

def polygon_area(poly):
    n = len(poly)
    if n < 3:
        return 0.0
    area = 0.0
    for i in range(n):
        j = (i + 1) % n
        area += poly[i][0] * poly[j][1]
        area -= poly[j][0] * poly[i][1]
    return abs(area) / 2.0

def clip_polygon_rect(poly, rx1, ry1, rx2, ry2):
    """Clips a convex polygon against an axis-aligned rectangle [rx1, ry1, rx2, ry2]."""
    def clip_edge(pts, inside_fn, intersect_fn):
        if not pts:
            return []
        res = []
        prev = pts[-1]
        prev_in = inside_fn(prev)
        for curr in pts:
            curr_in = inside_fn(curr)
            if curr_in:
                if not prev_in:
                    res.append(intersect_fn(prev, curr))
                res.append(curr)
            elif prev_in:
                res.append(intersect_fn(prev, curr))
            prev = curr
            prev_in = curr_in
        return res

    poly = clip_edge(
        poly,
        lambda p: p[0] >= rx1,
        lambda p1, p2: (rx1, p1[1] + (p2[1] - p1[1]) * (rx1 - p1[0]) / (p2[0] - p1[0]))
    )
    poly = clip_edge(
        poly,
        lambda p: p[0] <= rx2,
        lambda p1, p2: (rx2, p1[1] + (p2[1] - p1[1]) * (rx2 - p1[0]) / (p2[0] - p1[0]))
    )
    poly = clip_edge(
        poly,
        lambda p: p[1] >= ry1,
        lambda p1, p2: (p1[0] + (p2[0] - p1[0]) * (ry1 - p1[1]) / (p2[1] - p1[1]), ry1)
    )
    poly = clip_edge(
        poly,
        lambda p: p[1] <= ry2,
        lambda p1, p2: (p1[0] + (p2[0] - p1[0]) * (ry2 - p1[1]) / (p2[1] - p1[1]), ry2)
    )
    return poly

def get_disjoint_rects(rects):
    if not rects:
        return []
    xs = sorted(list(set([x for x, y, w, h in rects] + [x + w for x, y, w, h in rects])))
    disjoint = []
    for i in range(len(xs) - 1):
        x1, x2 = xs[i], xs[i + 1]
        if x2 - x1 <= 1e-12:
            continue
        y_intervals = []
        for rx, ry, rw, rh in rects:
            if rx <= x1 + 1e-12 and rx + rw >= x2 - 1e-12:
                y_intervals.append((ry, ry + rh))
        if not y_intervals:
            continue
        y_intervals.sort()
        merged_y = [y_intervals[0]]
        for curr_y1, curr_y2 in y_intervals[1:]:
            prev_y1, prev_y2 = merged_y[-1]
            if curr_y1 <= prev_y2 + 1e-12:
                merged_y[-1] = (prev_y1, max(prev_y2, curr_y2))
            else:
                merged_y.append((curr_y1, curr_y2))
        for y1, y2 in merged_y:
            if y2 - y1 > 1e-12:
                disjoint.append((x1, y1, x2, y2))
    return disjoint

def cluster_rects(disjoint_rects, max_gap):
    """Groups rectangles that are within `max_gap` distance of each other."""
    n = len(disjoint_rects)
    visited = [False] * n
    clusters = []

    def close_enough(r1, r2):
        dx = max(0.0, r1[0] - r2[2], r2[0] - r1[2])
        dy = max(0.0, r1[1] - r2[3], r2[1] - r1[3])
        return math.hypot(dx, dy) <= max_gap

    for i in range(n):
        if not visited[i]:
            comp = []
            queue = deque([i])
            visited[i] = True
            while queue:
                curr = queue.popleft()
                comp.append(disjoint_rects[curr])
                for nxt in range(n):
                    if not visited[nxt] and close_enough(disjoint_rects[curr], disjoint_rects[nxt]):
                        visited[nxt] = True
                        queue.append(nxt)
            clusters.append(comp)
    return clusters

def make_hex(cx, cy, a):
    angles = [math.radians(60 * i) for i in range(6)]
    return [(cx + a * math.cos(ang), cy + a * math.sin(ang)) for ang in angles]

def hex_rects_intersection_area(cx, cy, a_eff, h_poly, rects):
    """Fast exact intersection area using bounding box rejection and full-containment checks."""
    h_minx = cx - a_eff
    h_maxx = cx + a_eff
    half_h = a_eff * 0.8660254037844386
    h_miny = cy - half_h
    h_maxy = cy + half_h

    area = 0.0
    for rx1, ry1, rx2, ry2 in rects:
        if rx2 <= h_minx or rx1 >= h_maxx or ry2 <= h_miny or ry1 >= h_maxy:
            continue
        clipped = clip_polygon_rect(h_poly, rx1, ry1, rx2, ry2)
        if len(clipped) >= 3:
            area += polygon_area(clipped)
    return area

def get_cluster_candidates(cluster, a_eff, hs, vs):
    """Finds candidate shots for a single cluster by testing grid offsets."""
    minx = min(r[0] for r in cluster)
    miny = min(r[1] for r in cluster)
    maxx = max(r[2] for r in cluster)
    maxy = max(r[3] for r in cluster)

    cluster_area = sum((rx2 - rx1) * (ry2 - ry1) for rx1, ry1, rx2, ry2 in cluster)
    best_full_cover = None
    best_partial = (0.0, [])

    est_hexes = ((maxx - minx) / hs) * ((maxy - miny) / vs)
    steps = [0.0, 0.5] if est_hexes > 500 else [0.0, 0.25, 0.5, 0.75]

    for dx_mult in steps:
        for dy_mult in steps:
            dx = hs * dx_mult
            dy = vs * dy_mult
            candidates = []

            start_x = minx - hs + dx
            end_x = maxx + hs
            cols = int(math.ceil((end_x - start_x) / hs)) + 1

            for i in range(cols):
                cx = start_x + i * hs
                offset = (vs / 2.0) if (i % 2 == 1) else 0.0
                start_y = miny - vs + dy + offset
                end_y = maxy + vs
                rows = int(math.ceil((end_y - start_y) / vs)) + 1

                for j in range(rows):
                    cy = start_y + j * vs
                    h_poly = make_hex(cx, cy, a_eff)
                    gain = hex_rects_intersection_area(cx, cy, a_eff, h_poly, cluster)
                    if gain > 1e-9:
                        candidates.append((gain, round(cx, 6), round(cy, 6)))

            candidates.sort(key=lambda item: item[0], reverse=True)
            total_gain = sum(c[0] for c in candidates)

            if total_gain >= cluster_area - 1e-6:
                if best_full_cover is None or len(candidates) < len(best_full_cover):
                    best_full_cover = candidates
            elif total_gain > best_partial[0]:
                best_partial = (total_gain, candidates)

    return best_full_cover if best_full_cover is not None else best_partial[1]

def solve_case(case):
    a = float(case["side"])
    stage_error = float(case.get("stage_error", 0))
    target_pct = float(case.get("coverage_target", 100))

    a_eff = a - (2.0 * stage_error / math.sqrt(3))
    if a_eff <= 0:
        return []

    hs = 1.5 * a_eff
    vs = math.sqrt(3) * a_eff

    disjoint_rects = get_disjoint_rects(case["care_areas"])
    if not disjoint_rects:
        return []

    total_area = sum((rx2 - rx1) * (ry2 - ry1) for rx1, ry1, rx2, ry2 in disjoint_rects)
    required_area = total_area * (target_pct / 100.0) - 1e-6

    clusters = cluster_rects(disjoint_rects, max_gap=2.0 * a_eff)

    all_candidates = []
    for cluster in clusters:
        all_candidates.extend(get_cluster_candidates(cluster, a_eff, hs, vs))

    all_candidates.sort(key=lambda item: item[0], reverse=True)

    covered_area = 0.0
    chosen = []
    for gain, cx, cy in all_candidates:
        if covered_area >= required_area:
            break
        chosen.append([cx, cy])
        covered_area += gain

    return sorted(chosen)

if __name__ == "__main__":
    with open("Milestone1_input.json", "r") as f:
        data = json.load(f)

    ans = [solve_case(case) for case in data]

    with open("output.json", "w") as f:
        json.dump(ans, f, indent=2)
