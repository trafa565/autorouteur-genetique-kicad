"""Découpe d'une carte en « exercices » de routage.

Un exercice = une piste que vous avez routée, d'un point d'ancrage à un autre
(pastille, jonction en T, extrémité libre), éventuellement en passant par des vias.
On la retire de la carte : l'IA devra la retrouver. Votre piste d'origine sert de corrigé.
"""
from collections import defaultdict
from dataclasses import dataclass, asdict
import math

SNAP = 1000  # on arrondit les coordonnées au micromètre pour relier les extrémités


@dataclass
class Exercise:
    board: str
    index: int
    net: int
    net_name: str
    width: float
    start: dict          # {"x", "y", "layer", "kind", "label"}
    end: dict
    segment_ids: list    # segments de la carte qui forment la piste de référence
    via_ids: list        # vias traversés par la piste de référence
    path: list           # [[x, y, couche], ...] suite de points de la piste de référence
    length: float
    has_arc: bool

    def to_dict(self):
        return asdict(self)


class _UnionFind:
    def __init__(self):
        self.parent = {}

    def find(self, a):
        self.parent.setdefault(a, a)
        while self.parent[a] != a:
            self.parent[a] = self.parent[self.parent[a]]
            a = self.parent[a]
        return a

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def _key(x, y, layer):
    return ("p", round(x * SNAP), round(y * SNAP), layer)


def _point_on_segment(px, py, s, tol):
    vx, vy = s.x2 - s.x1, s.y2 - s.y1
    l2 = vx * vx + vy * vy
    if l2 == 0:
        return False
    t = ((px - s.x1) * vx + (py - s.y1) * vy) / l2
    if t <= 0.001 or t >= 0.999:
        return False
    cx, cy = s.x1 + t * vx, s.y1 + t * vy
    return math.hypot(px - cx, py - cy) <= tol


def build_exercises(board, min_length=0.5):
    """Renvoie la liste des exercices d'une carte."""
    segs = [s for s in board.segments if s.net != 0 and s.length > 1e-6]

    # 1) Extrémités tombant au milieu d'une autre piste (jonction en T non coupée) :
    #    on coupe la piste traversée en deux pour créer un vrai nœud.
    by_layer_net = defaultdict(list)
    for s in segs:
        by_layer_net[(s.layer, s.net)].append(s)
    split_points = defaultdict(list)  # id du segment -> points où le couper
    for group in by_layer_net.values():
        ends = defaultdict(int)
        for s in group:
            ends[(round(s.x1 * SNAP), round(s.y1 * SNAP))] += 1
            ends[(round(s.x2 * SNAP), round(s.y2 * SNAP))] += 1
        lonely = [k for k, n in ends.items() if n == 1]
        if not lonely or len(group) > 3000:
            continue
        for kx, ky in lonely:
            px, py = kx / SNAP, ky / SNAP
            for s in group:
                if _point_on_segment(px, py, s, max(0.005, s.width * 0.05)):
                    split_points[s.id].append((px, py))
                    break

    # Les pistes « élémentaires » : (x1, y1, x2, y2, couche, segment d'origine)
    pieces = []
    for s in segs:
        pts = [(s.x1, s.y1)]
        cut = sorted(split_points.get(s.id, []), key=lambda p: math.hypot(p[0] - s.x1, p[1] - s.y1))
        pts += cut + [(s.x2, s.y2)]
        for a, b in zip(pts, pts[1:]):
            pieces.append((a[0], a[1], b[0], b[1], s.layer, s))

    # 2) Graphe : chaque extrémité est un nœud ; pastilles et vias regroupent des nœuds.
    uf = _UnionFind()
    node_pads = defaultdict(set)
    node_vias = defaultdict(set)
    endpoints = set()
    for x1, y1, x2, y2, layer, s in pieces:
        endpoints.add((_key(x1, y1, layer), x1, y1, layer, s.net))
        endpoints.add((_key(x2, y2, layer), x2, y2, layer, s.net))

    # Index spatial grossier pour retrouver vite pastilles et vias proches d'un point
    cell = 2.0
    pad_grid, via_grid = defaultdict(list), defaultdict(list)
    for p in board.pads:
        r = max(p.w, p.h) / 2 + 0.05
        for gx in range(int((p.x - r) // cell), int((p.x + r) // cell) + 1):
            for gy in range(int((p.y - r) // cell), int((p.y + r) // cell) + 1):
                pad_grid[(gx, gy)].append(p)
    for v in board.vias:
        via_grid[(int(v.x // cell), int(v.y // cell))].append(v)

    for key, x, y, layer, net in endpoints:
        g = (int(x // cell), int(y // cell))
        for p in pad_grid.get(g, []):
            if p.net == net and layer in p.layers and p.contains(x, y):
                uf.union(("pad", p.id), key)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for v in via_grid.get((g[0] + dx, g[1] + dy), []):
                    if v.net == net and layer in v.layers and math.hypot(v.x - x, v.y - y) <= v.size / 2 + 0.01:
                        uf.union(("via", v.id), key)

    for key, *_ in endpoints:
        uf.find(key)
    for k in list(uf.parent):
        root = uf.find(k)
        if k[0] == "pad":
            node_pads[root].add(k[1])
        elif k[0] == "via":
            node_vias[root].add(k[1])

    adj = defaultdict(list)  # nœud -> [(index de la pièce, nœud voisin)]
    for i, (x1, y1, x2, y2, layer, s) in enumerate(pieces):
        a, b = uf.find(_key(x1, y1, layer)), uf.find(_key(x2, y2, layer))
        if a == b:
            continue
        adj[a].append((i, b))
        adj[b].append((i, a))

    def is_anchor(n):
        return bool(node_pads.get(n)) or len(adj[n]) != 2

    def describe(n, x, y, layer):
        if node_pads.get(n):
            p = board.pads[min(node_pads[n])]
            return {"x": round(p.x, 4), "y": round(p.y, 4), "layer": layer,
                    "kind": "pastille", "label": f"{p.ref}.{p.number}"}
        kind = "jonction" if len(adj[n]) > 2 else "extremite_libre"
        if node_vias.get(n):
            v = board.vias[min(node_vias[n])]
            return {"x": round(v.x, 4), "y": round(v.y, 4), "layer": layer, "kind": kind + "_via", "label": "via"}
        return {"x": round(x, 4), "y": round(y, 4), "layer": layer, "kind": kind, "label": ""}

    # 3) Parcours : on suit chaque chaîne de pistes entre deux ancrages.
    used = set()
    exercises = []
    for start in list(adj):
        if not is_anchor(start):
            continue
        for first_piece, nxt in adj[start]:
            if first_piece in used:
                continue
            chain = [first_piece]
            used.add(first_piece)
            prev, cur = start, nxt
            while not is_anchor(cur):
                options = [(i, m) for i, m in adj[cur] if i not in used]
                if not options:
                    break
                i, m = options[0]
                chain.append(i)
                used.add(i)
                prev, cur = cur, m
            exercises.append(_make_exercise(board, pieces, chain, start, cur, uf, node_vias, describe))

    # Boucles fermées sans ancrage : ignorées (rares, et pas un exercice pertinent)
    out = [e for e in exercises if e is not None and e.length >= min_length]
    for i, e in enumerate(out):
        e.index = i
    return out


def _make_exercise(board, pieces, chain, start_node, end_node, uf, node_vias, describe):
    # Remet les pièces dans l'ordre et dans le bon sens pour obtenir une polyligne
    path = []
    vias = []
    node = start_node
    for i in chain:
        x1, y1, x2, y2, layer, s = pieces[i]
        if uf.find(_key(x1, y1, layer)) != node:
            x1, y1, x2, y2 = x2, y2, x1, y1
        if path and path[-1][2] != layer:
            vias.extend(sorted(node_vias.get(node, [])))
        if not path or path[-1][2] != layer or (round(path[-1][0], 4), round(path[-1][1], 4)) != (round(x1, 4), round(y1, 4)):
            path.append([round(x1, 4), round(y1, 4), layer])
        path.append([round(x2, 4), round(y2, 4), layer])
        node = uf.find(_key(x2, y2, layer))
    if not path:
        return None
    segs = sorted({pieces[i][5].id for i in chain})
    first, last = pieces[chain[0]][5], pieces[chain[-1]][5]
    length = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(path, path[1:]) if a[2] == b[2])
    return Exercise(
        board=board.name, index=0, net=first.net, net_name=board.nets.get(first.net, str(first.net)),
        width=first.width,
        start=describe(start_node, path[0][0], path[0][1], path[0][2]),
        end=describe(end_node, path[-1][0], path[-1][1], path[-1][2]),
        segment_ids=segs, via_ids=sorted(set(vias)), path=path,
        length=round(length, 4), has_arc=any(pieces[i][5].from_arc for i in chain),
    )
