"""Modèle d'une carte KiCad : couches cuivre, pistes, vias, pastilles, zones interdites.

Compatible avec les fichiers KiCad 5 à 10 (les formats ont un peu changé entre versions).
Toutes les coordonnées sont en millimètres, axe Y vers le bas comme dans KiCad.
"""
from dataclasses import dataclass, field
import json
import math
import os

from . import sexpr
from .sexpr import child, children, value, floats

DEFAULT_CLEARANCE = 0.15  # mm, utilisé si ni la carte ni le .kicad_pro n'indiquent d'isolement


@dataclass
class Segment:
    """Un morceau de piste droit sur une couche."""
    id: int
    x1: float
    y1: float
    x2: float
    y2: float
    width: float
    layer: str
    net: int
    from_arc: bool = False  # vrai si ce morceau provient d'un arc découpé

    @property
    def length(self):
        return math.hypot(self.x2 - self.x1, self.y2 - self.y1)


@dataclass
class Via:
    id: int
    x: float
    y: float
    size: float
    drill: float
    layers: list  # couches cuivre traversées (toutes, de la première à la dernière)
    net: int


@dataclass
class Pad:
    """Pastille d'un composant, en coordonnées absolues."""
    id: int
    ref: str       # référence du composant (R1, U3...)
    number: str    # numéro de la pastille
    x: float
    y: float
    w: float
    h: float
    angle: float   # degrés
    shape: str     # rect, roundrect, circle, oval, custom, trapezoid
    layers: list   # couches cuivre
    net: int
    corner: float = 0.0  # rayon des coins arrondis (pastilles « roundrect »)

    def rect_arrondi(self):
        """(cx, cy, ux, uy, demi-largeur intérieure, demi-hauteur intérieure, rayon des coins)."""
        a = math.radians(self.angle)
        r = min(self.corner, self.w / 2, self.h / 2)
        return (self.x, self.y, math.cos(a), -math.sin(a), self.w / 2 - r, self.h / 2 - r, r)

    def capsule(self):
        """Approximation de la pastille par une « gélule » : un segment + un rayon.

        Pratique pour calculer des distances. Un peu optimiste dans les coins
        des pastilles rectangulaires, ce qui suffit pour l'entraînement.
        """
        a = math.radians(self.angle)
        # Axe long de la pastille, tourné comme dans KiCad (Y vers le bas)
        if self.w >= self.h:
            half, r = (self.w - self.h) / 2, self.h / 2
            dx, dy = math.cos(a), -math.sin(a)
        else:
            half, r = (self.h - self.w) / 2, self.w / 2
            dx, dy = math.sin(a), math.cos(a)
        return (self.x - dx * half, self.y - dy * half,
                self.x + dx * half, self.y + dy * half, r)

    def contains(self, x, y, tol=0.01):
        """Le point (x, y) est-il sur la pastille ?"""
        a = math.radians(self.angle)
        # Repasse le point dans le repère de la pastille
        px, py = x - self.x, y - self.y
        lx = px * math.cos(a) - py * math.sin(a)
        ly = px * math.sin(a) + py * math.cos(a)
        return abs(lx) <= self.w / 2 + tol and abs(ly) <= self.h / 2 + tol


@dataclass
class Keepout:
    """Zone interdite aux pistes (rule area / keepout)."""
    layers: list
    polygon: list  # [(x, y), ...]
    tracks: bool   # pistes interdites
    vias: bool     # vias interdits


@dataclass
class Board:
    name: str
    version: str
    copper_layers: list            # dans l'ordre du dessus vers le dessous
    nets: dict                     # numéro -> nom
    segments: list = field(default_factory=list)
    vias: list = field(default_factory=list)
    pads: list = field(default_factory=list)
    keepouts: list = field(default_factory=list)
    outline: tuple = None          # (xmin, ymin, xmax, ymax) du contour Edge.Cuts
    edges: list = field(default_factory=list)   # contour Edge.Cuts en segments (x1, y1, x2, y2)
    zones: list = field(default_factory=list)   # plans de cuivre : (net, couches, contour [(x, y)...])
    edge_clearance: float = None   # isolement cuivre / bord de carte (None : celui des pistes)
    clearance: float = DEFAULT_CLEARANCE
    arc_count: int = 0

    def summary(self):
        return {
            "carte": self.name,
            "version_fichier": self.version,
            "couches_cuivre": len(self.copper_layers),
            "equipotentielles": len([n for n in self.nets if n != 0]),
            "segments": len(self.segments),
            "arcs": self.arc_count,
            "vias": len(self.vias),
            "pastilles": len(self.pads),
            "zones_interdites": len(self.keepouts),
            "isolement_mm": self.clearance,
        }


# ---------------------------------------------------------------- lecture

def _rotate(x, y, deg):
    """Rotation dans la convention KiCad (angle positif = sens trigo à l'écran, Y vers le bas)."""
    a = math.radians(deg)
    return x * math.cos(a) + y * math.sin(a), -x * math.sin(a) + y * math.cos(a)


def _arc_points(start, mid, end, max_step_deg=15.0):
    """Découpe un arc (début, milieu, fin) en petits segments droits."""
    (x1, y1), (x2, y2), (x3, y3) = start, mid, end
    d = 2 * (x1 * (y2 - y3) + x2 * (y3 - y1) + x3 * (y1 - y2))
    if abs(d) < 1e-12:
        return [start, end]
    ux = ((x1**2 + y1**2) * (y2 - y3) + (x2**2 + y2**2) * (y3 - y1) + (x3**2 + y3**2) * (y1 - y2)) / d
    uy = ((x1**2 + y1**2) * (x3 - x2) + (x2**2 + y2**2) * (x1 - x3) + (x3**2 + y3**2) * (x2 - x1)) / d
    r = math.hypot(x1 - ux, y1 - uy)
    a1 = math.atan2(y1 - uy, x1 - ux)
    a2 = math.atan2(y2 - uy, x2 - ux)
    a3 = math.atan2(y3 - uy, x3 - ux)

    def ccw(a, b):
        return (b - a) % (2 * math.pi)
    # Sens de parcours : celui qui passe par le point milieu
    if ccw(a1, a2) <= ccw(a1, a3):
        sweep = ccw(a1, a3)
    else:
        sweep = -ccw(a3, a1)
    n = max(2, int(math.ceil(abs(math.degrees(sweep)) / max_step_deg)))
    pts = [(ux + r * math.cos(a1 + sweep * i / n), uy + r * math.sin(a1 + sweep * i / n)) for i in range(n + 1)]
    pts[0], pts[-1] = start, end
    return pts


def _net_of(node, name_to_num):
    """Numéro d'équipotentielle (KiCad <= 9 : (net 3), KiCad 10 : (net "GND"))."""
    n = child(node, "net")
    if n is None or len(n) < 2:
        return 0
    v = n[1]
    try:
        return int(v)
    except ValueError:
        return name_to_num.setdefault(v, len(name_to_num) + 1000000)


def _expand_layers(names, copper):
    out = []
    for name in names:
        if name in ("*.Cu", "F&B.Cu"):
            out.extend(copper if name == "*.Cu" else [copper[0], copper[-1]])
        elif name in copper:
            out.append(name)
    seen = set()
    return [l for l in out if not (l in seen or seen.add(l))]


def load(path, name=None, clearance=None):
    """Charge un fichier .kicad_pcb et renvoie un objet Board.

    L'isolement est pris, dans l'ordre : paramètre `clearance`, fichier .kicad_pro
    du même nom (KiCad 6+), valeur inscrite dans le .kicad_pcb (KiCad 5), défaut 0.15 mm.
    """
    with open(path, encoding="utf-8", errors="replace") as f:
        root = sexpr.parse(f.read())
    board = from_tree(root, name or os.path.basename(str(path)))
    pro = _clearance_from_project(str(path)[:-len(".kicad_pcb")] + ".kicad_pro")
    if pro is not None:
        board.clearance = pro
    bord = _edge_clearance_from_project(str(path)[:-len(".kicad_pcb")] + ".kicad_pro")
    if bord is not None:
        board.edge_clearance = bord
    if clearance is not None:
        board.clearance = clearance
    return board


def _clearance_from_project(path):
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        for nc in data["net_settings"]["classes"]:
            if nc.get("name") == "Default" and "clearance" in nc:
                return float(nc["clearance"])
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return None


def _edge_clearance_from_project(path):
    """Isolement minimal cuivre / bord de carte du .kicad_pro (KiCad 6+), ou None."""
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return float(data["board"]["design_settings"]["rules"]["min_copper_edge_clearance"])
    except (OSError, ValueError, KeyError, TypeError):
        return None


def from_tree(root, name="carte"):
    version = value(root, "version", "?")

    # Couches cuivre, dans l'ordre du fichier (F.Cu, In1.Cu..., B.Cu)
    copper = []
    layers_node = child(root, "layers")
    if layers_node:
        for l in layers_node[1:]:
            if isinstance(l, list) and len(l) >= 3 and str(l[1]).endswith(".Cu"):
                copper.append(l[1])
    order = lambda n: -1 if n == "F.Cu" else (999 if n == "B.Cu" else int("".join(c for c in n if c.isdigit()) or 0))
    copper.sort(key=order)

    nets = {}
    name_to_num = {}
    for n in children(root, "net"):
        if len(n) >= 3:
            nets[int(n[1])] = n[2]
            name_to_num[n[2]] = int(n[1])
        elif len(n) == 2:  # KiCad 10 : (net "nom") seul
            name_to_num.setdefault(n[1], len(name_to_num) + 1)

    board = Board(name=name, version=version, copper_layers=copper, nets=nets)

    # Isolement : KiCad 5 le met dans le fichier, KiCad 6+ dans le .kicad_pro
    setup = child(root, "setup")
    if setup is not None and value(setup, "clearance"):
        board.clearance = float(value(setup, "clearance"))
    if setup is not None and value(setup, "edge_clearance"):
        board.edge_clearance = float(value(setup, "edge_clearance"))
    for nc in children(root, "net_class"):
        if nc[1] == "Default" and value(nc, "clearance"):
            board.clearance = float(value(nc, "clearance"))

    # Pistes droites
    for s in children(root, "segment"):
        st, en = floats(s, "start"), floats(s, "end")
        layer = value(s, "layer")
        if not st or not en or layer not in copper:
            continue
        board.segments.append(Segment(len(board.segments), st[0], st[1], en[0], en[1],
                                      float(value(s, "width", 0.25)), layer, _net_of(s, name_to_num)))

    # Pistes en arc -> découpées en segments
    for a in children(root, "arc"):
        st, mi, en = floats(a, "start"), floats(a, "mid"), floats(a, "end")
        layer = value(a, "layer")
        if not (st and mi and en) or layer not in copper:
            continue
        board.arc_count += 1
        pts = _arc_points(tuple(st), tuple(mi), tuple(en))
        w, net = float(value(a, "width", 0.25)), _net_of(a, name_to_num)
        for p, q in zip(pts, pts[1:]):
            board.segments.append(Segment(len(board.segments), p[0], p[1], q[0], q[1], w, layer, net, True))

    # Vias
    for v in children(root, "via"):
        at = floats(v, "at")
        lnode = child(v, "layers")
        if not at or not lnode:
            continue
        ends = [l for l in lnode[1:] if l in copper]
        if len(ends) >= 2:
            i, j = sorted((copper.index(ends[0]), copper.index(ends[-1])))
            span = copper[i:j + 1]
        else:
            span = list(copper)
        board.vias.append(Via(len(board.vias), at[0], at[1], float(value(v, "size", 0.6)),
                              float(value(v, "drill", 0.3)), span, _net_of(v, name_to_num)))

    # Composants (« module » en KiCad 5, « footprint » ensuite) et leurs pastilles
    for fp in children(root, "footprint") + children(root, "module"):
        at = floats(fp, "at") or [0, 0]
        fx, fy = at[0], at[1]
        frot = at[2] if len(at) > 2 else 0.0
        ref = "?"
        for t in children(fp, "fp_text"):
            if len(t) > 2 and t[1] == "reference":
                ref = t[2]
        for p in children(fp, "property"):
            if len(p) > 2 and p[1] == "Reference":
                ref = p[2]
        for p in children(fp, "pad"):
            pat = floats(p, "at") or [0, 0]
            size = floats(p, "size") or [0, 0]
            lnode = child(p, "layers")
            players = _expand_layers(lnode[1:] if lnode else [], copper)
            ptype = p[2] if len(p) > 2 else "smd"
            if ptype in ("thru_hole", "np_thru_hole"):
                players = list(copper)
            if not players:
                continue
            dx, dy = _rotate(pat[0], pat[1], frot)
            # L'angle de la pastille dans le fichier inclut déjà celui du composant
            pangle = pat[2] if len(pat) > 2 else 0.0
            if ptype == "np_thru_hole":
                # (drill 1.2) ou (drill oval 21 1.1) : le trou peut être oblong
                drill = [v for v in (floats(p, "drill") or []) if v > 0] or size
                dw, dh = drill[0], drill[1] if len(drill) > 1 else drill[0]
                size = [max(size[0], dw), max(size[1] if len(size) > 1 else size[0], dh)]
            shape = p[3] if len(p) > 3 else "rect"
            h = size[1] if len(size) > 1 else size[0]
            corner = 0.0
            if shape == "roundrect":
                corner = float(value(p, "roundrect_rratio", 0.25)) * min(size[0], h)
            board.pads.append(Pad(len(board.pads), ref, str(p[1]), fx + dx, fy + dy,
                                  size[0], h, pangle, shape, players,
                                  0 if ptype == "np_thru_hole" else _net_of(p, name_to_num), corner))

    # Zones interdites aux pistes
    for z in children(root, "zone"):
        ko = child(z, "keepout")
        if ko is None:
            # Plan de cuivre : gardé pour savoir ce qu'il relie déjà (plugin KiCad)
            net = _net_of(z, name_to_num)
            lnode = child(z, "layers") or child(z, "layer")
            poly = child(z, "polygon")
            pts = child(poly, "pts") if poly else None
            if net and lnode and pts:
                xy = [(float(p[1]), float(p[2])) for p in pts[1:] if isinstance(p, list) and p[0] == "xy"]
                zl = _expand_layers(lnode[1:], copper)
                if len(xy) >= 3 and zl:
                    board.zones.append((net, zl, xy))
            continue
        tracks = any(isinstance(k, list) and k[0] == "tracks" and k[1] == "not_allowed" for k in ko[1:])
        vias = any(isinstance(k, list) and k[0] == "vias" and k[1] == "not_allowed" for k in ko[1:])
        if not (tracks or vias):
            continue
        lnode = child(z, "layers") or child(z, "layer")
        zl = _expand_layers(lnode[1:] if lnode else [], copper)
        poly = child(z, "polygon")
        pts = child(poly, "pts") if poly else None
        if not zl or not pts:
            continue
        xy = [(float(p[1]), float(p[2])) for p in pts[1:] if isinstance(p, list) and p[0] == "xy"]
        if len(xy) >= 3:
            board.keepouts.append(Keepout(zl, xy, tracks, vias))

    # Contour de la carte (Edge.Cuts) : contour extérieur, découpes intérieures, y compris celles
    # dessinées dans les composants. Gardé sous forme de petits segments droits.
    for g in _enfants_graphiques(root, "gr_"):
        board.edges += _edge_segments(g, lambda x, y: (x, y))
    for fp in children(root, "footprint") + children(root, "module"):
        at = floats(fp, "at") or [0, 0]
        fx, fy, frot = at[0], at[1], (at[2] if len(at) > 2 else 0.0)

        def vers_carte(x, y, fx=fx, fy=fy, frot=frot):
            dx, dy = _rotate(x, y, frot)
            return fx + dx, fy + dy
        for g in _enfants_graphiques(fp, "fp_"):
            board.edges += _edge_segments(g, vers_carte)
    if board.edges:
        xs = [v for s in board.edges for v in (s[0], s[2])]
        ys = [v for s in board.edges for v in (s[1], s[3])]
        board.outline = (min(xs), min(ys), max(xs), max(ys))
    # KiCad 10 n'a plus de numéros d'équipotentielle : on garde ceux attribués à la lecture
    for nom, num in name_to_num.items():
        board.nets.setdefault(num, nom)
    return board


def _enfants_graphiques(node, prefixe):
    out = []
    for kind in ("line", "rect", "arc", "poly", "circle", "curve"):
        out += [g for g in children(node, prefixe + kind) if value(g, "layer") == "Edge.Cuts"]
    return out


def _edge_segments(g, tf):
    """Segments (x1, y1, x2, y2) d'un élément graphique de Edge.Cuts, en coordonnées de la carte."""
    kind = g[0].split("_", 1)[1]
    pts = []
    st, en = floats(g, "start"), floats(g, "end")
    if kind == "line" and st and en:
        pts = [tuple(st), tuple(en)]
    elif kind == "rect" and st and en:
        pts = [(st[0], st[1]), (en[0], st[1]), (en[0], en[1]), (st[0], en[1]), (st[0], st[1])]
    elif kind == "arc":
        mi = floats(g, "mid")
        if st and mi and en:
            pts = _arc_points(tuple(st), tuple(mi), tuple(en), 5.0)
        elif st and en and value(g, "angle") is not None:
            # KiCad 5 : (start centre) (end point de départ) (angle degrés)
            cx, cy = st
            r = math.hypot(en[0] - cx, en[1] - cy)
            a0 = math.atan2(en[1] - cy, en[0] - cx)
            ang = math.radians(float(value(g, "angle")))
            n = max(2, int(abs(ang) / math.radians(5)) + 1)
            pts = [(cx + r * math.cos(a0 + ang * i / n), cy + r * math.sin(a0 + ang * i / n)) for i in range(n + 1)]
    elif kind == "circle":
        c = floats(g, "center") or st
        if c and en:
            r = math.hypot(en[0] - c[0], en[1] - c[1])
            pts = [(c[0] + r * math.cos(2 * math.pi * i / 72), c[1] + r * math.sin(2 * math.pi * i / 72)) for i in range(73)]
    elif kind in ("poly", "curve"):
        node = child(g, "pts")
        xy = [(float(p[1]), float(p[2])) for p in (node[1:] if node else []) if isinstance(p, list) and p[0] == "xy"]
        if kind == "curve" and len(xy) == 4:
            (ax, ay), (bx, by), (cx, cy), (dx, dy) = xy
            xy = [((1 - t) ** 3 * ax + 3 * (1 - t) ** 2 * t * bx + 3 * (1 - t) * t ** 2 * cx + t ** 3 * dx,
                   (1 - t) ** 3 * ay + 3 * (1 - t) ** 2 * t * by + 3 * (1 - t) * t ** 2 * cy + t ** 3 * dy)
                  for t in (i / 24 for i in range(25))]
        elif kind == "poly" and len(xy) >= 3:
            xy = xy + [xy[0]]
        pts = xy
    pts = [tf(x, y) for x, y in pts]
    return [(a[0], a[1], b[0], b[1]) for a, b in zip(pts, pts[1:])]


def interieur_carte(edges, x0, y0, W, H, cell):
    """Masque (H, W) des cases dont le centre est dans la carte, d'après le contour Edge.Cuts
    (règle pair-impair : un point est dedans s'il croise le contour un nombre impair de fois en
    allant vers la droite ; les découpes intérieures sont donc bien hors de la carte)."""
    import numpy as np
    cy = y0 + (np.arange(H) + 0.5) * cell
    cx = x0 + (np.arange(W) + 0.5) * cell
    parite = np.zeros((H, W), bool)
    for xa, ya, xb, yb in edges:
        if ya == yb:
            continue
        lo, hi = (ya, yb) if ya < yb else (yb, ya)
        i0 = int(np.searchsorted(cy, lo, side="left"))
        i1 = int(np.searchsorted(cy, hi, side="left"))     # lignes avec lo <= y < hi
        if i1 <= i0:
            continue
        rows = cy[i0:i1]
        xc = xa + (rows - ya) * (xb - xa) / (yb - ya)
        # cases à gauche du croisement : on inverse leur parité
        j = np.searchsorted(cx, xc, side="left")          # cx < xc pour les colonnes < j
        cols = np.arange(W)[None, :] < j[:, None]
        parite[i0:i1] ^= cols
    return parite
