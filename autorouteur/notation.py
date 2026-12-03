"""Notation d'une piste proposée par l'IA, comparée à votre piste d'origine.

La note va de 0 à 100 :
  * ressemblance : à quel point le tracé est proche du vôtre (forme et couches) ;
  * moins les pénalités : collisions, angles interdits (90° ou plus, angles non multiples de 45°),
    vias en trop ou en moins ;
  * fortement réduite si la piste n'arrive pas à destination.
Les réglages sont regroupés dans REGLAGES pour pouvoir les ajuster facilement.
"""
import math
import numpy as np

REGLAGES = {
    "echelle_ressemblance_mm": 0.3,   # écart moyen pour lequel la ressemblance tombe à 37 %
    "penalite_couche_mm": 1.0,        # un point sur la mauvaise couche compte comme 1 mm d'écart
    "pas_echantillonnage_mm": 0.1,
    "penalite_collision": 10.0,
    "penalite_angle_90": 10.0,        # virage de 90° ou plus
    "penalite_angle_hors_45": 5.0,    # direction qui n'est pas un multiple de 45°
    "penalite_via": 3.0,              # par via d'écart avec votre piste
    "facteur_non_arrivee": 0.3,       # la note est multipliée par ce facteur si la cible n'est pas atteinte
    "tolerance_angle_deg": 1.0,
}


# ------------------------------------------------------------------ obstacles

class Obstacles:
    """Tout ce qui est déjà sur la carte, rangé par couche, pour tester les collisions.

    Pistes, vias et pastilles rondes sont des « gélules » (segment + rayon) ; les autres
    pastilles sont des rectangles exacts. Les pistes, vias
    et pastilles des autres équipotentielles sont des obstacles ; la même équipotentielle
    a le droit de se toucher.
    """

    def __init__(self, board, exclude_segments=()):
        self.board = board
        self.clearance = board.clearance
        excl = set(exclude_segments)
        per_layer = {l: [] for l in board.copper_layers}
        for s in board.segments:
            if s.id not in excl:
                per_layer[s.layer].append((s.x1, s.y1, s.x2, s.y2, s.width / 2, s.net))
        for v in board.vias:
            for l in v.layers:
                per_layer[l].append((v.x, v.y, v.x, v.y, v.size / 2, v.net))
        rects = {l: [] for l in board.copper_layers}
        for p in board.pads:
            if p.shape in ("circle", "oval"):
                x1, y1, x2, y2, r = p.capsule()
                for l in p.layers:
                    per_layer[l].append((x1, y1, x2, y2, r, p.net))
            else:  # pastilles rectangulaires : forme exacte
                for l in p.layers:
                    rects[l].append(p.rect_arrondi() + (p.net,))
        self.arrays = {l: np.array(v, dtype=np.float64).reshape(-1, 6) for l, v in per_layer.items()}
        self.rects = {l: np.array(v, dtype=np.float64).reshape(-1, 8) for l, v in rects.items()}
        self.keepouts = board.keepouts
        self.outline = board.outline

    def violations(self, path, width, net, via_size=0.6):
        """Compte les violations d'isolement d'un tracé [[x, y, couche], ...]."""
        count = 0
        for a, b in zip(path, path[1:]):
            if a[2] != b[2]:
                count += self._check_points(np.array([[a[0], a[1]]]), via_size / 2, net,
                                            self._via_layers(a[2], b[2]))
                continue
            pts = _sample(a[0], a[1], b[0], b[1], 0.05)
            count += self._check_points(pts, width / 2, net, [a[2]])
        return count

    def _via_layers(self, la, lb):
        cu = self.board.copper_layers
        i, j = sorted((cu.index(la), cu.index(lb)))
        return cu[i:j + 1]

    def _check_points(self, pts, radius, net, layers):
        hits = 0
        xmin, ymin = pts.min(axis=0) - 5
        xmax, ymax = pts.max(axis=0) + 5
        for layer in layers:
            arr = self.arrays.get(layer)
            if arr is None or not len(arr):
                continue
            # Pré-filtre rapide sur une boîte englobante
            m = ((np.minimum(arr[:, 0], arr[:, 2]) < xmax) & (np.maximum(arr[:, 0], arr[:, 2]) > xmin) &
                 (np.minimum(arr[:, 1], arr[:, 3]) < ymax) & (np.maximum(arr[:, 1], arr[:, 3]) > ymin) &
                 (arr[:, 5] != net))
            sub = arr[m]
            if len(sub):
                d = _dist_points_segments(pts, sub[:, :4])
                limit = sub[:, 4][None, :] + radius + self.clearance - 1e-3
                hits += int(np.any(d < limit, axis=0).sum())
            rc = self.rects.get(layer)
            if rc is not None and len(rc):
                rc = rc[(rc[:, 7] != net) & (rc[:, 0] > xmin - 5) & (rc[:, 0] < xmax + 5) &
                        (rc[:, 1] > ymin - 5) & (rc[:, 1] < ymax + 5)]
                if len(rc):
                    q = pts[:, None, :] - rc[None, :, 0:2]
                    lx = q[..., 0] * rc[None, :, 2] + q[..., 1] * rc[None, :, 3]
                    ly = -q[..., 0] * rc[None, :, 3] + q[..., 1] * rc[None, :, 2]
                    dx = np.maximum(np.abs(lx) - rc[None, :, 4], 0)
                    dy = np.maximum(np.abs(ly) - rc[None, :, 5], 0)
                    d = np.sqrt(dx ** 2 + dy ** 2) - rc[None, :, 6]
                    hits += int(np.any(d < radius + self.clearance - 1e-3, axis=0).sum())
            for ko in self.keepouts:
                if layer in ko.layers and ko.tracks and any(_inside(p[0], p[1], ko.polygon) for p in pts[::5]):
                    hits += 1
        if self.outline:
            x0, y0, x1, y1 = self.outline
            if np.any((pts[:, 0] < x0) | (pts[:, 0] > x1) | (pts[:, 1] < y0) | (pts[:, 1] > y1)):
                hits += 1
        return hits


def _sample(x1, y1, x2, y2, step):
    n = max(1, int(math.ceil(math.hypot(x2 - x1, y2 - y1) / step)))
    t = np.linspace(0, 1, n + 1)
    return np.stack([x1 + (x2 - x1) * t, y1 + (y2 - y1) * t], axis=1)


def _dist_points_segments(pts, segs):
    """Distance de chaque point (N) à chaque segment (M) -> tableau N x M."""
    p = pts[:, None, :]
    a = segs[None, :, 0:2]
    b = segs[None, :, 2:4]
    ab = b - a
    l2 = (ab ** 2).sum(-1)
    t = np.where(l2 > 0, ((p - a) * ab).sum(-1) / np.where(l2 > 0, l2, 1), 0)
    t = np.clip(t, 0, 1)
    c = a + ab * t[..., None]
    return np.sqrt(((p - c) ** 2).sum(-1))


def _inside(x, y, poly):
    inside = False
    j = len(poly) - 1
    for i in range(len(poly)):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi + 1e-12) + xi:
            inside = not inside
        j = i
    return inside


# ------------------------------------------------------------------ géométrie du tracé

def resample(path, step):
    """Points régulièrement espacés le long d'un tracé, avec leur couche."""
    out = []
    for a, b in zip(path, path[1:]):
        if a[2] != b[2]:
            continue
        pts = _sample(a[0], a[1], b[0], b[1], step)
        out.extend((x, y, a[2]) for x, y in pts)
    if not out and path:
        out = [(path[0][0], path[0][1], path[0][2])]
    return out


def angle_stats(path, tol=REGLAGES["tolerance_angle_deg"]):
    """Compte les angles interdits d'un tracé.

    Renvoie (virages >= 90°, directions non multiples de 45°).
    """
    headings = []
    for a, b in zip(path, path[1:]):
        if a[2] != b[2]:
            headings.append(None)  # changement de couche : on repart à zéro
            continue
        if math.hypot(b[0] - a[0], b[1] - a[1]) < 1e-4:
            continue
        headings.append(math.degrees(math.atan2(b[1] - a[1], b[0] - a[0])))
    off45 = sum(1 for h in headings if h is not None and min(h % 45, 45 - h % 45) > tol)
    sharp = 0
    for h1, h2 in zip(headings, headings[1:]):
        if h1 is None or h2 is None:
            continue
        turn = abs((h2 - h1 + 180) % 360 - 180)
        if turn >= 90 - tol:
            sharp += 1
    return sharp, off45


def count_vias(path):
    return sum(1 for a, b in zip(path, path[1:]) if a[2] != b[2])


def similarity(candidate, reference, r=REGLAGES):
    """Écart moyen (mm) entre deux tracés, dans les deux sens (distance de chanfrein)."""
    step = r["pas_echantillonnage_mm"]
    A = resample(candidate, step)
    B = resample(reference, step)
    pa = np.array([[p[0], p[1]] for p in A])
    pb = np.array([[p[0], p[1]] for p in B])
    la = np.array([p[2] for p in A])
    lb = np.array([p[2] for p in B])
    d = np.sqrt(((pa[:, None, :] - pb[None, :, :]) ** 2).sum(-1))
    d = d + r["penalite_couche_mm"] * (la[:, None] != lb[None, :])
    return float((d.min(axis=1).mean() + d.min(axis=0).mean()) / 2)


# ------------------------------------------------------------------ note finale

def score(candidate, exercise, obstacles=None, r=REGLAGES):
    """Note (0 à 100) d'un tracé candidat pour un exercice. Renvoie un dict détaillé."""
    ref = exercise["path"] if isinstance(exercise, dict) else exercise.path
    width = exercise["width"] if isinstance(exercise, dict) else exercise.width
    net = exercise["net"] if isinstance(exercise, dict) else exercise.net

    ecart = similarity(candidate, ref, r)
    ressemblance = 100.0 * math.exp(-ecart / r["echelle_ressemblance_mm"])

    sharp, off45 = angle_stats(candidate)
    via_diff = abs(count_vias(candidate) - count_vias(ref))
    collisions = obstacles.violations(candidate, width, net) if obstacles is not None else 0

    end_ref = ref[-1]
    end_c = candidate[-1]
    dist_fin = math.hypot(end_c[0] - end_ref[0], end_c[1] - end_ref[1])
    arrive = dist_fin <= max(width, 0.2) and end_c[2] == end_ref[2]

    penalites = (r["penalite_collision"] * collisions + r["penalite_angle_90"] * sharp +
                 r["penalite_angle_hors_45"] * off45 + r["penalite_via"] * via_diff)
    note = max(0.0, ressemblance - penalites)
    if not arrive:
        note *= r["facteur_non_arrivee"]
    return {
        "note": round(note, 2),
        "ressemblance": round(ressemblance, 2),
        "ecart_moyen_mm": round(ecart, 3),
        "arrive": arrive,
        "distance_cible_mm": round(dist_fin, 3),
        "collisions": collisions,
        "virages_90_ou_plus": sharp,
        "directions_hors_45": off45,
        "ecart_vias": via_diff,
    }
