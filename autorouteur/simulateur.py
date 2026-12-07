"""Simulateur de routage : prépare chaque exercice sous forme de grilles et fait avancer
les têtes de piste pas à pas, pour toute une population de réseaux en même temps.

Vocabulaire
-----------
* « fenêtre » : la zone de la carte autour de l'exercice, découpée en cases de 0,1 mm ;
* « tête de piste » : le bout de la piste en train d'être tracée ;
* « emplacement de couche » : 0 = F.Cu, 1 = In1.Cu, 2 = In2.Cu, 3 = B.Cu
  (une carte 2 couches utilise seulement 0 et 3).

Ce que voit le réseau à chaque pas (voir `observe`) :
* une grille fine 32 x 32 (pas de 0,25 mm, soit 8 mm de côté) centrée sur la tête ;
* une grille large 32 x 32 (pas de 0,5 mm, soit 16 mm de côté) ;
* une grille globale 32 x 32 (pas de 2 mm, soit 64 mm de côté) ;
  chacune avec, pour chaque couche : zones interdites (autres équipotentielles + isolement,
  zones interdites, hors carte) et cuivre de la même équipotentielle ; plus le chevelu des
  connexions non routées, le dehors de la carte (contour Edge.Cuts réel, découpes comprises)
  et la position de la cible. Les obstacles y sont élargis de la demi-épaisseur de la piste
  + l'isolement : le réseau « voit » où l'axe de SA piste peut passer ;
* quelques nombres : direction et distance de la cible, couche actuelle et couche cible,
  direction actuelle, nombre de vias posés, largeur de piste, type de signal
  (déduit du nom de l'équipotentielle : masse, alimentation, horloge, paire différentielle, analogique, signal).

Les actions possibles : avancer dans l'une des 8 directions (multiples de 45°) d'un segment de
0,05, 0,1, 0,5 ou 2 mm (32 choix), ou poser un via vers une autre couche (3 choix). Les virages
de 90° ou plus et les segments qui violeraient l'isolement sont masqués : impossibles.
"""
import math
import random
import re

import numpy as np
from matplotlib.path import Path as MplPath
from scipy import ndimage
import torch

from . import pcb as pcbmod

CASE = 0.1          # mm, résolution des grilles internes
# Longueurs de segment au choix du réseau (mm). Un pas en diagonale avance de cette longueur
# en X ET en Y (comme une piste à 45° tracée sur une grille) : la tête reste toujours sur une
# grille de 0,05 mm partant du centre de la pastille de départ.
LONGUEURS = (0.05, 0.1, 0.5, 2.0)
GRILLE = 0.05       # mm, pas de la grille des positions (plus petite longueur)
PAS = 0.25          # mm, pas de référence : nombre max de pas d'un exercice, échantillonnage des notes
PAS_REF = 0.1       # mm, écart entre les points de votre tracé utilisés par la note et le professeur
# Format du réseau (entrées et actions), enregistré dans chaque modèle et chaque essai :
# 1 = 8 directions par pas de 0,25 mm ; 2 = 8 directions x 4 longueurs ;
# 3 = + contour réel de la carte (canal à part) et isolement en entrée.
# Un modèle d'un autre format ne peut pas servir (nombre de poids différent).
FORMAT_ACTIONS = 3
ANCIEN_FORMAT = ("modèle d'un ancien format (avant les longueurs de segment variables et le contour "
                 "de carte en entrée) : il ne marche plus avec le réseau actuel. Lancez un nouvel essai.")
# Ce que « voit » le réseau. Chaque vue = (nombre de cases de côté, taille d'une case en mm).
# Toutes les vues sont centrées sur la tête de piste.
VISIONS = {
    # 3 vues nettes : 8 mm à 0,25 mm, 16 mm à 0,5 mm, 64 mm à 2 mm
    "3vues": {"case": 0.25, "vues": [(32, 0.25), (32, 0.5), (32, 2.0)], "largeur": 1},
    # Plan « 90 », n°5 : réseau plus grand (2 fois plus de filtres et de neurones) et vue moyenne
    # élargie à 32 mm à 0,5 mm (64 x 64 cases), pour mieux planifier les pistes longues
    "3vues_l": {"case": 0.25, "vues": [(32, 0.25), (64, 0.5), (32, 2.0)], "largeur": 2},
    # une seule vue de 64 mm à 0,25 mm (256 x 256 cases)
    "unique_025": {"case": 0.25, "vues": [(256, 0.25)], "largeur": 2},
    # une seule vue de 64 mm à 0,1 mm (640 x 640 cases)
    "unique_01": {"case": 0.1, "vues": [(640, 0.1)], "largeur": 2},
    # 3 grandes vues : 64 mm à 0,1 mm, 120 mm à 0,1 mm, 220 mm à 0,5 mm (toute la carte)
    "3vues_xl": {"case": 0.1, "vues": [(640, 0.1), (1200, 0.1), (440, 0.5)], "largeur": 2},
    # vue précise de 50 mm à 0,05 mm (1000 x 1000) + vue d'ensemble de 220 mm à 0,5 mm (440 x 440)
    "precis": {"case": 0.05, "vues": [(1000, 0.05), (440, 0.5)], "largeur": 2},
}
VISION = "3vues"


def set_vision(nom):
    """Choisit la vision du réseau (voir VISIONS)."""
    global VISION
    if nom not in VISIONS:
        raise ValueError(f"Vision inconnue : {nom}. Choix possibles : {', '.join(VISIONS)}")
    VISION = nom


def vision():
    return VISIONS[VISION]
NB_COUCHES = 4
NB_DIRECTIONS = 8
NB_LONGUEURS = len(LONGUEURS)
NB_MOUVEMENTS = NB_DIRECTIONS * NB_LONGUEURS   # action a < NB_MOUVEMENTS : direction a % 8, longueur a // 8
NB_ACTIONS = NB_MOUVEMENTS + 3          # + via vers l'une des 3 autres couches
CANAUX_STATIQUES = 2 * NB_COUCHES + 2   # interdit x4, même équipotentielle x4, chevelu, hors carte
CANAL_HORS_CARTE = 2 * NB_COUCHES + 1
CANAUX = CANAUX_STATIQUES + 1           # + cible
TYPES_SIGNAL = ["signal", "masse", "alimentation", "horloge", "paire_differentielle", "analogique"]
# direction et distance de la cible (3), couche actuelle et couche cible (2 x 4), direction
# actuelle (9), vias posés, épaisseur de la piste, isolement, plusieurs couches (4), type de signal (6)
NB_SCALAIRES = 3 + NB_COUCHES * 2 + (NB_DIRECTIONS + 1) + 4 + len(TYPES_SIGNAL)
TOLERANCE_GRILLE = 0.05                 # mm, marge pour l'imprécision des cases
MARGE_ECHANTILLON = 0.005               # mm, couvre l'écart entre deux points de contrôle d'un segment
MARGE_EXACT = 0.2                       # mm : près d'un obstacle, la distance est calculée exactement
TUILE = 1.0                             # mm, côté des tuiles de l'index spatial des obstacles
MARGE_INDEX = 0.5                       # mm ajoutés au rayon de recherche de l'index (sécurité)
OBSTACLES_PAR_TUILE = 32                # au-delà, la tuile est « lourde » et traitée à part
COMPACTER_AU_DELA = 200_000             # points : au-delà, calcul exact seulement pour les points proches
ACCROCHAGE_MM = 0.8                     # distance à partir de laquelle on finit automatiquement sur la pastille
VIA_TAILLE = 0.6                        # mm, diamètre de via par défaut

_RE_TYPES = [
    ("masse", re.compile(r"^(/)?([ADP]?GND[A-Z0-9_]*|GND|VSS[A-Z0-9_]*|0V|MASSE|EARTH|CHASSIS|PE)$", re.I)),
    ("alimentation", re.compile(r"^(/)?(\+|-)|^(/)?(V(CC|DD|BUS|BAT|IN|OUT|SYS|REG|MOT)[A-Z0-9_.]*|[0-9]+V[0-9]*[A-Z0-9_]*|PWR[A-Z0-9_]*)$|VCC|VDD", re.I)),
    ("horloge", re.compile(r"CLK|SCK|SCLK|XTAL|OSC|XIN|XOUT|MCLK|BCLK", re.I)),
    ("paire_differentielle", re.compile(r"(_|-)(P|N|DP|DM)$|D[+-]$|[+-]$|CAN_?[HL]$|USB_?D[PMN+-]|(TX|RX)[DP]?[+-]$|_(TXP|TXN|RXP|RXN)$", re.I)),
    ("analogique", re.compile(r"AIN|ADC|VREF|SENSE|ANA|^AN[0-9]|_AN[0-9]|NTC|THERM", re.I)),
]


def type_signal(nom):
    """Classe une équipotentielle d'après son nom (index dans TYPES_SIGNAL)."""
    nom = (nom or "").split("/")[-1] if "/" in (nom or "") and not (nom or "").startswith("Net-(") else (nom or "")
    if nom.startswith("Net-(") or nom.startswith("unconnected"):
        return 0
    for t, rx in _RE_TYPES:
        if rx.search(nom):
            return TYPES_SIGNAL.index(t)
    return 0


# Directions : angle k*45°, Y vers le bas comme dans KiCad (vecteurs unitaires)
DIRS = torch.tensor([[math.cos(k * math.pi / 4), math.sin(k * math.pi / 4)] for k in range(8)])
# Déplacement d'un pas « de longueur 1 » : (1, 0) en axe, (1, 1) en diagonale
DEPL = torch.round(DIRS / DIRS.abs().max(-1, keepdim=True).values)
# Vecteurs des NB_MOUVEMENTS actions de déplacement (NB_MOUVEMENTS, 2)
MOUVEMENTS = torch.cat([DEPL * l for l in LONGUEURS])
# Points de contrôle « grossiers » de l'isolement le long de chaque direction, en pas de grille
# (0,05 mm en X/Y) : chaque longueur possible en fait partie (voir Lot._rayons_libres).
POINTS_GROSSIERS = [1, 2, 5, 10, 15, 20, 25, 30, 35, 40]
MARGE_CERTIFICAT = 0.08   # mm retirés aux distances avant de déclarer un intervalle libre sans contrôle fin


def emplacement(layer, copper):
    """Numéro d'emplacement (0..3) d'une couche cuivre, ou None si la carte a plus de 4 couches."""
    i = copper.index(layer)
    if layer == "F.Cu":
        return 0
    if layer == "B.Cu":
        return 3
    return i if i <= 2 else None


# ===================================================================== préparation d'un exercice

def _fill_capsule(mask, x0, y0, x1, y1, x2, y2, r, cell=CASE):
    H, W = mask.shape
    ja = int(max(0, math.floor((min(x1, x2) - r - x0) / cell)))
    jb = int(min(W, math.ceil((max(x1, x2) + r - x0) / cell) + 1))
    ia = int(max(0, math.floor((min(y1, y2) - r - y0) / cell)))
    ib = int(min(H, math.ceil((max(y1, y2) + r - y0) / cell) + 1))
    if ja >= jb or ia >= ib:
        return
    xs = x0 + (np.arange(ja, jb) + 0.5) * cell
    ys = y0 + (np.arange(ia, ib) + 0.5) * cell
    X, Y = xs[None, :], ys[:, None]      # diffusion numpy : plus rapide que meshgrid
    vx, vy = x2 - x1, y2 - y1
    l2 = vx * vx + vy * vy
    if l2 > 0:
        t = np.clip(((X - x1) * vx + (Y - y1) * vy) / l2, 0, 1)
    else:
        t = 0
    d2 = (X - x1 - t * vx) ** 2 + (Y - y1 - t * vy) ** 2
    mask[ia:ib, ja:jb] |= d2 <= r * r


def _fill_pad(mask, x0, y0, p, cell=CASE, grow=0.0):
    if p.shape in ("circle", "oval"):
        x1, y1, x2, y2, r = p.capsule()
        _fill_capsule(mask, x0, y0, x1, y1, x2, y2, r + grow, cell)
        return
    H, W = mask.shape
    r = math.hypot(p.w, p.h) / 2 + grow
    ja, jb = int(max(0, (p.x - r - x0) // cell)), int(min(W, (p.x + r - x0) // cell + 2))
    ia, ib = int(max(0, (p.y - r - y0) // cell)), int(min(H, (p.y + r - y0) // cell + 2))
    if ja >= jb or ia >= ib:
        return
    X = (x0 + (np.arange(ja, jb) + 0.5) * cell)[None, :]
    Y = (y0 + (np.arange(ia, ib) + 0.5) * cell)[:, None]
    a = math.radians(p.angle)
    px, py = X - p.x, Y - p.y
    lx = px * math.cos(a) - py * math.sin(a)
    ly = px * math.sin(a) + py * math.cos(a)
    mask[ia:ib, ja:jb] |= (np.abs(lx) <= p.w / 2 + grow) & (np.abs(ly) <= p.h / 2 + grow)


def _fill_polygon(mask, x0, y0, poly, cell=CASE):
    H, W = mask.shape
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    ja, jb = int(max(0, (min(xs) - x0) // cell)), int(min(W, (max(xs) - x0) // cell + 2))
    ia, ib = int(max(0, (min(ys) - y0) // cell)), int(min(H, (max(ys) - y0) // cell + 2))
    if ja >= jb or ia >= ib:
        return
    X, Y = np.meshgrid(x0 + (np.arange(ja, jb) + 0.5) * cell, y0 + (np.arange(ia, ib) + 0.5) * cell)
    inside = MplPath(poly).contains_points(np.stack([X.ravel(), Y.ravel()], 1)).reshape(X.shape)
    mask[ia:ib, ja:jb] |= inside


class Probleme:
    """Un exercice prêt pour le simulateur (grilles numpy + infos)."""

    def __init__(self, **kw):
        self.__dict__.update(kw)


def hors_carte(board, x0, y0, W, H, cell, points_dedans=()):
    """Cases (H, W) hors de la carte : à l'extérieur du contour Edge.Cuts ou dans une découpe.
    Si le contour est incomplet (un point de la piste tombe « dehors »), on se rabat sur le
    rectangle englobant du contour. Sans contour : rien n'est hors carte."""
    cx = x0 + (np.arange(W) + 0.5) * cell
    cy = y0 + (np.arange(H) + 0.5) * cell
    if board.edges:
        dedans = pcbmod.interieur_carte(board.edges, x0, y0, W, H, cell)
        ok = True
        for px, py in points_dedans:
            i, j = int((py - y0) / cell), int((px - x0) / cell)
            if 0 <= i < H and 0 <= j < W and not dedans[i, j]:
                ok = False
                break
        if ok:
            return ~dedans
    if board.outline:
        bx0, by0, bx1, by1 = board.outline
        return (cy[:, None] < by0) | (cy[:, None] > by1) | (cx[None, :] < bx0) | (cx[None, :] > bx1)
    return np.zeros((H, W), bool)


def preparer(board, ex, autres_exercices=(), nb_retires=0, rng=None, marge=None):
    """Transforme un exercice en grilles pour le simulateur.

    `autres_exercices` : les autres exercices de la même carte. `nb_retires` d'entre eux,
    tirés au hasard, sont retirés en plus de la piste à router et remplacés par leur
    chevelu, pour imiter une carte plus ou moins avancée dans le routage.
    `nb_retires="aleatoire"` : 20 % des fois aucune, sinon un nombre tiré entre 1 et toutes.
    """
    rng = rng or random.Random()
    copper = board.copper_layers
    slots = {l: emplacement(l, copper) for l in copper}
    path = ex["path"]
    width = ex["width"]
    net = ex["net"]
    clr = board.clearance

    xs = [p[0] for p in path]
    ys = [p[1] for p in path]
    diag = math.hypot(max(xs) - min(xs), max(ys) - min(ys))
    m = marge if marge is not None else 4.0 + 0.3 * diag
    x0, y0 = min(xs) - m, min(ys) - m
    x1, y1 = max(xs) + m, max(ys) + m
    W = int(math.ceil((x1 - x0) / CASE))
    H = int(math.ceil((y1 - y0) / CASE))

    hidden = set(ex["segment_ids"])
    chevelu = []
    autres = [o for o in autres_exercices if o["index"] != ex["index"]]
    if nb_retires == "aleatoire":
        nb_retires = 0 if (not autres or rng.random() < 0.2) else rng.randint(1, len(autres))
    for o in rng.sample(autres, min(int(nb_retires), len(autres))):
        hidden.update(o["segment_ids"])
        chevelu.append((o["start"]["x"], o["start"]["y"], o["end"]["x"], o["end"]["y"]))

    # Cuivre des autres équipotentielles : gardé en géométrie exacte (pas de cases) pour que
    # le contrôle d'isolement soit précis au micromètre, même entre des pastilles fines.
    #   gélules : (x1, y1, x2, y2, rayon) -> pistes, vias, pastilles rondes ou oblongues
    #   rectangles : (cx, cy, ux, uy, demi-largeur, demi-hauteur, rayon des coins) -> autres pastilles
    zones = np.zeros((NB_COUCHES, H, W), bool)    # zones interdites et hors carte
    meme = np.zeros((NB_COUCHES, H, W), bool)     # cuivre de la même équipotentielle
    autre = np.zeros((NB_COUCHES, H, W), bool)    # cuivre des autres (grille rapide, pour un tri préalable)
    caps, rects = [], []
    portee = width / 2 + clr + 1.0
    bbox = (x0 - portee - 3, y0 - portee - 3, x1 + portee + 3, y1 + portee + 3)

    def near(ax, ay, bx=None, by=None):
        bx = ax if bx is None else bx
        by = ay if by is None else by
        return not (max(ax, bx) < bbox[0] or min(ax, bx) > bbox[2] or max(ay, by) < bbox[1] or min(ay, by) > bbox[3])

    def couches(names):
        m = [0.0] * NB_COUCHES
        for l in names:
            k = slots.get(l)
            if k is not None:
                m[k] = 1.0
        return m

    for sg in board.segments:
        if sg.id in hidden or not near(sg.x1, sg.y1, sg.x2, sg.y2):
            continue
        k = slots.get(sg.layer)
        if k is None:
            continue
        if sg.net == net:
            _fill_capsule(meme[k], x0, y0, sg.x1, sg.y1, sg.x2, sg.y2, sg.width / 2)
        else:
            caps.append([sg.x1, sg.y1, sg.x2, sg.y2, sg.width / 2] + couches([sg.layer]))
            _fill_capsule(autre[k], x0, y0, sg.x1, sg.y1, sg.x2, sg.y2, sg.width / 2)
    for v in board.vias:
        if not near(v.x, v.y):
            continue
        if v.net == net:
            for l in v.layers:
                k = slots.get(l)
                if k is not None:
                    _fill_capsule(meme[k], x0, y0, v.x, v.y, v.x, v.y, v.size / 2)
        else:
            caps.append([v.x, v.y, v.x, v.y, v.size / 2] + couches(v.layers))
            for l in v.layers:
                k = slots.get(l)
                if k is not None:
                    _fill_capsule(autre[k], x0, y0, v.x, v.y, v.x, v.y, v.size / 2)
    for pd in board.pads:
        if not near(pd.x, pd.y):
            continue
        if pd.net == net and pd.net != 0:
            for l in pd.layers:
                k = slots.get(l)
                if k is not None:
                    _fill_pad(meme[k], x0, y0, pd)
        else:
            if pd.shape in ("circle", "oval"):
                caps.append(list(pd.capsule()) + couches(pd.layers))
            else:
                rects.append(list(pd.rect_arrondi()) + couches(pd.layers))
            for l in pd.layers:
                k = slots.get(l)
                if k is not None:
                    _fill_pad(autre[k], x0, y0, pd)
    for ko in board.keepouts:
        if not ko.tracks:
            continue
        for l in ko.layers:
            k = slots.get(l)
            if k is not None:
                _fill_polygon(zones[k], x0, y0, ko.polygon)
    # Bord de carte : le contour réel (Edge.Cuts), découpes comprises. L'isolement au bord est
    # celui de la carte (min_copper_edge_clearance) s'il est plus grand que celui des pistes.
    pts_piste = [(p[0], p[1]) for p in path]
    clr_bord = board.edge_clearance if board.edge_clearance is not None else clr
    dehors = hors_carte(board, x0, y0, W, H, CASE, pts_piste)
    if clr_bord > clr and dehors.any():
        dehors = ndimage.distance_transform_edt(~dehors) * CASE < (clr_bord - clr)
    zones |= dehors[None]

    valid = np.zeros(NB_COUCHES, bool)
    for l, k in slots.items():
        if k is not None:
            valid[k] = True
    # Couches absentes : tout est interdit
    zones[~valid] = True

    # Distance (mm) aux zones interdites et au bord de carte, couche par couche
    big = 1e3
    dist = np.stack([ndimage.distance_transform_edt(~zones[k]) * CASE if zones[k].any() else np.full((H, W), big)
                     for k in range(NB_COUCHES)])
    dist = np.where(np.stack([zones[k].all() for k in range(NB_COUCHES)])[:, None, None], 0.0, dist).astype(np.float32)
    # Grille rapide de distance au cuivre des autres : sert seulement à savoir où le calcul exact est utile
    dist_cuivre = np.stack([ndimage.distance_transform_edt(~autre[k]) * CASE if autre[k].any() else np.full((H, W), big)
                            for k in range(NB_COUCHES)]).astype(np.float32)
    caps = np.array(caps, np.float32).reshape(-1, 5 + NB_COUCHES)
    rects = np.array(rects, np.float32).reshape(-1, 7 + NB_COUCHES)

    # --- Grille de vision : cases de la taille choisie (voir VISIONS), qui couvre la fenêtre
    # + la moitié de la plus grande vue de chaque côté. C'est elle que « regarde » le réseau.
    def raster_vision(CASE_GROSSE, cm):
        gx0, gy0 = x0 - cm, y0 - cm
        GW = int(math.ceil((x1 - x0 + 2 * cm) / CASE_GROSSE))
        GH = int(math.ceil((y1 - y0 + 2 * cm) / CASE_GROSSE))
        grosse = np.zeros((CANAUX_STATIQUES, GH, GW), bool)
        marge_case = CASE_GROSSE * 0.71  # une case est marquée dès qu'un objet la touche (même fin)
        besoin = width / 2 + clr
        gb = (gx0 - 3, gy0 - 3, gx0 + GW * CASE_GROSSE + 3, gy0 + GH * CASE_GROSSE + 3)

        def gnear(ax, ay, bx, by):
            return not (max(ax, bx) < gb[0] or min(ax, bx) > gb[2] or max(ay, by) < gb[1] or min(ay, by) > gb[3])

        for sgt in board.segments:
            k = slots.get(sgt.layer)
            if sgt.id in hidden or k is None or not gnear(sgt.x1, sgt.y1, sgt.x2, sgt.y2):
                continue
            same = sgt.net == net
            _fill_capsule(grosse[NB_COUCHES + k] if same else grosse[k], gx0, gy0, sgt.x1, sgt.y1, sgt.x2, sgt.y2,
                          sgt.width / 2 + marge_case + (0 if same else besoin), CASE_GROSSE)
        for v in board.vias:
            if not gnear(v.x, v.y, v.x, v.y):
                continue
            same = v.net == net
            for l in v.layers:
                k = slots.get(l)
                if k is not None:
                    _fill_capsule(grosse[NB_COUCHES + k] if same else grosse[k], gx0, gy0, v.x, v.y, v.x, v.y,
                                  v.size / 2 + marge_case + (0 if same else besoin), CASE_GROSSE)
        for pd in board.pads:
            if not gnear(pd.x, pd.y, pd.x, pd.y):
                continue
            same = pd.net == net and pd.net != 0
            for l in pd.layers:
                k = slots.get(l)
                if k is not None:
                    _fill_pad(grosse[NB_COUCHES + k] if same else grosse[k], gx0, gy0, pd, CASE_GROSSE,
                              marge_case + (0 if same else besoin))
        for ko in board.keepouts:
            if ko.tracks:
                for l in ko.layers:
                    k = slots.get(l)
                    if k is not None:
                        _fill_polygon(grosse[k], gx0, gy0, ko.polygon, CASE_GROSSE)
        # Bord de carte : canal à part (le réseau voit le contour), et dans les zones interdites,
        # élargi comme les autres obstacles de l'épaisseur de la piste + l'isolement au bord
        dehors_g = hors_carte(board, gx0, gy0, GW, GH, CASE_GROSSE, pts_piste)
        grosse[CANAL_HORS_CARTE] = dehors_g
        if dehors_g.any():
            proche_bord = ndimage.distance_transform_edt(~dehors_g) * CASE_GROSSE < width / 2 + clr_bord + marge_case - CASE_GROSSE / 2
            grosse[:NB_COUCHES] |= (dehors_g | proche_bord)[None]
        grosse[:NB_COUCHES][~valid] = True
        for (ax, ay, bx, by) in chevelu:
            _fill_capsule(grosse[2 * NB_COUCHES], gx0, gy0, ax, ay, bx, by, marge_case, CASE_GROSSE)
        return grosse, (gx0, gy0)

    # Une grille par taille de case utilisée dans les vues
    rasters = {}
    for cell in sorted({c for _, c in vision()["vues"]}):
        cm = max(n * c for n, c in vision()["vues"] if c == cell) / 2 + 2.0
        rasters[cell] = raster_vision(cell, cm)

    start_slot = slots[path[0][2]]
    end_slot = slots[path[-1][2]]
    tx, ty = path[-1][0], path[-1][1]
    # Couches acceptées à l'arrivée : celle de votre piste, ou toute couche où la pastille cible existe
    ok_end = np.zeros(NB_COUCHES, bool)
    ok_end[end_slot] = True
    ti, tj = int((ty - y0) / CASE), int((tx - x0) / CASE)
    if 0 <= ti < H and 0 <= tj < W and ex["end"]["kind"] == "pastille":
        ok_end |= meme[:, ti, tj] & valid

    ref = []
    for a, b in zip(path, path[1:]):
        if a[2] != b[2]:
            continue
        n = max(1, int(math.ceil(math.hypot(b[0] - a[0], b[1] - a[1]) / PAS_REF)))
        for i in range(n + 1):
            t = i / n
            ref.append((a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, slots[a[2]]))
    ref = np.array(ref, np.float32)

    via_sizes = [board.vias[i].size for i in ex["via_ids"]] or [VIA_TAILLE]
    return Probleme(
        board=board.name, index=ex["index"], origin=(x0, y0), shape=(H, W),
        dist=dist, dist_cuivre=dist_cuivre, meme=meme, caps=caps, rects=rects, valid=valid,
        start=(path[0][0], path[0][1]), start_slot=start_slot,
        target=(tx, ty), end_slot=end_slot, ok_end=ok_end,
        width=width, clearance=clr, via_radius=max(via_sizes) / 2,
        ref=ref, ref_vias=sum(1 for a, b in zip(path, path[1:]) if a[2] != b[2]),
        ref_length=ex["length"], net_name=ex["net_name"],
        rasters=rasters, type_signal=type_signal(ex["net_name"]),
    )


# ===================================================================== simulation en lot

class Lot:
    """Plusieurs exercices empilés sur le même appareil (GPU ou CPU)."""

    def __init__(self, problemes, device):
        self.p = problemes
        self.device = device
        E = len(problemes)
        H = max(pb.shape[0] for pb in problemes) + 2
        W = max(pb.shape[1] for pb in problemes) + 2
        H += (-H) % 10
        W += (-W) % 10
        self.H, self.W = H, W
        # Distances au cuivre des autres équipotentielles (décalées d'une case : bordure interdite)
        dist = np.zeros((E, NB_COUCHES, H, W), np.float32)
        distc = np.zeros((E, NB_COUCHES, H, W), np.float32)
        for e, pb in enumerate(problemes):
            h, w = pb.shape
            dist[e, :, 1:h + 1, 1:w + 1] = pb.dist
            distc[e, :, 1:h + 1, 1:w + 1] = pb.dist_cuivre
        self.dist = torch.from_numpy(dist).to(device)
        self.dist_c = torch.from_numpy(distc).to(device)
        # Obstacles exacts, rangés par couche : (couches, E, M, 5) gélules et (couches, E, M, 7)
        # rectangles. Les lignes en trop sont des obstacles « très loin » ; la dernière ligne en
        # est toujours un : c'est la case vide des listes de l'index spatial.
        LOIN = 1e6
        self.origin = torch.tensor([[pb.origin[0] - CASE, pb.origin[1] - CASE] for pb in problemes],
                                   dtype=torch.float32, device=device)
        self.seuil_exact = float(max(max(pb.width / 2, pb.via_radius) + pb.clearance for pb in problemes)) + MARGE_EXACT
        self.Ht = int(math.ceil(H * CASE / TUILE)) + 1
        self.Wt = int(math.ceil(W * CASE / TUILE)) + 1
        cl = [[pb.caps[pb.caps[:, 5 + k] > 0, :5] for pb in problemes] for k in range(NB_COUCHES)]
        rl = [[pb.rects[pb.rects[:, 7 + k] > 0, :7] for pb in problemes] for k in range(NB_COUCHES)]
        mc = max(len(c) for l in cl for c in l) + 1
        mr = max(len(r) for l in rl for r in l) + 1
        C = np.zeros((NB_COUCHES, E, mc, 5), np.float32)
        C[..., :4] = LOIN
        R = np.zeros((NB_COUCHES, E, mr, 7), np.float32)
        R[..., :2] = LOIN
        R[..., 2] = 1
        for k in range(NB_COUCHES):
            for e in range(E):
                C[k, e, :len(cl[k][e])] = cl[k][e]
                R[k, e, :len(rl[k][e])] = rl[k][e]
        self.caps = torch.from_numpy(C).to(device)
        self.rects = torch.from_numpy(R).to(device)
        # Boîtes englobantes (coin bas, coin haut) pour l'index spatial
        a, b, r = self.caps[..., 0:2], self.caps[..., 2:4], self.caps[..., 4:5]
        self.tuiles_c, self.lourd_c, self.table_c = self._index_spatial(
            torch.minimum(a, b) - r, torch.maximum(a, b) + r, a[..., 0] < LOIN / 2)
        ux, uy = self.rects[..., 2].abs(), self.rects[..., 3].abs()
        hx, hy, rr = self.rects[..., 4], self.rects[..., 5], self.rects[..., 6]
        ext = torch.stack([ux * hx + uy * hy + rr, uy * hx + ux * hy + rr], -1)
        ctr = self.rects[..., 0:2]
        self.tuiles_r, self.lourd_r, self.table_r = self._index_spatial(ctr - ext, ctr + ext, ctr[..., 0] < LOIN / 2)
        self.a_des_tuiles_lourdes = self.table_c is not None or self.table_r is not None
        # Grilles de vision : une par taille de case utilisée dans les vues
        self.vues = []
        grilles = {}
        for cell in sorted({c for _, c in vision()["vues"]}):
            GH = max(pb.rasters[cell][0].shape[1] for pb in problemes)
            GW = max(pb.rasters[cell][0].shape[2] for pb in problemes)
            gros = np.zeros((E, GH, GW, CANAUX_STATIQUES), np.uint8)
            gros[..., :NB_COUCHES] = 1  # hors de la zone connue : interdit
            gros[..., CANAL_HORS_CARTE] = 1
            for e, pb in enumerate(problemes):
                r = pb.rasters[cell][0]
                gros[e, :r.shape[1], :r.shape[2]] = np.moveaxis(r, 0, -1)
            orig = torch.tensor([pb.rasters[cell][1] for pb in problemes], dtype=torch.float32, device=device)
            grilles[cell] = (torch.from_numpy(gros).to(device), orig)
        for n, c in vision()["vues"]:
            o = (torch.arange(n, device=device) - (n - 1) / 2) * c
            grid, orig = grilles[c]
            self.vues.append((grid, c, torch.stack(torch.meshgrid(o, o, indexing="ij"), -1), orig))
        self.type_signal = torch.tensor([pb.type_signal for pb in problemes], device=device)
        f = lambda v: torch.tensor(v, dtype=torch.float32, device=device)
        self.start = f([pb.start for pb in problemes])
        self.target = f([pb.target for pb in problemes])
        self.width = f([pb.width for pb in problemes])
        self.clr = f([pb.clearance for pb in problemes])
        self.via_r = f([pb.via_radius for pb in problemes])
        self.start_slot = torch.tensor([pb.start_slot for pb in problemes], device=device)
        self.end_slot = torch.tensor([pb.end_slot for pb in problemes], device=device)
        self.ok_end = torch.from_numpy(np.stack([pb.ok_end for pb in problemes])).to(device)
        self.valid = torch.from_numpy(np.stack([pb.valid for pb in problemes])).to(device)
        self.ref_vias = f([pb.ref_vias for pb in problemes])
        # self.seuil_exact (calculé plus haut) : au-delà de cette distance lue sur la grille
        # rapide, aucun contrôle ne peut échouer
        M = max(len(pb.ref) for pb in problemes)
        ref = np.zeros((E, M, 3), np.float32)
        ref_mask = np.zeros((E, M), bool)
        for e, pb in enumerate(problemes):
            ref[e, :len(pb.ref)] = pb.ref
            ref_mask[e, :len(pb.ref)] = True
        self.ref = torch.from_numpy(ref).to(device)
        self.ref_mask = torch.from_numpy(ref_mask).to(device)
        self.max_steps = int(min(800, max(2 * pb.ref_length / PAS + 40 for pb in problemes)))

        self.dirs = DIRS.to(device)
        self.mouvements = MOUVEMENTS.to(device)
        # Contrôle de l'isolement des déplacements (voir _rayons_libres), en pas de grille de 0,05 mm
        fin_g = torch.tensor(POINTS_GROSSIERS)
        debut_g = torch.cat([torch.zeros(1, dtype=torch.long), fin_g[:-1]])
        self.depl = DEPL.to(device)
        self.grossier = (DEPL[:, None, :] * GRILLE * fin_g[None, :, None]).to(device)          # (8, C, 2)
        self.ecart_grossier = (DEPL.norm(dim=-1)[:, None] * GRILLE * (fin_g - debut_g)[None]).to(device)  # (8, C)
        self.debut_grossier = debut_g.float().to(device)
        nf = int((fin_g - debut_g).max()) - 1
        fins = torch.full((len(fin_g), max(1, nf)), -1.0)
        for i, (a, b) in enumerate(zip(debut_g.tolist(), fin_g.tolist())):
            fins[i, :b - a - 1] = torch.arange(1, b - a).float()
        self.fins = fins.to(device)
        self.idx_longueurs = torch.tensor([POINTS_GROSSIERS.index(int(round(l / GRILLE))) for l in LONGUEURS], device=device)

    # --------------------------------------------------------------- index spatial

    def _index_spatial(self, lo, hi, reel):
        """Range les obstacles par tuiles de TUILE mm. lo, hi (couches, E, M, 2) : boîtes
        englobantes ; reel (couches, E, M) : faux pour les lignes de remplissage.

        Pour chaque tuile, on garde les numéros des obstacles qui peuvent être à moins de
        `seuil_exact + MARGE_INDEX` d'un point de la tuile, complétés par M - 1 (l'obstacle « très
        loin »). Tous les obstacles assez proches pour compter sont dans la liste, donc les
        contrôles d'isolement donnent exactement le même résultat qu'en testant toute la carte.

        Renvoie :
          - listes (couches, E, Ht, Wt, K) avec K <= OBSTACLES_PAR_TUILE ;
          - lourd (couches, E, Ht, Wt) : -1, ou la ligne de `table` pour les rares tuiles qui ont
            plus d'obstacles (une zone remplie découpée en nombreux segments, par exemple) ;
          - table (nb tuiles lourdes, K lourd) : leurs listes complètes (None s'il n'y en a pas)."""
        L, E, M = lo.shape[:3]
        rayon = self.seuil_exact + MARGE_INDEX
        o = self.origin[None, :, None, :]
        t0 = torch.floor((lo - rayon - o) / TUILE).clamp(-1, 1e6).long()
        t1 = torch.floor((hi + rayon - o) / TUILE).clamp(-1, 1e6).long()
        t0[..., 0].clamp_(0, self.Wt - 1)
        t1[..., 0].clamp_(0, self.Wt - 1)
        t0[..., 1].clamp_(0, self.Ht - 1)
        t1[..., 1].clamp_(0, self.Ht - 1)
        xs = torch.arange(self.Wt, device=self.device)[:, None]
        ys = torch.arange(self.Ht, device=self.device)[:, None]
        reel = reel.clone()
        reel[..., M - 1] = False
        listes = []
        for k in range(L):
            for e in range(E):
                xin = (t0[k, e, :, 0] <= xs) & (xs <= t1[k, e, :, 0]) & reel[k, e]   # (Wt, M)
                yin = (t0[k, e, :, 1] <= ys) & (ys <= t1[k, e, :, 1])                # (Ht, M)
                m = yin[:, None, :] & xin[None, :, :]                                # (Ht, Wt, M)
                K = max(1, int(m.sum(-1).max()))
                mf = m.to(torch.float16 if m.is_cuda else torch.float32)
                idx = torch.topk(mf, K, dim=-1, sorted=True).indices   # les vrais obstacles en tête
                listes.append(torch.where(m.gather(-1, idx), idx, torch.full_like(idx, M - 1)))
        K = min(OBSTACLES_PAR_TUILE, max(l.shape[-1] for l in listes))
        out = torch.full((L, E, self.Ht, self.Wt, K), M - 1, dtype=torch.long, device=self.device)
        lourd = torch.full((L, E, self.Ht, self.Wt), -1, dtype=torch.long, device=self.device)
        lignes = []
        for i, l in enumerate(listes):
            out[i // E, i % E, ..., :min(K, l.shape[-1])] = l[..., :K]
            if l.shape[-1] > K:
                trop = (l != M - 1).sum(-1) > K                       # (Ht, Wt)
                ty, tx = trop.nonzero(as_tuple=True)
                lourd[i // E, i % E, ty, tx] = torch.arange(len(ty), device=self.device) + sum(len(x) for x in lignes)
                lignes.append(l[ty, tx])
        if not lignes:
            return out, lourd, None
        Kl = max(x.shape[-1] for x in lignes)
        table = torch.cat([torch.nn.functional.pad(x, (0, Kl - x.shape[-1]), value=M - 1) for x in lignes])
        return out, lourd, table

    def _tuile(self, pos):
        """Indices (ty, tx) de la tuile de chaque point. pos (..., 2), origine par exercice déjà retirée."""
        ty = torch.floor(pos[..., 1] / TUILE).clamp(-1, 1e6).long().clamp(0, self.Ht - 1)
        tx = torch.floor(pos[..., 0] / TUILE).clamp(-1, 1e6).long().clamp(0, self.Wt - 1)
        return ty, tx

    # --------------------------------------------------------------- observation

    def _gather(self, grid, cell, pos, offsets, origin=None):
        """Lit la grille autour de chaque tête. pos (E, P, 2) -> (E, P, n, n, C)."""
        E, P = pos.shape[:2]
        n = offsets.shape[0]
        origin = self.origin if origin is None else origin
        rel = pos - origin[:, None, :]                           # (E, P, 2) en mm, x puis y
        Hc, Wc = grid.shape[1], grid.shape[2]
        iy = torch.floor((rel[..., 1, None, None] + offsets[..., 0]) / cell).long().clamp(0, Hc - 1)
        ix = torch.floor((rel[..., 0, None, None] + offsets[..., 1]) / cell).long().clamp(0, Wc - 1)
        e = torch.arange(E, device=self.device)[:, None, None, None].expand(E, P, n, n)
        return grid[e, iy, ix]

    def observe(self, st, p0=0, p1=None):
        """Ce que voient les individus p0 à p1 : liste de vues (E, p, C, n, n) et nombres (E, p, NB_SCALAIRES)."""
        pos = st["pos"][:, p0:p1]
        E, P = pos.shape[:2]

        def cible(off, sigma):
            pts = pos[..., None, None, :] + off.flip(-1)            # (E, P, n, n, [x, y])
            d2 = ((pts - self.target[:, None, None, None, :]) ** 2).sum(-1)
            return torch.exp(-d2 / (2 * sigma ** 2))[..., None]

        vues = []
        for grid, cell, off, orig in self.vues:
            v = self._gather(grid, cell, pos, off, orig).float()
            sigma = max(0.5, off.shape[0] * cell / 16)
            vues.append(torch.cat([v, cible(off, sigma)], -1).permute(0, 1, 4, 2, 3))

        to_t = self.target[:, None, :] - pos
        d = to_t.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        oh = lambda idx, n: torch.nn.functional.one_hot(idx, n).float()
        scal = torch.cat([
            to_t / d, torch.log1p(d),
            oh(st["slot"][:, p0:p1], NB_COUCHES), oh(self.end_slot[:, None].expand(E, P), NB_COUCHES),
            oh(st["heading"][:, p0:p1], NB_DIRECTIONS + 1),
            st["nvia"][:, p0:p1, None] / 4.0,
            self.width[:, None, None].expand(E, P, 1),      # épaisseur imposée de la piste (mm)
            self.clr[:, None, None].expand(E, P, 1),        # isolement de la carte (mm)
            (self.valid.sum(-1, keepdim=True)[:, None, :].expand(E, P, 1) > 2).float(),
            oh(self.type_signal[:, None].expand(E, P), len(TYPES_SIGNAL)),
        ], -1)
        return vues, scal

    def taille_bloc(self, P, budget_octets=1.5e9):
        """Nombre d'individus à traiter d'un coup pour ne pas saturer la mémoire."""
        par_individu = len(self.p) * sum(off.shape[0] ** 2 * CANAUX * 4 for _, _, off, _ in self.vues)
        return max(1, min(P, int(budget_octets // max(1, par_individu * 3))))

    # --------------------------------------------------------------- règles

    def masque_actions(self, st):
        """Actions autorisées (E, P, NB_ACTIONS) : 8 directions x 4 longueurs, puis 3 vias."""
        E, P = st["pos"].shape[:2]
        h = st["heading"]
        k = torch.arange(NB_DIRECTIONS, device=self.device)
        diff = (k[None, None, :] - h[..., None]) % NB_DIRECTIONS
        # Tout droit ou virage de 45° seulement (pas de 90°) ; toutes directions au départ ou après un via
        dir_ok = (diff == 0) | (diff == 1) | (diff == NB_DIRECTIONS - 1) | (h[..., None] == NB_DIRECTIONS)
        # Vias : vers une autre couche existante, au moins 2 pas après le départ / le via précédent
        autres = self._autres_couches(st["slot"])                # (E, P, 3), -1 si absente
        via_ok = (autres >= 0) & (st["since_via"][..., None] >= 2)
        # Comme le routeur interactif de KiCad : les mouvements qui violeraient l'isolement
        # sont refusés. Le réseau choisit seulement parmi les mouvements légaux.
        need = self.width[:, None] / 2 + self.clr[:, None] + MARGE_ECHANTILLON
        libre = self._rayons_libres(st["pos"], st["slot"], need)              # (E, P, 8, 4)
        mv_ok = libre & dir_ok[..., None]                                    # (E, P, 8, 4)
        mv_ok = mv_ok.permute(0, 1, 3, 2).reshape(E, P, NB_MOUVEMENTS)       # longueur puis direction
        vb = self._via_bloque(st["pos"])
        # Gardés pour step() : les pistes qui bougeront d'ici là (accrochage) ne sont plus concernées
        st["_via_bloque"] = vb
        st["_mv_ok"] = mv_ok
        via_ok &= ~vb[..., None]
        return torch.cat([mv_ok, via_ok], -1)

    def _rayons_libres(self, pos, slots, need):
        """Pour chaque tête, chaque direction et chaque longueur : le segment respecte-t-il
        l'isolement ? (E, P, 8, NB_LONGUEURS)

        Contrôler un point tous les 0,05 mm jusqu'à 2 mm, dans 8 directions, coûterait 320 points
        par tête et par pas. On contrôle d'abord quelques points (« grossiers ») : la distance d
        mesurée en un point garantit qu'il n'y a aucun obstacle dans un disque de rayon d - need
        autour de lui. Si les disques de deux points voisins se touchent, tout le segment entre eux
        est libre. Seuls les intervalles qui frôlent un obstacle (disques trop petits) sont ensuite
        contrôlés finement, tous les 0,05 mm, comme avant."""
        E, P = pos.shape[:2]
        D, C = NB_DIRECTIONS, self.grossier.shape[1]
        pts = pos[:, :, None, None, :] + self.grossier[None, None]                       # (E, P, 8, C, 2)
        sl = slots[:, :, None, None].expand(E, P, D, C)
        d = self._dist_at(pts.reshape(E, -1, 2), sl.reshape(E, -1)).reshape(E, P, D, C)
        d0 = self._dist_at(pos, slots)[:, :, None, None].expand(E, P, D, 1)             # la tête elle-même
        d = torch.cat([d0, d], -1)                                                      # (E, P, 8, C+1)
        nd = need[..., None, None]
        ok = d >= nd
        marge = (d - nd - MARGE_CERTIFICAT).clamp_min(0)
        deux_ok = ok[..., :-1] & ok[..., 1:]                                            # intervalle i : point i -> i+1
        certain = deux_ok & (marge[..., :-1] + marge[..., 1:] >= self.ecart_grossier)
        libre = certain.clone()
        douteux = deux_ok & ~certain
        e_i, p_i, k_i, i_i = douteux.nonzero(as_tuple=True)
        if len(e_i):
            # Points fins (tous les 0,05 mm) à l'intérieur des intervalles douteux
            f = self.fins[i_i]                                                          # (U, F) en pas de grille, -1 = rien
            depart = pos[e_i, p_i] + self.depl[k_i] * GRILLE * self.debut_grossier[i_i, None]
            fp = depart[:, None, :] + self.depl[k_i][:, None, :] * GRILLE * f.clamp_min(0)[..., None]
            U, F = f.shape
            fd = self._dist_points(fp.reshape(-1, 2), slots[e_i, p_i][:, None].expand(U, F).reshape(-1),
                                   e_i[:, None].expand(U, F).reshape(-1)).reshape(U, F)
            fin_ok = ((fd >= need.expand(E, P)[e_i, p_i][:, None]) | (f < 0)).all(-1)
            libre[e_i, p_i, k_i, i_i] = fin_ok
        libre = libre.int().cumprod(-1).bool()                                          # jusqu'au point i+1
        return libre[..., self.idx_longueurs]

    def _dist_points(self, pos, slots, e):
        """Comme _dist_at, pour une liste de points d'exercices différents : pos (U, 2)."""
        rel = pos - self.origin[e]
        iy = torch.floor(rel[:, 1] / CASE).long().clamp(0, self.H - 1)
        ix = torch.floor(rel[:, 0] / CASE).long().clamp(0, self.W - 1)
        approx = self.dist_c[e, slots, iy, ix]
        out = approx.clone()
        (i,) = (approx < self.seuil_exact).nonzero(as_tuple=True)
        if len(i):
            out[i] = self._dist_cuivre_points(pos[i], slots[i], e[i])
        return torch.minimum(out + 1e-3, self.dist[e, slots, iy, ix] + TOLERANCE_GRILLE)

    def _via_bloque(self, pos):
        # Les 4 couches d'un seul coup
        E, P = pos.shape[:2]
        vneed = self.via_r[:, None, None] + self.clr[:, None, None]
        kk = torch.arange(NB_COUCHES, device=self.device)[None, None, :].expand(E, P, NB_COUCHES)
        pp = pos[:, :, None, :].expand(E, P, NB_COUCHES, 2)
        d = self._dist_at(pp.reshape(E, -1, 2), kk.reshape(E, -1)).reshape(E, P, NB_COUCHES)
        return (self.valid[:, None, :] & (d < vneed)).any(-1)

    def _autres_couches(self, slot):
        """Pour chaque piste, les 3 autres couches où un via peut mener (E, P, 3), -1 si absente.
        Ne dépend que de l'exercice et de la couche : lu dans une table calculée une fois."""
        if not hasattr(self, "_table_autres"):
            E = len(self.p)
            k = torch.arange(NB_COUCHES, device=self.device)[None, :].expand(E, NB_COUCHES)
            self._table_autres = self._calcul_autres_couches(k)                 # (E, couches, 3)
        e = torch.arange(slot.shape[0], device=self.device)[:, None].expand_as(slot)
        return self._table_autres[e, slot]

    def _calcul_autres_couches(self, slot):
        E, P = slot.shape
        out = torch.full((E, P, 3), -1, dtype=torch.long, device=self.device)
        for i in range(3):
            # i-ème couche valide différente de la couche actuelle
            cand = torch.arange(NB_COUCHES, device=self.device)[None, None, :].expand(E, P, NB_COUCHES)
            ok = self.valid[:, None, :] & (cand != slot[..., None])
            rank = ok.long().cumsum(-1) - 1
            sel = ok & (rank == i)
            has = sel.any(-1)
            out[..., i] = torch.where(has, sel.float().argmax(-1), torch.full_like(slot, -1))
        return out

    def _dist_cuivre(self, pos, slots):
        """Distance exacte (mm) au cuivre des autres équipotentielles. pos (E, N, 2), slots (E, N).

        Pour aller vite : une grille de 0,1 mm donne d'abord une distance approchée ; le calcul
        exact (géométrie réelle des pistes et pastilles) n'est fait que pour les points proches
        d'un obstacle, là où la précision compte.

        Le calcul exact ne teste que les obstacles de la tuile du point (index spatial), et il est
        fait pour tous les points d'un coup, toutes couches confondues, sans tri préalable : le GPU
        n'attend jamais le processeur. On garde ensuite la valeur exacte pour les points proches
        et la valeur approchée pour les autres."""
        approx = self._grille(self.dist_c, pos, slots)
        E, N = slots.shape
        proche = approx < self.seuil_exact
        if E * N > COMPACTER_AU_DELA:
            # Beaucoup de points (masque des 32 déplacements) : la plupart sont loin de tout
            # obstacle, on ne fait le calcul exact que pour les points proches.
            ei, ni = proche.nonzero(as_tuple=True)
            out = approx.clone()
            if len(ei):
                out[ei, ni] = self._dist_cuivre_points(pos[ei, ni], slots[ei, ni], ei)
            return out
        e = torch.arange(E, device=self.device)[:, None].expand(E, N)
        ty, tx = self._tuile(pos - self.origin[:, None, :])
        K = self.tuiles_c.shape[-1] + self.tuiles_r.shape[-1]
        bloc = max(1, min(N, int(4e6 // max(1, E * K))))
        dc, dr = [], []
        for n0 in range(0, N, bloc):
            s = slice(n0, n0 + bloc)
            p, sl, ee = pos[:, s, None, :], slots[:, s, None], e[:, s, None]
            dc.append(self._d_gelules(p, self.caps[sl, ee, self.tuiles_c[slots[:, s], e[:, s], ty[:, s], tx[:, s]]]))
            dr.append(self._d_rectangles(p, self.rects[sl, ee, self.tuiles_r[slots[:, s], e[:, s], ty[:, s], tx[:, s]]]))
        dc = dc[0] if len(dc) == 1 else torch.cat(dc, 1)
        dr = dr[0] if len(dr) == 1 else torch.cat(dr, 1)
        if self.a_des_tuiles_lourdes:
            # Rares points proches d'une tuile qui a trop d'obstacles : liste complète
            for lourd, table, obst, f, d in ((self.lourd_c, self.table_c, self.caps, self._d_gelules, dc),
                                             (self.lourd_r, self.table_r, self.rects, self._d_rectangles, dr)):
                if table is None:
                    continue
                ligne = lourd[slots, e, ty, tx]
                ei, ni = (proche & (ligne >= 0)).nonzero(as_tuple=True)
                if len(ei):
                    o = obst[slots[ei, ni][:, None], ei[:, None], table[ligne[ei, ni]]]   # (u, K lourd, .)
                    d[ei, ni] = f(pos[ei, ni][:, None, :], o)
        return torch.where(proche, torch.minimum(dc, dr), approx)

    def _dist_cuivre_points(self, pos, slots, e):
        """Distance exacte pour une liste de points : pos (U, 2), slots (U,), e (U,) exercice."""
        ty, tx = self._tuile(pos - self.origin[e])
        K = self.tuiles_c.shape[-1] + self.tuiles_r.shape[-1]
        U = pos.shape[0]
        bloc = max(1, int(4e6 // max(1, K)))
        out = []
        for u0 in range(0, U, bloc):
            s = slice(u0, u0 + bloc)
            p, sl, ee = pos[s, None, :], slots[s], e[s]
            dc = self._d_gelules(p, self.caps[sl[:, None], ee[:, None], self.tuiles_c[sl, ee, ty[s], tx[s]]])
            dr = self._d_rectangles(p, self.rects[sl[:, None], ee[:, None], self.tuiles_r[sl, ee, ty[s], tx[s]]])
            d = torch.minimum(dc, dr)
            if self.a_des_tuiles_lourdes:
                for lourd, table, obst, f in ((self.lourd_c, self.table_c, self.caps, self._d_gelules),
                                              (self.lourd_r, self.table_r, self.rects, self._d_rectangles)):
                    if table is None:
                        continue
                    ligne = lourd[sl, ee, ty[s], tx[s]]
                    (i,) = (ligne >= 0).nonzero(as_tuple=True)
                    if len(i):
                        o = obst[sl[i][:, None], ee[i][:, None], table[ligne[i]]]
                        d[i] = torch.minimum(d[i], f(p[i], o))
            out.append(d)
        return out[0] if len(out) == 1 else torch.cat(out)

    @staticmethod
    def _d_gelules(pk, C):
        """Distance des points pk (..., 1, 2) aux gélules C (..., K, 5) : minimum sur K."""
        a, b, r = C[..., 0:2], C[..., 2:4], C[..., 4]
        ab = b - a
        l2 = (ab ** 2).sum(-1).clamp_min(1e-12)
        t = (((pk - a) * ab).sum(-1) / l2).clamp(0, 1)
        return (((pk - a - ab * t[..., None]) ** 2).sum(-1).sqrt() - r).min(-1).values

    @staticmethod
    def _d_rectangles(pk, R):
        """Distance des points pk (..., 1, 2) aux rectangles arrondis R (..., K, 7) : minimum sur K."""
        q = pk - R[..., 0:2]
        ux, uy = R[..., 2], R[..., 3]
        lx = q[..., 0] * ux + q[..., 1] * uy
        ly = -q[..., 0] * uy + q[..., 1] * ux
        dx = (lx.abs() - R[..., 4]).clamp_min(0)
        dy = (ly.abs() - R[..., 5]).clamp_min(0)
        return ((dx ** 2 + dy ** 2).sqrt() - R[..., 6]).min(-1).values

    def _grille(self, grid, pos, slots):
        E, P = pos.shape[:2]
        rel = pos - self.origin[:, None, :]
        iy = torch.floor(rel[..., 1] / CASE).long().clamp(0, self.H - 1)
        ix = torch.floor(rel[..., 0] / CASE).long().clamp(0, self.W - 1)
        e = torch.arange(E, device=self.device)[:, None].expand(E, P)
        return grid[e, slots, iy, ix]

    def _dist_at(self, pos, slots):
        """Distance au plus proche obstacle sur la couche `slots` : cuivre des autres
        équipotentielles (calcul exact) ou zone interdite / bord de carte (grille de 0,1 mm)."""
        return torch.minimum(self._dist_cuivre(pos, slots) + 1e-3, self._dist_zone(pos, slots) + TOLERANCE_GRILLE)

    def _pas_libre(self, pos, vec, slots, need, n=5):
        """Le déplacement pos -> pos + vec respecte-t-il l'isolement ? (n+1 points contrôlés)"""
        E, P = pos.shape[:2]
        frac = torch.arange(1, n + 1, device=self.device).float() / n
        pts = pos[:, :, None, :] + vec[:, :, None, :] * frac[None, None, :, None]
        d = self._dist_at(pts.reshape(E, -1, 2), slots[:, :, None].expand(E, P, n).reshape(E, -1)).reshape(E, P, n)
        return (d >= need[..., None]).all(-1)

    def _dist_zone(self, pos, slots):
        E, P = pos.shape[:2]
        rel = pos - self.origin[:, None, :]
        iy = torch.floor(rel[..., 1] / CASE).long().clamp(0, self.H - 1)
        ix = torch.floor(rel[..., 0] / CASE).long().clamp(0, self.W - 1)
        e = torch.arange(E, device=self.device)[:, None].expand(E, P)
        return self.dist[e, slots, iy, ix]

    # --------------------------------------------------------------- déroulé complet

    def initial(self, P):
        E = len(self.p)
        d = self.device
        return {
            "pos": self.start[:, None, :].expand(E, P, 2).clone(),
            "slot": self.start_slot[:, None].expand(E, P).clone(),
            "heading": torch.full((E, P), NB_DIRECTIONS, dtype=torch.long, device=d),
            "nvia": torch.zeros((E, P), device=d),
            "since_via": torch.zeros((E, P), dtype=torch.long, device=d),
            "alive": torch.ones((E, P), dtype=torch.bool, device=d),
            "finish": torch.zeros((E, P), dtype=torch.bool, device=d),
            "arrived": torch.zeros((E, P), dtype=torch.bool, device=d),
            "crashed": torch.zeros((E, P), dtype=torch.bool, device=d),
            "n_pas": torch.zeros((E, P), device=d),          # pas joués
            "n_interdits": torch.zeros((E, P), device=d),    # dont le 1er choix du réseau (avant masque) était interdit
        }

    def step(self, st, action):
        """Applique les actions (E, P) choisies. Modifie st sur place."""
        # D'abord l'accrochage automatique sur la pastille (comme le routeur de KiCad).
        # Les pistes qui s'accrochent ne bougent plus selon le réseau pendant ce pas.
        self._accrochage(st)
        alive = st["alive"] & ~st["finish"]
        is_move = action < NB_MOUVEMENTS
        am = action.clamp(min=0, max=NB_MOUVEMENTS - 1)
        # --- déplacements
        newpos = torch.where((alive & is_move)[..., None], st["pos"] + self.mouvements[am], st["pos"])
        mv_ok = st.pop("_mv_ok", None)
        if mv_ok is not None:
            # Déjà contrôlé par masque_actions, sur les mêmes positions
            hit = ~mv_ok.gather(-1, am[..., None])[..., 0]
        else:
            need = self.width[:, None] / 2 + self.clr[:, None] + MARGE_ECHANTILLON
            n = int(round(self.mouvements.abs().max().item() / GRILLE))
            hit = ~self._pas_libre(st["pos"], newpos - st["pos"], st["slot"], need, n)
        # --- vias
        autres = self._autres_couches(st["slot"])
        vi = (action - NB_MOUVEMENTS).clamp(min=0, max=2)
        newslot = torch.where(is_move, st["slot"], autres.gather(-1, vi[..., None])[..., 0].clamp(min=0))
        # Déjà calculé par masque_actions sur les mêmes positions (les pistes déplacées par
        # l'accrochage sont arrivées ou en fin de piste, donc hors du calcul ci-dessous)
        via_hit = st.pop("_via_bloque", None)
        if via_hit is None:
            via_hit = self._via_bloque(st["pos"])
        # Si aucune action n'est possible (impasse), le masque est vide : la piste est bloquée
        crash = alive & (torch.where(is_move, hit, via_hit) | st.pop("_impasse", torch.zeros_like(hit)))

        upd = alive & ~crash
        st["pos"] = torch.where(upd[..., None], newpos, st["pos"])
        st["heading"] = torch.where(upd, torch.where(is_move, am % NB_DIRECTIONS, torch.full_like(action, NB_DIRECTIONS)),
                                    st["heading"])
        st["slot"] = torch.where(upd, newslot, st["slot"])
        st["nvia"] = st["nvia"] + (upd & ~is_move).float()
        st["since_via"] = torch.where(upd & ~is_move, torch.zeros_like(st["since_via"]), st["since_via"] + 1)
        st["crashed"] |= crash
        st["alive"] = st["alive"] & ~crash

    def _dir_index(self, v):
        """Indice (0..7) de la direction d'un vecteur multiple de 45°."""
        a = torch.atan2(v[..., 1], v[..., 0])
        return (torch.round(a / (math.pi / 4)).long()) % NB_DIRECTIONS

    def _segment_libre(self, a, b, slot, need, n=24):
        return self._pas_libre(a, b - a, slot, need, n)

    def _deux_segments_libres(self, quels, a, c, b, slot, need, n=24):
        """Les segments a -> c puis c -> b respectent-ils l'isolement ? Calculé seulement pour
        les têtes `quels` (E, P) : les autres valent Faux."""
        out = torch.zeros_like(quels)
        ei, pi = quels.nonzero(as_tuple=True)
        if not len(ei):
            return out
        frac = torch.arange(1, n + 1, device=self.device).float() / n
        A, C, B = a[ei, pi], c[ei, pi], b[ei, pi]
        pts = torch.cat([A[:, None] + (C - A)[:, None] * frac[None, :, None],
                         C[:, None] + (B - C)[:, None] * frac[None, :, None]], 1)   # (U, 2n, 2)
        U = len(ei)
        d = self._dist_points(pts.reshape(-1, 2), slot[ei, pi][:, None].expand(U, 2 * n).reshape(-1),
                              ei[:, None].expand(U, 2 * n).reshape(-1)).reshape(U, 2 * n)
        out[ei, pi] = (d >= need.expand_as(quels)[ei, pi][:, None]).all(-1)
        return out

    def _accrochage(self, st):
        """Quand la tête est à moins de ACCROCHAGE_MM de la cible, on essaie de finir la piste
        avec au plus 2 segments à 45° (diagonale puis droite, ou droite puis diagonale), sans
        violer l'isolement et sans virage de 90°. Le point d'arrivée est alors exactement
        le centre de la pastille cible : aucune imprécision liée aux cases ou aux pas."""
        # 1) Pistes qui avaient trouvé un accrochage au pas précédent : on termine sur la cible
        fin = st["finish"] & st["alive"]
        st["pos"] = torch.where(fin[..., None], self.target[:, None, :].expand_as(st["pos"]), st["pos"])
        st["arrived"] |= fin
        st["alive"] &= ~fin
        st["finish"] &= ~fin

        tgt = self.target[:, None, :].expand_as(st["pos"])
        d = (st["pos"] - tgt).norm(dim=-1)
        e = torch.arange(len(self.p), device=self.device)[:, None].expand_as(st["slot"])
        ok_layer = self.ok_end[e, st["slot"]]
        cand = st["alive"] & ok_layer & (d <= ACCROCHAGE_MM)
        if not cand.any():
            return
        # Déjà sur la cible (à 1 µm près)
        direct = cand & (d < 1e-3)
        need = self.width[:, None] / 2 + self.clr[:, None]
        delta = tgt - st["pos"]
        sx, sy = torch.sign(delta[..., 0]), torch.sign(delta[..., 1])
        a = torch.minimum(delta[..., 0].abs(), delta[..., 1].abs())
        diag = torch.stack([sx * a, sy * a], -1)
        droit = delta - diag
        h = st["heading"]

        def dir_ok(v):
            longueur = v.norm(dim=-1)
            k = self._dir_index(v)
            diff = (k - h) % NB_DIRECTIONS
            return (longueur < 1e-6) | (h == NB_DIRECTIONS) | (diff == 0) | (diff == 1) | (diff == NB_DIRECTIONS - 1)

        def premier_non_nul(v1, v2):
            return torch.where((v1.norm(dim=-1) > 1e-6)[..., None], v1, v2)

        meilleur_coin = None
        trouve = direct.clone()
        coin = st["pos"].clone()
        for v1, v2 in ((diag, droit), (droit, diag)):
            c = st["pos"] + v1
            ok = cand & ~trouve & dir_ok(premier_non_nul(v1, v2))
            # Virage entre les deux segments : 45° par construction (diagonale <-> axe)
            ok &= self._deux_segments_libres(ok, st["pos"], c, tgt, st["slot"], need)
            coin = torch.where(ok[..., None], c, coin)
            trouve |= ok
        # Le coin devient la position ; au pas suivant on rejoint exactement la cible
        a_coin = trouve & ~direct & ((coin - st["pos"]).norm(dim=-1) > 1e-6) & ((coin - tgt).norm(dim=-1) > 1e-6)
        st["pos"] = torch.where(a_coin[..., None], coin, st["pos"])
        st["finish"] |= a_coin
        arrive_now = trouve & ~a_coin
        st["pos"] = torch.where(arrive_now[..., None], tgt, st["pos"])
        st["arrived"] |= arrive_now
        st["alive"] &= ~arrive_now


def rollout_retour(lot, policy, P, rappel=None, retours=6, recul=3):
    """Comme rollout, avec sortie d'impasse par retour en arrière (plan « 90 », n°3).

    Quand une piste n'a plus aucun mouvement permis, au lieu de s'arrêter, elle revient
    `recul` x (numéro du retour) points en arrière sur son propre tracé et y interdit le mouvement
    qu'elle avait choisi : le réseau prend alors son choix suivant. Au plus `retours` retours par
    piste ; ensuite elle s'arrête comme avant. Ne regarde jamais votre piste : utilisable dans KiCad.
    Renvoie (st, trace) comme rollout ; st["n_retours"] compte les retours faits."""
    st = lot.initial(P)
    E = st["pos"].shape[0]
    bloc = lot.taille_bloc(P)
    cles = [k for k, v in st.items() if torch.is_tensor(v)]
    hist = []                                  # état avant chaque pas (global)
    acts = []                                  # action jouée à chaque pas (E, P)
    traces_pos = [st["pos"].clone()]
    traces_slot = [st["slot"].clone()]
    traces_alive = [torch.ones_like(st["alive"])]
    n_ret = torch.zeros((E, P), dtype=torch.long, device=st["pos"].device)
    st["n_retours"] = n_ret
    ban = torch.zeros((E, P, NB_ACTIONS), dtype=torch.bool, device=st["pos"].device)
    ee, pp = torch.meshgrid(torch.arange(E, device=n_ret.device), torch.arange(P, device=n_ret.device), indexing="ij")
    for _ in range(int(lot.max_steps * 1.5)):
        if not st["alive"].any():
            break
        mask = lot.masque_actions(st) & ~ban
        coince = st["alive"] & ~st["finish"] & ~mask.any(-1) & (n_ret < retours) & (len(hist) > 0)
        if coince.any():
            # Retour en arrière : chaque piste coincée remonte de k points valides sur son tracé
            valid = torch.stack(traces_alive, 2)                        # (E, P, T)
            T = valid.shape[2]
            rang = valid.long().cumsum(2)                               # numéro du point valide
            k = recul * (n_ret + 1)
            cible = (rang[..., -1] - k).clamp(min=1)                    # rang du point où revenir
            g = (rang >= cible[..., None]).float().argmax(2)            # pas global de ce point
            g = torch.minimum(g, torch.full_like(g, len(hist) - 1))
            for key in cles:
                if key in ("n_pas", "n_interdits", "n_retours"):
                    continue
                pile = torch.stack([h[key] for h in hist], 0)           # (T, E, P, ...)
                restaure = pile[g, ee, pp]
                st[key] = torch.where(coince.reshape(E, P, *([1] * (restaure.dim() - 2))), restaure, st[key])
            # le tracé abandonné n'en fait plus partie
            tt = torch.arange(T, device=valid.device)
            efface = coince[..., None] & (tt[None, None, :] > g[..., None])
            for j in range(T):
                if efface[..., j].any():
                    traces_alive[j] = traces_alive[j] & ~efface[..., j]
            # interdire, au point de retour, le mouvement choisi la dernière fois
            a_pris = torch.stack(acts, 0)[g, ee, pp]                    # (E, P)
            ban = torch.where(coince[..., None], torch.nn.functional.one_hot(a_pris.clamp(min=0), NB_ACTIONS).bool(), ban)
            n_ret += coince.long()
            st.pop("_mv_ok", None)
            mask = lot.masque_actions(st) & ~ban
        st["_impasse"] = ~mask.any(-1)
        hist.append({key: st[key].clone() for key in cles if key not in ("n_retours",)})
        actions = []
        for p0 in range(0, P, bloc):
            p1 = min(P, p0 + bloc)
            vues, scal = lot.observe(st, p0, p1)
            actions.append(policy(vues, scal, mask[:, p0:p1], p0, p1))
        action = torch.cat(actions, 1)
        acts.append(action.clone())
        ban = torch.zeros_like(ban)
        was_alive = st["alive"].clone()
        interdits = getattr(policy, "interdits", None)
        if interdits:
            actif = (st["alive"] & ~st["finish"]).float()
            st["n_pas"] += actif
            st["n_interdits"] += torch.cat(interdits, 1).float() * actif
            interdits.clear()
        lot.step(st, action)
        traces_pos.append(st["pos"].clone())
        traces_slot.append(st["slot"].clone())
        traces_alive.append(was_alive & ~st["crashed"])
        if rappel is not None:
            rappel(st)
    trace = {"pos": torch.stack(traces_pos, 2), "slot": torch.stack(traces_slot, 2), "valid": torch.stack(traces_alive, 2)}
    return st, trace


def rollout(lot, policy, P, rappel=None):
    """Fait router tous les exercices du lot par les P réseaux.

    `policy(vues, scal, masque, p0, p1)` renvoie les actions (E, p1 - p0) des individus p0 à p1.
    Renvoie l'état final et la trace (positions et couches à chaque pas).
    `rappel(st)`, s'il est donné, est appelé après chaque pas (affichage en direct dans KiCad).
    """
    st = lot.initial(P)
    bloc = lot.taille_bloc(P)
    traces_pos = [st["pos"].clone()]
    traces_slot = [st["slot"].clone()]
    traces_alive = [torch.ones_like(st["alive"])]
    for _ in range(lot.max_steps):
        if not st["alive"].any():
            break
        mask = lot.masque_actions(st)
        st["_impasse"] = ~mask.any(-1)
        actions = []
        for p0 in range(0, P, bloc):  # par blocs d'individus si les vues sont grandes
            p1 = min(P, p0 + bloc)
            vues, scal = lot.observe(st, p0, p1)
            actions.append(policy(vues, scal, mask[:, p0:p1], p0, p1))
        action = torch.cat(actions, 1)
        was_alive = st["alive"].clone()
        interdits = getattr(policy, "interdits", None)
        if interdits:
            actif = (st["alive"] & ~st["finish"]).float()
            st["n_pas"] += actif
            st["n_interdits"] += torch.cat(interdits, 1).float() * actif
            interdits.clear()
        lot.step(st, action)
        traces_pos.append(st["pos"].clone())
        traces_slot.append(st["slot"].clone())
        traces_alive.append(was_alive & ~st["crashed"])
        if rappel is not None:
            rappel(st)
    trace = {
        "pos": torch.stack(traces_pos, 2),       # (E, P, T, 2)
        "slot": torch.stack(traces_slot, 2),     # (E, P, T)
        "valid": torch.stack(traces_alive, 2),   # (E, P, T) point faisant partie du tracé
    }
    return st, trace


REGLAGES_NOTE = {
    "echelle_ressemblance_mm": 0.3,
    "penalite_couche_mm": 1.0,
    "penalite_collision": 10.0,
    "penalite_via": 3.0,
    "facteur_non_arrivee": 0.3,
}


SOUS_POINTS_NOTE = 8   # points de contrôle de la note sur chaque segment proposé


def taux_interdit(st):
    """Part (0 à 1) des pas où le 1er choix du réseau, avant le masque, était interdit. (E, P)"""
    return st["n_interdits"] / st["n_pas"].clamp_min(1)


def noter_lot(lot, st, trace, r=REGLAGES_NOTE, penalite_interdit=0.0):
    """Même principe que notation.score, mais calculé en lot sur GPU.

    Les angles interdits n'ont pas besoin d'être pénalisés : le simulateur les rend impossibles.
    Renvoie les notes (E, P).
    """
    E, P, T, _ = trace["pos"].shape
    notes = torch.zeros((E, P), device=lot.device)
    ecarts = torch.zeros((E, P), device=lot.device)
    S = SOUS_POINTS_NOTE
    fr = (torch.arange(S, device=lot.device).float() + 0.5) / S
    for e in range(E):
        m = lot.ref_mask[e]
        ref = lot.ref[e, m]                                       # (M, 3)
        rc = ref[:, 2].long()
        # Les segments de la piste proposée : du point t-1 au point t (le 1er est un point seul).
        # Ils peuvent mesurer jusqu'à 2,8 mm : on les note sur toute leur longueur, pas seulement
        # à leurs extrémités.
        bloc = max(1, int(3e7 // max(1, T * S * len(ref))))
        da_l, db_l = [], []
        for p0 in range(0, P, bloc):
            b = trace["pos"][e, p0:p0 + bloc]                     # (p, T, 2)
            n = b.shape[0]
            a = torch.cat([b[:, :1], b[:, :-1]], 1)
            sl = trace["slot"][e, p0:p0 + bloc]                   # (p, T)
            valid = trace["valid"][e, p0:p0 + bloc]               # (p, T)
            lg = (b - a).norm(dim=-1)
            poids = torch.where(valid, lg.clamp_min(PAS_REF), torch.zeros_like(lg))   # un point seul compte comme 0,1 mm
            # da : écart moyen de la piste proposée à la vôtre (points répartis le long de chaque segment)
            sp = a[:, :, None, :] + (b - a)[:, :, None, :] * fr[None, None, :, None]   # (p, T, S, 2)
            d = torch.cdist(sp.reshape(n, T * S, 2), ref[None, :, :2].expand(n, -1, 2)).reshape(n, T, S, -1)
            d = d + r["penalite_couche_mm"] * (sl[:, :, None, None] != rc).float()
            da_l.append((d.min(-1).values.mean(-1) * poids).sum(-1) / poids.sum(-1).clamp_min(1e-6))
            del d
            # db : pour chaque point de votre piste, distance au segment proposé le plus proche
            ab = (b - a)[:, None]                                 # (p, 1, T, 2)
            q = ref[None, :, None, :2] - a[:, None]               # (p, M, T, 2)
            t = ((q * ab).sum(-1) / (ab ** 2).sum(-1).clamp_min(1e-12)).clamp(0, 1)
            dseg = (q - ab * t[..., None]).norm(dim=-1)
            dseg = dseg + r["penalite_couche_mm"] * (sl[:, None, :] != rc[None, :, None]).float()
            db_l.append(dseg.masked_fill(~valid[:, None, :], 1e3).min(-1).values.mean(-1))
        da, db = torch.cat(da_l), torch.cat(db_l)
        ecart = (da + db) / 2
        ecarts[e] = ecart
        ress = 100 * torch.exp(-ecart / r["echelle_ressemblance_mm"])
        pen = r["penalite_collision"] * st["crashed"][e].float() + r["penalite_via"] * (st["nvia"][e] - lot.ref_vias[e]).abs()
        if penalite_interdit:
            # Entraînement seulement : points retirés pour chaque pas où le réseau voulait une action
            # interdite (le masque l'a bloquée, mais c'était une mauvaise décision)
            pen = pen + penalite_interdit * taux_interdit(st)[e]
        note = (ress - pen).clamp_min(0)
        notes[e] = torch.where(st["arrived"][e], note, note * r["facteur_non_arrivee"])
    return notes, ecarts


def trace_vers_chemin(lot, trace, e, p, copper):
    """Convertit la trace d'un réseau en tracé [[x, y, couche], ...] simplifié."""
    inv = {}
    for l in copper:
        k = emplacement(l, copper)
        if k is not None:
            inv[k] = l
    pos = trace["pos"][e, p].cpu().numpy()
    slot = trace["slot"][e, p].cpu().numpy()
    valid = trace["valid"][e, p].cpu().numpy()
    pts = [[float(pos[t, 0]), float(pos[t, 1]), inv.get(int(slot[t]), "F.Cu")] for t in range(len(pos)) if valid[t]]
    # Supprime les doublons et fusionne les points alignés
    out = []
    for q in pts:
        if out and abs(out[-1][0] - q[0]) < 1e-6 and abs(out[-1][1] - q[1]) < 1e-6 and out[-1][2] == q[2]:
            continue
        if len(out) >= 2 and out[-1][2] == q[2] == out[-2][2]:
            a, b = out[-2], out[-1]
            cross = (b[0] - a[0]) * (q[1] - b[1]) - (b[1] - a[1]) * (q[0] - b[0])
            dot = (b[0] - a[0]) * (q[0] - b[0]) + (b[1] - a[1]) * (q[1] - b[1])
            if abs(cross) < 1e-6 and dot > 0:
                out[-1] = q
                continue
        out.append(q)
    return out
