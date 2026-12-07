"""Proposer une piste avec un modèle entraîné, sur une carte réelle (cœur du plugin KiCad).

Indépendant de KiCad : prend une carte lue par pcb.py (fichier ou texte renvoyé par KiCad),
un point de départ (pastille ou bout de piste) et renvoie le tracé proposé.

Exemple, pour essayer sans KiCad (PowerShell) :
    python -m autorouteur.proposition cartes\\EDV2.kicad_pcb essais\\mon-essai\\meilleur_modele.pt R12 1
(route depuis la pastille 1 de R12 vers la pastille la plus proche de la même équipotentielle
qui ne lui est pas encore reliée).
"""
import argparse
import math
import sys
import time

import torch

from . import donnees, pcb, reseau, sexpr, simulateur as sim

TOL = 0.01   # mm : deux extrémités plus proches que cela sont reliées


class Proposeur:
    def __init__(self, modele, device="cpu"):
        self.device = device
        genes, self.infos = donnees.charger_modele(modele, device)   # fixe aussi la vision
        self.genes = genes.reshape(1, -1).float()
        self.vision = sim.VISION
        self.modele = modele
        self._texte, self._carte = None, None

    # ------------------------------------------------------------------ carte
    def carte_depuis_texte(self, texte, nom="carte", clearance=None, edge_clearance=None):
        """Lit le texte .kicad_pcb (celui que renvoie KiCad). Gardé en cache s'il n'a pas changé."""
        if texte != self._texte:
            b = pcb.from_tree(sexpr.parse(texte), nom)
            self._texte, self._carte = texte, b
        b = self._carte
        if clearance is not None:
            b.clearance = clearance
        if edge_clearance is not None:
            b.edge_clearance = edge_clearance
        return b

    # ------------------------------------------------------------------ proposition
    def proposer(self, board, depart, largeur=None, via=None, cible=None, progres=None, intervalle=0.15, essais=1,
                 retour=False):
        """depart : {"x", "y", "couche", "net"} (mm, nom de couche, numéro d'équipotentielle
        de `board`). cible : (x, y, couche) ou None pour la pastille la plus proche de la même
        équipotentielle qui n'est pas encore reliée au départ.
        essais > 1 : le réseau trace plusieurs variantes (la gloutonne + des tirages selon ses propres
        préférences) et garde celle qui arrive et qu'il trouve la plus probable (plan « 90 », n°1).
        progres(points) : appelé pendant le calcul, au plus toutes les `intervalle` secondes, avec
        le tracé construit jusque-là [[x, y, couche], ...] (affichage en direct).
        Renvoie {"chemin": [[x, y, couche], ...], "arrive", "cible", "largeur", "duree_ms"}
        ou {"erreur": "..."}."""
        t0 = time.perf_counter()
        sim.set_vision(self.vision)
        net = depart["net"]
        if not net:
            return {"erreur": "Le point de départ n'a pas d'équipotentielle."}
        if depart["couche"] not in board.copper_layers or sim.emplacement(depart["couche"], board.copper_layers) is None:
            return {"erreur": f"Couche {depart['couche']} non prise en charge (4 couches cuivre au plus)."}
        if cible is None:
            cible = cible_la_plus_proche(board, depart)
            if cible is None:
                return {"erreur": "Rien à relier : toutes les pastilles de cette équipotentielle sont déjà connectées."}
        largeur = largeur or largeur_par_defaut(board, net)
        ex = {
            "index": -1, "net": net, "net_name": board.nets.get(net, ""), "width": largeur,
            # Tracé « de référence » fictif (ligne droite) : il ne sert qu'à cadrer la fenêtre
            "path": [[depart["x"], depart["y"], depart["couche"]], [cible[0], cible[1], depart["couche"]]]
            + ([[cible[0], cible[1], cible[2]]] if cible[2] != depart["couche"] else []),
            "segment_ids": [], "via_ids": [],
            "length": math.hypot(cible[0] - depart["x"], cible[1] - depart["y"]),
            "start": {"x": depart["x"], "y": depart["y"]}, "end": {"x": cible[0], "y": cible[1], "kind": "pastille"},
        }
        diag = ex["length"]
        pb = sim.preparer(board, ex, marge=5.0 + 0.6 * diag)
        if via:
            pb.via_radius = via[0] / 2
        lot = sim.Lot([pb], self.device)
        # Comme à l'entraînement : un réseau qui tourne en rond ne fait pas attendre
        lot.max_steps = int(min(300, 2 * diag / sim.PAS + 40))
        rappel = None
        if progres is not None:
            inv = {sim.emplacement(l, board.copper_layers): l for l in board.copper_layers}
            points = [[depart["x"], depart["y"], depart["couche"]]]
            dernier = [time.perf_counter()]

            def rappel(st):
                x, y = st["pos"][0, 0].tolist()
                q = [x, y, inv.get(int(st["slot"][0, 0]), depart["couche"])]
                if q != points[-1] and not bool(st["crashed"][0, 0]):
                    points.append(q)
                if time.perf_counter() - dernier[0] >= intervalle:
                    progres(list(points))
                    dernier[0] = time.perf_counter()
        with torch.inference_mode():
            if essais > 1:
                pol = reseau.politique_essais(self.genes, essais)
                st, trace = (sim.rollout_retour if retour else sim.rollout)(lot, pol, essais, rappel)  # en direct : la gloutonne
                k = int(reseau.choix_essai(st, pol.logp)[0])
            else:
                st, trace = (sim.rollout_retour if retour else sim.rollout)(lot, reseau.politique(self.genes), 1, rappel)
                k = 0
        chemin = sim.trace_vers_chemin(lot, trace, 0, k, board.copper_layers)
        return {"chemin": chemin, "arrive": bool(st["arrived"][0, k]), "cible": list(cible), "largeur": largeur,
                "duree_ms": round(1000 * (time.perf_counter() - t0)), "essais": essais}


# ===================================================================== connexions

def _pad_contient(p, x, y, marge=TOL):
    """Le point (x, y) est-il sur la pastille p (rectangle tourné, approximation suffisante) ?"""
    a = math.radians(p.angle)
    dx, dy = x - p.x, y - p.y
    lx = dx * math.cos(a) - dy * math.sin(a)
    ly = dx * math.sin(a) + dy * math.cos(a)
    return abs(lx) <= p.w / 2 + marge and abs(ly) <= p.h / 2 + marge


def groupes_connectes(board, net):
    """Regroupe le cuivre d'une équipotentielle (pistes, vias, pastilles, plans de cuivre) en
    morceaux reliés. Renvoie (groupe de chaque objet, objets) ; un objet = (genre, objet) avec
    genre "seg", "via", "pad" ou "zone".

    Pour aller vite sur les grosses équipotentielles (masse...), chaque objet est rangé dans
    les cases de 1 mm qu'il occupe : un point n'est comparé qu'aux objets de sa case."""
    from matplotlib.path import Path as MplPath
    objets = [("seg", s) for s in board.segments if s.net == net] + \
             [("via", v) for v in board.vias if v.net == net] + \
             [("pad", p) for p in board.pads if p.net == net]
    zones = [(couches, MplPath(poly)) for n, couches, poly in getattr(board, "zones", []) if n == net]
    parent = list(range(len(objets) + len(zones)))

    def racine(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def unir(i, j):
        parent[racine(i)] = racine(j)

    def points(o):
        k, it = o
        if k == "seg":
            return [(it.x1, it.y1, {it.layer}), (it.x2, it.y2, {it.layer})]
        if k == "via":
            return [(it.x, it.y, set(it.layers))]
        return [(it.x, it.y, set(it.layers))]

    def touche(o, x, y, couches):
        k, it = o
        if k == "pad":
            return bool(couches & set(it.layers)) and _pad_contient(it, x, y)
        if k == "via":
            return bool(couches & set(it.layers)) and math.hypot(x - it.x, y - it.y) <= it.size / 2 + TOL
        if it.layer not in couches:
            return False
        return min(math.hypot(x - it.x1, y - it.y1), math.hypot(x - it.x2, y - it.y2)) <= TOL

    def boite(o):
        k, it = o
        if k == "seg":
            return min(it.x1, it.x2), min(it.y1, it.y2), max(it.x1, it.x2), max(it.y1, it.y2)
        r = it.size / 2 if k == "via" else math.hypot(it.w, it.h) / 2
        return it.x - r, it.y - r, it.x + r, it.y + r

    cases = {}
    for i, o in enumerate(objets):
        x0, y0, x1, y1 = boite(o)
        for cx in range(math.floor(x0 - TOL), math.floor(x1 + TOL) + 1):
            for cy in range(math.floor(y0 - TOL), math.floor(y1 + TOL) + 1):
                cases.setdefault((cx, cy), []).append(i)
    for i, oi in enumerate(objets):
        for x, y, c in points(oi):
            for j in cases.get((math.floor(x), math.floor(y)), ()):
                if j != i and touche(objets[j], x, y, c):
                    unir(i, j)
            # Un plan de cuivre relie tout ce qui tombe dedans sur sa couche
            for z, (couches, chemin) in enumerate(zones):
                if c & set(couches) and chemin.contains_point((x, y)):
                    unir(i, len(objets) + z)
    return [racine(i) for i in range(len(objets))], objets


def cible_la_plus_proche(board, depart):
    """La pastille la plus proche de la même équipotentielle qui n'est pas reliée au départ."""
    net = depart["net"]
    groupe, objets = groupes_connectes(board, net)
    x, y, couche = depart["x"], depart["y"], depart["couche"]
    g0 = set()
    for g, (k, it) in zip(groupe, objets):
        if k == "pad" and _pad_contient(it, x, y) and couche in it.layers:
            g0.add(g)
        elif k == "seg" and it.layer == couche and min(math.hypot(x - it.x1, y - it.y1), math.hypot(x - it.x2, y - it.y2)) <= TOL:
            g0.add(g)
        elif k == "via" and math.hypot(x - it.x, y - it.y) <= it.size / 2 + TOL:
            g0.add(g)
    meilleur = None
    for g, (k, it) in zip(groupe, objets):
        if k != "pad" or g in g0:
            continue
        d = math.hypot(it.x - x, it.y - y)
        if meilleur is None or d < meilleur[0]:
            couches = [l for l in it.layers if sim.emplacement(l, board.copper_layers) is not None]
            if not couches:
                continue
            meilleur = (d, it.x, it.y, couche if couche in couches else couches[0])
    return None if meilleur is None else meilleur[1:]


def bout_libre(board, seg, strict=False):
    """Extrémité d'une piste qui n'est reliée à rien d'autre (là où l'on continue le routage).
    Si les deux bouts sont reliés : la fin de la piste, ou None avec strict=True."""
    def libre(x, y):
        for s in board.segments:
            if s is not seg and s.net == seg.net and s.layer == seg.layer and \
                    min(math.hypot(x - s.x1, y - s.y1), math.hypot(x - s.x2, y - s.y2)) <= TOL:
                return False
        for v in board.vias:
            if v.net == seg.net and math.hypot(x - v.x, y - v.y) <= v.size / 2 + TOL:
                return False
        for p in board.pads:
            if p.net == seg.net and seg.layer in p.layers and _pad_contient(p, x, y):
                return False
        return True
    if libre(seg.x2, seg.y2):
        return seg.x2, seg.y2
    if libre(seg.x1, seg.y1):
        return seg.x1, seg.y1
    return None if strict else (seg.x2, seg.y2)


def largeur_par_defaut(board, net):
    """Épaisseur des pistes déjà tracées sur cette équipotentielle, sinon 0,25 mm."""
    ws = [s.width for s in board.segments if s.net == net]
    return max(set(ws), key=ws.count) if ws else 0.25


# ===================================================================== essai sans KiCad

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("carte")
    ap.add_argument("modele")
    ap.add_argument("composant")
    ap.add_argument("pastille")
    ap.add_argument("--appareil", default="cpu")
    a = ap.parse_args(argv)
    board = pcb.load(a.carte)
    p = next((p for p in board.pads if p.ref == a.composant and p.number == a.pastille), None)
    if p is None:
        print("Pastille introuvable"); return 1
    prop = Proposeur(a.modele, a.appareil)
    couche = next(l for l in p.layers if sim.emplacement(l, board.copper_layers) is not None)
    r = prop.proposer(board, {"x": p.x, "y": p.y, "couche": couche, "net": p.net})
    print(r)
    return 0


if __name__ == "__main__":
    sys.exit(main())
