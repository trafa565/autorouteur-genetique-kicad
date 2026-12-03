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
    def proposer(self, board, depart, largeur=None, via=None, cible=None):
        """depart : {"x", "y", "couche", "net"} (mm, nom de couche, numéro d'équipotentielle
        de `board`). cible : (x, y, couche) ou None pour la pastille la plus proche de la même
        équipotentielle qui n'est pas encore reliée au départ.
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
        lot.max_steps = int(min(1500, 4 * diag / sim.PAS + 80))
        with torch.no_grad():
            st, trace = sim.rollout(lot, reseau.politique(self.genes), 1)
        chemin = sim.trace_vers_chemin(lot, trace, 0, 0, board.copper_layers)
        return {"chemin": chemin, "arrive": bool(st["arrived"][0, 0]), "cible": list(cible), "largeur": largeur,
                "duree_ms": round(1000 * (time.perf_counter() - t0))}


# ===================================================================== connexions

def _pad_contient(p, x, y, marge=TOL):
    """Le point (x, y) est-il sur la pastille p (rectangle tourné, approximation suffisante) ?"""
    a = math.radians(p.angle)
    dx, dy = x - p.x, y - p.y
    lx = dx * math.cos(a) - dy * math.sin(a)
    ly = dx * math.sin(a) + dy * math.cos(a)
    return abs(lx) <= p.w / 2 + marge and abs(ly) <= p.h / 2 + marge


def groupes_connectes(board, net):
    """Regroupe le cuivre d'une équipotentielle (pistes, vias, pastilles) en morceaux reliés.
    Renvoie (groupe de chaque objet, objets) ; un objet = ("seg"|"via"|"pad", objet)."""
    objets = [("seg", s) for s in board.segments if s.net == net] + \
             [("via", v) for v in board.vias if v.net == net] + \
             [("pad", p) for p in board.pads if p.net == net]
    parent = list(range(len(objets)))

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

    for i, oi in enumerate(objets):
        for x, y, c in points(oi):
            for j, oj in enumerate(objets):
                if j != i and touche(oj, x, y, c):
                    unir(i, j)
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


def bout_libre(board, seg):
    """Extrémité d'une piste qui n'est reliée à rien d'autre (là où l'on continue le routage)."""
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
    return seg.x2, seg.y2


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
