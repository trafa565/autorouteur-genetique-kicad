"""Données d'entraînement communes aux deux modes (génétique et imitation).

* Chargement des exercices et des cartes.
* Une carte entière est gardée de côté pour l'évaluation : jamais vue à l'entraînement,
  la même pour tous les modes, pour comparer directement les essais.
* Augmentation ×8 : chaque carte peut être tournée de 0°, 90°, 180° ou 270°, avec ou sans
  miroir. Huit variantes par carte sans rien router de plus.
* Évaluation commune : note moyenne d'un réseau sur la carte d'évaluation.
"""
import copy
import gzip
import json
import math
import os
import random

import torch

from . import pcb, reseau, simulateur as sim

NB_VARIANTES = 8


# ===================================================================== augmentation

def _transforme_point(x, y, k):
    """Variante k (0..7) : k % 4 quarts de tour (sens trigonométrique à l'écran), miroir si k >= 4."""
    if k >= 4:
        x = -x
    for _ in range(k % 4):
        x, y = y, -x       # quart de tour à l'écran (axe Y vers le bas)
    return x, y


def _transforme_angle(a, k):
    if k >= 4:
        a = -a
    return a + 90.0 * (k % 4)


def transformer_carte(board, k):
    """Copie de la carte tournée / retournée selon la variante k."""
    if k == 0:
        return board
    b = copy.deepcopy(board)
    for s in b.segments:
        s.x1, s.y1 = _transforme_point(s.x1, s.y1, k)
        s.x2, s.y2 = _transforme_point(s.x2, s.y2, k)
    for v in b.vias:
        v.x, v.y = _transforme_point(v.x, v.y, k)
    for p in b.pads:
        p.x, p.y = _transforme_point(p.x, p.y, k)
        p.angle = _transforme_angle(p.angle, k)
    for ko in b.keepouts:
        ko.polygon = [_transforme_point(x, y, k) for x, y in ko.polygon]
    b.edges = [_transforme_point(xa, ya, k) + _transforme_point(xb, yb, k) for xa, ya, xb, yb in b.edges]
    b.zones = [(n, l, [_transforme_point(x, y, k) for x, y in poly]) for n, l, poly in b.zones]
    if b.outline:
        x0, y0, x1, y1 = b.outline
        pts = [_transforme_point(x, y, k) for x, y in ((x0, y0), (x1, y0), (x0, y1), (x1, y1))]
        b.outline = (min(p[0] for p in pts), min(p[1] for p in pts), max(p[0] for p in pts), max(p[1] for p in pts))
    b.name = f"{board.name}#v{k}"
    return b


def transformer_exercice(ex, k):
    if k == 0:
        return ex
    e = dict(ex)
    e["path"] = [list(_transforme_point(p[0], p[1], k)) + [p[2]] for p in ex["path"]]
    for cle in ("start", "end"):
        d = dict(ex[cle])
        d["x"], d["y"] = _transforme_point(d["x"], d["y"], k)
        e[cle] = d
    return e


# ===================================================================== données

class Donnees:
    """Exercices de toutes les cartes, découpés en entraînement / évaluation."""

    def __init__(self, dossier, carte_evaluation="auto", longueur_max_mm=30.0, augmentation=True):
        self.boards = {}
        self.exos = {}
        self.augmentation = augmentation
        rep = os.path.join(dossier, "exercices")
        for f in sorted(os.listdir(rep)):
            if not f.endswith(".json.gz"):
                continue
            with gzip.open(os.path.join(rep, f), "rt", encoding="utf-8") as fh:
                d = json.load(fh)
            key = f[:-len(".json.gz")]
            if not os.path.exists(d["fichier"]):
                print(f"  ! carte introuvable pour {key} : {d['fichier']} (ignorée)")
                continue
            self.boards[key] = d["fichier"]
            self.exos[key] = d["exercices"]
        if not self.boards:
            raise RuntimeError(f"Aucune carte trouvée dans {rep}")

        def ok(e):
            return e.get("utilisable", True) and len(e["path"]) >= 2 and e["length"] <= longueur_max_mm

        compte = {k: sum(ok(e) for e in v) for k, v in self.exos.items()}
        if carte_evaluation in (None, "", "auto"):
            # Par défaut : la carte de taille moyenne (médiane du nombre d'exercices)
            tri = sorted(compte, key=lambda k: (compte[k], k))
            carte_evaluation = tri[len(tri) // 2] if len(tri) > 1 else None
        # Plusieurs cartes gardées de côté possibles : « EDV2,LMA,Chargeur30W »
        self.cartes_evaluation = [c.strip() for c in (carte_evaluation or "").split(",") if c.strip()]
        for c in self.cartes_evaluation:
            if c not in self.boards:
                raise ValueError(f"Carte d'évaluation inconnue : {c}. Cartes : {', '.join(self.boards)}")
        self.carte_evaluation = ",".join(self.cartes_evaluation) or None
        self.train, self.eval = [], []
        for k, v in self.exos.items():
            for e in v:
                if ok(e):
                    (self.eval if k in self.cartes_evaluation else self.train).append((k, e["index"]))
        # Échantillon d'évaluation fixe (128 au plus par carte) pour garder des mesures rapides et comparables.
        # Pour une seule carte, même tirage qu'avant (notes comparables aux anciens essais).
        self.eval_fixe = []
        for c in self.cartes_evaluation:
            ev = [x for x in self.eval if x[0] == c]
            self.eval_fixe += sorted(random.Random(4321).sample(ev, min(128, len(ev))))
        self.eval_cles = [k for k, _ in self.eval_fixe]
        self._loaded = {}
        self._variantes = {}

    def board(self, key, k=0):
        if key not in self._loaded:
            self._loaded[key] = pcb.load(self.boards[key])
        if k == 0:
            return self._loaded[key]
        if (key, k) not in self._variantes:
            self._variantes[(key, k)] = (transformer_carte(self._loaded[key], k),
                                         [transformer_exercice(e, k) for e in self.exos[key]])
        return self._variantes[(key, k)][0]

    def exercices(self, key, k=0):
        if k == 0:
            return self.exos[key]
        self.board(key, k)
        return self._variantes[(key, k)][1]

    def tirer(self, items, k, rng, favoriser=1.0):
        """k exercices tirés sans remise. favoriser > 1 : les pistes de plus de 5 mm et celles
        avec via sont tirées favoriser fois plus souvent (c'est là que se perdent les points)."""
        k = min(k, len(items))
        if favoriser <= 1.0:
            return rng.sample(items, k)
        def poids(it):
            e = self.exos[it[0]][it[1]]
            return favoriser if (e["length"] > 5.0 or len(e.get("via_ids") or []) > 0) else 1.0
        # Efraimidis-Spirakis : clé u^(1/w), on garde les k plus grandes
        cles = sorted(((rng.random() ** (1.0 / poids(it)), j) for j, it in enumerate(items)), reverse=True)
        return [items[j] for _, j in cles[:k]]

    def preparer(self, items, rng, chevelu=True, augmenter=None):
        """Problèmes prêts pour le simulateur. Avec augmentation, chaque exercice reçoit
        une variante (rotation / miroir) tirée au hasard."""
        augmenter = self.augmentation if augmenter is None else augmenter
        out = []
        for key, i in items:
            k = rng.randrange(NB_VARIANTES) if augmenter else 0
            exs = self.exercices(key, k)
            out.append(sim.preparer(self.board(key, k), exs[i], exs, "aleatoire" if chevelu else 0, rng))
        return out

    def problemes_evaluation(self):
        """Exercices de la carte d'évaluation, tels quels (pas de chevelu, pas d'augmentation)."""
        return self.preparer(self.eval_fixe, random.Random(1234), chevelu=False, augmenter=False)


# ===================================================================== évaluation commune

def evaluer(genes, problemes, device, bloc=16, cles=None, essais=1, retour=False):
    """Note moyenne (0 à 100) d'un réseau (genes : vecteur ou (1, N)) sur des problèmes.
    Avec cles (la carte de chaque problème) et plusieurs cartes, la note est la moyenne des notes
    par carte (chaque carte compte autant), et dernier_par_carte garde le détail.

    essais > 1 : plusieurs tracés par piste, on garde celui qui arrive et que le réseau trouve le
    plus probable (reseau.politique_essais). Sans regarder votre piste : utilisable dans KiCad.

    Renvoie (note moyenne, taux d'arrivée en %, liste des tracés proposés)."""
    global dernier_interdit_pct, dernier_par_carte, dernier_par_longueur
    genes = genes.reshape(1, -1).to(device)
    notes, arrivees, traces = [], [], []
    n_int, n_pas = 0.0, 0.0
    with torch.no_grad():
        for k in range(0, len(problemes), bloc):
            pbs = problemes[k:k + bloc]
            lot = sim.Lot(pbs, device)
            if essais > 1:
                pol = reseau.politique_essais(genes, essais, graine=k)
                st, tr = (sim.rollout_retour if retour else sim.rollout)(lot, pol, essais)
                n, _ = sim.noter_lot(lot, st, tr)
                ch = reseau.choix_essai(st, pol.logp)
            else:
                st, tr = (sim.rollout_retour if retour else sim.rollout)(lot, reseau.politique(genes), 1)
                n, _ = sim.noter_lot(lot, st, tr)
                ch = torch.zeros(len(pbs), dtype=torch.long, device=n.device)
            ar = torch.arange(len(pbs), device=n.device)
            notes += n[ar, ch].tolist()
            n_int += float(st["n_interdits"][:, 0].sum())
            n_pas += float(st["n_pas"][:, 0].sum())
            arrivees += st["arrived"][ar, ch].tolist()
            for e in range(len(pbs)):
                c = int(ch[e])
                traces.append({"pos": tr["pos"][e, c][tr["valid"][e, c]].cpu().tolist(),
                               "slot": tr["slot"][e, c][tr["valid"][e, c]].cpu().tolist(),
                               "note": n[e, c].item(), "arrive": bool(st["arrived"][e, c])})
    if not notes:
        return None, None, []
    dernier_interdit_pct = 100.0 * n_int / max(1.0, n_pas)
    dernier_par_longueur = {}
    for (a, b) in TRANCHES:
        v = [n for n, pb in zip(notes, problemes) if a <= pb.ref_length < b]
        if v:
            dernier_par_longueur[f"{a}-{b}"] = {"note": round(sum(v) / len(v), 2), "pistes": len(v)}
    dernier_par_carte = None
    if cles is not None and len(cles) == len(notes) and len(set(cles)) > 1:
        par = {}
        for c, n, a in zip(cles, notes, arrivees):
            par.setdefault(c, []).append((n, a))
        dernier_par_carte = {c: {"note": round(sum(x[0] for x in v) / len(v), 2),
                                 "arrivee_pct": round(100.0 * sum(x[1] for x in v) / len(v), 1)} for c, v in par.items()}
        return (sum(v["note"] for v in dernier_par_carte.values()) / len(dernier_par_carte),
                sum(v["arrivee_pct"] for v in dernier_par_carte.values()) / len(dernier_par_carte), traces)
    return sum(notes) / len(notes), 100.0 * sum(arrivees) / len(arrivees), traces


# Part des pas où le 1er choix du réseau (avant le masque) était interdit, lors du dernier evaluer()
dernier_interdit_pct = None
# Détail par carte du dernier evaluer() sur plusieurs cartes ({carte: {note, arrivee_pct}}), sinon None
dernier_par_carte = None
# Note par tranche de longueur de piste (mm) du dernier evaluer()
TRANCHES = [(0, 2), (2, 5), (5, 10), (10, 20), (20, 1000)]
dernier_par_longueur = None


def genes_instinct(device="cpu"):
    """Réseau « vide » qui va seulement droit vers la cible : le point de comparaison."""
    g = torch.zeros(1, reseau.nb_poids(), device=device)
    g[0, -1] = 3.0
    return g


def sauver_modele(chemin, genes, **infos):
    from . import commun
    commun.sauver_torch(dict(genes=genes.detach().reshape(-1).cpu(), nb_poids=reseau.nb_poids(), vision=sim.VISION,
                             format_actions=sim.FORMAT_ACTIONS, **infos), chemin)


def charger_modele(chemin, device="cpu"):
    data = torch.load(chemin, map_location=device, weights_only=True)
    raison = reseau.incompatibilite(data)
    if raison:
        raise ValueError(f"{os.path.basename(chemin)} : {raison}")
    sim.set_vision(data.get("vision", "3vues"))
    return data["genes"].to(device), data
