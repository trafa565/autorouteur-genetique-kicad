"""Inspection d'un modèle pour l'interface : architecture, poids couche par couche, et ce que le
réseau voit et calcule à un pas donné d'une piste de la carte d'évaluation.

Tout se calcule sur le processeur : l'inspection ne gêne pas un entraînement en cours sur le GPU.
"""
import math
import random

import torch
import torch.nn.functional as F

from . import donnees, reseau, simulateur as sim

NOMS_CANAUX = ["Zones interdites F.Cu", "Zones interdites In1.Cu", "Zones interdites In2.Cu", "Zones interdites B.Cu",
               "Même équipotentielle F.Cu", "Même équipotentielle In1.Cu", "Même équipotentielle In2.Cu",
               "Même équipotentielle B.Cu", "Chevelu", "Hors carte", "Cible"]
DIRECTIONS = ["→ est", "↘ sud-est", "↓ sud", "↙ sud-ouest", "← ouest", "↖ nord-ouest", "↑ nord", "↗ nord-est"]
COUCHES = ["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"]


def noms_scalaires():
    n = ["Direction de la cible x", "Direction de la cible y", "Distance de la cible (log)"]
    n += [f"Couche actuelle {c}" for c in COUCHES] + [f"Couche cible {c}" for c in COUCHES]
    n += [f"Direction actuelle {d}" for d in DIRECTIONS] + ["Direction actuelle : aucune (départ, via)"]
    n += ["Vias posés / 4", "Épaisseur imposée de la piste (mm)", "Isolement (mm)", "Carte à plus de 2 couches"]
    n += [f"Type de signal : {t}" for t in sim.TYPES_SIGNAL]
    return n


def noms_actions():
    out = []
    for a in range(sim.NB_MOUVEMENTS):
        out.append(f"{DIRECTIONS[a % 8]} · {str(sim.LONGUEURS[a // 8]).replace('.', ',')} mm")
    out += ["via vers la 1re autre couche", "via vers la 2e autre couche", "via vers la 3e autre couche"]
    return out


def _r(t, n=4):
    return [round(float(v), n) for v in t.reshape(-1).tolist()]


def _stats(t):
    t = t.reshape(-1).float()
    lo, hi = float(t.min()), float(t.max())
    h = torch.histc(t, bins=30, min=lo, max=hi if hi > lo else lo + 1e-6)
    return {"n": t.numel(), "moyenne": round(float(t.mean()), 5), "ecart": round(float(t.std()) if t.numel() > 1 else 0.0, 5),
            "min": round(lo, 5), "max": round(hi, 5), "nuls_pct": round(100 * float((t.abs() < 1e-6).float().mean()), 2),
            "histo": [int(v) for v in h.tolist()]}


def description_couche(nom, forme):
    if nom == "instinct":
        return "Force de l'« instinct » : envie d'aller vers la cible, ajoutée aux scores des déplacements"
    if nom.startswith("v"):
        i, j = nom[1], nom.split(".")[1][1:]
        n, c = sim.vision()["vues"][int(i)]
        genre = "filtres" if nom.endswith(".w") else "biais"
        return f"Vue {int(i) + 1} ({n} × {n} cases de {c} mm), étage de convolution {int(j) + 1} : {genre}"
    if nom.startswith("d1"):
        return "Couche dense : toutes les vues + les 30 nombres → 64 neurones" + (" (poids)" if nom.endswith(".w") else " (biais)")
    return "Sortie : 64 neurones → scores des 35 actions" + (" (poids)" if nom.endswith(".w") else " (biais)")


def charger(chemin):
    genes, infos = donnees.charger_modele(chemin, "cpu")
    return genes.reshape(1, -1).float(), {k: v for k, v in infos.items() if isinstance(v, (int, float, str, bool, type(None)))}


def resume(chemin):
    """Architecture, statistiques et valeurs de toutes les couches."""
    genes, infos = charger(chemin)
    w = reseau.unpack(genes)
    couches = []
    for nom, forme in reseau.shapes():
        t = w[nom][0]
        couches.append({"nom": nom, "forme": list(forme), "description": description_couche(nom, forme),
                        "stats": _stats(t), "valeurs": _r(t)})
    return {"vision": sim.VISION, "vues": [list(v) for v in sim.vision()["vues"]], "nb_poids": reseau.nb_poids(),
            "infos": infos, "couches": couches, "canaux": NOMS_CANAUX, "scalaires": noms_scalaires(),
            "actions": noms_actions(), "longueurs": list(sim.LONGUEURS)}


class Pas:
    """Rejoue une piste de la carte d'évaluation et renvoie tout ce que le réseau voit et calcule à un pas."""

    def __init__(self, dossier_donnees):
        self.dossier = dossier_donnees
        self._d = {}

    def donnees(self, carte):
        if carte not in self._d:
            self._d[carte] = donnees.Donnees(self.dossier, carte, augmentation=False)
        return self._d[carte]

    def calculer(self, chemin, carte, exo, pas):
        genes, _ = charger(chemin)
        d = self.donnees(carte)
        exo = max(0, min(int(exo), len(d.eval_fixe) - 1))
        (cle, i) = d.eval_fixe[exo]
        pb = d.preparer([(cle, i)], random.Random(0), chevelu=False, augmenter=False)
        lot = sim.Lot(pb, "cpu")
        st = lot.initial(1)
        pol = reseau.politique(genes)
        trace = [st["pos"][0, 0].tolist() + [int(st["slot"][0, 0])]]
        k = 0
        with torch.inference_mode():
            while k < int(pas) and st["alive"].any() and k < lot.max_steps:
                m = lot.masque_actions(st)
                st["_impasse"] = ~m.any(-1)
                v, s = lot.observe(st)
                lot.step(st, pol(v, s, m))
                trace.append(st["pos"][0, 0].tolist() + [int(st["slot"][0, 0])])
                k += 1
            fini = not bool(st["alive"].any())
            m = lot.masque_actions(st)
            vues, scal = lot.observe(st)
            act = self._activations(genes, vues, scal)
        logits = act["logits"].masked_fill(~m[0, 0], -1e9)
        probs = F.softmax(logits, -1)
        ex = d.exercices(cle)[i]
        return {
            "carte": cle, "exercice": exo, "nb_exercices": len(d.eval_fixe), "net": ex.get("net_name", ""),
            "pas": k, "termine": fini, "arrive": bool(st["arrived"][0, 0]), "collision": bool(st["crashed"][0, 0]),
            "position": [round(x, 3) for x in st["pos"][0, 0].tolist()], "couche": COUCHES[int(st["slot"][0, 0])],
            "trace": [[round(a, 3), round(b, 3), c] for a, b, c in trace],
            "reference": [[round(p[0], 3), round(p[1], 3)] for p in ex["path"]],
            "vues": [{"taille": int(v.shape[-1]), "canaux": [_r(v[0, 0, c], 3) for c in range(v.shape[2])]} for v in vues],
            "scalaires": _r(scal[0, 0]),
            "convolutions": act["convs"],
            "dense": _r(act["dense"]),
            "scores": _r(act["logits"]), "probas": _r(probs), "autorise": [bool(b) for b in m[0, 0].tolist()],
            "choix": int(torch.argmax(logits)), "instinct": _r(act["instinct"]),
        }

    @staticmethod
    def _activations(genes, vues, scal):
        """Comme reseau.forward, en gardant chaque étape."""
        w = reseau.unpack(genes)
        E, P = scal.shape[:2]
        convs, feats = [], []
        for i, x in enumerate(vues):
            j, etages = 0, []
            while f"v{i}.c{j}.w" in w:
                x = F.relu(reseau._gconv(x, w[f"v{i}.c{j}.w"], w[f"v{i}.c{j}.b"]))
                etages.append({"taille": int(x.shape[-1]), "canaux": [_r(x[0, 0, c], 3) for c in range(x.shape[2])]})
                j += 1
            convs.append(etages)
            feats.append(x.reshape(E, P, -1))
        h = torch.cat(feats + [scal], -1)
        h = F.relu(torch.einsum("epi,pio->epo", h, w["d1.w"]) + w["d1.b"][None])
        logits = torch.einsum("epi,pio->epo", h, w["d2.w"]) + w["d2.b"][None]
        dist = torch.expm1(scal[..., 2:3])
        cible = scal[..., :2] * dist
        gain = dist - (cible[..., None, :] - sim.MOUVEMENTS[None, None]).norm(dim=-1)
        inst = w["instinct"][None, :, :] * gain
        total = torch.cat([logits[..., :sim.NB_MOUVEMENTS] + inst, logits[..., sim.NB_MOUVEMENTS:]], -1)
        return {"convs": convs, "dense": h[0, 0], "logits": total[0, 0], "instinct": inst[0, 0]}
