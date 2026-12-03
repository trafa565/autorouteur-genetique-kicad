"""Évaluation commune : note n'importe quel modèle (génétique, imitation, hybride) sur la
carte d'évaluation, et prépare l'aperçu « pistes proposées / pistes d'origine » de l'interface.

Exemple (PowerShell) : comparer plusieurs essais sur la même carte d'évaluation
    python -m autorouteur.evaluer essais\\imitation essais\\hybride essais\\genetique

Chaque argument est un dossier d'essai (contenant meilleur_modele.pt) ou un fichier .pt.
"""
import argparse
import json
import os
import sys

import torch

from . import donnees, simulateur as sim


def lire_essai(dossier):
    """Contenu de essai.json (mode et réglages), ou {} s'il est absent."""
    p = os.path.join(dossier, "essai.json")
    if not os.path.exists(p):
        return {}
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def chemin_modele(cible):
    return cible if cible.endswith(".pt") else os.path.join(cible, "meilleur_modele.pt")


def _chemin_vers_couches(trace, copper):
    inv = {}
    for l in copper:
        k = sim.emplacement(l, copper)
        if k is not None:
            inv[k] = l
    out = []
    for (x, y), s in zip(trace["pos"], trace["slot"]):
        q = [round(x, 3), round(y, 3), inv.get(int(s), "F.Cu")]
        if out and out[-1] == q:
            continue
        out.append(q)
    return out


def plateau(board):
    """Géométrie de la carte pour l'affichage (SVG) dans l'interface."""
    return {
        "nom": board.name,
        "couches": [l for l in board.copper_layers if sim.emplacement(l, board.copper_layers) is not None],
        "contour": board.outline,
        "pads": [[round(p.x, 3), round(p.y, 3), round(p.w, 3), round(p.h, 3), round(p.angle, 1), p.shape,
                  "*" if len(p.layers) > 1 else p.layers[0] if p.layers else "F.Cu", round(p.corner, 3)]
                 for p in board.pads],
        "pistes": [[round(s.x1, 3), round(s.y1, 3), round(s.x2, 3), round(s.y2, 3), round(s.width, 3), s.layer, s.id]
                   for s in board.segments],
        "vias": [[round(v.x, 3), round(v.y, 3), round(v.size, 3), v.id] for v in board.vias],
    }


def comparer(modele, dossier_donnees="donnees", carte_evaluation="auto", longueur_max_mm=30.0, device=None):
    """Note un modèle sur la carte d'évaluation et renvoie tout ce qu'il faut pour l'aperçu."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    genes, infos = donnees.charger_modele(modele, device)          # fixe aussi la vision
    d = donnees.Donnees(dossier_donnees, carte_evaluation, longueur_max_mm, augmentation=False)
    pbs = d.problemes_evaluation()
    note, arrivee, traces = donnees.evaluer(genes, pbs, device)
    instinct, _, _ = donnees.evaluer(donnees.genes_instinct(device), pbs, device)
    board = d.board(d.carte_evaluation)
    exos = d.exercices(d.carte_evaluation)
    liste = []
    for (key, i), tr in zip(d.eval_fixe, traces):
        ex = exos[i]
        liste.append({"index": i, "net": ex.get("net_name", ""), "longueur": round(ex["length"], 2), "largeur": ex["width"],
                      "reference": ex["path"], "propose": _chemin_vers_couches(tr, board.copper_layers),
                      "note": round(tr["note"], 1), "arrive": tr["arrive"],
                      "segments": ex.get("segment_ids", []), "vias": ex.get("via_ids", [])})
    return {"carte": d.carte_evaluation, "note": note, "arrivee_pct": arrivee, "instinct": instinct,
            "vision": sim.VISION, "infos": {k: v for k, v in infos.items() if k not in ("genes",)},
            "plateau": plateau(board), "exercices": liste}


def comparer_essai(dossier, dossier_donnees="donnees", device=None):
    """Comme `comparer`, avec les réglages de l'essai et un cache (recalculé si le modèle change)."""
    modele = chemin_modele(dossier)
    if not os.path.exists(modele):
        return None
    cache = os.path.join(dossier, "apercu_evaluation.json")
    if os.path.exists(cache) and os.path.getmtime(cache) >= os.path.getmtime(modele):
        with open(cache, encoding="utf-8") as f:
            return json.load(f)
    cfg = lire_essai(dossier).get("config", {})
    res = comparer(modele, dossier_donnees, cfg.get("carte_evaluation", "auto"), cfg.get("longueur_max_mm", 30.0), device)
    res["infos"] = {k: v for k, v in res["infos"].items() if isinstance(v, (int, float, str, bool, type(None)))}
    with open(cache + ".tmp", "w", encoding="utf-8") as f:
        json.dump(res, f)
    os.replace(cache + ".tmp", cache)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("essais", nargs="+", help="dossiers d'essai ou fichiers .pt")
    ap.add_argument("--donnees", default="donnees")
    ap.add_argument("--carte-evaluation", default="auto")
    ap.add_argument("--appareil")
    args = ap.parse_args(argv)
    print(f"{'essai':40s} {'mode':10s} {'vision':10s} {'note':>6s} {'arrivées':>9s}")
    instinct = None
    for e in args.essais:
        m = chemin_modele(e)
        if not os.path.exists(m):
            print(f"{e:40s} (pas encore de meilleur_modele.pt)")
            continue
        r = comparer(m, args.donnees, args.carte_evaluation, device=args.appareil)
        instinct = r["instinct"]
        print(f"{e:40s} {str(r['infos'].get('mode', '?')):10s} {r['vision']:10s} {r['note']:6.1f} {r['arrivee_pct']:8.1f}%")
    if instinct is not None:
        print(f"{'(instinct : aller droit vers la cible)':40s} {'':10s} {'':10s} {instinct:6.1f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
