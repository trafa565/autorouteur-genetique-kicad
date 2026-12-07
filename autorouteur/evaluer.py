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
        "bords": [[round(v, 3) for v in s] for s in board.edges],
        "pads": [[round(p.x, 3), round(p.y, 3), round(p.w, 3), round(p.h, 3), round(p.angle, 1), p.shape,
                  "*" if len(p.layers) > 1 else p.layers[0] if p.layers else "F.Cu", round(p.corner, 3)]
                 for p in board.pads],
        "pistes": [[round(s.x1, 3), round(s.y1, 3), round(s.x2, 3), round(s.y2, 3), round(s.width, 3), s.layer, s.id]
                   for s in board.segments],
        "vias": [[round(v.x, 3), round(v.y, 3), round(v.size, 3), v.id] for v in board.vias],
    }


def comparer(modele, dossier_donnees="donnees", carte_evaluation="auto", longueur_max_mm=30.0, device=None, essais=1,
             retour=False):
    """Note un modèle sur la carte d'évaluation et renvoie tout ce qu'il faut pour l'aperçu."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    genes, infos = donnees.charger_modele(modele, device)          # fixe aussi la vision
    d = donnees.Donnees(dossier_donnees, carte_evaluation, longueur_max_mm, augmentation=False)
    pbs = d.problemes_evaluation()
    note, arrivee, traces = donnees.evaluer(genes, pbs, device, cles=d.eval_cles, essais=essais, retour=retour)
    par_carte = donnees.dernier_par_carte
    par_longueur = donnees.dernier_par_longueur
    instinct, _, _ = donnees.evaluer(donnees.genes_instinct(device), pbs, device, cles=d.eval_cles)
    instinct_par_carte = donnees.dernier_par_carte
    # Plusieurs cartes d'évaluation : l'aperçu montre la première, la note couvre toutes
    premiere = d.cartes_evaluation[0]
    board = d.board(premiere)
    exos = d.exercices(premiere)
    liste = []
    for (key, i), tr in zip(d.eval_fixe, traces):
        if key != premiere:
            continue
        ex = exos[i]
        liste.append({"index": i, "net": ex.get("net_name", ""), "longueur": round(ex["length"], 2), "largeur": ex["width"],
                      "reference": ex["path"], "propose": _chemin_vers_couches(tr, board.copper_layers),
                      "note": round(tr["note"], 1), "arrive": tr["arrive"],
                      "segments": ex.get("segment_ids", []), "vias": ex.get("via_ids", [])})
    return {"carte": d.carte_evaluation, "note": note, "arrivee_pct": arrivee, "instinct": instinct,
            "par_carte": par_carte, "instinct_par_carte": instinct_par_carte, "par_longueur": par_longueur, "essais": essais,
            "vision": sim.VISION, "infos": {k: v for k, v in infos.items() if k not in ("genes",)},
            "plateau": plateau(board), "exercices": liste}


def sauvegarde_en_cours(dossier):
    """Fichier de reprise de l'essai (population.pt ou imitation.pt), ou None."""
    for nom in ("population.pt", "imitation.pt"):
        p = os.path.join(dossier, nom)
        if os.path.exists(p):
            return p
    return None


def modele_actuel(dossier):
    """Le dernier réseau de l'essai, même jamais évalué : le meilleur de la dernière génération
    (génétique) ou le réseau en cours d'apprentissage (imitation). Écrit modele_actuel.pt
    (recréé si la sauvegarde de l'essai est plus récente) et renvoie son chemin, ou None."""
    src = sauvegarde_en_cours(dossier)
    if src is None:
        return None
    dest = os.path.join(dossier, "modele_actuel.pt")
    if os.path.exists(dest) and os.path.getmtime(dest) >= os.path.getmtime(src):
        return dest
    data = torch.load(src, map_location="cpu")
    if data.get("format_actions", 1) != sim.FORMAT_ACTIONS:
        raise ValueError(f"Cet essai est un {sim.ANCIEN_FORMAT}")
    genes = data["pop"][0] if "pop" in data else data["genes"]
    sim.set_vision(data.get("vision", "3vues"))
    etat = {}
    p = os.path.join(dossier, "etat.json")
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            etat = json.load(f)
    infos = {"mode": lire_essai(dossier).get("mode", "?")}
    if "generation" in etat:
        infos["generation"] = etat["generation"]
    if "iteration" in etat:
        infos["iteration"] = etat["iteration"]
    donnees.sauver_modele(dest, genes, **infos)
    return dest


def modeles_essai(dossier):
    """Modèles visibles d'un essai : {"meilleur": chemin ou None, "actuel": True/False}."""
    m = chemin_modele(dossier)
    return {"meilleur": os.path.exists(m), "actuel": sauvegarde_en_cours(dossier) is not None,
            "compatible": essai_compatible(dossier)}


def essai_compatible(dossier):
    """Faux pour un essai créé avec un ancien format du réseau."""
    from .commun import format_essai
    return format_essai(dossier) in (None, sim.FORMAT_ACTIONS)


def comparer_essai(dossier, dossier_donnees="donnees", device=None, modele="auto", carte=None):
    """Comme `comparer`, avec les réglages de l'essai et un cache (recalculé si le modèle change).

    modele : « meilleur » (meilleur_modele.pt), « actuel » (dernier réseau, voir modele_actuel)
    ou « auto » (le meilleur s'il existe, sinon l'actuel). carte : carte à afficher (par défaut
    la carte d'évaluation de l'essai, jamais vue à l'entraînement)."""
    if not essai_compatible(dossier):
        raise ValueError(f"Cet essai est un {sim.ANCIEN_FORMAT}")
    if modele == "auto":
        modele = "meilleur" if os.path.exists(chemin_modele(dossier)) else "actuel"
    if modele == "meilleur":
        chemin = chemin_modele(dossier)
        if not os.path.exists(chemin):
            return None
    elif modele == "actuel":
        chemin = modele_actuel(dossier)
        if chemin is None:
            return None
    else:
        raise ValueError(f"modèle inconnu : {modele}")
    cfg = lire_essai(dossier).get("config", {})
    carte_essai = cfg.get("carte_evaluation", "auto")
    carte = carte or carte_essai
    nom_cache = "apercu_evaluation.json" if (modele, carte) == ("meilleur", carte_essai) else \
        f"apercu_{modele}_{''.join(c if c.isalnum() or c in '-_' else '_' for c in carte)}.json"
    cache = os.path.join(dossier, nom_cache)
    if os.path.exists(cache) and os.path.getmtime(cache) >= os.path.getmtime(chemin):
        with open(cache, encoding="utf-8") as f:
            res = json.load(f)
    else:
        res = comparer(chemin, dossier_donnees, carte, cfg.get("longueur_max_mm", 30.0), device)
        res["infos"] = {k: v for k, v in res["infos"].items() if isinstance(v, (int, float, str, bool, type(None)))}
        with open(cache + ".tmp", "w", encoding="utf-8") as f:
            json.dump(res, f)
        os.replace(cache + ".tmp", cache)
    res["modele"] = modele
    # Une carte autre que celle d'évaluation de l'essai a servi à l'entraînement
    reelle = carte_evaluation_essai(dossier)
    res["carte_vue"] = reelle is not None and res["carte"] != reelle
    return res


def carte_evaluation_essai(dossier):
    """Nom de la carte d'évaluation réellement utilisée par l'essai (lu dans mesures.jsonl si
    elle était « auto »), ou None si on ne la connaît pas encore."""
    carte = lire_essai(dossier).get("config", {}).get("carte_evaluation", "auto")
    if carte != "auto":
        return carte
    p = os.path.join(dossier, "mesures.jsonl")
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            for ligne in f:
                if '"reference"' in ligne:
                    try:
                        return json.loads(ligne).get("carte_evaluation")
                    except ValueError:
                        pass
    return None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("essais", nargs="+", help="dossiers d'essai ou fichiers .pt")
    ap.add_argument("--donnees", default="donnees")
    ap.add_argument("--carte-evaluation", default="auto")
    ap.add_argument("--appareil")
    ap.add_argument("--retour", action="store_true", help="sortie d'impasse par retour en arrière")
    ap.add_argument("--essais", type=int, default=1, dest="nb_essais", help="tracés essayés par piste (on garde le meilleur, défaut 1)")
    args = ap.parse_args(argv)
    print(f"{'essai':40s} {'mode':10s} {'vision':10s} {'note':>6s} {'arrivées':>9s}")
    instinct = None
    for e in args.essais:
        m = chemin_modele(e)
        if not os.path.exists(m):
            print(f"{e:40s} (pas encore de meilleur_modele.pt)")
            continue
        try:
            r = comparer(m, args.donnees, args.carte_evaluation, device=args.appareil, essais=args.nb_essais, retour=args.retour)
        except ValueError as err:
            print(f"{e:40s} {err}")
            continue
        instinct = r["instinct"]
        print(f"{e:40s} {str(r['infos'].get('mode', '?')):10s} {r['vision']:10s} {r['note']:6.1f} {r['arrivee_pct']:8.1f}%"
              + ("".join(f"   {c} {v['note']:.1f}" for c, v in r["par_carte"].items()) if r.get("par_carte") else ""))
    if instinct is not None:
        print(f"{'(instinct : aller droit vers la cible)':40s} {'':10s} {'':10s} {instinct:6.1f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
