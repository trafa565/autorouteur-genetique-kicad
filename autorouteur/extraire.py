"""Construit la base d'exercices à partir d'un dossier de cartes KiCad.

Utilisation (dans un terminal, depuis le dossier du projet) :
    python -m autorouteur.extraire "C:\\Users\\moi\\Documents\\PCB" --sortie donnees

Pour chaque carte, on obtient un fichier donnees/exercices/<carte>.json.gz et un
rapport donnees/rapport_extraction.md avec quelques images d'exemple.
"""
import argparse
import collections
import gzip
import json
import os
import random
import sys
import time

from . import pcb, exercices, notation


def find_boards(paths):
    out = []
    for p in paths:
        if os.path.isdir(p):
            for root, _, files in os.walk(p):
                out += [os.path.join(root, f) for f in files if f.endswith(".kicad_pcb")]
        elif p.endswith(".kicad_pcb"):
            out.append(p)
    return sorted(out)


def process(path, clearance=None):
    board = pcb.load(path, clearance=clearance)
    exs = exercices.build_exercises(board)
    obstacles = notation.Obstacles(board)
    stats = collections.Counter()
    items = []
    for e in exs:
        s = notation.score(e.path, e, obstacles)
        e_dict = e.to_dict()
        e_dict["controle_reference"] = s
        # On n'entraîne que sur les pistes « propres » : votre piste doit avoir 100/100.
        # Les exceptions (collision avec l'isolement, 90°, arcs) sont gardées mais marquées.
        e_dict["utilisable"] = s["note"] >= 99.9
        stats["utilisables"] += e_dict["utilisable"]
        stats["exercices"] += 1
        stats["pastille_a_pastille"] += e.start["kind"] == "pastille" and e.end["kind"] == "pastille"
        stats["avec_via"] += bool(e.via_ids)
        stats["avec_arc"] += e.has_arc
        stats["ref_collision"] += s["collisions"] > 0
        stats["ref_virage_90"] += s["virages_90_ou_plus"] > 0
        stats["ref_hors_45"] += s["directions_hors_45"] > 0
        stats["longueur_totale_mm"] += e.length
        items.append(e_dict)
    return board, stats, items


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("chemins", nargs="+", help="dossiers ou fichiers .kicad_pcb")
    ap.add_argument("--sortie", default="donnees", help="dossier de sortie (défaut : donnees)")
    ap.add_argument("--isolement", type=float, default=None,
                    help="isolement en mm, si vous voulez forcer la valeur pour toutes les cartes")
    ap.add_argument("--apercus", type=int, default=6, help="nombre d'images d'exemple dans le rapport")
    args = ap.parse_args(argv)

    files = find_boards(args.chemins)
    if not files:
        print("Aucun fichier .kicad_pcb trouvé.")
        return 1
    os.makedirs(os.path.join(args.sortie, "exercices"), exist_ok=True)
    os.makedirs(os.path.join(args.sortie, "apercus"), exist_ok=True)

    lines = ["# Rapport d'extraction des exercices", "",
             f"Généré le {time.strftime('%Y-%m-%d %H:%M')} à partir de {len(files)} carte(s).", "",
             "| Carte | Version KiCad | Couches | Isolement | Exercices | Pastille→pastille | Avec via | Avec arc | Réf. en collision | Réf. avec virage ≥ 90° | Réf. hors 45° |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    total = collections.Counter()
    samples = []
    names_seen = collections.Counter()
    for f in files:
        t = time.time()
        try:
            board, stats, items = process(f, args.isolement)
        except Exception as exc:  # une carte illisible ne doit pas tout arrêter
            print(f"  ! {f} : {exc}")
            lines.append(f"| {os.path.basename(f)} | erreur : {exc} | | | | | | | | | |")
            continue
        base = os.path.splitext(os.path.basename(f))[0]
        names_seen[base] += 1
        if names_seen[base] > 1:
            base = f"{base}_{names_seen[base]}"
        out = os.path.join(args.sortie, "exercices", base + ".json.gz")
        with gzip.open(out, "wt", encoding="utf-8") as fh:
            json.dump({"fichier": os.path.abspath(f), "carte": board.summary(), "exercices": items}, fh)
        total.update(stats)
        n = stats["exercices"] or 1
        pct = lambda k: f'{stats[k]} ({100 * stats[k] / n:.0f} %)'
        lines.append(f"| {base} | {board.version} | {len(board.copper_layers)} | {board.clearance} mm | {stats['exercices']} | "
                     f"{pct('pastille_a_pastille')} | {pct('avec_via')} | {pct('avec_arc')} | {pct('ref_collision')} | "
                     f"{pct('ref_virage_90')} | {pct('ref_hors_45')} |")
        print(f"  {base} : {stats['exercices']} exercices ({time.time() - t:.1f} s)")
        samples += [(board, e) for e in items if e["start"]["kind"] == "pastille" and e["end"]["kind"] == "pastille"
                    and len(e["path"]) >= 4]

    n = total["exercices"] or 1
    lines += ["", f"**Total : {total['exercices']} exercices**, {total['longueur_totale_mm'] / 1000:.1f} m de pistes, "
              f"dont **{total['utilisables']} utilisables pour l'entraînement** (votre piste obtient 100/100).", "",
              f"- Pistes de référence en collision avec l'isolement retenu : {total['ref_collision']} ({100 * total['ref_collision'] / n:.1f} %). "
              "Ce sont souvent des exceptions de règles propres à la carte ; on peut les exclure de l'entraînement.",
              f"- Pistes de référence avec un virage de 90° ou plus : {total['ref_virage_90']} ({100 * total['ref_virage_90'] / n:.1f} %).",
              f"- Pistes de référence avec une direction hors 45° (souvent des arcs) : {total['ref_hors_45']} ({100 * total['ref_hors_45'] / n:.1f} %).",
              ""]
    from . import apercu  # import tardif : matplotlib n'est utile que pour les images
    random.Random(0).shuffle(samples)
    if samples and args.apercus:
        lines += ["## Exemples d'exercices", "", "En blanc : votre piste (le corrigé). Elle est retirée de la carte pendant l'exercice.", ""]
        for i, (board, e) in enumerate(samples[:args.apercus]):
            img = os.path.join("apercus", f"exemple_{i + 1}.png")
            apercu.draw_exercise(board, e, os.path.join(args.sortie, img))
            lines.append(f"![exemple {i + 1}]({img.replace(os.sep, '/')})")
    with open(os.path.join(args.sortie, "rapport_extraction.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"Terminé : {total['exercices']} exercices. Rapport : {os.path.join(args.sortie, 'rapport_extraction.md')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
