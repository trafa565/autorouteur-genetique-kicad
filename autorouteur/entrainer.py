"""Lance l'entraînement génétique (mode « génétique » ou affinage du mode « hybride »).

Exemples (PowerShell, depuis le dossier du projet) :
    python -m autorouteur.entrainer --donnees donnees --modeles essais\\genetique --duree 30
    python -m autorouteur.entrainer --modeles essais\\hybride --depart essais\\imitation\\meilleur_modele.pt --jusqua 06:00

L'entraînement reprend automatiquement depuis la dernière sauvegarde du dossier --modeles.
"""
import argparse
import sys
from dataclasses import asdict

from . import commun, genetique


def parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--donnees", default="donnees")
    ap.add_argument("--modeles", default="modeles")
    ap.add_argument("--duree", type=float, default=10, help="durée en minutes (si --jusqua n'est pas donné)")
    ap.add_argument("--jusqua", help="heure de fin, ex. 06:00")
    ap.add_argument("--population", type=int)
    ap.add_argument("--exercices", type=int, help="exercices par génération")
    ap.add_argument("--mutation", type=float, help="force de mutation de départ (défaut 0,02)")
    ap.add_argument("--elite", type=float, help="part de l'élite gardée telle quelle (défaut 0,06)")
    ap.add_argument("--parents", type=float, help="part des meilleurs qui deviennent parents (défaut 0,25)")
    ap.add_argument("--longueur-max", type=float, help="longueur max des pistes (mm, défaut 30)")
    ap.add_argument("--vision", help="3vues (défaut), unique_025, unique_01, 3vues_xl, precis")
    ap.add_argument("--carte-evaluation", default="auto", help="carte gardée de côté (défaut : automatique)")
    ap.add_argument("--sans-augmentation", action="store_true", help="pas de rotations ni de miroirs")
    ap.add_argument("--depart", help="modèle de départ (mode hybride), ex. essais\\imitation\\meilleur_modele.pt")
    ap.add_argument("--appareil", help="cuda ou cpu (par défaut : cuda si disponible)")
    ap.add_argument("--selection", choices=["croisement", "evolution", "mutation"],
                    help="croisement (défaut), evolution (variations autour d'un modèle central, moyenne des gagnantes) "
                         "ou mutation (chaque poids retouché de +o puis -o, gains positifs appliqués ensemble)")
    ap.add_argument("--o", type=float, dest="mutation_o", help="mutation : taille de la retouche o (défaut 0,02)")
    ap.add_argument("--couches", help="mutation : couches retouchées, ex. d2 (sortie, défaut) ou d2,d1")
    ap.add_argument("--penalite-interdit", type=float, help="points retirés de la note de sélection si 100 %% des pas "
                                                            "voulaient une action interdite (défaut 50, 0 = aucune)")
    ap.add_argument("--passages", type=int, help="évolution : N, générations sur le même lot d'exercices (défaut 1)")
    ap.add_argument("--cible", type=float, help="évolution : %%target, note à dépasser pour garder une variation "
                                                 "(défaut : la note du modèle central sur le lot)")
    ap.add_argument("--variation", type=float, help="évolution : taille des variations (défaut 0,01)")
    ap.add_argument("--variations", type=int, help="évolution : nombre de variations créées par tour (défaut 126)")
    ap.add_argument("--validation-tous-les", type=int, help="générations entre deux notes sur les cartes d'évaluation (défaut 25)")
    ap.add_argument("--retour-apres", type=int, help="générations sans record avant de revenir au meilleur modèle (défaut 100)")
    ap.add_argument("--marge-record", type=float, help="un record doit battre le précédent d'au moins ce nombre de points (défaut 0)")
    ap.add_argument("--favoriser-longues", type=float, help="pistes > 5 mm et avec via tirées ce nombre de fois plus souvent (défaut 1)")
    ap.add_argument("--demi-precision", action="store_true",
                    help="convolutions en float16 sur GPU : environ 25 %% plus rapide en vision 3vues_xl, "
                         "sans gain en 3vues ; décisions très légèrement différentes")
    return ap


def main(argv=None):
    args = parser().parse_args(argv)
    cfg = genetique.Config()
    for attr, val in (("population", args.population), ("exercices_par_generation", args.exercices),
                      ("mutation_initiale", args.mutation), ("part_elite", args.elite),
                      ("part_parents", args.parents), ("longueur_max_mm", args.longueur_max),
                      ("vision", args.vision), ("depart", args.depart), ("selection", args.selection),
                      ("passages", args.passages), ("cible_pct", args.cible), ("variation", args.variation),
                      ("variations", args.variations), ("mutation_o", args.mutation_o),
                      ("couches_mutation", args.couches), ("penalite_interdit", args.penalite_interdit),
                      ("validation_tous_les", args.validation_tous_les), ("retour_apres", args.retour_apres),
                      ("marge_record", args.marge_record), ("favoriser_longues", args.favoriser_longues)):
        if val is not None:
            setattr(cfg, attr, val)
    cfg.carte_evaluation = args.carte_evaluation
    cfg.augmentation = not args.sans_augmentation
    if args.demi_precision:
        cfg.demi_precision = True

    journal = commun.Journal(args.modeles)
    commun.ecrire_config(args.modeles, "hybride" if cfg.depart else "genetique", asdict(cfg))
    d = genetique.Donnees(args.donnees, cfg.carte_evaluation, cfg.longueur_max_mm, cfg.augmentation)
    ent = genetique.Entraineur(d, args.modeles, cfg, args.appareil)
    journal(f"Reprise à la génération {ent.etat.generation}")
    try:
        ent.entrainer(commun.fin_epoch(args.duree, args.jusqua), journal)
    except KeyboardInterrupt:
        journal("Arrêt demandé : sauvegarde...")
        ent.sauver()
    journal("Fin de la session d'entraînement.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
