"""Lance l'apprentissage par imitation (1re étape du mode hybride).

Exemple (PowerShell, depuis le dossier du projet) :
    python -m autorouteur.imiter --donnees donnees --modeles essais\\imitation --duree 120

Le meilleur réseau (sur la carte d'évaluation) est enregistré dans <modeles>\\meilleur_modele.pt.
Pour l'affiner ensuite par algorithme génétique :
    python -m autorouteur.entrainer --modeles essais\\hybride --depart essais\\imitation\\meilleur_modele.pt
"""
import argparse
import sys
from dataclasses import asdict

from . import commun, donnees, imitation


def parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--donnees", default="donnees")
    ap.add_argument("--modeles", default="essais/imitation")
    ap.add_argument("--duree", type=float, default=10, help="durée en minutes (si --jusqua n'est pas donné)")
    ap.add_argument("--jusqua", help="heure de fin, ex. 06:00")
    ap.add_argument("--exercices", type=int, help="exercices par lot (défaut 128)")
    ap.add_argument("--taux", type=float, help="taux d'apprentissage (défaut 0,001)")
    ap.add_argument("--dagger", type=float, help="part max des pas joués par le réseau lui-même (défaut 0,6)")
    ap.add_argument("--longueur-max", type=float, help="longueur max des pistes (mm, défaut 30)")
    ap.add_argument("--vision", help="3vues (défaut), unique_025, unique_01, 3vues_xl, precis")
    ap.add_argument("--carte-evaluation", default="auto", help="carte gardée de côté (défaut : automatique)")
    ap.add_argument("--sans-augmentation", action="store_true", help="pas de rotations ni de miroirs")
    ap.add_argument("--appareil", help="cuda ou cpu (par défaut : cuda si disponible)")
    ap.add_argument("--depart", help="modèle de départ (.pt, même vision), au lieu d'un réseau au hasard")
    ap.add_argument("--poids-via", type=float, help="l'erreur sur un via compte ce nombre de fois (défaut 4)")
    ap.add_argument("--poids-interdit", type=float, help="pénalité sur la probabilité donnée aux actions interdites (défaut 1, 0 = aucune)")
    ap.add_argument("--poids-interdit-depart", type=float, help="la pénalité des interdits démarre à cette valeur (défaut 0,2)")
    ap.add_argument("--rampe-interdit", type=int, help="lots pour monter jusqu'à --poids-interdit (défaut 500, 0 = d'un coup)")
    ap.add_argument("--evaluation-tous-les", type=int, help="lots entre deux notes sur les cartes de test (défaut 10)")
    ap.add_argument("--marge-record", type=float, help="un record doit battre le précédent d'au moins ce nombre de points (défaut 0)")
    ap.add_argument("--favoriser-longues", type=float, help="pistes > 5 mm et avec via tirées ce nombre de fois plus souvent (défaut 1)")
    ap.add_argument("--sans-cibles-douces", action="store_true", help="une seule bonne longueur par pas (ancien comportement)")
    ap.add_argument("--dagger-fixe", action="store_true", help="DAgger à partir du lot 200 (ancien comportement) au lieu de « selon la courbe »")
    ap.add_argument("--sans-decroissance", action="store_true", help="taux d'apprentissage constant au lieu de la décroissance cosinus")
    return ap


def main(argv=None):
    args = parser().parse_args(argv)
    cfg = imitation.ConfigImitation()
    for attr, val in (("exercices_par_lot", args.exercices), ("taux_apprentissage", args.taux),
                      ("dagger_max", args.dagger), ("longueur_max_mm", args.longueur_max), ("vision", args.vision),
                      ("depart", args.depart), ("poids_via", args.poids_via),
                      ("poids_interdit", args.poids_interdit), ("poids_interdit_depart", args.poids_interdit_depart),
                      ("rampe_interdit", args.rampe_interdit), ("marge_record", args.marge_record),
                      ("favoriser_longues", args.favoriser_longues), ("evaluation_tous_les", args.evaluation_tous_les)):
        if val is not None:
            setattr(cfg, attr, val)
    cfg.carte_evaluation = args.carte_evaluation
    cfg.augmentation = not args.sans_augmentation
    if args.sans_cibles_douces:
        cfg.cibles_douces = False
    if args.dagger_fixe:
        cfg.dagger_mode = "fixe"
    if args.sans_decroissance:
        cfg.decroissance = "aucune"

    journal = commun.Journal(args.modeles)
    commun.ecrire_config(args.modeles, "imitation", asdict(cfg))
    d = donnees.Donnees(args.donnees, cfg.carte_evaluation, cfg.longueur_max_mm, cfg.augmentation)
    imi = imitation.Imitateur(d, args.modeles, cfg, args.appareil)
    journal(f"Reprise au lot {imi.etat.iteration}")
    try:
        imi.entrainer(commun.fin_epoch(args.duree, args.jusqua), journal)
    except KeyboardInterrupt:
        journal("Arrêt demandé : sauvegarde...")
        imi.sauver()
    journal("Fin de la session d'imitation.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
