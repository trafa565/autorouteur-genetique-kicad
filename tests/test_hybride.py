"""Tests du mode hybride : augmentation, professeur, imitation, évaluation commune, interface."""
import gzip
import json
import math
import random
import time

import torch

from autorouteur import donnees, evaluer, genetique, imitation, interface, pcb, sexpr, exercices, simulateur as sim
from autorouteur.professeur import Professeur
from tests.test_etape1 import CARTE


def dossier_donnees(tmp_path):
    """Deux copies de la carte de test : une pour l'entraînement, une pour l'évaluation."""
    (tmp_path / "exercices").mkdir()
    for nom in ("carte_a", "carte_b"):
        f = tmp_path / f"{nom}.kicad_pcb"
        f.write_text(CARTE, encoding="utf-8")
        b = pcb.load(str(f), nom)
        exs = [e.to_dict() for e in exercices.build_exercises(b)]
        with gzip.open(tmp_path / "exercices" / f"{nom}.json.gz", "wt", encoding="utf-8") as fh:
            json.dump({"fichier": str(f), "carte": nom, "exercices": exs}, fh)
    return str(tmp_path)


def test_augmentation_garde_les_distances(tmp_path):
    d = donnees.Donnees(dossier_donnees(tmp_path), "carte_b")
    assert d.carte_evaluation == "carte_b" and d.train and d.eval
    assert all(k == "carte_a" for k, _ in d.train) and all(k == "carte_b" for k, _ in d.eval)
    b0 = d.board("carte_a")
    for k in range(donnees.NB_VARIANTES):
        bk = d.board("carte_a", k)
        p0, q0 = b0.pads[0], b0.pads[1]
        pk, qk = bk.pads[0], bk.pads[1]
        assert math.isclose(math.hypot(p0.x - q0.x, p0.y - q0.y), math.hypot(pk.x - qk.x, pk.y - qk.y), abs_tol=1e-9)
        # la piste transformée part toujours du centre de la pastille transformée
        ex, ex0 = d.exercices("carte_a", k)[0], d.exercices("carte_a")[0]
        i = next(j for j, p in enumerate(b0.pads) if math.hypot(p.x - ex0["path"][0][0], p.y - ex0["path"][0][1]) < 1e-6)
        assert math.hypot(bk.pads[i].x - ex["path"][0][0], bk.pads[i].y - ex["path"][0][1]) < 1e-6


def test_reference_libre_dans_toutes_les_variantes(tmp_path):
    d = donnees.Donnees(dossier_donnees(tmp_path), "carte_b")
    rng = random.Random(0)
    for k in range(donnees.NB_VARIANTES):
        exs = d.exercices("carte_a", k)
        ex = [e for e in exs if e["net"] == 1][0]
        pb = sim.preparer(d.board("carte_a", k), ex, exs, 0, rng)
        lot = sim.Lot([pb], "cpu")
        pos = torch.tensor(pb.ref[None, :, :2])
        slots = torch.tensor(pb.ref[None, :, 2]).long()
        assert bool((lot._dist_at(pos, slots) >= pb.width / 2 + pb.clearance - 1e-6).all()), k


def test_le_professeur_arrive_au_pad(tmp_path):
    d = donnees.Donnees(dossier_donnees(tmp_path), "carte_b")
    pbs = d.preparer(d.train, random.Random(0), chevelu=False, augmenter=False)
    lot = sim.Lot(pbs, "cpu")
    prof = Professeur(lot, 1)

    st = lot.initial(1)
    for _ in range(lot.max_steps):
        if not st["alive"].any():
            break
        masque = lot.masque_actions(st)
        st["_impasse"] = ~masque.any(-1)
        a = prof.actions(st, masque)
        assert bool(((a < 0) | masque.gather(-1, a.clamp_min(0)[..., None])[..., 0]).all())  # toujours autorisée
        lot.step(st, a.clamp_min(0))
    assert st["arrived"].float().mean() >= 0.5


def test_imitation_apprend(tmp_path):
    d = donnees.Donnees(dossier_donnees(tmp_path), "carte_b")
    cfg = imitation.ConfigImitation(exercices_par_lot=4, evaluation_tous_les=2, sauvegarde_tous_les=2, taux_apprentissage=3e-3)
    imi = imitation.Imitateur(d, str(tmp_path / "imi"), cfg, "cpu")
    pbs = d.preparer(d.train, random.Random(0), chevelu=False, augmenter=False)
    avant, _, _ = imi.passe(pbs, apprendre=False)
    for _ in range(15):
        imi.passe(pbs, apprendre=True)
    apres, _, _ = imi.passe(pbs, apprendre=False)
    assert apres < avant
    # 2 lots exactement, quelle que soit la vitesse du PC : le fichier ARRETER est déposé après le 2e
    imi.cfg.evaluation_tous_les = 1

    lots = []

    def journal(m):
        if isinstance(m, dict) and m.get("type") == "imitation":
            lots.append(m)
            if len(lots) == 2:
                (tmp_path / "imi" / "ARRETER").touch()

    imi.entrainer(time.time() + 600, journal)
    assert len(lots) == 2 and all("validation" in m for m in lots)
    assert (tmp_path / "imi" / "meilleur_modele.pt").exists()
    # reprise
    imi2 = imitation.Imitateur(d, str(tmp_path / "imi"), cfg, "cpu")
    assert imi2.etat.iteration == imi.etat.iteration


def test_affinage_part_du_modele_d_imitation(tmp_path):
    d = donnees.Donnees(dossier_donnees(tmp_path), "carte_b")
    g = torch.randn(reseau_nb()) * 0.01
    donnees.sauver_modele(str(tmp_path / "depart.pt"), g, mode="imitation")
    cfg = genetique.Config(population=6, exercices_par_generation=2, depart=str(tmp_path / "depart.pt"))
    ent = genetique.Entraineur(d, str(tmp_path / "hyb"), cfg, "cpu")
    assert torch.equal(ent.pop[0], g) and not torch.equal(ent.pop[1], g)
    journal = []
    ent.entrainer(time.time() + 2, journal.append)   # le réseau de départ est évalué avant la 1re génération
    assert any(isinstance(m, dict) and m.get("type") == "depart" for m in journal)
    assert (tmp_path / "hyb" / "meilleur_modele.pt").exists()


def reseau_nb():
    from autorouteur import reseau
    return reseau.nb_poids()


def test_evaluation_commune_et_apercu(tmp_path):
    dd = dossier_donnees(tmp_path)
    m = str(tmp_path / "m.pt")
    donnees.sauver_modele(m, donnees.genes_instinct()[0], mode="genetique")
    r = evaluer.comparer(m, dd, "carte_b", device="cpu")
    assert r["carte"] == "carte_b" and 0 <= r["note"] <= 100
    assert math.isclose(r["note"], r["instinct"])
    ex = r["exercices"][0]
    assert ex["reference"] and ex["propose"] and ex["propose"][0][2] in r["plateau"]["couches"]


def test_interface_construit_les_commandes(tmp_path):
    et = interface.construire_etapes({"nom": "n1", "mode": "hybride", "duree_imitation": "5", "jusqua": "06:00",
                                      "population": "32", "taux": "0.002", "augmentation": False}, "essais", "donnees")
    assert len(et) == 2
    (d1, a1), (d2, a2) = et
    assert "autorouteur.imiter" in a1 and "--taux" in a1 and "--population" not in a1 and "--sans-augmentation" in a1
    assert "autorouteur.entrainer" in a2 and a2[a2.index("--depart") + 1].startswith(d1) and "--jusqua" in a2
    for mauvais in ("../x", "a b", ""):
        try:
            interface.construire_etapes({"nom": mauvais, "mode": "genetique"}, "essais", "donnees")
            raise AssertionError(mauvais)
        except ValueError:
            pass
