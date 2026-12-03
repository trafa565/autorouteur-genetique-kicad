"""Tests de l'étape 2 : simulateur, réseau et algorithme génétique (petite carte inventée)."""
import random
import torch

from autorouteur import sexpr, pcb, exercices, simulateur as sim, reseau
from tests.test_etape1 import CARTE


def probleme():
    b = pcb.from_tree(sexpr.parse(CARTE), "test")
    exs = [e.to_dict() for e in exercices.build_exercises(b)]
    ex = [e for e in exs if e["net"] == 1][0]
    return b, ex, exs


def test_preparation_et_reference_libre():
    b, ex, exs = probleme()
    pb = sim.preparer(b, ex, exs, "aleatoire", random.Random(0))
    assert pb.valid.tolist() == [True, False, False, True]   # carte 2 couches : F.Cu et B.Cu
    lot = sim.Lot([pb], "cpu")
    pos = torch.tensor(pb.ref[None, :, :2])
    slots = torch.tensor(pb.ref[None, :, 2]).long()
    # votre piste respecte l'isolement (contrôle exact)
    assert bool((lot._dist_at(pos, slots) >= pb.width / 2 + pb.clearance).all())


def test_reseau_et_rollout():
    b, ex, exs = probleme()
    lot = sim.Lot([sim.preparer(b, ex, exs)], "cpu")
    P = 4
    genes = reseau.init_population(P, "cpu", torch.Generator().manual_seed(0))
    assert genes.shape == (P, reseau.nb_poids())
    st, trace = sim.rollout(lot, reseau.politique(genes), P)
    notes, _ = sim.noter_lot(lot, st, trace)
    assert notes.shape == (1, P) and (notes >= 0).all() and (notes <= 100).all()


def test_jamais_de_virage_a_90():
    b, ex, exs = probleme()
    lot = sim.Lot([sim.preparer(b, ex, exs)], "cpu")
    genes = reseau.init_population(8, "cpu", torch.Generator().manual_seed(1))
    st, trace = sim.rollout(lot, reseau.politique(genes), 8)
    from autorouteur import notation
    for p in range(8):
        chemin = sim.trace_vers_chemin(lot, trace, 0, p, b.copper_layers)
        sharp, _ = notation.angle_stats(chemin[:-1] if st["arrived"][0, p] else chemin)
        assert sharp == 0


def test_les_trois_visions():
    b, ex, exs = probleme()
    for nom in sim.VISIONS:
        sim.set_vision(nom)
        try:
            lot = sim.Lot([sim.preparer(b, ex, exs)], "cpu")
            genes = reseau.init_population(2, "cpu", torch.Generator().manual_seed(0))
            vues, scal = lot.observe(lot.initial(2))
            assert reseau.forward(genes, vues, scal).shape == (1, 2, sim.NB_ACTIONS)
        finally:
            sim.set_vision("3vues")


def test_instinct_seul_arrive():
    b, ex, exs = probleme()
    lot = sim.Lot([sim.preparer(b, ex, exs)], "cpu")
    genes = torch.zeros(1, reseau.nb_poids())
    genes[0, -1] = 3.0
    st, _ = sim.rollout(lot, reseau.politique(genes), 1)
    assert bool(st["arrived"][0, 0])
