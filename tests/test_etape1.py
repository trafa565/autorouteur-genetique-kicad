"""Tests de l'étape 1 sur une petite carte inventée (aucune carte réelle dans le dépôt)."""
from autorouteur import sexpr, pcb, exercices, notation

CARTE = """(kicad_pcb (version 20241229) (generator "pcbnew")
  (layers (0 "F.Cu" signal) (2 "B.Cu" signal) (25 "Edge.Cuts" user))
  (net 0 "") (net 1 "SIG") (net 2 "GND")
  (gr_rect (start 0 0) (end 30 20) (layer "Edge.Cuts"))
  (footprint "R" (layer "F.Cu") (at 5 10)
    (property "Reference" "R1")
    (pad "1" smd rect (at 0 0) (size 1 1) (layers "F.Cu") (net 1 "SIG"))
    (pad "2" smd rect (at 0 2.5) (size 1 1) (layers "F.Cu") (net 2 "GND")))
  (footprint "R" (layer "F.Cu") (at 25 10 90)
    (property "Reference" "R2")
    (pad "1" smd rect (at 0 0 90) (size 1 1) (layers "F.Cu") (net 1 "SIG")))
  (segment (start 5 10) (end 10 5) (width 0.25) (layer "F.Cu") (net 1))
  (segment (start 10 5) (end 15 5) (width 0.25) (layer "F.Cu") (net 1))
  (via (at 15 5) (size 0.6) (drill 0.3) (layers "F.Cu" "B.Cu") (net 1))
  (segment (start 15 5) (end 20 5) (width 0.25) (layer "B.Cu") (net 1))
  (via (at 20 5) (size 0.6) (drill 0.3) (layers "F.Cu" "B.Cu") (net 1))
  (segment (start 20 5) (end 25 10) (width 0.25) (layer "F.Cu") (net 1))
  (segment (start 12 0.5) (end 12 3) (width 0.25) (layer "F.Cu") (net 2))
)"""


def carte():
    return pcb.from_tree(sexpr.parse(CARTE), "test")


def test_lecture():
    b = carte()
    assert b.copper_layers == ["F.Cu", "B.Cu"]
    assert len(b.segments) == 5 and len(b.vias) == 2 and len(b.pads) == 3
    assert b.outline == (0, 0, 30, 20)
    r2 = [p for p in b.pads if p.ref == "R2"][0]
    assert (r2.x, r2.y) == (25, 10)


def test_un_exercice_pastille_a_pastille_avec_vias():
    b = carte()
    exs = [e for e in exercices.build_exercises(b) if e.net == 1]
    assert len(exs) == 1
    e = exs[0]
    assert {e.start["label"], e.end["label"]} == {"R1.1", "R2.1"}
    assert len(e.via_ids) == 2
    assert notation.count_vias(e.path) == 2


def test_la_reference_a_la_note_maximale():
    b = carte()
    e = [e for e in exercices.build_exercises(b) if e.net == 1][0]
    s = notation.score(e.path, e, notation.Obstacles(b))
    assert s["note"] == 100 and s["collisions"] == 0 and s["arrive"]


def test_une_ligne_droite_est_moins_bien_notee():
    b = carte()
    e = [e for e in exercices.build_exercises(b) if e.net == 1][0]
    droite = [e.path[0], [e.path[-1][0], e.path[-1][1], e.path[0][2]]]
    s = notation.score(droite, e, notation.Obstacles(b))
    assert s["note"] < 60


def test_collision_detectee():
    b = carte()
    e = [e for e in exercices.build_exercises(b) if e.net == 1][0]
    # Traverse la piste GND verticale en x = 12
    mauvais = [[10, 2, "F.Cu"], [14, 2, "F.Cu"]]
    assert notation.Obstacles(b).violations(mauvais, 0.25, 1) > 0


def test_angles():
    assert notation.angle_stats([[0, 0, "F.Cu"], [1, 0, "F.Cu"], [1, 1, "F.Cu"]]) == (1, 0)   # 90°
    assert notation.angle_stats([[0, 0, "F.Cu"], [1, 0, "F.Cu"], [2, 1, "F.Cu"]]) == (0, 0)   # 45°
    assert notation.angle_stats([[0, 0, "F.Cu"], [2, 1, "F.Cu"]]) == (0, 1)                   # hors 45°


def test_kicad5_module_et_nets_numerotes():
    txt = """(kicad_pcb (version 20171130) (host pcbnew "(5.1.9)")
      (layers (0 F.Cu signal) (31 B.Cu signal))
      (setup (clearance 0.2))
      (net 0 "") (net 1 A)
      (module R (layer F.Cu) (at 0 0)
        (fp_text reference R9 (at 0 0) (layer F.SilkS))
        (pad 1 thru_hole circle (at 0 0) (size 1.5 1.5) (drill 0.8) (layers *.Cu *.Mask) (net 1 A))
        (pad 2 thru_hole circle (at 10 0) (size 1.5 1.5) (drill 0.8) (layers *.Cu *.Mask) (net 1 A)))
      (segment (start 0 0) (end 10 0) (width 0.25) (layer B.Cu) (net 1)))"""
    b = pcb.from_tree(sexpr.parse(txt))
    assert b.clearance == 0.2
    exs = exercices.build_exercises(b)
    assert len(exs) == 1 and exs[0].start["label"].startswith("R9")
