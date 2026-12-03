"""Contour de carte : intérieur, découpe et lecture des éléments Edge.Cuts."""
from autorouteur import pcb, sexpr


def test_decoupe_hors_carte():
    # Carré de 10 mm avec une découpe carrée de 4 mm au milieu (segments dans le désordre)
    bord = [(0, 0, 10, 0), (10, 10, 10, 0), (0, 10, 10, 10), (0, 0, 0, 10),
            (3, 3, 7, 3), (7, 7, 7, 3), (3, 7, 7, 7), (3, 3, 3, 7)]
    m = pcb.interieur_carte(bord, -1, -1, 12, 12, 1.0)    # cases de 1 mm, centre en x = -0,5 + j
    assert m[2, 2]           # (1,5 ; 1,5) : dans la carte
    assert not m[6, 6]       # (5,5 ; 5,5) : dans la découpe
    assert not m[0, 0]       # dehors


def test_lecture_edge_cuts():
    texte = """(kicad_pcb (version 20240108) (layers (0 "F.Cu" signal) (31 "B.Cu" signal))
      (gr_rect (start 0 0) (end 20 10) (layer "Edge.Cuts"))
      (gr_circle (center 10 5) (end 11 5) (layer "Edge.Cuts"))
      (footprint "trou" (at 5 5 90) (fp_line (start -1 0) (end 1 0) (layer "Edge.Cuts"))))"""
    b = pcb.from_tree(sexpr.parse(texte))
    assert b.outline == (0, 0, 20, 10)
    assert len(b.edges) == 4 + 72 + 1
    # ligne du composant tournée de 90° autour de (5, 5)
    x1, y1, x2, y2 = b.edges[-1]
    assert abs(x1 - 5) < 1e-9 and abs(x2 - 5) < 1e-9 and abs(abs(y1 - y2) - 2) < 1e-9
