"""Lecteur minimal du format S-expression utilisé par KiCad (.kicad_pcb).

Un fichier KiCad ressemble à : (kicad_pcb (version 20241229) (segment (start 1 2) ...))
On le transforme en listes Python imbriquées : ['kicad_pcb', ['version', '20241229'], ...]
"""
import re

_TOKEN = re.compile(r'\(|\)|"(?:[^"\\]|\\.)*"|[^\s()"]+')


def parse(text):
    """Transforme le texte d'un fichier KiCad en listes imbriquées."""
    # Boucle écrite pour la vitesse (le plugin KiCad relit la carte à chaque proposition)
    pile = []
    courant = []
    for tok in _TOKEN.findall(text):
        c = tok[0]
        if c == "(":
            pile.append(courant)
            courant = []
        elif c == ")":
            if not pile:
                raise ValueError("Fichier KiCad mal formé (parenthèses non équilibrées)")
            parent = pile.pop()
            parent.append(courant)
            courant = parent
        elif c == '"':
            tok = tok[1:-1]
            if "\\" in tok:
                tok = tok.replace('\\"', '"').replace("\\\\", "\\")
            courant.append(tok)
        else:
            courant.append(tok)
    if pile or not courant:
        raise ValueError("Fichier KiCad mal formé (parenthèses non équilibrées)")
    return courant[0]


def children(node, name):
    """Tous les sous-éléments d'un nœud qui portent ce nom."""
    return [c for c in node[1:] if isinstance(c, list) and c and c[0] == name]


def child(node, name, default=None):
    """Le premier sous-élément portant ce nom (ou `default`)."""
    for c in node[1:]:
        if isinstance(c, list) and c and c[0] == name:
            return c
    return default


def value(node, name, default=None, index=1):
    """Valeur d'un sous-élément, ex. value(seg, 'width') -> '0.25'."""
    c = child(node, name)
    if c is None or len(c) <= index:
        return default
    return c[index]


def floats(node, name):
    """Liste de nombres d'un sous-élément, ex. floats(seg, 'start') -> [x, y]."""
    c = child(node, name)
    if c is None:
        return None
    out = []
    for v in c[1:]:
        try:
            out.append(float(v))
        except (TypeError, ValueError):
            pass
    return out
