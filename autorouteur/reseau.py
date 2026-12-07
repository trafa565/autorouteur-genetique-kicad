"""Le réseau de neurones, écrit pour évaluer toute une population d'un coup.

Chaque individu de la population a ses propres poids, rangés dans un seul long vecteur
(ses « gènes »). La fonction `forward` découpe ce vecteur en couches et calcule les
décisions de tous les individus en parallèle (convolutions groupées).

Structure (elle s'adapte à la vision choisie, voir simulateur.VISIONS) :
  pour chaque vue (10 canaux x n x n cases) : une « tour » de convolutions 3x3 qui divisent
  la taille par 2 à chaque étage, jusqu'à 5 x 5 cases ou moins ;
  + 30 nombres (direction et distance de la cible, couches, direction actuelle, épaisseur imposée de la piste, isolement, type de signal...)
  -> couche dense -> 35 actions (8 directions x 4 longueurs de segment, + 3 vias)
  + un « instinct » qui pousse vers la cible (sa force est un gène, elle évolue aussi).

Nombre de poids : voir `resume()` (il dépend de la vision choisie).
"""
import math
import torch
import torch.nn.functional as F

from . import simulateur as sim
from .simulateur import CANAUX, NB_SCALAIRES, NB_ACTIONS, NB_MOUVEMENTS, MOUVEMENTS


def _tour(n, largeur):
    """Étages de convolution d'une vue de n x n cases : liste de (entrée, sortie)."""
    etages = []
    c_in, c_out, taille = CANAUX, 8 * largeur, n
    while taille > 5:
        etages.append((c_in, c_out))
        c_in, c_out = c_out, 16 * largeur
        taille = (taille + 1) // 2
    return etages, c_in * taille * taille


def shapes():
    v = sim.vision()
    largeur = v["largeur"]
    out, total = [], 0
    for i, (n, _) in enumerate(v["vues"]):
        etages, sortie = _tour(n, largeur)
        for j, (ci, co) in enumerate(etages):
            out += [(f"v{i}.c{j}.w", (co, ci, 3, 3)), (f"v{i}.c{j}.b", (co,))]
        total += sortie
    cache = 64 * largeur
    out += [("d1.w", (total + NB_SCALAIRES, cache)), ("d1.b", (cache,)),
            ("d2.w", (cache, NB_ACTIONS)), ("d2.b", (NB_ACTIONS,)),
            # « Instinct » : envie d'aller vers la cible. Toujours le dernier gène.
            ("instinct", (1,))]
    return out


def nb_poids():
    return sum(math.prod(s) for _, s in shapes())


def incompatibilite(data):
    """Pourquoi un modèle ou une sauvegarde (dict lu dans un .pt) ne peut pas servir avec le
    simulateur actuel, ou None s'il est utilisable. Ne change pas la vision courante."""
    if data.get("format_actions", 1) != sim.FORMAT_ACTIONS:
        return sim.ANCIEN_FORMAT[0].upper() + sim.ANCIEN_FORMAT[1:]
    vision = data.get("vision", "3vues")
    if vision not in sim.VISIONS:
        return f"Vision inconnue dans ce modèle : {vision}"
    avant = sim.VISION
    try:
        sim.set_vision(vision)
        attendu = nb_poids()
    finally:
        sim.set_vision(avant)
    if data.get("nb_poids", attendu) != attendu:
        return f"Ce modèle a {data.get('nb_poids')} poids, alors que la vision {vision} en demande {attendu}."
    return None


def resume():
    """Description lisible du réseau pour la vision courante."""
    v = sim.vision()
    lignes = [f"Vision « {sim.VISION} » : {nb_poids()} poids"]
    for i, (n, c) in enumerate(v["vues"]):
        etages, sortie = _tour(n, v["largeur"])
        lignes.append(f"  vue {i + 1} : {n} x {n} cases de {c} mm ({n * c:g} mm), "
                      f"{len(etages)} étages de convolution -> {sortie} valeurs")
    return "\n".join(lignes)


def init_population(P, device, generator=None):
    """Population de départ : poids aléatoires (initialisation de He)."""
    parts = []
    for name, shape in shapes():
        if name == "instinct":
            parts.append(torch.full((P, 1), 3.0, device=device))
        elif name.endswith(".b"):
            parts.append(torch.zeros(P, math.prod(shape), device=device))
        else:
            fan_in = math.prod(shape[1:]) if len(shape) == 4 else shape[0]
            w = torch.randn(P, math.prod(shape), device=device, generator=generator) * math.sqrt(2.0 / fan_in)
            parts.append(w)
    return torch.cat(parts, 1)


def unpack(genes):
    """Découpe le vecteur de gènes (P, N) en tenseurs de poids (P, ...)."""
    out = {}
    i = 0
    P = genes.shape[0]
    for name, shape in shapes():
        n = math.prod(shape)
        out[name] = genes[:, i:i + n].reshape(P, *shape)
        i += n
    return out


def _gconv(x, w, b, stride=2):
    """Convolution où chaque individu a ses propres filtres. x : (E, P, C, H, W)."""
    E, P, C, H, W = x.shape
    out_c = w.shape[1]
    y = F.conv2d(x.reshape(E, P * C, H, W), w.reshape(P * out_c, C, 3, 3), b.reshape(P * out_c),
                 stride=stride, padding=1, groups=P)
    return y.reshape(E, P, out_c, y.shape[-2], y.shape[-1])


def forward(genes, vues, scal):
    """Scores des actions (E, P, NB_ACTIONS) pour chaque exercice et chaque individu."""
    w = unpack(genes)
    E, P = scal.shape[:2]
    feats = []
    for i, x in enumerate(vues):
        j = 0
        while f"v{i}.c{j}.w" in w:
            x = F.relu(_gconv(x, w[f"v{i}.c{j}.w"], w[f"v{i}.c{j}.b"]))
            j += 1
        feats.append(x.reshape(E, P, -1))
    h = torch.cat(feats + [scal], -1)
    h = F.relu(torch.einsum("epi,pio->epo", h, w["d1.w"]) + w["d1.b"][None])
    logits = torch.einsum("epi,pio->epo", h, w["d2.w"]) + w["d2.b"][None]
    # Instinct : chaque déplacement est noté par ce qu'il fait gagner vers la cible (en mm).
    # Loin de la cible, le grand segment dans la bonne direction gagne ; tout près, un grand
    # segment dépasserait la cible et un petit l'emporte.
    # scal[..., :2] = direction de la cible, scal[..., 2] = log(1 + distance)
    dist = torch.expm1(scal[..., 2:3])                                        # (E, P, 1)
    cible = scal[..., :2] * dist                                              # vecteur vers la cible
    mv = MOUVEMENTS.to(scal.device)                                           # (32, 2)
    gain = dist - (cible[..., None, :] - mv).norm(dim=-1)                     # (E, P, 32)
    instinct = w["instinct"][None, :, :]
    return torch.cat([logits[..., :NB_MOUVEMENTS] + instinct * gain, logits[..., NB_MOUVEMENTS:]], -1)


def politique_essais(genes, P, temperature=1.0, graine=0):
    """Plusieurs essais par piste (plan « 90 », n°1) : l'individu 0 joue le choix glouton, les
    P - 1 autres tirent leurs actions au hasard selon les préférences du réseau (même réseau).
    choisir.logp garde la log-probabilité cumulée de chaque tracé (E, P) pour choisir ensuite."""
    genes = genes.reshape(1, -1)
    gen = torch.Generator(device=genes.device).manual_seed(graine)
    def choisir(vues, scal, masque, p0=0, p1=None):
        p1 = P if p1 is None else p1
        logits = forward(genes.expand(p1 - p0, -1), vues, scal).float()
        brut = logits.argmax(-1)
        choisir.interdits.append(~masque.gather(-1, brut[..., None])[..., 0])
        logits = logits.masked_fill(~masque, -1e9)
        a = logits.argmax(-1)
        if temperature > 0:
            pr = torch.softmax(logits / temperature, -1)
            s = torch.multinomial(pr.reshape(-1, pr.shape[-1]), 1, generator=gen).reshape(a.shape)
            if p0 == 0:
                s[:, 0] = a[:, 0]                     # individu 0 = glouton
            a = s
        g = torch.log_softmax(logits, -1).gather(-1, a[..., None])[..., 0] * masque.any(-1)
        lp = choisir.logp
        if lp is None or lp.shape[0] != g.shape[0]:
            choisir.logp = lp = torch.zeros(g.shape[0], P, device=g.device)
        lp[:, p0:p1] += g
        return a
    choisir.interdits = []
    choisir.logp = None
    return choisir


def choix_essai(st, logp):
    """Indice (E,) du tracé gardé parmi les essais : celui qui arrive et que le réseau trouve le
    plus probable ; si aucun n'arrive, le glouton (individu 0)."""
    sc = torch.where(st["arrived"], logp, torch.full_like(logp, -1e18))
    best = sc.argmax(-1)
    return torch.where(st["arrived"].any(-1), best, torch.zeros_like(best))


DEMI_PRECISION = False   # convolutions en float16 sur GPU (plus rapide, décisions très légèrement différentes)


def politique(genes):
    """Renvoie une fonction de décision utilisable par simulateur.rollout."""
    def choisir(vues, scal, masque, p0=0, p1=None):
        with torch.autocast("cuda", dtype=torch.float16, enabled=DEMI_PRECISION and genes.is_cuda):
            logits = forward(genes[p0:p1], vues, scal).float()
        # Premier choix du réseau AVANT le masque : était-il interdit ? (lu par simulateur.rollout)
        brut = logits.argmax(-1)
        choisir.interdits.append(~masque.gather(-1, brut[..., None])[..., 0])
        return logits.masked_fill(~masque, -1e9).argmax(-1)
    choisir.interdits = []
    return choisir
