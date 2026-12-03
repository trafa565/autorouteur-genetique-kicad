"""Le « professeur » : traduit votre piste d'origine en actions du simulateur, pas à pas.

À chaque pas, il regarde où en est la tête de piste le long de votre tracé et choisit,
parmi les actions autorisées (masque), celle qui suit le mieux votre piste :
* poser un via si votre piste change de couche à cet endroit ;
* sinon, la direction (à 45°) qui rapproche le plus d'un point situé un peu plus loin
  sur votre tracé (0,75 mm devant).

Ces actions servent de « bonnes réponses » pour l'apprentissage par imitation.
"""
import torch

from .simulateur import NB_DIRECTIONS, PAS

FENETRE = 12      # points de votre tracé examinés devant la position connue (12 x 0,25 mm = 3 mm)
AVANCE = 3        # on vise 3 points plus loin (0,75 mm)


class Professeur:
    def __init__(self, lot, P):
        self.lot = lot
        E = len(lot.p)
        self.prog = torch.zeros((E, P), dtype=torch.long, device=lot.device)
        self.dernier = (lot.ref_mask.sum(-1) - 1).clamp_min(0)          # (E,)

    def actions(self, st, masque):
        """Action du professeur (E, P), ou -1 s'il n'y a aucune action autorisée."""
        lot = self.lot
        E, P = st["pos"].shape[:2]
        dev = lot.device
        last = self.dernier[:, None, None]
        idx = (self.prog[..., None] + torch.arange(FENETRE, device=dev)).clamp(max=last)   # (E, P, W)
        e = torch.arange(E, device=dev)[:, None, None].expand_as(idx)
        pts = lot.ref[e, idx]                                                             # (E, P, W, 3)
        d = (pts[..., :2] - st["pos"][:, :, None, :]).norm(dim=-1)
        d = d + 1e3 * (pts[..., 2].long() != st["slot"][..., None])
        j = d.argmin(-1)
        proche = idx.gather(-1, j[..., None])[..., 0]
        self.prog = torch.maximum(self.prog, proche)

        e2 = torch.arange(E, device=dev)[:, None].expand(E, P)
        suivant = (self.prog + 1).clamp(max=self.dernier[:, None])
        p_suiv = lot.ref[e2, suivant]
        # 1) Votre piste change-t-elle de couche ici ?
        change = (p_suiv[..., 2].long() != st["slot"]) & ((p_suiv[..., :2] - st["pos"]).norm(dim=-1) < 0.2)
        autres = lot._autres_couches(st["slot"])                                         # (E, P, 3)
        via_i = (autres == p_suiv[..., 2].long()[..., None]).float().argmax(-1)
        via_ok = change & masque[..., NB_DIRECTIONS:].gather(-1, via_i[..., None])[..., 0]

        # 2) Sinon : la direction qui rapproche le plus d'un point un peu plus loin sur la même couche
        cible_i = self.prog.clone()
        for k in range(1, AVANCE + 1):
            c = (self.prog + k).clamp(max=self.dernier[:, None])
            meme = lot.ref[e2, c][..., 2].long() == st["slot"]
            cible_i = torch.where(meme & (c == cible_i + 1), c, cible_i)
        cible = lot.ref[e2, cible_i][..., :2]
        nouv = st["pos"][:, :, None, :] + PAS * lot.dirs[None, None]                     # (E, P, 8, 2)
        cout = (nouv - cible[:, :, None, :]).norm(dim=-1)
        cout = cout.masked_fill(~masque[..., :NB_DIRECTIONS], 1e9)
        direction = cout.argmin(-1)
        a = torch.where(via_ok, NB_DIRECTIONS + via_i, direction)
        # Aucune direction possible : on prend le premier via autorisé
        sans_dir = ~masque[..., :NB_DIRECTIONS].any(-1) & ~via_ok
        a = torch.where(sans_dir, NB_DIRECTIONS + masque[..., NB_DIRECTIONS:].float().argmax(-1), a)
        aucune = ~masque.any(-1)
        return torch.where(aucune, torch.full_like(a, -1), a)
