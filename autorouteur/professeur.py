"""Le « professeur » : traduit votre piste d'origine en actions du simulateur, pas à pas.

À chaque pas, il regarde où en est la tête de piste le long de votre tracé et choisit,
parmi les actions autorisées (masque), celle qui suit le mieux votre piste :
* poser un via si votre piste change de couche à cet endroit ;
* sinon, parmi les 32 déplacements (8 directions x 0,05 / 0,1 / 0,5 / 2 mm), celui qui avance
  le plus loin le long de votre tracé en restant dessus (à TOLERANCE près). Vos pistes sont
  ainsi découpées en segments de ces longueurs : 2 mm tant que c'est possible, puis 0,5, 0,1 et
  0,05 mm à l'approche d'un virage ;
* si aucun déplacement ne reste sur votre tracé (piste hors de la grille de 0,05 mm, angle
  autre que 45°, ou le réseau s'est écarté : DAgger), celui qui rapproche le plus d'un point
  un peu plus loin sur votre tracé.

Ces actions servent de « bonnes réponses » pour l'apprentissage par imitation.
"""
import torch

from .simulateur import NB_DIRECTIONS, NB_MOUVEMENTS, PAS_REF

FENETRE = 40      # points de votre tracé examinés devant la position connue (40 x 0,1 mm = 4 mm)
AVANCE = 3        # repli : on vise 3 points plus loin (0,3 mm)
TOLERANCE = 0.035  # mm : écart admis avec votre tracé (moitié de la diagonale d'une case de 0,05 mm)
PART_MEILLEUR = 0.7  # part de la bonne réponse donnée au déplacement qui avance le plus (cibles douces)


class Professeur:
    def __init__(self, lot, P):
        self.lot = lot
        E = len(lot.p)
        self.prog = torch.zeros((E, P), dtype=torch.long, device=lot.device)
        self.dernier = (lot.ref_mask.sum(-1) - 1).clamp_min(0)          # (E,)

    def _sur_trace(self, q, a, b, meme, idx):
        """Distance des points q (E, P, N, 2) aux segments [a, b] (E, P, W-1, 2) de la même couche,
        et avancement le long du tracé (indice de point fractionnaire) au segment le plus proche."""
        ab = b - a
        l2 = (ab ** 2).sum(-1).clamp_min(1e-12)[:, :, None]                               # (E, P, 1, W-1)
        aq = q[:, :, :, None, :] - a[:, :, None]                                          # (E, P, N, W-1, 2)
        t = ((aq * ab[:, :, None]).sum(-1) / l2).clamp(0, 1)
        d = (aq - ab[:, :, None] * t[..., None]).norm(dim=-1)
        d = d.masked_fill(~meme[:, :, None], float("inf"))
        dmin, j = d.min(-1)                                                               # (E, P, N)
        avance = idx[..., :-1].float()[:, :, None, :].expand_as(t).gather(-1, j[..., None])[..., 0] \
            + t.gather(-1, j[..., None])[..., 0]
        return dmin, avance

    def actions(self, st, masque):
        """Action du professeur (E, P), ou -1 s'il n'y a aucune action autorisée."""
        lot = self.lot
        E, P = st["pos"].shape[:2]
        dev = lot.device
        last = self.dernier[:, None, None]
        idx = (self.prog[..., None] + torch.arange(FENETRE, device=dev)).clamp(max=last)   # (E, P, W)
        e = torch.arange(E, device=dev)[:, None, None].expand_as(idx)
        pts = lot.ref[e, idx]                                                             # (E, P, W, 3)
        couche = pts[..., 2].long() == st["slot"][..., None]
        d = (pts[..., :2] - st["pos"][:, :, None, :]).norm(dim=-1)
        d = d + 1e3 * ~couche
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
        via_ok = change & masque[..., NB_MOUVEMENTS:].gather(-1, via_i[..., None])[..., 0]

        # 2) Le déplacement qui avance le plus loin en restant sur votre tracé
        mv_masque = masque[..., :NB_MOUVEMENTS]
        a, b = pts[:, :, :-1, :2], pts[:, :, 1:, :2]
        meme = couche[..., :-1] & couche[..., 1:]
        nouv = st["pos"][:, :, None, :] + lot.mouvements[None, None]                     # (E, P, 32, 2)
        d_mv, av_mv = self._sur_trace(nouv, a, b, meme, idx)
        _, av_0 = self._sur_trace(st["pos"][:, :, None, :], a, b, meme, idx)
        bon = mv_masque & (d_mv <= TOLERANCE) & (av_mv > av_0 + 1e-3)
        suivi = av_mv.masked_fill(~bon, -1.0).argmax(-1)

        # 3) Repli : le déplacement qui rapproche le plus d'un point un peu plus loin sur la même couche
        cible_i = self.prog.clone()
        for k in range(1, AVANCE + 1):
            c = (self.prog + k).clamp(max=self.dernier[:, None])
            m = lot.ref[e2, c][..., 2].long() == st["slot"]
            cible_i = torch.where(m & (c == cible_i + 1), c, cible_i)
        cible = lot.ref[e2, cible_i][..., :2]
        cout = (nouv - cible[:, :, None, :]).norm(dim=-1).masked_fill(~mv_masque, 1e9)
        repli = cout.argmin(-1)

        mouvement = torch.where(bon.any(-1), suivi, repli)
        a = torch.where(via_ok, NB_MOUVEMENTS + via_i, mouvement)
        # Aucun déplacement possible : on prend le premier via autorisé
        sans_dir = ~mv_masque.any(-1) & ~via_ok
        a = torch.where(sans_dir, NB_MOUVEMENTS + masque[..., NB_MOUVEMENTS:].float().argmax(-1), a)
        aucune = ~masque.any(-1)
        a = torch.where(aucune, torch.full_like(a, -1), a)

        # Bonnes réponses « douces » : quand plusieurs déplacements suivent votre tracé (2 mm et
        # 0,5 mm dans la même direction, par exemple), ce ne sont pas des erreurs. Le plus long
        # reçoit PART_MEILLEUR de la bonne réponse, les autres se partagent le reste selon ce
        # qu'ils font avancer. Ailleurs (via, repli, aucun autre choix), une seule bonne réponse.
        cibles = torch.zeros(masque.shape, device=dev)
        cibles.scatter_(-1, a.clamp(min=0)[..., None], 1.0)
        doux = bon.any(-1) & ~via_ok & ~sans_dir & ~aucune
        autres_bons = bon.clone()
        autres_bons.scatter_(-1, suivi[..., None], False)
        gain = ((av_mv - av_0[..., :1]).clamp(min=0) * autres_bons).float()
        total = gain.sum(-1, keepdim=True)
        a_partager = doux & (total[..., 0] > 0)
        part = torch.where(a_partager, torch.full_like(total[..., 0], PART_MEILLEUR), torch.ones_like(total[..., 0]))
        mv = torch.zeros_like(gain)
        mv.scatter_(-1, suivi[..., None], part[..., None])
        mv += (1 - part[..., None]) * gain / total.clamp_min(1e-9)
        cibles[..., :NB_MOUVEMENTS] = torch.where(doux[..., None], mv, cibles[..., :NB_MOUVEMENTS])
        cibles[aucune] = 0
        self.cibles = cibles                    # (E, P, NB_ACTIONS), somme 1 (0 si aucune action)
        return a
