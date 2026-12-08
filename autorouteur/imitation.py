"""Apprentissage par imitation (supervisé), première moitié du mode hybride.

Principe :
1. on retire une de vos pistes et on fait avancer la tête de piste pas à pas ;
2. à chaque pas, le « professeur » (professeur.py) donne l'action qui suit votre tracé ;
3. le réseau propose ses scores pour les 11 actions ; les actions interdites (90°, isolement,
   via impossible) sont masquées ;
4. l'erreur (entropie croisée) entre sa proposition et l'action du professeur est
   rétropropagée pour corriger tous les poids d'un petit pas (optimiseur Adam).

Pour que le réseau apprenne aussi à se rattraper quand il s'écarte de votre tracé, une
partie des pas est jouée avec SES propres choix (méthode « DAgger ») : le professeur
indique alors comment revenir sur votre piste.

Le réseau obtenu a exactement le même format que ceux de l'algorithme génétique : il peut
servir de point de départ à l'affinage génétique (`entrainer --depart ...`).
"""
from dataclasses import dataclass, asdict, field
import json
import math
import os
import random
import time

import torch
import torch.nn.functional as F

from . import commun, donnees, reseau, simulateur as sim
from .professeur import Professeur


@dataclass
class ConfigImitation:
    exercices_par_lot: int = 128     # 32 avant : des lots plus grands donnent des corrections plus stables
    taux_apprentissage: float = 1e-3
    decroissance: str = "cosinus"    # « cosinus » : le taux baisse jusqu'à taux_min à la fin de la session ; « aucune »
    taux_min: float = 5e-5
    taux_affinage: float = 1e-4      # taux de départ quand on part d'un modèle déjà entraîné (1e-3 l'abîme)
    cibles_douces: bool = True       # les longueurs qui suivent aussi votre tracé ne comptent pas comme des fautes
    poids_via: float = 4.0           # l'erreur sur un via compte ce nombre de fois (les vias sont rares)
    poids_interdit: float = 1.0      # pénalité sur la probabilité que le réseau donne aux actions interdites
                                     # (avant le masque) : -log(1 - p_interdite), ce nombre de fois
    poids_interdit_depart: float = 0.2   # la pénalité démarre à cette valeur et monte jusqu'à poids_interdit
    rampe_interdit: int = 500            # ... en ce nombre de lots (0 = poids_interdit dès le début).
                                         # Appliquée d'un coup, elle dérègle un modèle entraîné (banc 2, essai E2)
    dagger_mode: str = "courbe"      # « courbe » : démarre quand la précision plafonne ; « fixe » : au lot dagger_debut
    dagger_max: float = 0.6          # part maximale des pas joués par le réseau lui-même
    dagger_debut: int = 200          # mode fixe : lot où le réseau commence à jouer ses propres choix
    dagger_depart: float = 0.05      # mode courbe : part au démarrage, puis montée sur dagger_rampe lots
    dagger_rampe: int = 300
    plateau_lots: int = 40           # mode courbe : la précision a plafonné si les plateau_lots derniers lots
    plateau_gain: float = 1.0        # ne gagnent pas plateau_gain points sur les plateau_lots précédents
    longueur_max_mm: float = 30.0
    favoriser_longues: float = 1.0      # > 1 : pistes > 5 mm et avec via tirées ce nombre de fois plus souvent
    marge_record: float = 0.0           # un record doit battre le précédent d'au moins cette marge
    evaluation_tous_les: int = 10       # lots de 128 : une évaluation toutes les ~7 minutes
    sauvegarde_tous_les: int = 10
    carte_evaluation: str = "auto"
    augmentation: bool = True
    vision: str = "3vues"
    graine: int = 0
    depart: str = ""                    # modèle de départ (.pt) au lieu d'un réseau au hasard


@dataclass
class EtatImitation:
    iteration: int = 0
    meilleure_evaluation: float = -1.0
    reference_instinct: float = None
    temps_total_s: float = 0.0
    historique: list = field(default_factory=list)
    debut_dagger: int = None             # mode courbe : lot où la précision a plafonné
    debut_session: float = None          # début de la session (pour la courbe du taux après une reprise)
    fin_session: float = None


class Imitateur:
    def __init__(self, d, dossier, cfg=None, device=None):
        self.cfg = cfg or ConfigImitation()
        self.d = d
        self.dir = dossier
        os.makedirs(dossier, exist_ok=True)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        sim.set_vision(self.cfg.vision)
        self.rng = random.Random(self.cfg.graine)
        torch.manual_seed(self.cfg.graine)
        self.genes = torch.nn.Parameter(reseau.init_population(1, self.device))
        self.opt = torch.optim.Adam([self.genes], lr=self.cfg.taux_apprentissage)
        self.etat = EtatImitation()
        self._eval = None
        if not self.charger() and self.cfg.depart:
            # Nouvel essai qui part d'un modèle existant (même vision obligatoire)
            g0, _ = donnees.charger_modele(self.cfg.depart, self.device)
            sim.set_vision(self.cfg.vision)
            if g0.numel() != reseau.nb_poids():
                raise ValueError("Le modèle de départ n'a pas la même vision que l'essai.")
            with torch.no_grad():
                self.genes.copy_(g0.reshape(1, -1))
            # Un modèle déjà entraîné sait se rattraper : on garde DAgger à son maximum dès le début,
            # sinon il réapprend sans ses propres erreurs et sa note baisse (banc du 4 décembre)
            if self.cfg.dagger_mode == "courbe":
                self.etat.debut_dagger = -10 ** 6

    # --------------------------------------------------------------- sauvegarde
    def chemin(self, nom):
        return os.path.join(self.dir, nom)

    def sauver(self):
        commun.sauver_torch({"genes": self.genes.detach().cpu(), "opt": self.opt.state_dict(), "nb_poids": reseau.nb_poids(),
                             "vision": sim.VISION, "format_actions": sim.FORMAT_ACTIONS, "config": asdict(self.cfg)},
                            self.chemin("imitation.pt"), garder_precedent=True)
        commun.sauver_json(asdict(self.etat), self.chemin("etat.json"), garder_precedent=True)

    def charger(self):
        p = self.chemin("imitation.pt")
        if not os.path.exists(p):
            return False
        data = commun.lire_avec_secours(p, lambda c: torch.load(c, map_location=self.device))
        if data.get("format_actions", 1) != sim.FORMAT_ACTIONS:
            raise SystemExit(f"Impossible de reprendre cet essai : {sim.ANCIEN_FORMAT}")
        if data.get("nb_poids") != reseau.nb_poids() or data.get("vision") != sim.VISION:
            print("  ! la sauvegarde ne correspond pas au réseau actuel : nouveau départ")
            return False
        with torch.no_grad():
            self.genes.copy_(data["genes"].to(self.device))
        self.opt.load_state_dict(data["opt"])
        self.etat = EtatImitation(**commun.lire_avec_secours(self.chemin("etat.json"), lambda c: json.load(open(c, encoding="utf-8"))))
        return True

    # --------------------------------------------------------------- un lot
    def part_dagger(self):
        c = self.cfg
        it = self.etat.iteration
        if c.dagger_mode == "fixe":
            if it < c.dagger_debut:
                return 0.0
            return min(c.dagger_max, c.dagger_max * (it - c.dagger_debut) / max(1, c.dagger_debut))
        if self.etat.debut_dagger is None:
            # La précision (bonnes réponses, longueurs équivalentes comprises) plafonne-t-elle ?
            n = c.plateau_lots
            h = [x.get("precision_equiv_pct", x.get("precision_pct")) for x in self.etat.historique
                 if x.get("type") == "imitation"]
            h = [v for v in h[-2 * n:] if v is not None]
            if len(h) < 2 * n or sum(h[n:]) / n - sum(h[:n]) / n >= c.plateau_gain:
                return 0.0
            self.etat.debut_dagger = it
        k = (it - self.etat.debut_dagger) / max(1, c.dagger_rampe)
        return min(c.dagger_max, c.dagger_depart + (c.dagger_max - c.dagger_depart) * k)

    def taux(self, fraction):
        """Taux d'apprentissage pour la fraction (0 à 1) de la session déjà écoulée."""
        c = self.cfg
        haut = c.taux_affinage if c.depart else c.taux_apprentissage
        if c.decroissance != "cosinus":
            return haut
        f = min(1.0, max(0.0, fraction))
        bas = min(c.taux_min, haut / 20)
        return bas + 0.5 * (haut - bas) * (1 + math.cos(math.pi * f))

    def poids_interdit_actuel(self):
        c = self.cfg
        if c.rampe_interdit <= 0 or c.poids_interdit_depart is None:
            return c.poids_interdit
        k = min(1.0, self.etat.iteration / c.rampe_interdit)
        return c.poids_interdit_depart + (c.poids_interdit - c.poids_interdit_depart) * k

    def passe(self, problemes, apprendre=True, beta=0.0):
        """Déroule les exercices avec le professeur. Renvoie (perte moyenne, précision exacte en %,
        précision en % en comptant juste toute longueur qui suit aussi votre tracé)."""
        c = self.cfg
        lot = sim.Lot(problemes, self.device)
        prof = Professeur(lot, 1)
        st = lot.initial(1)
        total, justes, justes_eq, perte_totale, poids_total, interdits = 0, 0, 0, 0.0, 0.0, 0
        if apprendre:
            self.opt.zero_grad()
        for _ in range(lot.max_steps):
            if not st["alive"].any():
                break
            masque = lot.masque_actions(st)
            st["_impasse"] = ~masque.any(-1)
            a_prof = prof.actions(st, masque)
            actif = st["alive"] & ~st["finish"] & (a_prof >= 0)
            with torch.set_grad_enabled(apprendre):
                vues, scal = lot.observe(st)
                brut = reseau.forward(self.genes, vues, scal)        # scores AVANT le masque
                logits = brut.masked_fill(~masque, -1e9)
                n = int(actif.sum())
                if n:
                    # Décisions interdites : probabilité que le réseau leur donne avant le masque
                    p_int = (F.softmax(brut[actif], -1) * (~masque[actif]).float()).sum(-1)
                    pen_int = -torch.log((1 - p_int).clamp_min(1e-6))
                    interdits += int((~masque[actif].gather(-1, brut[actif].argmax(-1)[:, None])[:, 0]).sum())
                    if c.cibles_douces:
                        cib = prof.cibles[actif]
                    else:
                        cib = F.one_hot(a_prof[actif], sim.NB_ACTIONS).float()
                    ce = -(cib * F.log_softmax(logits[actif], -1)).sum(-1)          # entropie croisée par pas
                    # Les vias sont rares : leur erreur compte poids_via fois
                    w = 1 + (c.poids_via - 1) * (cib[:, sim.NB_MOUVEMENTS:].sum(-1) > 0.5).float()
                    if apprendre:
                        (ce * w + self.poids_interdit_actuel() * pen_int * w).sum().backward()
                    perte_totale += float(ce.detach().sum())
                    poids_total += float(w.sum())
                    choix = logits.argmax(-1)[actif]
                    justes += int((choix == a_prof[actif]).sum())
                    justes_eq += int((prof.cibles[actif].gather(-1, choix[:, None])[:, 0] > 0).sum())
                    total += n
            # Action jouée : celle du professeur, ou (DAgger) celle du réseau
            choix_reseau = logits.detach().argmax(-1)
            jouer_reseau = torch.rand(a_prof.shape, device=self.device) < beta
            action = torch.where(jouer_reseau | (a_prof < 0), choix_reseau, a_prof)
            lot.step(st, action)
        if apprendre and total:
            self.genes.grad /= poids_total
            torch.nn.utils.clip_grad_norm_([self.genes], 1.0)
            self.opt.step()
        if not total:
            return None, None, None
        self.dernier_interdit_pct = 100.0 * interdits / total
        return perte_totale / total, 100.0 * justes / total, 100.0 * justes_eq / total

    # --------------------------------------------------------------- évaluation
    def evaluer(self):
        if self._eval is None:
            self._eval = self.d.problemes_evaluation()
        if not self._eval:
            return None, None, None, None
        note, arrivee, _ = donnees.evaluer(self.genes.detach(), self._eval, self.device, cles=self.d.eval_cles)
        self.par_carte = donnees.dernier_par_carte
        pr, pq, pi = [], [], []
        for k in range(0, len(self._eval), 16):
            _, p, q = self.passe(self._eval[k:k + 16], apprendre=False)
            if p is not None:
                pr.append(p)
                pq.append(q)
                pi.append(self.dernier_interdit_pct)
        self.interdit_eval_pct = sum(pi) / len(pi) if pi else None
        moy = lambda v: sum(v) / len(v) if v else None
        return note, arrivee, moy(pr), moy(pq)

    # --------------------------------------------------------------- boucle
    def entrainer(self, fin_epoch, journal=print):
        cfg = self.cfg
        items = self.d.train
        journal(f"Imitation sur {self.device} : {len(items)} exercices, carte d'évaluation "
                f"« {self.d.carte_evaluation} » ({len(self.d.eval_fixe)} exercices).")
        journal(reseau.resume())
        if self.etat.reference_instinct is None:
            if self._eval is None:
                self._eval = self.d.problemes_evaluation()
            self.etat.reference_instinct, _, _ = donnees.evaluer(donnees.genes_instinct(self.device), self._eval, self.device)
        journal({"type": "reference", "instinct": round(self.etat.reference_instinct, 2),
                 "carte_evaluation": self.d.carte_evaluation})
        arret = self.chemin("ARRETER")
        if os.path.exists(arret):
            os.remove(arret)
        # Après une reprise (coupure, fenêtre fermée) vers la même heure de fin, on garde la même
        # courbe de taux : sinon le taux remonterait d'un coup et abîmerait le réseau
        if self.etat.fin_session is None or abs(self.etat.fin_session - fin_epoch) > 120:
            self.etat.debut_session, self.etat.fin_session = time.time(), fin_epoch
        debut_session = self.etat.debut_session
        while time.time() < fin_epoch and not os.path.exists(arret):
            t0 = time.time()
            batch = self.d.tirer(items, cfg.exercices_par_lot, self.rng, cfg.favoriser_longues)
            pbs = self.d.preparer(batch, self.rng)
            beta = self.part_dagger()
            lr = self.taux((t0 - debut_session) / max(1.0, fin_epoch - debut_session))
            for g in self.opt.param_groups:
                g["lr"] = lr
            perte, precision, precision_eq = self.passe(pbs, apprendre=True, beta=beta)
            self.etat.iteration += 1
            dt = time.time() - t0
            self.etat.temps_total_s += dt
            info = {"type": "imitation", "iteration": self.etat.iteration,
                    "perte": None if perte is None else round(perte, 4),
                    "precision_pct": None if precision is None else round(precision, 1),
                    "precision_equiv_pct": None if precision_eq is None else round(precision_eq, 1),
                    "interdit_pct": None if precision is None else round(self.dernier_interdit_pct, 1),
                    "dagger": round(beta, 2), "taux": round(lr, 6), "poids_interdit": round(self.poids_interdit_actuel(), 3),
                    "duree_s": round(dt, 2)}
            if self.etat.iteration % cfg.evaluation_tous_les == 0:
                note, arrivee, prec_eval, prec_eval_eq = self.evaluer()
                info.update(validation=None if note is None else round(note, 2),
                            arrivee_pct=None if arrivee is None else round(arrivee, 1),
                            precision_eval_pct=None if prec_eval is None else round(prec_eval, 1),
                            precision_eval_equiv_pct=None if prec_eval_eq is None else round(prec_eval_eq, 1),
                            interdit_eval_pct=None if self.interdit_eval_pct is None else round(self.interdit_eval_pct, 1))
                if self.par_carte:
                    info["validation_cartes"] = self.par_carte
                info["validation_longueurs"] = donnees.dernier_par_longueur
                if note is not None and note > self.etat.meilleure_evaluation + cfg.marge_record:
                    self.etat.meilleure_evaluation = note
                    donnees.sauver_modele(self.chemin("meilleur_modele.pt"), self.genes, iteration=self.etat.iteration,
                                          validation=note, mode="imitation")
                    info["nouveau_record"] = True
            self.etat.historique.append(info)
            journal(info)
            if self.etat.iteration % cfg.sauvegarde_tous_les == 0:
                self.sauver()
        self.validation_finale(journal)
        self.sauver()

    def validation_finale(self, journal=print):
        """En fin de session : si le dernier lot n'a pas été évalué, on l'évalue, pour que même
        un essai court ait un meilleur_modele.pt (affichage des pistes, affinage hybride)."""
        it = self.etat.iteration
        if it == 0 or (it % self.cfg.evaluation_tous_les == 0
                       and os.path.exists(self.chemin("meilleur_modele.pt"))):
            return
        note, arrivee, _, _ = self.evaluer()
        if note is None:
            return
        info = {"type": "fin", "iteration": it, "validation": round(note, 2),
                "arrivee_pct": None if arrivee is None else round(arrivee, 1)}
        if note > self.etat.meilleure_evaluation or not os.path.exists(self.chemin("meilleur_modele.pt")):
            self.etat.meilleure_evaluation = max(note, self.etat.meilleure_evaluation)
            donnees.sauver_modele(self.chemin("meilleur_modele.pt"), self.genes, iteration=it,
                                  validation=note, mode="imitation")
            info["nouveau_record"] = True
        journal(info)
