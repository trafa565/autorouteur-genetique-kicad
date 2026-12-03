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
import os
import random
import time

import torch
import torch.nn.functional as F

from . import donnees, reseau, simulateur as sim
from .professeur import Professeur


@dataclass
class ConfigImitation:
    exercices_par_lot: int = 32
    taux_apprentissage: float = 1e-3
    dagger_max: float = 0.5          # part maximale des pas joués par le réseau lui-même
    dagger_debut: int = 200          # nombre de lots avant de commencer à jouer ses propres choix
    longueur_max_mm: float = 30.0
    evaluation_tous_les: int = 25
    sauvegarde_tous_les: int = 25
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

    # --------------------------------------------------------------- sauvegarde
    def chemin(self, nom):
        return os.path.join(self.dir, nom)

    def sauver(self):
        tmp = self.chemin("imitation.pt.tmp")
        torch.save({"genes": self.genes.detach().cpu(), "opt": self.opt.state_dict(), "nb_poids": reseau.nb_poids(),
                    "vision": sim.VISION, "format_actions": sim.FORMAT_ACTIONS, "config": asdict(self.cfg)}, tmp)
        os.replace(tmp, self.chemin("imitation.pt"))
        with open(self.chemin("etat.json"), "w", encoding="utf-8") as f:
            json.dump(asdict(self.etat), f, indent=1)

    def charger(self):
        p = self.chemin("imitation.pt")
        if not os.path.exists(p):
            return False
        data = torch.load(p, map_location=self.device)
        if data.get("format_actions", 1) != sim.FORMAT_ACTIONS:
            raise SystemExit(f"Impossible de reprendre cet essai : {sim.ANCIEN_FORMAT}")
        if data.get("nb_poids") != reseau.nb_poids() or data.get("vision") != sim.VISION:
            print("  ! la sauvegarde ne correspond pas au réseau actuel : nouveau départ")
            return False
        with torch.no_grad():
            self.genes.copy_(data["genes"].to(self.device))
        self.opt.load_state_dict(data["opt"])
        with open(self.chemin("etat.json"), encoding="utf-8") as f:
            self.etat = EtatImitation(**json.load(f))
        return True

    # --------------------------------------------------------------- un lot
    def part_dagger(self):
        c = self.cfg
        if self.etat.iteration < c.dagger_debut:
            return 0.0
        return min(c.dagger_max, c.dagger_max * (self.etat.iteration - c.dagger_debut) / max(1, c.dagger_debut))

    def passe(self, problemes, apprendre=True, beta=0.0):
        """Déroule les exercices avec le professeur. Renvoie (perte moyenne, précision en %)."""
        lot = sim.Lot(problemes, self.device)
        prof = Professeur(lot, 1)
        st = lot.initial(1)
        total, justes, perte_totale = 0, 0, 0.0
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
                logits = reseau.forward(self.genes, vues, scal).masked_fill(~masque, -1e9)
                n = int(actif.sum())
                if n:
                    perte = F.cross_entropy(logits[actif], a_prof[actif], reduction="sum")
                    if apprendre:
                        perte.backward()
                    perte_totale += float(perte.detach())
                    justes += int((logits.argmax(-1)[actif] == a_prof[actif]).sum())
                    total += n
            # Action jouée : celle du professeur, ou (DAgger) celle du réseau
            choix_reseau = logits.detach().argmax(-1)
            jouer_reseau = torch.rand(a_prof.shape, device=self.device) < beta
            action = torch.where(jouer_reseau | (a_prof < 0), choix_reseau, a_prof)
            lot.step(st, action)
        if apprendre and total:
            self.genes.grad /= total
            torch.nn.utils.clip_grad_norm_([self.genes], 1.0)
            self.opt.step()
        return (perte_totale / total if total else None), (100.0 * justes / total if total else None)

    # --------------------------------------------------------------- évaluation
    def evaluer(self):
        if self._eval is None:
            self._eval = self.d.problemes_evaluation()
        if not self._eval:
            return None, None, None
        note, arrivee, _ = donnees.evaluer(self.genes.detach(), self._eval, self.device)
        precisions = []
        for k in range(0, len(self._eval), 16):
            _, p = self.passe(self._eval[k:k + 16], apprendre=False)
            if p is not None:
                precisions.append(p)
        return note, arrivee, (sum(precisions) / len(precisions) if precisions else None)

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
        while time.time() < fin_epoch and not os.path.exists(arret):
            t0 = time.time()
            batch = self.rng.sample(items, min(cfg.exercices_par_lot, len(items)))
            pbs = self.d.preparer(batch, self.rng)
            beta = self.part_dagger()
            perte, precision = self.passe(pbs, apprendre=True, beta=beta)
            self.etat.iteration += 1
            dt = time.time() - t0
            self.etat.temps_total_s += dt
            info = {"type": "imitation", "iteration": self.etat.iteration,
                    "perte": None if perte is None else round(perte, 4),
                    "precision_pct": None if precision is None else round(precision, 1),
                    "dagger": round(beta, 2), "duree_s": round(dt, 2)}
            if self.etat.iteration % cfg.evaluation_tous_les == 0:
                note, arrivee, prec_eval = self.evaluer()
                info.update(validation=None if note is None else round(note, 2),
                            arrivee_pct=None if arrivee is None else round(arrivee, 1),
                            precision_eval_pct=None if prec_eval is None else round(prec_eval, 1))
                if note is not None and note > self.etat.meilleure_evaluation:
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
        note, arrivee, _ = self.evaluer()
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
