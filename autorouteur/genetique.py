"""Entraînement par algorithme génétique.

À chaque génération :
1. on prend un lot d'exercices : une partie fixe (toujours les mêmes, pour que le classement
   d'une génération à l'autre ne dépende pas seulement du tirage) et le reste tiré au hasard
   (avec retrait aléatoire de pistes remplacées par le chevelu) ;
2. chaque individu de la population route tous les exercices du lot ;
3. chaque individu reçoit la moyenne de ses notes (0 à 100) ;
4. les meilleurs (élite) sont gardés tels quels ;
5. les autres places sont remplies par des enfants : deux parents tirés parmi les meilleurs,
   croisement couche par couche, puis mutation (petit bruit aléatoire sur les poids).
   Chaque individu porte sa propre force de mutation, qui évolue elle aussi.

En mode hybride, une copie intacte du modèle de départ reste toujours dans la population, et
si la note sur la carte d'évaluation ne fait plus de record pendant `retour_apres` générations
en restant nettement en dessous, on repart du meilleur modèle évalué.

Tout l'état (population, historique) est sauvegardé régulièrement : l'entraînement
reprend là où il s'était arrêté.
"""
from dataclasses import dataclass, field, asdict
import concurrent.futures as cf
import json
import math
import os
import random
import time

import torch

from . import commun, donnees, reseau, simulateur as sim


@dataclass
class Config:
    population: int = 128
    exercices_par_generation: int = 64     # pistes notées à chaque génération (24 avant : trop bruité)
    exercices_fixes: int = 16              # dont celles-ci, toujours les mêmes : un classement plus stable
    garder_depart: bool = True             # mode hybride : une copie intacte du modèle de départ reste dans la population
    retour_apres: int = 100                # générations sans record avant de revenir au meilleur modèle (0 = jamais)
    part_elite: float = 0.06
    part_parents: float = 0.25
    mutation_initiale: float = 0.02
    longueur_max_mm: float = 30.0       # on commence par les pistes courtes (réglable)
    carte_evaluation: str = "auto"      # carte gardée de côté pour l'évaluation (commune à tous les modes)
    augmentation: bool = True           # rotations 90/180/270° et miroirs (×8)
    depart: str = ""                    # modèle de départ (ex. issu de l'imitation) : mode hybride
    validation_tous_les: int = 25
    sauvegarde_tous_les: int = 10
    graine: int = 0
    vision: str = "3vues"               # voir simulateur.VISIONS : 3vues, unique_025, unique_01
    demi_precision: bool = False        # convolutions en float16 : utile pour les grandes visions
    # Sélection : « croisement » (élite, parents, croisement, mutation) ou « evolution » :
    # de petites variations autour d'un modèle central, on garde celles dont la note dépasse le
    # seuil, et le modèle central avance vers la moyenne des gagnantes (stratégie d'évolution).
    selection: str = "croisement"
    passages: int = 1                   # évolution : N, nombre de générations sur le même lot d'exercices
    cible_pct: float = None             # évolution : %target, seuil de note pour garder une variation
                                        # (None = la note du modèle central sur ce lot : on garde ce qui l'améliore)
    variation: float = 0.01             # évolution : taille des variations autour du modèle central
    variations: int = 126               # évolution : nombre de variations créées par tour (arrondi au pair :
                                        # elles vont par paires opposées) ; la population = variations + 1 (le centre)
    pas_evolution: float = 1.0          # évolution : part du chemin vers la moyenne des gagnantes
    # Sélection « mutation » (recherche poids par poids) : chaque poids des couches choisies est
    # retouché de +o puis de -o, sur le même lot d'exercices ; à la fin du tour, toutes les retouches
    # qui améliorent la note sont appliquées ensemble, et gardées seulement si l'ensemble fait mieux.
    mutation_o: float = 0.02            # o : taille de la retouche
    couches_mutation: str = "d2"        # couches retouchées : noms séparés par des virgules (d2 = sortie, d1, v0...)
    marge_record: float = 0.0           # un record doit battre le précédent d'au moins cette marge (bruit de la note)
    favoriser_longues: float = 1.0      # > 1 : pistes > 5 mm et avec via tirées ce nombre de fois plus souvent
    penalite_interdit: float = 50.0     # points retirés de la note de sélection si 100 % des pas voulaient une
                                        # action interdite (le masque bloque, mais c'est une mauvaise décision)


# Les données (chargement, carte d'évaluation, augmentation) sont communes aux deux modes
Donnees = donnees.Donnees


# ===================================================================== algorithme

@dataclass
class Etat:
    generation: int = 0
    historique: list = field(default_factory=list)
    meilleure_validation: float = -1.0
    derniere_amelioration: int = 0      # génération du dernier record (ou du dernier retour au meilleur)
    reference_instinct: float = None
    temps_total_s: float = 0.0


class Entraineur:
    def __init__(self, d, dossier_modeles, cfg=None, device=None):
        self.cfg = cfg or Config()
        self.d = d
        self.dir = dossier_modeles
        os.makedirs(self.dir, exist_ok=True)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        sim.set_vision(self.cfg.vision)
        reseau.DEMI_PRECISION = bool(self.cfg.demi_precision)
        self.rng = random.Random(self.cfg.graine)
        self.etat = Etat()
        self.gen_torch = torch.Generator(device=self.device).manual_seed(self.cfg.graine)
        if self.cfg.selection == "evolution" and self.cfg.variations:
            # En évolution, la population = le centre + les variations (par paires opposées)
            self.cfg.population = 2 * max(1, (int(self.cfg.variations) + 1) // 2) + 1
        if not self.charger():
            P = self.cfg.population
            if self.cfg.depart:
                # Mode hybride : toute la population part du réseau appris par imitation,
                # avec de petites variations (l'individu n°0 en est une copie exacte)
                g0, _ = donnees.charger_modele(self.cfg.depart, self.device)
                self.pop = g0[None].repeat(P, 1)
                self.pop[1:] += self.cfg.mutation_initiale * torch.randn(
                    self.pop[1:].shape, device=self.device, generator=self.gen_torch)
            else:
                self.pop = reseau.init_population(P, self.device, self.gen_torch)
            self.sigma = torch.full((P,), self.cfg.mutation_initiale, device=self.device)
        self._eval = None
        self._fixes = None
        # Le modèle de départ, gardé intact dans la population à chaque génération
        self.ancre = None
        if self.cfg.depart and self.cfg.garder_depart:
            g0, _ = donnees.charger_modele(self.cfg.depart, self.device)
            self.ancre = g0.reshape(-1).float()

    # --------------------------------------------------------------- sauvegarde
    def chemin(self, nom):
        return os.path.join(self.dir, nom)

    def sauver(self):
        commun.sauver_torch({"pop": self.pop.cpu(), "sigma": self.sigma.cpu(), "config": asdict(self.cfg),
                             "nb_poids": reseau.nb_poids(), "vision": sim.VISION, "format_actions": sim.FORMAT_ACTIONS},
                            self.chemin("population.pt"), garder_precedent=True)
        commun.sauver_json(asdict(self.etat), self.chemin("etat.json"), garder_precedent=True)

    def charger(self):
        p = self.chemin("population.pt")
        if not os.path.exists(p):
            return False
        data = commun.lire_avec_secours(p, lambda c: torch.load(c, map_location=self.device))
        if data.get("format_actions", 1) != sim.FORMAT_ACTIONS:
            # On ne repart pas de zéro en silence : cela écraserait l'ancien essai
            raise SystemExit(f"Impossible de reprendre cet essai : {sim.ANCIEN_FORMAT}")
        if data.get("nb_poids") != reseau.nb_poids() or data.get("vision", "3vues") != sim.VISION:
            print("  ! la population sauvegardée ne correspond pas au réseau actuel : nouveau départ")
            return False
        self.pop, self.sigma = data["pop"].to(self.device), data["sigma"].to(self.device)
        if self.pop.shape[0] != self.cfg.population:
            print(f"  ! population sauvegardée de {self.pop.shape[0]} individus : on garde cette taille")
            self.cfg.population = self.pop.shape[0]
        self.etat = Etat(**commun.lire_avec_secours(self.chemin("etat.json"), lambda c: json.load(open(c, encoding="utf-8"))))
        return True

    # --------------------------------------------------------------- évaluation
    BLOC_EXERCICES = 128     # au-delà, les exercices sont routés par blocs (mémoire GPU)

    def evaluer(self, genes, problemes):
        """Notes moyennes (P,) de chaque individu sur une liste de problèmes.
        Renvoie (moyennes, notes (E, P), st réduit à arrived / crashed, None, None)."""
        # Mémoire GPU ~ exercices x individus : on garde des blocs d'environ 128 x 128
        B = max(16, self.BLOC_EXERCICES * 128 // max(128, genes.shape[0]))
        notes_l, arr, cra, n_int, n_pas = [], [], [], 0, 0
        with torch.no_grad():
            for k in range(0, len(problemes), B):
                lot = sim.Lot(problemes[k:k + B], self.device)
                st, trace = sim.rollout(lot, reseau.politique(genes), genes.shape[0])
                n, _ = sim.noter_lot(lot, st, trace, penalite_interdit=self.cfg.penalite_interdit)
                notes_l.append(n)
                arr.append(st["arrived"])
                cra.append(st["crashed"])
                n_int = n_int + sim.taux_interdit(st).sum(0)               # même mesure qu'avant : moyenne
                n_pas += st["arrived"].shape[0]                            # par exercice
                del lot, st, trace
        notes = torch.cat(notes_l)
        self._interdit = n_int / max(1, n_pas) * 100                       # (P,) en %
        return notes.mean(0), notes, {"arrived": torch.cat(arr), "crashed": torch.cat(cra)}, None, None

    # --------------------------------------------------------------- une génération
    def generation(self, problemes):
        if self.cfg.selection == "evolution":
            return self.generation_evolution(problemes)
        if self.cfg.selection == "mutation":
            return self.generation_mutation(problemes)
        cfg = self.cfg
        P = self.pop.shape[0]
        fit, notes, st, _, _ = self.evaluer(self.pop, problemes)
        order = torch.argsort(fit, descending=True)
        n_elite = max(1, int(cfg.part_elite * P))
        n_par = max(2, int(cfg.part_parents * P))
        parents = order[:n_par]

        new = [self.pop[order[:n_elite]]]
        new_sigma = [self.sigma[order[:n_elite]]]
        n_child = P - n_elite
        g = self.gen_torch
        pa = parents[torch.randint(n_par, (n_child,), device=self.device, generator=g)]
        pb = parents[torch.randint(n_par, (n_child,), device=self.device, generator=g)]
        # Croisement couche par couche : chaque couche vient du parent A ou du parent B
        child = self.pop[pa].clone()
        i = 0
        for _, shape in reseau.shapes():
            n = math.prod(shape)
            take_b = torch.rand(n_child, device=self.device, generator=g) < 0.5
            child[take_b, i:i + n] = self.pop[pb[take_b], i:i + n]
            i += n
        # Mutation auto-adaptative
        sig = self.sigma[pa] * torch.exp(0.2 * torch.randn(n_child, device=self.device, generator=g))
        sig = sig.clamp(1e-4, 0.2)
        child += sig[:, None] * torch.randn(child.shape, device=self.device, generator=g)
        new.append(child)
        new_sigma.append(sig)
        self.pop = torch.cat(new)
        self.sigma = torch.cat(new_sigma)
        if self.ancre is not None and P > n_elite:
            # Le dernier enfant est remplacé par le modèle de départ intact : la population ne
            # peut pas perdre ce qu'elle savait au départ (s'il redevient le meilleur, il redevient élite)
            self.pop[-1] = self.ancre
            self.sigma[-1] = cfg.mutation_initiale

        return {
            "generation": self.etat.generation,
            "meilleur": round(float(fit[order[0]]), 2),
            "moyenne": round(float(fit.mean()), 2),
            "arrivee_meilleur_pct": round(100 * float(st["arrived"][:, order[0]].float().mean()), 1),
            "collision_meilleur_pct": round(100 * float(st["crashed"][:, order[0]].float().mean()), 1),
            "mutation_moyenne": round(float(self.sigma.mean()), 5),
        }

    def generation_evolution(self, problemes):
        """Une génération de la stratégie d'évolution. pop[0] = le modèle central ; les autres
        individus = le centre plus une petite variation, par paires opposées (+e et -e), ce qui
        rend la comparaison plus juste. Toutes les variations routent les mêmes exercices."""
        cfg = self.cfg
        P = self.pop.shape[0]
        centre = self.pop[0].clone()
        n = (P - 1) // 2
        g = self.gen_torch
        eps = torch.randn((n, centre.numel()), device=self.device, generator=g)
        variations = torch.cat([eps, -eps])                                 # (2n, poids)
        self.pop = torch.cat([centre[None], centre[None] + cfg.variation * variations])
        fit, notes, st, _, _ = self.evaluer(self.pop, problemes)
        note_centre = float(fit[0])
        seuil = note_centre if cfg.cible_pct is None else float(cfg.cible_pct)
        gains = fit[1:] - seuil
        gagnantes = gains > 0
        if not gagnantes.any():
            # Aucune variation ne passe le seuil : on prend le meilleur quart, à poids égal
            k = max(1, len(gains) // 4)
            idx = torch.topk(fit[1:], k).indices
            poids = torch.zeros_like(gains)
            poids[idx] = 1.0
        else:
            poids = gains.clamp(min=0)
        direction = (poids[:, None] * variations).sum(0) / poids.sum().clamp_min(1e-9)
        nouveau = centre + cfg.pas_evolution * cfg.variation * direction
        # (Pas d'« ancre » ici : c'est le retour au meilleur modèle évalué qui protège le centre.)
        # La population sauvegardée = le nouveau centre en tête (c'est lui qui est évalué sur EDV2)
        self.pop[0] = nouveau
        self.sigma = torch.full((P,), cfg.variation, device=self.device)
        best = int(torch.argmax(fit))
        return {
            "generation": self.etat.generation,
            "meilleur": round(float(fit[best]), 2),
            "moyenne": round(float(fit.mean()), 2),
            "centre": round(note_centre, 2),
            "gagnantes": int(gagnantes.sum()),
            "arrivee_meilleur_pct": round(100 * float(st["arrived"][:, best].float().mean()), 1),
            "collision_meilleur_pct": round(100 * float(st["crashed"][:, best].float().mean()), 1),
            "mutation_moyenne": cfg.variation,
        }

    def indices_mutation(self):
        """Indices (dans le vecteur de gènes) des poids des couches à retoucher."""
        voulues = [c.strip() for c in self.cfg.couches_mutation.split(",") if c.strip()]
        idx, i = [], 0
        for nom, forme in reseau.shapes():
            n = math.prod(forme)
            if any(nom == v or nom.startswith(v + ".") for v in voulues):
                idx.append(torch.arange(i, i + n, device=self.device))
            i += n
        if not idx:
            raise ValueError(f"Aucune couche ne correspond à « {self.cfg.couches_mutation} »")
        return torch.cat(idx)

    def generation_mutation(self, problemes):
        """Une génération de la recherche poids par poids. pop[0] = le modèle central ; chaque autre
        individu = le centre avec UN poids retouché de +o ou -o. Tous routent le même lot, gardé
        jusqu'à la fin du tour (self._garder_lot)."""
        cfg = self.cfg
        P = self.pop.shape[0]
        if getattr(self, "_mut", None) is None:
            idx = self.indices_mutation()
            # Candidats du tour : chaque poids avec +o, puis chaque poids avec -o
            self._mut = {"idx": idx, "signe": torch.cat([torch.ones(len(idx)), -torch.ones(len(idx))]).to(self.device),
                         "poids": torch.cat([idx, idx]), "pos": 0, "gain": torch.zeros(len(idx), device=self.device),
                         "meilleur_signe": torch.zeros(len(idx), device=self.device)}
        M = self._mut
        centre = self.pop[0].clone()
        n = min(P - 1, len(M["poids"]) - M["pos"])
        sl = slice(M["pos"], M["pos"] + n)
        pop = centre[None].repeat(n + 1, 1)
        rang = torch.arange(1, n + 1, device=self.device)
        pop[rang, M["poids"][sl]] += cfg.mutation_o * M["signe"][sl]
        fit, notes, st, _, _ = self.evaluer(pop, problemes)
        gains = fit[1:] - fit[0]
        # Pour chaque poids testé, on garde le meilleur gain positif et son signe
        k = (torch.arange(M["pos"], M["pos"] + n, device=self.device) % len(M["idx"]))
        mieux = gains > M["gain"][k]
        M["gain"][k] = torch.where(mieux, gains, M["gain"][k])
        M["meilleur_signe"][k] = torch.where(mieux, M["signe"][sl], M["meilleur_signe"][k])
        M["pos"] += n
        info = {"generation": self.etat.generation, "meilleur": round(float(fit.max()), 2), "moyenne": round(float(fit.mean()), 2),
                "centre": round(float(fit[0]), 2), "testes": M["pos"], "a_tester": len(M["poids"]),
                "gains_positifs": int((M["gain"] > 0).sum()), "mutation_moyenne": cfg.mutation_o,
                "arrivee_meilleur_pct": round(100 * float(st["arrived"][:, 0].float().mean()), 1),
                "collision_meilleur_pct": round(100 * float(st["crashed"][:, 0].float().mean()), 1)}
        self._garder_lot = M["pos"] < len(M["poids"])
        if not self._garder_lot:
            # Fin du tour : toutes les retouches gagnantes ensemble, vérifiées sur le même lot ;
            # sinon seulement la meilleure moitié ; sinon on garde le centre.
            pos = M["gain"] > 0
            essais = [centre]
            for part in (1.0, 0.5, 0.25):
                if not pos.any():
                    break
                seuil = torch.quantile(M["gain"][pos], 1 - part) if part < 1 else 0.0
                garde = pos & (M["gain"] >= seuil)
                c = centre.clone()
                c[M["idx"][garde]] += cfg.mutation_o * M["meilleur_signe"][garde]
                essais.append(c)
            f2, _, _, _, _ = self.evaluer(torch.stack(essais), problemes)
            choix = int(torch.argmax(f2))
            info.update(tour_fini=True, retouches=int(pos.sum()), note_avant=round(float(f2[0]), 2),
                        note_apres=round(float(f2[choix]), 2), applique=["aucune", "toutes", "meilleure moitié", "meilleur quart"][choix])
            centre = essais[choix]
            self._mut = None
        self.pop = centre[None].repeat(P, 1)
        self.sigma = torch.full((P,), cfg.mutation_o, device=self.device)
        return info

    def valider(self, genes=None):
        """Note du meilleur individu (l'élite n°1) sur la carte d'évaluation, jamais vue."""
        if self._eval is None:
            self._eval = self.d.problemes_evaluation()
        if not self._eval:
            return None
        genes = self.pop[:1] if genes is None else genes
        note, _, _ = donnees.evaluer(genes, self._eval, self.device, cles=self.d.eval_cles)
        self.interdit_eval = donnees.dernier_interdit_pct
        self.par_carte = donnees.dernier_par_carte
        return note

    def reference_instinct(self):
        """Note d'un réseau « vide » qui suit seulement son instinct (aller droit vers la cible).
        C'est le point de comparaison : l'IA doit faire mieux pour imiter votre style."""
        return self.valider(donnees.genes_instinct(self.device))

    # --------------------------------------------------------------- boucle
    def entrainer(self, fin_epoch, journal=print):
        """Boucle jusqu'à l'heure `fin_epoch` (secondes depuis 1970)."""
        cfg = self.cfg
        items = self.d.train
        if not items:
            journal("Aucun exercice disponible.")
            return
        journal(f"Entraînement génétique sur {self.device} : {len(items)} exercices, carte d'évaluation "
                f"« {self.d.carte_evaluation} » ({len(self.d.eval_fixe)} exercices), population {self.pop.shape[0]}"
                + (f", départ : {cfg.depart}" if cfg.depart else "") + ".")
        journal(reseau.resume())
        if self.etat.reference_instinct is None:
            self.etat.reference_instinct = self.reference_instinct()
        journal(f"Point de comparaison (aller droit vers la cible, sans apprentissage) : "
                f"{self.etat.reference_instinct:.1f}/100 sur la carte d'évaluation")
        journal({"type": "reference", "instinct": round(self.etat.reference_instinct, 2),
                 "carte_evaluation": self.d.carte_evaluation})
        if cfg.depart and self.etat.generation == 0 and self.etat.meilleure_validation < 0:
            # Mode hybride : le réseau de départ est le premier « record » à battre
            v = self.valider()
            if v is not None:
                self.etat.meilleure_validation = v
                donnees.sauver_modele(self.chemin("meilleur_modele.pt"), self.pop[0], generation=0,
                                      validation=v, mode="hybride")
                journal({"type": "depart", "validation": round(v, 2), "validation_cartes": self.par_carte})
        arret = self.chemin("ARRETER")
        if os.path.exists(arret):
            os.remove(arret)
        pool = cf.ThreadPoolExecutor(1)

        n_fixes = min(cfg.exercices_fixes, cfg.exercices_par_generation, len(items))
        if self._fixes is None and n_fixes:
            # Pistes fixes : tirées une fois (toujours les mêmes pour un essai) et préparées une fois
            rf = random.Random(cfg.graine + 1)
            self._fixes = self.d.preparer(self.d.tirer(items, n_fixes, rf, cfg.favoriser_longues), rf)

        def next_batch():
            n = min(cfg.exercices_par_generation - n_fixes, len(items))
            return (self._fixes or []) + (self.d.preparer(self.d.tirer(items, n, self.rng, cfg.favoriser_longues), self.rng)
                                          if n > 0 else [])

        fut = pool.submit(next_batch)
        pbs, restants = None, 0
        while time.time() < fin_epoch and not os.path.exists(arret):
            t0 = time.time()
            if restants <= 0 and not getattr(self, "_garder_lot", False):
                # Nouveau lot d'exercices (en évolution, gardé pendant N passages)
                pbs = fut.result()
                fut = pool.submit(next_batch)  # le lot suivant se prépare pendant le calcul
                restants = max(1, cfg.passages) if cfg.selection == "evolution" else 1
            restants -= 1
            info = self.generation(pbs)
            self.etat.generation += 1
            dt = time.time() - t0
            self.etat.temps_total_s += dt
            info["duree_s"] = round(dt, 2)
            if getattr(self, "_interdit", None) is not None:
                info["interdit_moyen_pct"] = round(float(self._interdit.mean()), 1)
                info["interdit_centre_pct"] = round(float(self._interdit[0]), 1)
            if self.etat.generation % cfg.validation_tous_les == 0:
                v = self.valider()
                info["validation"] = None if v is None else round(v, 2)
                if getattr(self, "interdit_eval", None) is not None:
                    info["interdit_eval_pct"] = round(self.interdit_eval, 1)
                if getattr(self, "par_carte", None):
                    info["validation_cartes"] = self.par_carte
                info["validation_longueurs"] = donnees.dernier_par_longueur
                if v is not None and v > self.etat.meilleure_validation + cfg.marge_record:
                    self.etat.meilleure_validation = v
                    self.etat.derniere_amelioration = self.etat.generation
                    donnees.sauver_modele(self.chemin("meilleur_modele.pt"), self.pop[0],
                                          generation=self.etat.generation, validation=v,
                                          mode="hybride" if cfg.depart else "genetique")
                    info["nouveau_record"] = True
                elif v is not None and self.doit_revenir(v):
                    self.revenir_au_meilleur()
                    info["retour_au_meilleur"] = True
                    journal({"type": "retour", "generation": self.etat.generation, "validation": round(v, 2),
                             "meilleure": round(self.etat.meilleure_validation, 2)})
            self.etat.historique.append(info)
            journal(dict(info, type="generation"))
            if self.etat.generation % cfg.sauvegarde_tous_les == 0:
                self.sauver()
        pool.shutdown(wait=False, cancel_futures=True)
        self.validation_finale(journal)
        self.sauver()

    def doit_revenir(self, v):
        """Vrai si la note d'évaluation n'a plus fait de record depuis `retour_apres` générations
        et reste nettement sous le meilleur (plus de 1 point)."""
        r = self.cfg.retour_apres
        return (r > 0 and os.path.exists(self.chemin("meilleur_modele.pt"))
                and self.etat.generation - self.etat.derniere_amelioration >= r
                and v < self.etat.meilleure_validation - 1.0)

    def revenir_au_meilleur(self):
        """Repart du meilleur modèle évalué : une copie exacte en tête, le reste de la population
        en petites variations autour de lui."""
        g, _ = donnees.charger_modele(self.chemin("meilleur_modele.pt"), self.device)
        P = self.pop.shape[0]
        s = self.cfg.mutation_initiale / 2
        self.pop = g.reshape(1, -1).float().repeat(P, 1)
        self.pop[1:] += s * torch.randn(self.pop[1:].shape, device=self.device, generator=self.gen_torch)
        self.sigma = torch.full((P,), s, device=self.device)
        self.etat.derniere_amelioration = self.etat.generation

    def validation_finale(self, journal=print):
        """En fin de session : si la dernière génération n'a pas été évaluée, on l'évalue, pour
        que même un essai court ait un meilleur_modele.pt à afficher dans l'interface."""
        g = self.etat.generation
        if g == 0 or (g % self.cfg.validation_tous_les == 0
                      and os.path.exists(self.chemin("meilleur_modele.pt"))):
            return
        v = self.valider()
        if v is None:
            return
        info = {"type": "fin", "generation": g, "validation": round(v, 2)}
        if v > self.etat.meilleure_validation or not os.path.exists(self.chemin("meilleur_modele.pt")):
            self.etat.meilleure_validation = max(v, self.etat.meilleure_validation)
            donnees.sauver_modele(self.chemin("meilleur_modele.pt"), self.pop[0], generation=g, validation=v,
                                  mode="hybride" if self.cfg.depart else "genetique")
            info["nouveau_record"] = True
        journal(info)
