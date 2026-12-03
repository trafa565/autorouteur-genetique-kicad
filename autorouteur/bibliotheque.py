"""Bibliothèque de modèles : des réseaux mis de côté sous un nom, pour les garder, les
télécharger, les importer depuis un autre PC, les afficher ou partir d'eux pour un nouvel essai.

Chaque modèle est un fichier <nom>.pt du dossier « bibliotheque » (au même format que
meilleur_modele.pt), avec quelques informations : essai d'origine, note, carte d'évaluation...
Le dossier reste sur votre PC (il n'est pas envoyé sur GitHub).
"""
import io
import os
import re
import time

import torch

from . import evaluer, reseau, simulateur as sim

NOM_OK = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
TAILLE_MAX = 200 * 1024 * 1024


class Bibliotheque:
    def __init__(self, dossier):
        self.dossier = os.path.abspath(dossier)
        os.makedirs(self.dossier, exist_ok=True)

    def chemin(self, nom):
        if not nom or not NOM_OK.match(nom):
            raise ValueError("Nom de modèle invalide : lettres, chiffres, tirets, points et soulignés seulement.")
        return os.path.join(self.dossier, nom + ".pt")

    def existe(self, nom):
        return os.path.exists(self.chemin(nom))

    def lister(self):
        out = []
        for f in sorted(os.listdir(self.dossier)):
            if not f.endswith(".pt") or not NOM_OK.match(f[:-3]):
                continue
            p = os.path.join(self.dossier, f)
            try:
                data = torch.load(p, map_location="cpu", weights_only=True)
            except Exception:  # noqa: BLE001 : fichier abîmé, on l'ignore
                continue
            raison = reseau.incompatibilite(data)
            out.append({"nom": f[:-3], "vision": data.get("vision", "3vues"), "mode": data.get("mode"),
                        "compatible": raison is None, "raison": raison,
                        "note": data.get("validation"), "carte_evaluation": data.get("carte_evaluation"),
                        "source": data.get("source"), "date": data.get("date", os.path.getmtime(p)),
                        "taille_ko": round(os.path.getsize(p) / 1024)})
        return out

    def _ecrire(self, nom, data, ecraser=False):
        dest = self.chemin(nom)
        if os.path.exists(dest) and not ecraser:
            raise ValueError(f"Un modèle « {nom} » existe déjà dans la bibliothèque : choisissez un autre nom.")
        tmp = dest + ".tmp"
        torch.save(data, tmp)
        os.replace(tmp, dest)
        return {"ok": True, "nom": nom}

    def sauver_depuis_essai(self, dossier_essai, modele, nom):
        """Copie le meilleur modèle (ou le dernier réseau) d'un essai dans la bibliothèque."""
        if modele == "meilleur":
            src = evaluer.chemin_modele(dossier_essai)
            if not os.path.exists(src):
                raise ValueError("Cet essai n'a pas encore de meilleur modèle.")
        elif modele == "actuel":
            src = evaluer.modele_actuel(dossier_essai)
            if src is None:
                raise ValueError("Cet essai n'a pas encore de sauvegarde.")
        else:
            raise ValueError("modèle inconnu")
        data = torch.load(src, map_location="cpu", weights_only=True)
        raison = reseau.incompatibilite(data)
        if raison:
            raise ValueError(raison)
        data.update(source=f"{os.path.basename(dossier_essai)} ({'meilleur modèle' if modele == 'meilleur' else 'dernier réseau'})",
                    date=time.time())
        if not data.get("carte_evaluation"):
            carte = evaluer.carte_evaluation_essai(dossier_essai)
            if carte:
                data["carte_evaluation"] = carte
        return self._ecrire(nom, data)

    def importer(self, octets, nom):
        """Ajoute un fichier .pt envoyé depuis le navigateur, après vérification."""
        if len(octets) > TAILLE_MAX:
            raise ValueError("Fichier trop gros pour un modèle.")
        try:
            # weights_only : seuls des tenseurs et des valeurs simples sont acceptés (aucun code)
            data = torch.load(io.BytesIO(octets), map_location="cpu", weights_only=True)
        except Exception as e:  # noqa: BLE001
            raise ValueError(f"Ce fichier n'est pas un modèle lisible ({type(e).__name__}).") from None
        if not isinstance(data, dict) or not torch.is_tensor(data.get("genes")):
            raise ValueError("Ce fichier .pt ne contient pas de modèle de l'autorouteur (pas de « genes »).")
        vision = data.get("vision", "3vues")
        genes = data["genes"].reshape(-1).float()
        # Le nombre de poids est vérifié sur le tenseur lui-même, pas sur ce que dit le fichier
        raison = reseau.incompatibilite(dict(data, nb_poids=genes.numel()))
        if raison:
            raise ValueError(raison)
        attendu = genes.numel()
        data = {k: v for k, v in data.items() if k in ("mode", "validation", "generation", "iteration",
                                                         "carte_evaluation", "source")}
        data.update(genes=genes, nb_poids=attendu, vision=vision, date=time.time(), format_actions=sim.FORMAT_ACTIONS)
        data.setdefault("source", "fichier importé")
        return self._ecrire(nom, data)

    def vision(self, nom):
        return torch.load(self.chemin(nom), map_location="cpu", weights_only=True).get("vision", "3vues")

    def apercu(self, nom, dossier_donnees, carte=None, device=None):
        """Pistes routées par un modèle de la bibliothèque (avec cache, comme pour un essai)."""
        import json
        p = self.chemin(nom)
        if not os.path.exists(p):
            raise ValueError(f"Modèle inconnu : {nom}")
        data = torch.load(p, map_location="cpu", weights_only=True)
        raison = reseau.incompatibilite(data)
        if raison:
            raise ValueError(raison)
        carte_modele = data.get("carte_evaluation")
        carte = carte or carte_modele or "auto"
        cache_dir = os.path.join(self.dossier, ".apercus")
        os.makedirs(cache_dir, exist_ok=True)
        cache = os.path.join(cache_dir, f"{nom}__{re.sub(r'[^A-Za-z0-9_-]', '_', carte)}.json")
        if os.path.exists(cache) and os.path.getmtime(cache) >= os.path.getmtime(p):
            with open(cache, encoding="utf-8") as f:
                res = json.load(f)
        else:
            res = evaluer.comparer(p, dossier_donnees, carte, device=device)
            res["infos"] = {k: v for k, v in res["infos"].items() if isinstance(v, (int, float, str, bool, type(None)))}
            with open(cache + ".tmp", "w", encoding="utf-8") as f:
                json.dump(res, f)
            os.replace(cache + ".tmp", cache)
        res["modele"] = "bibliotheque"
        res["carte_vue"] = carte_modele is not None and res["carte"] != carte_modele
        return res
