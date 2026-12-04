"""Interface web locale : régler, lancer, arrêter, suivre et comparer les essais.

Lancement (PowerShell, depuis le dossier du projet, environnement activé) :
    python -m autorouteur.interface

Le navigateur s'ouvre sur http://127.0.0.1:8765. Tout reste sur votre PC : le serveur
n'écoute que sur votre propre machine (127.0.0.1), rien ne part sur Internet.

Chaque essai est un dossier de <essais> (par défaut « essais ») qui contient :
  essai.json (mode et réglages), mesures.jsonl (les mesures, ligne par ligne),
  journal.txt, console.txt (sortie brute, utile en cas d'erreur), meilleur_modele.pt.
Les essais lancés en ligne de commande dans ce dossier apparaissent aussi.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time
import webbrowser
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from . import genetique, imitation, reseau, simulateur as sim

ICI = os.path.dirname(os.path.abspath(__file__))
RACINE = os.path.dirname(ICI)
NOM_OK = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")

DESCRIPTION_VISIONS = {
    "3vues": "3 vues : 8 mm à 0,25 mm, 16 mm à 0,5 mm, 64 mm à 2 mm (rapide, conseillé pour débuter)",
    "unique_025": "1 vue de 64 mm à 0,25 mm",
    "unique_01": "1 vue de 64 mm à 0,1 mm",
    "3vues_xl": "3 grandes vues : 64 mm et 120 mm à 0,1 mm, 220 mm à 0,5 mm (lent)",
    "precis": "50 mm à 0,05 mm + 220 mm à 0,5 mm (précis, lent)",
}


# ===================================================================== lecture des essais

class Mesures:
    """Lit mesures.jsonl petit à petit (seules les nouvelles lignes sont relues)."""

    def __init__(self):
        self.cache = {}
        self.verrou = threading.Lock()

    def lire(self, chemin):
        with self.verrou:
            pos, lignes = self.cache.get(chemin, (0, []))
            if not os.path.exists(chemin):
                return []
            if os.path.getsize(chemin) < pos:          # fichier recréé
                pos, lignes = 0, []
            with open(chemin, "rb") as f:
                f.seek(pos)
                bloc = f.read()
            fin = bloc.rfind(b"\n") + 1                  # on ignore une ligne en cours d'écriture
            for l in bloc[:fin].decode("utf-8", "replace").splitlines():
                try:
                    lignes.append(json.loads(l))
                except ValueError:
                    pass
            self.cache[chemin] = (pos + fin, lignes)
            return lignes


def _queue(chemin, n=60):
    if not os.path.exists(chemin):
        return []
    with open(chemin, "rb") as f:
        f.seek(max(0, os.path.getsize(chemin) - 30000))
        return f.read().decode("utf-8", "replace").splitlines()[-n:]


def resume_essai(dossier, mesures):
    with open(os.path.join(dossier, "essai.json"), encoding="utf-8") as f:
        essai = json.load(f)
    lignes = mesures.lire(os.path.join(dossier, "mesures.jsonl"))
    meilleure, instinct, derniere, depart, temps = None, None, None, None, 0.0
    for m in lignes:
        t = m.get("type")
        if t == "reference":
            instinct = m.get("instinct")
        elif t == "depart":
            depart = m.get("validation")
        elif t in ("generation", "imitation"):
            derniere = m
            temps += m.get("duree_s") or 0
        v = m.get("validation")
        if v is not None and (meilleure is None or v > meilleure):
            meilleure = v
    mj = os.path.join(dossier, "mesures.jsonl")
    return {
        "nom": os.path.basename(dossier), "mode": essai.get("mode"), "config": essai.get("config", {}),
        "debut": essai.get("debut"), "meilleure": meilleure, "instinct": instinct, "depart": depart,
        "iteration": None if derniere is None else derniere.get("generation", derniere.get("iteration")),
        "heures": round(temps / 3600, 2), "modele": os.path.exists(os.path.join(dossier, "meilleur_modele.pt")),
        "ancien_format": essai.get("format_actions", 1) != sim.FORMAT_ACTIONS,
        "maj": os.path.getmtime(mj) if os.path.exists(mj) else None,
    }


# ===================================================================== lancement

class Tache:
    """Une ou deux étapes (hybride : imitation puis affinage génétique) lancées l'une après l'autre."""

    def __init__(self, nom, etapes, journal_dir):
        self.nom = nom
        self.etapes = etapes            # [(dossier, argv)]
        self.i = 0
        self.proc = None
        self.arrete = False
        self.erreur = None
        self.fini = False
        self.journal_dir = journal_dir
        threading.Thread(target=self._run, daemon=True).start()

    def dossier_courant(self):
        return self.etapes[min(self.i, len(self.etapes) - 1)][0]

    def _run(self):
        env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
        drapeaux = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
        try:
            for self.i, (dossier, argv) in enumerate(self.etapes):
                if self.arrete:
                    break
                os.makedirs(dossier, exist_ok=True)
                with open(os.path.join(dossier, "console.txt"), "a", encoding="utf-8") as out:
                    out.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} : {' '.join(argv)}\n")
                    out.flush()
                    self.proc = subprocess.Popen([sys.executable] + argv, cwd=RACINE, env=env, stdout=out,
                                                 stderr=subprocess.STDOUT, creationflags=drapeaux,
                                                 start_new_session=(os.name != "nt"))
                    code = self.proc.wait()
                if code != 0 and not self.arrete:
                    self.erreur = f"L'étape s'est arrêtée avec une erreur (code {code}) : voir console.txt de {os.path.basename(dossier)}."
                    break
                if self.i + 1 < len(self.etapes) and not os.path.exists(os.path.join(dossier, "meilleur_modele.pt")):
                    self.erreur = "L'imitation n'a pas produit de modèle (durée trop courte ?) : affinage annulé."
                    break
        except Exception as e:  # noqa: BLE001
            self.erreur = str(e)
        self.fini = True

    def arreter(self, forcer=False):
        self.arrete = True
        open(os.path.join(self.dossier_courant(), "ARRETER"), "w").close()
        if forcer and self.proc and self.proc.poll() is None:
            self.proc.terminate()

    def etat(self):
        return {"nom": self.nom, "en_cours": not self.fini, "etape": self.i + 1, "nb_etapes": len(self.etapes),
                "dossier": os.path.basename(self.dossier_courant()), "erreur": self.erreur, "arrete": self.arrete}


def _f(v, typ=float):
    if v in (None, ""):
        return None
    return typ(v)


def modele_de_depart(depart, essais, biblio):
    """« essai:NOM » (meilleur modèle d'un essai), « biblio:NOM » (bibliothèque) ou NOM d'essai.
    Renvoie (chemin du .pt, vision du modèle)."""
    import torch
    if depart.startswith("biblio:"):
        chemin = biblio.chemin(depart[len("biblio:"):])
    else:
        nom = depart[len("essai:"):] if depart.startswith("essai:") else depart
        if not NOM_OK.match(nom):
            raise ValueError("Modèle de départ invalide")
        chemin = os.path.join(essais, nom, "meilleur_modele.pt")
    if not os.path.exists(chemin):
        raise ValueError(f"Modèle de départ introuvable : {depart}")
    data = torch.load(chemin, map_location="cpu", weights_only=True)
    raison = reseau.incompatibilite(data)
    if raison:
        raise ValueError(f"Modèle de départ {depart} : {raison}")
    return chemin, data.get("vision", "3vues")


def construire_etapes(p, essais, donnees, biblio=None):
    """Traduit le formulaire en commandes `python -m autorouteur.entrainer / imiter`."""
    nom = str(p.get("nom", "")).strip()
    if not NOM_OK.match(nom):
        raise ValueError("Nom d'essai invalide : lettres, chiffres, tirets, points et soulignés seulement.")
    mode = p.get("mode")
    if mode in ("evolution", "mutation"):
        # Évolution et mutation : la génétique avec cette sélection (affinage d'un modèle)
        p = dict(p, selection=mode)
        mode = "genetique"
    elif mode == "genetique":
        p = dict(p, selection="croisement")
    depart = None
    if p.get("depart"):
        depart, vision_depart = modele_de_depart(str(p["depart"]), essais, biblio)
        p = dict(p, vision=vision_depart)     # l'essai prend forcément la vision du modèle de départ
    commun = ["--donnees", donnees]
    if p.get("vision"):
        commun += ["--vision", p["vision"]]
    commun += ["--carte-evaluation", p.get("carte_evaluation") or "auto"]
    if _f(p.get("longueur_max")) is not None:
        commun += ["--longueur-max", str(_f(p["longueur_max"]))]
    if not p.get("augmentation", True):
        commun.append("--sans-augmentation")
    if p.get("appareil") in ("cuda", "cpu"):
        commun += ["--appareil", p["appareil"]]

    def duree(cle_min, cle_heure):
        if p.get(cle_heure):
            if not re.match(r"^\d{1,2}:\d{2}$", p[cle_heure]):
                raise ValueError("Heure de fin attendue au format HH:MM, ex. 06:00")
            return ["--jusqua", p[cle_heure]]
        return ["--duree", str(_f(p.get(cle_min)) or 10)]

    gen = []
    for cle, opt, typ in (("population", "--population", int), ("exercices", "--exercices", int),
                          ("mutation", "--mutation", float), ("elite", "--elite", float), ("parents", "--parents", float),
                          ("passages", "--passages", int), ("cible", "--cible", float), ("variation", "--variation", float),
                          ("variations", "--variations", int), ("o", "--o", float)):
        if _f(p.get(cle), typ) is not None:
            gen += [opt, str(_f(p[cle], typ))]
    if p.get("selection") in ("croisement", "evolution", "mutation"):
        gen += ["--selection", p["selection"]]
    if p.get("selection") == "mutation" and str(p.get("couches") or "").strip():
        couches = str(p["couches"]).strip()
        if not re.match(r"^[A-Za-z0-9_.,]+$", couches):
            raise ValueError("Couches : noms séparés par des virgules, ex. d2 ou d2,d1")
        gen += ["--couches", couches]
    imi = []
    for cle, opt, typ in (("exercices_imitation", "--exercices", int), ("taux", "--taux", float),
                          ("dagger", "--dagger", float)):
        if _f(p.get(cle), typ) is not None:
            imi += [opt, str(_f(p[cle], typ))]

    d_final = os.path.join(essais, nom)
    dep = ["--depart", depart] if depart else []
    if mode == "genetique":
        return [(d_final, ["-m", "autorouteur.entrainer", "--modeles", d_final] + commun + gen
                 + duree("duree", "jusqua") + dep)]
    if mode == "imitation":
        return [(d_final, ["-m", "autorouteur.imiter", "--modeles", d_final] + commun + imi
                 + duree("duree", "jusqua") + dep)]
    if mode == "hybride":
        d_imi = os.path.join(essais, nom + "-imitation")
        return [(d_imi, ["-m", "autorouteur.imiter", "--modeles", d_imi] + commun + imi
                 + ["--duree", str(_f(p.get("duree_imitation")) or 60)] + dep),
                (d_final, ["-m", "autorouteur.entrainer", "--modeles", d_final, "--depart",
                           os.path.join(d_imi, "meilleur_modele.pt")] + commun + gen + duree("duree", "jusqua"))]
    raise ValueError("Mode inconnu (genetique, imitation ou hybride)")


def etapes_reprise(dossier, p, donnees):
    """Relance un essai existant avec ses propres réglages (lus dans essai.json) : il reprend
    sa dernière sauvegarde (population ou réseau), son compteur et son meilleur modèle."""
    with open(os.path.join(dossier, "essai.json"), encoding="utf-8") as f:
        essai = json.load(f)
    if essai.get("format_actions", 1) != sim.FORMAT_ACTIONS:
        raise ValueError(f"Impossible de reprendre cet essai : {sim.ANCIEN_FORMAT}")
    mode, c = essai.get("mode"), essai.get("config", {})
    if p.get("jusqua"):
        if not re.match(r"^\d{1,2}:\d{2}$", p["jusqua"]):
            raise ValueError("Heure de fin attendue au format HH:MM, ex. 06:00")
        fin = ["--jusqua", p["jusqua"]]
    else:
        fin = ["--duree", str(_f(p.get("duree")) or 60)]
    argv = ["--modeles", dossier, "--donnees", donnees, "--vision", c.get("vision", "3vues"),
            "--carte-evaluation", c.get("carte_evaluation", "auto"), "--longueur-max", str(c.get("longueur_max_mm", 30.0))]
    if c.get("augmentation") is False:
        argv.append("--sans-augmentation")
    if p.get("appareil") in ("cuda", "cpu"):
        argv += ["--appareil", p["appareil"]]
    if mode == "imitation":
        for opt, cle in (("--exercices", "exercices_par_lot"), ("--taux", "taux_apprentissage"), ("--dagger", "dagger_max"),
                         ("--poids-via", "poids_via"), ("--poids-interdit", "poids_interdit")):
            if c.get(cle) is not None:
                argv += [opt, str(c[cle])]
        # Un essai créé avant ces options les reprend dans leur ancien comportement
        if c.get("cibles_douces") is False or "cibles_douces" not in c:
            argv.append("--sans-cibles-douces")
        if c.get("dagger_mode", "fixe") == "fixe":
            argv.append("--dagger-fixe")
        if c.get("decroissance", "aucune") == "aucune":
            argv.append("--sans-decroissance")
        return [(dossier, ["-m", "autorouteur.imiter"] + argv + fin)]
    if mode in ("genetique", "hybride"):
        for opt, cle in (("--population", "population"), ("--exercices", "exercices_par_generation"),
                         ("--mutation", "mutation_initiale"), ("--elite", "part_elite"), ("--parents", "part_parents"),
                         ("--selection", "selection"), ("--passages", "passages"), ("--cible", "cible_pct"),
                         ("--variation", "variation"), ("--variations", "variations"), ("--o", "mutation_o"),
                         ("--couches", "couches_mutation"), ("--penalite-interdit", "penalite_interdit")):
            if c.get(cle) is not None:
                argv += [opt, str(c[cle])]
        if c.get("depart"):
            argv += ["--depart", c["depart"]]
        if c.get("demi_precision"):
            argv.append("--demi-precision")
        return [(dossier, ["-m", "autorouteur.entrainer"] + argv + fin)]
    raise ValueError(f"Mode d'essai inconnu : {mode}")


# ===================================================================== serveur

class Application:
    def __init__(self, essais, donnees, bibliotheque="bibliotheque"):
        from .bibliotheque import Bibliotheque
        self.essais = os.path.abspath(essais)
        self.donnees = os.path.abspath(donnees)
        self.biblio = Bibliotheque(bibliotheque)
        os.makedirs(self.essais, exist_ok=True)
        self.mesures = Mesures()
        self.taches = {}
        self.verrou_apercu = threading.Lock()

    def dossier(self, nom):
        if not nom or not NOM_OK.match(nom):
            raise ValueError("essai inconnu")
        d = os.path.join(self.essais, nom)
        if not os.path.isdir(d):
            raise ValueError(f"essai inconnu : {nom}")
        return d

    def infos(self):
        import torch
        rep = os.path.join(self.donnees, "exercices")
        cartes = sorted(f[:-len(".json.gz")] for f in os.listdir(rep) if f.endswith(".json.gz")) if os.path.isdir(rep) else []
        return {
            "cuda": torch.cuda.is_available(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "visions": [{"nom": k, "description": DESCRIPTION_VISIONS.get(k, k)} for k in sim.VISIONS],
            "cartes": cartes, "donnees": self.donnees, "essais": self.essais,
            "defauts": {"genetique": asdict(genetique.Config()), "imitation": asdict(imitation.ConfigImitation())},
        }

    def liste(self):
        out = []
        for nom in sorted(os.listdir(self.essais)):
            d = os.path.join(self.essais, nom)
            if os.path.exists(os.path.join(d, "essai.json")):
                try:
                    out.append(resume_essai(d, self.mesures))
                except (OSError, ValueError):
                    pass
        connus = {e["nom"] for e in out}
        taches = {}
        for t in self.taches.values():
            et = t.etat()
            taches[et["dossier"]] = et
            if t.nom not in connus and not t.fini:     # hybride : l'affinage n'a pas encore commencé
                out.append({"nom": t.nom, "mode": "hybride", "en_attente": True, "config": {}})
        for e in out:
            e["tache"] = taches.get(e["nom"])
            if e["nom"] in self.taches and e["tache"] is None:
                e["tache"] = self.taches[e["nom"]].etat()
            e["en_cours"] = bool(e.get("tache") and e["tache"]["en_cours"])
        return out

    def lancer(self, p):
        etapes = construire_etapes(p, self.essais, self.donnees, self.biblio)
        return self._demarrer(p["nom"].strip(), etapes)

    def _demarrer(self, nom, etapes):
        for t in self.taches.values():
            if not t.fini and any(os.path.normcase(d) == os.path.normcase(e[0]) for d, _ in t.etapes for e in etapes):
                raise ValueError(f"L'essai {t.nom} utilise déjà ce dossier : arrêtez-le d'abord.")
        self.taches[nom] = Tache(nom, etapes, self.essais)
        return {"ok": True, "etapes": [" ".join(a) for _, a in etapes]}

    def reprendre(self, p):
        nom = p.get("essai")
        return self._demarrer(nom, etapes_reprise(self.dossier(nom), p, self.donnees))

    # --------------------------------------------------------------- bibliothèque de modèles
    def bibliotheque(self):
        return self.biblio.lister()

    def sauver_modele(self, p):
        return self.biblio.sauver_depuis_essai(self.dossier(p.get("essai")), p.get("modele", "meilleur"),
                                               str(p.get("nom", "")).strip())

    def fichier_modele(self, q):
        """Chemin et nom de téléchargement d'un modèle (d'un essai ou de la bibliothèque)."""
        from . import evaluer
        if q.get("biblio"):
            chemin = self.biblio.chemin(q["biblio"])
            if not os.path.exists(chemin):
                raise ValueError("modèle inconnu")
            return chemin, q["biblio"] + ".pt"
        nom, modele = q.get("essai"), q.get("modele", "meilleur")
        d = self.dossier(nom)
        chemin = evaluer.chemin_modele(d) if modele == "meilleur" else evaluer.modele_actuel(d) if modele == "actuel" else None
        if not chemin or not os.path.exists(chemin):
            raise ValueError("Cet essai n'a pas ce modèle.")
        return chemin, f"{nom}_{'meilleur' if modele == 'meilleur' else 'dernier'}.pt"

    def arreter(self, p):
        nom = p.get("essai")
        tache = self.taches.get(nom) or next((t for t in self.taches.values()
                                              if any(os.path.basename(d) == nom for d, _ in t.etapes)), None)
        if tache:
            tache.arreter(bool(p.get("forcer")))
        else:   # essai lancé en ligne de commande : on dépose simplement le fichier ARRETER
            open(os.path.join(self.dossier(nom), "ARRETER"), "w").close()
        return {"ok": True}

    def apercu(self, nom, modele="auto", carte=None, biblio=None):
        from . import evaluer
        if carte and carte not in self.infos_cartes():
            raise ValueError("carte inconnue")
        if biblio:
            with self.verrou_apercu:
                return self.biblio.apercu(biblio, self.donnees, carte or None)
        if modele not in ("auto", "meilleur", "actuel"):
            raise ValueError("modèle inconnu")
        with self.verrou_apercu:
            r = evaluer.comparer_essai(self.dossier(nom), self.donnees, modele=modele, carte=carte or None)
        if r is None:
            raise ValueError("Cet essai n'a pas encore de modèle enregistré : attendez la fin de la 1re génération "
                             "ou du 1er lot.")
        return r

    # --------------------------------------------------------------- inspection d'un modèle
    def inspecter(self, q):
        """Architecture et poids d'un modèle (essai ou bibliothèque), calculés sur le processeur."""
        from . import inspection
        chemin, nom = self.fichier_modele(q)
        with self.verrou_apercu:
            r = inspection.resume(chemin)
        r["fichier"] = nom
        return r

    def inspecter_pas(self, q):
        """Ce que le modèle voit et calcule au pas demandé d'une piste de la carte choisie."""
        from . import inspection
        if not hasattr(self, "_inspection"):
            self._inspection = inspection.Pas(self.donnees)
        carte = q.get("carte") or "EDV2"
        if carte not in self.infos_cartes():
            raise ValueError("carte inconnue")
        chemin, _ = self.fichier_modele(q)
        with self.verrou_apercu:
            return self._inspection.calculer(chemin, carte, int(q.get("exo", 0)), int(q.get("pas", 0)))

    def infos_cartes(self):
        rep = os.path.join(self.donnees, "exercices")
        return sorted(f[:-len(".json.gz")] for f in os.listdir(rep) if f.endswith(".json.gz")) if os.path.isdir(rep) else []

    def modeles(self):
        """Essais qui ont au moins un modèle à afficher, avec leur carte d'évaluation."""
        from . import evaluer
        out = []
        for e in self.liste():
            if e.get("en_attente"):
                continue
            d = os.path.join(self.essais, e["nom"])
            m = evaluer.modeles_essai(d)
            if m["meilleur"] or m["actuel"]:
                out.append({"nom": e["nom"], "mode": e["mode"], "vision": e["config"].get("vision"),
                            "meilleure": e["meilleure"], "iteration": e["iteration"], "en_cours": e["en_cours"],
                            "carte_evaluation": evaluer.carte_evaluation_essai(d), "modeles": m, "debut": e.get("debut"),
                            "ancien_format": e.get("ancien_format", False)})
        return out


def handler(app):
    page = os.path.join(ICI, "interface.html")

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _json(self, obj, code=200):
            data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def _essayer(self, f):
            try:
                self._json(f())
            except ValueError as e:
                self._json({"erreur": str(e)}, 400)
            except Exception as e:  # noqa: BLE001
                self._json({"erreur": f"{type(e).__name__} : {e}"}, 500)

        def do_GET(self):
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            if u.path in ("/", "/index.html"):
                with open(page, "rb") as f:
                    data = f.read()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            elif u.path == "/api/infos":
                self._essayer(app.infos)
            elif u.path == "/api/essais":
                self._essayer(app.liste)
            elif u.path == "/api/mesures":
                def f():
                    lignes = app.mesures.lire(os.path.join(app.dossier(q.get("essai")), "mesures.jsonl"))
                    return {"total": len(lignes), "mesures": lignes[int(q.get("depuis", 0)):]}
                self._essayer(f)
            elif u.path == "/api/journal":
                def f():
                    d = app.dossier(q.get("essai"))
                    return {"journal": _queue(os.path.join(d, "journal.txt"), 40),
                            "console": _queue(os.path.join(d, "console.txt"), 25)}
                self._essayer(f)
            elif u.path == "/api/apercu":
                self._essayer(lambda: app.apercu(q.get("essai"), q.get("modele", "auto"), q.get("carte"), q.get("biblio")))
            elif u.path == "/api/modeles":
                self._essayer(app.modeles)
            elif u.path == "/api/inspecter":
                self._essayer(lambda: app.inspecter(q))
            elif u.path == "/api/inspecter_pas":
                self._essayer(lambda: app.inspecter_pas(q))
            elif u.path == "/api/bibliotheque":
                self._essayer(app.bibliotheque)
            elif u.path == "/api/telecharger":
                try:
                    chemin, nom = app.fichier_modele(q)
                except ValueError as e:
                    return self._json({"erreur": str(e)}, 400)
                with open(chemin, "rb") as f:
                    data = f.read()
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Disposition", f'attachment; filename="{nom}"')
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            else:
                self.send_error(404)

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            u = urlparse(self.path)
            if u.path == "/api/importer":       # fichier .pt brut dans le corps de la requête
                q = {k: v[0] for k, v in parse_qs(u.query).items()}
                if n > 200 * 1024 * 1024:
                    return self._json({"erreur": "Fichier trop gros pour un modèle."}, 400)
                octets = self.rfile.read(n)
                return self._essayer(lambda: app.biblio.importer(octets, str(q.get("nom", "")).strip()))
            try:
                p = json.loads(self.rfile.read(n) or b"{}")
            except ValueError:
                return self._json({"erreur": "requête invalide"}, 400)
            u = urlparse(self.path).path
            if u == "/api/lancer":
                self._essayer(lambda: app.lancer(p))
            elif u == "/api/arreter":
                self._essayer(lambda: app.arreter(p))
            elif u == "/api/reprendre":
                self._essayer(lambda: app.reprendre(p))
            elif u == "/api/sauver_modele":
                self._essayer(lambda: app.sauver_modele(p))
            else:
                self.send_error(404)

    return H


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--essais", default="essais", help="dossier des essais (défaut : essais)")
    ap.add_argument("--donnees", default="donnees", help="dossier des données extraites (défaut : donnees)")
    ap.add_argument("--bibliotheque", default="bibliotheque", help="dossier des modèles mis de côté (défaut : bibliotheque)")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--sans-navigateur", action="store_true", help="ne pas ouvrir le navigateur")
    args = ap.parse_args(argv)
    app = Application(args.essais, args.donnees, args.bibliotheque)
    serveur = ThreadingHTTPServer(("127.0.0.1", args.port), handler(app))
    url = f"http://127.0.0.1:{args.port}"
    print(f"Interface ouverte sur {url}")
    print("Ctrl+C pour fermer. Un essai déjà lancé continue, mais gardez l'interface ouverte pendant "
          "un essai hybride : c'est elle qui enchaîne l'imitation puis l'affinage.")
    if not args.sans_navigateur:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        serveur.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
