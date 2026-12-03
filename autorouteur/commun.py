"""Petits outils communs aux commandes (heure de fin, journal)."""
import datetime as dt
import json
import os
import time


def fin_epoch(duree_min=None, jusqua=None):
    """Heure de fin (secondes depuis 1970) : durée en minutes, ou heure du type « 06:00 »."""
    if jusqua:
        h, m = map(int, jusqua.split(":"))
        now = dt.datetime.now()
        fin = now.replace(hour=h, minute=m, second=0, microsecond=0)
        if fin <= now:
            fin += dt.timedelta(days=1)
        return fin.timestamp()
    return time.time() + (duree_min or 10) * 60


class Journal:
    """Écrit chaque ligne à l'écran et dans <dossier>/journal.txt ; les mesures (dict) vont
    aussi dans <dossier>/mesures.jsonl, lu par l'interface web."""

    def __init__(self, dossier):
        os.makedirs(dossier, exist_ok=True)
        self.txt = open(os.path.join(dossier, "journal.txt"), "a", encoding="utf-8")
        self.jsonl = open(os.path.join(dossier, "mesures.jsonl"), "a", encoding="utf-8")

    def __call__(self, msg):
        if isinstance(msg, dict):
            msg = dict(msg, heure=time.time())
            self.jsonl.write(json.dumps(msg, ensure_ascii=False) + "\n")
            self.jsonl.flush()
            msg = json.dumps(msg, ensure_ascii=False)
        line = f"{dt.datetime.now():%Y-%m-%d %H:%M:%S} {msg}"
        print(line, flush=True)
        self.txt.write(line + "\n")
        self.txt.flush()


def format_essai(dossier):
    """Format des actions d'un essai (voir simulateur.FORMAT_ACTIONS) : 1 pour les essais créés
    avant les longueurs de segment variables, None si l'essai n'existe pas encore."""
    p = os.path.join(dossier, "essai.json")
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f).get("format_actions", 1)


def ecrire_config(dossier, mode, cfg_dict):
    from .simulateur import FORMAT_ACTIONS, ANCIEN_FORMAT
    fmt = format_essai(dossier)
    if fmt is not None and fmt != FORMAT_ACTIONS:
        # Un ancien essai ne peut pas être repris : on le laisse intact
        raise SystemExit(f"Impossible de reprendre cet essai : {ANCIEN_FORMAT}")
    with open(os.path.join(dossier, "essai.json"), "w", encoding="utf-8") as f:
        json.dump({"mode": mode, "config": cfg_dict, "debut": time.time(), "format_actions": FORMAT_ACTIONS},
                  f, indent=1, ensure_ascii=False)
