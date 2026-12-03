"""Bouton « Autorouteur IA » de KiCad : ouvre la fenêtre de l'autorouteur.

Le réseau de neurones a besoin de PyTorch, déjà installé dans l'environnement du projet
(dossier .venv). Ce petit script lance donc la fenêtre avec le Python du projet, en lui
transmettant l'accès à l'API de KiCad (variables KICAD_API_SOCKET et KICAD_API_TOKEN).
Le dossier du projet est lu dans config.json (écrit par installer_plugin.ps1).
"""
import json
import os
import subprocess
import sys

ICI = os.path.dirname(os.path.abspath(__file__))


def main():
    with open(os.path.join(ICI, "config.json"), encoding="utf-8") as f:
        projet = json.load(f)["projet"]
    py = os.path.join(projet, ".venv", "Scripts", "pythonw.exe")
    if not os.path.exists(py):
        py = os.path.join(projet, ".venv", "Scripts", "python.exe")
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "DETACHED_PROCESS", 0)
    with open(os.path.join(projet, "kicad_ia.log"), "a", encoding="utf-8") as log:
        subprocess.Popen([py, "-m", "autorouteur.kicad_ia"], cwd=projet, env=dict(os.environ),
                         stdout=log, stderr=log, creationflags=flags, close_fds=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
