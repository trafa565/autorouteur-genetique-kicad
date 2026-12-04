@echo off
rem Lance l'interface de l'autorouteur (double-clic). Fonctionne depuis n'importe ou :
rem le script se place d'abord dans le dossier du projet, puis utilise le Python du projet (.venv).
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Environnement .venv introuvable dans %~dp0
  echo Voir le README, section Installation.
  pause
  exit /b 1
)
echo Interface de l'autorouteur : http://127.0.0.1:8765  (fermer cette fenetre arrete l'interface)
".venv\Scripts\python.exe" -m autorouteur.interface %*
if errorlevel 1 pause
