# Installe le bouton « Autorouteur IA » dans KiCad 10 (à lancer depuis le dossier du projet) :
#   powershell -ExecutionPolicy Bypass -File kicad_plugin\installer_plugin.ps1
$projet = Split-Path -Parent $PSScriptRoot
$source = Join-Path $PSScriptRoot "fr.autorouteur.ia"
$dest = Join-Path ([Environment]::GetFolderPath("MyDocuments")) "KiCad\10.0\plugins\fr.autorouteur.ia"
New-Item -ItemType Directory -Force $dest | Out-Null
Copy-Item -Recurse -Force (Join-Path $source "*") $dest
# Dossier du projet, pour que le bouton trouve le réseau et son Python
$config = @{ projet = $projet } | ConvertTo-Json
[IO.File]::WriteAllText((Join-Path $dest "config.json"), $config, (New-Object Text.UTF8Encoding $false))
# L'API de KiCad pour le Python du projet
& (Join-Path $projet ".venv\Scripts\python.exe") -m pip install --quiet "kicad-python==0.6.0"
Write-Host "Plugin installe dans $dest"
Write-Host "Relancez l'editeur de PCB de KiCad : le bouton Autorouteur IA apparait dans la barre d'outils."
