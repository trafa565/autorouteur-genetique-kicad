"""Fenêtre « Autorouteur IA » pour KiCad 10 : propose la piste à router, en couleur.

Lancée par le plugin KiCad (dossier kicad_plugin), elle se connecte à l'éditeur de PCB ouvert
par l'API de KiCad (kicad-python). Utilisation :
1. tracez une piste (chaque morceau posé déclenche une proposition), ou sélectionnez une
   pastille ou le dernier morceau d'une piste ;
2. l'IA propose la suite de la piste jusqu'à la pastille la plus proche de la même
   équipotentielle qui n'y est pas encore reliée. La proposition est dessinée sur un calque de
   dessin bien visible (Eco2.User par défaut, au choix), à l'épaisseur de la piste ;
3. la touche choisie (Espace par défaut) ou « Accepter » la transforme en vraies pistes et vias,
   « Effacer » la retire. Chaque déclenchement automatique peut être décoché.

Peut aussi se lancer à la main, KiCad ouvert avec l'API activée :
    .venv\\Scripts\\python -m autorouteur.kicad_ia
"""
import glob
import json
import math
import os
import queue
import socket
import sys
import threading
import time
import traceback
import tkinter as tk
from tkinter import filedialog, ttk

ICI = os.path.dirname(os.path.abspath(__file__))
PROJET = os.path.dirname(ICI)
PORT_UNIQUE = 8766          # une seule fenêtre : un 2e lancement la ramène simplement devant
NM = 1e6                    # nanomètres par mm (unité de l'API KiCad)
JOURNAL = os.path.join(PROJET, "kicad_ia.log")
RAMENER = threading.Event()  # un 2e lancement demande de ramener la fenêtre devant


def log(*a):
    with open(JOURNAL, "a", encoding="utf-8") as f:
        f.write(time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a) + "\n")


def modeles_disponibles():
    """Meilleurs modèles des essais et modèles de la bibliothèque : [(libellé, chemin)],
    du mieux noté au moins bien noté. Les modèles d'un ancien format sont écartés."""
    import torch
    from . import reseau
    out = []
    for p in glob.glob(os.path.join(PROJET, "essais", "*", "meilleur_modele.pt")) + \
            glob.glob(os.path.join(PROJET, "bibliotheque", "*.pt")):
        try:
            d = torch.load(p, map_location="cpu", weights_only=True)
        except Exception:  # noqa: BLE001
            continue
        if reseau.incompatibilite(d):
            continue
        nom = os.path.basename(os.path.dirname(p)) if p.endswith("meilleur_modele.pt") else "bibliothèque : " + os.path.basename(p)[:-3]
        note = d.get("validation")
        out.append((note if note is not None else -1, f"{nom} (note {note:.1f})" if note is not None else nom, p))
    out.sort(key=lambda t: -t[0])
    return [(l, p) for _, l, p in out]


class Pont:
    """Tout ce qui parle à KiCad (API kicad-python)."""

    def __init__(self):
        from kipy import KiCad
        self.kicad = KiCad(client_name="autorouteur-ia")
        self.board = self.kicad.get_board()
        self.fantomes = []        # éléments dessinés de la proposition en cours
        # Tous les dessins de proposition déjà créés : un Ctrl+Z dans KiCad peut en faire
        # réapparaître un (même identifiant) ; on les retire alors (voir nettoyer)
        self.tous_fantomes = set(lire_fantomes())
        self._dessines = 0          # points déjà dessinés en direct
        self._couche = None

    def texte(self):
        return self.board.get_as_string()

    def nom_fichier(self):
        try:
            return self.board.document.board_filename
        except Exception:  # noqa: BLE001
            return "carte"

    def isolement_bord(self):
        from . import pcb
        try:
            dossier = self.board.get_project().path
            nom = os.path.splitext(os.path.basename(self.nom_fichier()))[0]
            return pcb._edge_clearance_from_project(os.path.join(dossier, nom + ".kicad_pro"))
        except Exception:  # noqa: BLE001
            return None

    def classe(self, net):
        """Règles de la classe d'équipotentielle : largeur, isolement, via (mm)."""
        try:
            nc = list(self.board.get_netclass_for_nets(net).values())[0]
            f = lambda v: None if v is None else v / NM
            return {"largeur": f(nc.track_width), "isolement": f(nc.clearance),
                    "via": f(nc.via_diameter), "percage": f(nc.via_drill)}
        except Exception:  # noqa: BLE001
            return {}

    def selection(self):
        from kipy.board_types import Pad, Track, Via
        return [it for it in self.board.get_selection() if isinstance(it, (Pad, Track, Via))]

    def couche_active(self):
        from kipy.util.board_layer import canonical_name
        return canonical_name(self.board.get_active_layer())

    # ------------------------------------------------------------------ dessin
    def effacer(self):
        if self.fantomes:
            try:
                self.board.remove_items(self.fantomes)
            except Exception as e:  # noqa: BLE001 : déjà supprimés à la main
                log("effacer :", e)
        self.fantomes = []
        self._dessines = 0

    def pistes(self):
        """{identifiant: piste} des pistes droites de la carte (les arcs ne servent pas de départ)."""
        from kipy.board_types import Track
        return {it.id.value: it for it in self.board.get_tracks() if isinstance(it, Track)}

    def nettoyer(self):
        """Retire les anciens dessins de proposition revenus sur la carte (annulation dans KiCad)."""
        if not self.tous_fantomes:
            return
        actuels = {it.id.value for it in self.fantomes}
        revenus = [s for s in self.board.get_shapes() if s.id.value in self.tous_fantomes and s.id.value not in actuels]
        if revenus:
            self.board.remove_items(revenus)

    def _calque_visible(self, calque):
        from kipy.util.board_layer import layer_from_canonical_name
        couche = layer_from_canonical_name(calque)
        try:
            visibles = list(self.board.get_visible_layers())
            if couche not in visibles:
                self.board.set_visible_layers(visibles + [couche])
        except Exception as e:  # noqa: BLE001
            log("calque visible :", e)
        return couche

    def _ajouter(self, items):
        if items:
            crees = list(self.board.create_items(items))
            self.fantomes += crees
            self.tous_fantomes.update(it.id.value for it in crees)
            ecrire_fantomes(self.tous_fantomes)

    def prolonger(self, points, largeur, via_mm, calque="Eco2.User"):
        """Affichage en direct : ne dessine que les morceaux nouveaux depuis le dernier appel."""
        if self._dessines == 0:
            self.effacer()
            self._couche = self._calque_visible(calque)
        debut = max(0, self._dessines - 1)
        self._ajouter(self._formes(points[debut:], largeur, via_mm, self._couche))
        self._dessines = len(points)

    def dessiner(self, chemin, largeur, via_mm, calque="Eco2.User"):
        """Proposition sur un calque de dessin (couleur selon le thème) : segments à l'épaisseur
        de la piste, cercles aux vias. Le calque est rendu visible s'il ne l'était pas."""
        couche = self._calque_visible(calque)
        self.effacer()
        self._ajouter(self._formes(chemin, largeur, via_mm, couche))

    def _formes(self, chemin, largeur, via_mm, couche):
        from kipy.board_types import BoardCircle, BoardSegment
        from kipy.geometry import Vector2
        items = []
        for a, b in zip(chemin, chemin[1:]):
            if a[2] != b[2]:
                c = BoardCircle()
                c.layer = couche
                c.center = Vector2.from_xy(round(b[0] * NM), round(b[1] * NM))
                c.radius_point = Vector2.from_xy(round((b[0] + via_mm / 2) * NM), round(b[1] * NM))
                c.attributes.stroke.width = round(0.1 * NM)
                items.append(c)
                continue
            if abs(a[0] - b[0]) < 1e-6 and abs(a[1] - b[1]) < 1e-6:
                continue
            s = BoardSegment()
            s.layer = couche
            s.start = Vector2.from_xy(round(a[0] * NM), round(a[1] * NM))
            s.end = Vector2.from_xy(round(b[0] * NM), round(b[1] * NM))
            s.attributes.stroke.width = round(largeur * NM)
            items.append(s)
        return items

    def accepter(self, chemin, largeur, net_nom, via_mm, percage_mm):
        """Remplace la proposition grise par de vraies pistes et vias (une seule annulation)."""
        from kipy.board_types import Net, Track, Via
        from kipy.geometry import Vector2
        from kipy.util.board_layer import layer_from_canonical_name
        net = Net()
        net.name = net_nom
        items = []
        for a, b in zip(chemin, chemin[1:]):
            if a[2] != b[2]:
                v = Via()
                v.position = Vector2.from_xy(round(b[0] * NM), round(b[1] * NM))
                v.net = net
                v.diameter = round(via_mm * NM)
                v.drill_diameter = round(percage_mm * NM)
                items.append(v)
                continue
            if abs(a[0] - b[0]) < 1e-6 and abs(a[1] - b[1]) < 1e-6:
                continue
            t = Track()
            t.start = Vector2.from_xy(round(a[0] * NM), round(a[1] * NM))
            t.end = Vector2.from_xy(round(b[0] * NM), round(b[1] * NM))
            t.width = round(largeur * NM)
            t.layer = layer_from_canonical_name(a[2])
            t.net = net
            items.append(t)
        # Le dessin est retiré à part : un Ctrl+Z n'annule ainsi que les pistes ajoutées
        self.effacer()
        commit = self.board.begin_commit()
        try:
            crees = self.board.create_items(items)
        except Exception:
            self.board.drop_commit(commit)
            raise
        self.board.push_commit(commit, "Piste proposée par l'IA")
        return [it.id.value for it in crees]


# Calques de dessin proposés pour la proposition (la couleur dépend du thème de KiCad)
CALQUES = [("Jaune (Eco2.User)", "Eco2.User"), ("Vert (Eco1.User)", "Eco1.User"), ("Bleu (Cmts.User)", "Cmts.User"),
           ("Gris (Dwgs.User)", "Dwgs.User"), ("User.1", "User.1"), ("User.2", "User.2")]
# Touches possibles pour accepter (codes de touche Windows)
TOUCHES = [("Espace", 0x20), ("Tab", 0x09), ("²", 0xDE), ("Inser", 0x2D), ("F9", 0x78), ("F10", 0x79),
           ("F11", 0x7A), ("F12", 0x7B), ("aucune", 0)]
REGLAGES = os.path.join(PROJET, "kicad_ia.json")
FANTOMES = os.path.join(PROJET, "kicad_ia_dessins.json")


def lire_fantomes():
    try:
        with open(FANTOMES, encoding="utf-8") as f:
            return json.load(f)[-2000:]
    except (OSError, ValueError):
        return []


def ecrire_fantomes(ids):
    try:
        with open(FANTOMES, "w", encoding="utf-8") as f:
            json.dump(sorted(ids)[-2000:], f)
    except OSError as e:
        log("dessins :", e)


def lire_reglages():
    d = {"calque": "Eco2.User", "touche": "Espace", "auto_selection": True, "auto_trace": True, "gpu": False, "essais": 8, "retour": True}
    try:
        with open(REGLAGES, encoding="utf-8") as f:
            d.update(json.load(f))
    except (OSError, ValueError):
        pass
    return d


class ToucheGlobale:
    """Surveille une touche dans tout Windows (crochet clavier), pour accepter la proposition
    alors que c'est la fenêtre de KiCad qui a le clavier. La touche n'est « prise » (KiCad ne la
    reçoit pas) que si une proposition attend et que KiCad ou cette fenêtre est au premier plan ;
    sinon elle passe normalement."""

    def __init__(self, quand_appuyee, doit_prendre):
        self.vk = 0
        self.quand_appuyee = quand_appuyee
        self.doit_prendre = doit_prendre
        if sys.platform == "win32":
            threading.Thread(target=self._boucle, daemon=True).start()

    def _boucle(self):
        import ctypes
        from ctypes import wintypes
        u32, k32 = ctypes.WinDLL("user32", use_last_error=True), ctypes.WinDLL("kernel32")

        class KBD(ctypes.Structure):
            _fields_ = [("vkCode", wintypes.DWORD), ("scanCode", wintypes.DWORD), ("flags", wintypes.DWORD),
                        ("time", wintypes.DWORD), ("dwExtraInfo", ctypes.c_size_t)]
        LRESULT = ctypes.c_ssize_t
        PROC = ctypes.WINFUNCTYPE(LRESULT, ctypes.c_int, wintypes.WPARAM, wintypes.LPARAM)
        u32.SetWindowsHookExW.argtypes = (ctypes.c_int, PROC, wintypes.HINSTANCE, wintypes.DWORD)
        u32.SetWindowsHookExW.restype = wintypes.HHOOK
        u32.CallNextHookEx.argtypes = (wintypes.HHOOK, ctypes.c_int, wintypes.WPARAM, wintypes.LPARAM)
        u32.CallNextHookEx.restype = LRESULT
        u32.GetForegroundWindow.restype = wintypes.HWND
        u32.GetWindowTextW.argtypes = (wintypes.HWND, wintypes.LPWSTR, ctypes.c_int)
        k32.GetModuleHandleW.restype = wintypes.HMODULE

        def titre_premier_plan():
            buf = ctypes.create_unicode_buffer(300)
            u32.GetWindowTextW(u32.GetForegroundWindow(), buf, 300)
            return buf.value

        def proc(code, wparam, lparam):
            try:
                if code == 0 and wparam in (0x100, 0x104) and self.vk:      # WM_KEYDOWN, WM_SYSKEYDOWN
                    k = ctypes.cast(lparam, ctypes.POINTER(KBD)).contents
                    if k.vkCode == self.vk:
                        t = titre_premier_plan()
                        if any(m in t for m in ("Éditeur de PCB", "PCB Editor", "Autorouteur IA")) and self.doit_prendre():
                            self.quand_appuyee()
                            return 1
            except Exception as e:  # noqa: BLE001
                log("touche :", e)
            return u32.CallNextHookEx(None, code, wparam, lparam)
        self._proc = PROC(proc)          # gardé : sinon Python le libère
        if not u32.SetWindowsHookExW(13, self._proc, k32.GetModuleHandleW(None), 0):   # WH_KEYBOARD_LL
            log("crochet clavier impossible :", ctypes.get_last_error())
            return
        msg = wintypes.MSG()
        while u32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
            u32.TranslateMessage(ctypes.byref(msg))
            u32.DispatchMessageW(ctypes.byref(msg))


class Fenetre:
    def __init__(self, racine):
        self.r = racine
        racine.title("Autorouteur IA")
        racine.attributes("-topmost", True)
        racine.resizable(False, False)
        self.pont = None
        self.proposeur = None
        self.taches = queue.Queue()
        self.occupe = False
        self.derniere_sel = None
        self.resultat = None
        self.pistes_connues = None       # identifiants des pistes déjà vues (détection du tracé)
        self.retours = queue.Queue()     # résultats des fils de calcul, traités par la fenêtre
        self.touche_appuyee = threading.Event()
        self.tours = 0
        self.kicad_occupe = False
        R = lire_reglages()

        f = ttk.Frame(racine, padding=8)
        f.grid()
        ttk.Label(f, text="Modèle").grid(row=0, column=0, sticky="w")
        self.modeles = modeles_disponibles()
        self.v_modele = tk.StringVar(value=self.modeles[0][0] if self.modeles else "")
        self.c_modele = ttk.Combobox(f, textvariable=self.v_modele, values=[m[0] for m in self.modeles], width=44, state="readonly")
        self.c_modele.grid(row=0, column=1, columnspan=2, sticky="we")
        self.c_modele.bind("<<ComboboxSelected>>", lambda e: self.charger_modele())
        ttk.Button(f, text="Fichier...", command=self.parcourir).grid(row=0, column=3, padx=(4, 0))

        ttk.Label(f, text="Couleur").grid(row=1, column=0, sticky="w", pady=(4, 0))
        self.v_calque = tk.StringVar(value=next((l for l, c in CALQUES if c == R["calque"]), CALQUES[0][0]))
        c = ttk.Combobox(f, textvariable=self.v_calque, values=[l for l, _ in CALQUES], width=20, state="readonly")
        c.grid(row=1, column=1, sticky="w", pady=(4, 0))
        c.bind("<<ComboboxSelected>>", lambda e: self.sauver_reglages())
        ttk.Label(f, text="Accepter avec").grid(row=1, column=2, sticky="e", pady=(4, 0))
        self.v_touche = tk.StringVar(value=R["touche"] if R["touche"] in [t for t, _ in TOUCHES] else "Espace")
        c = ttk.Combobox(f, textvariable=self.v_touche, values=[t for t, _ in TOUCHES], width=8, state="readonly")
        c.grid(row=1, column=3, sticky="w", pady=(4, 0))
        c.bind("<<ComboboxSelected>>", lambda e: self.sauver_reglages())

        self.v_trace = tk.BooleanVar(value=R["auto_trace"])
        ttk.Checkbutton(f, text="Proposer pendant que je trace une piste (à chaque nouveau morceau)",
                        variable=self.v_trace, command=self.sauver_reglages).grid(row=2, column=0, columnspan=4, sticky="w", pady=(4, 0))
        self.v_auto = tk.BooleanVar(value=R["auto_selection"])
        ttk.Checkbutton(f, text="Proposer à chaque sélection (pastille ou bout de piste)", variable=self.v_auto,
                        command=self.sauver_reglages).grid(row=3, column=0, columnspan=4, sticky="w")
        self.v_direct = tk.BooleanVar(value=R.get("direct", True))
        ttk.Checkbutton(f, text="Dessiner la proposition en direct, pendant qu'elle se construit", variable=self.v_direct,
                        command=self.sauver_reglages).grid(row=5, column=0, columnspan=4, sticky="w")
        self.v_gpu = tk.BooleanVar(value=R["gpu"])
        ttk.Checkbutton(f, text="Carte graphique (plus lente pour une seule piste : à laisser décochée)", variable=self.v_gpu,
                        command=lambda: (self.sauver_reglages(), self.charger_modele())).grid(row=4, column=0, columnspan=4, sticky="w")
        self.v_retour = tk.BooleanVar(value=R.get("retour", True))
        ttk.Checkbutton(f, text="Sortir des impasses (revenir en arrière quand la piste est bloquée)", variable=self.v_retour,
                        command=self.sauver_reglages).grid(row=8, column=0, columnspan=4, sticky="w")
        ttk.Label(f, text="Essais par piste").grid(row=7, column=0, sticky="w")
        self.v_essais = tk.StringVar(value=str(R.get("essais", 8)))
        c = ttk.Combobox(f, textvariable=self.v_essais, values=["1", "4", "8", "16"], width=4, state="readonly")
        c.grid(row=7, column=1, sticky="w")
        c.bind("<<ComboboxSelected>>", lambda e: self.sauver_reglages())
        ttk.Label(f, text="(plus d'essais : meilleur tracé mais plus lent ; 1 : le plus rapide)").grid(row=7, column=2, columnspan=2, sticky="w")
        b = ttk.Frame(f)
        b.grid(row=6, column=0, columnspan=4, pady=6, sticky="we")
        ttk.Button(b, text="Proposer", command=self.proposer).pack(side="left")
        ttk.Button(b, text="Accepter", command=self.accepter).pack(side="left", padx=4)
        ttk.Button(b, text="Effacer", command=self.effacer).pack(side="left")
        self.v_etat = tk.StringVar(value="")
        ttk.Label(f, textvariable=self.v_etat, wraplength=440, justify="left").grid(row=8, column=0, columnspan=4, sticky="w")
        racine.protocol("WM_DELETE_WINDOW", self.fermer)

        # La touche n'accepte qu'une proposition complète (arrivée sur la pastille)
        self.touche = ToucheGlobale(self.touche_appuyee.set,
                                    lambda: bool(self.resultat and self.resultat["arrive"]) and not self.occupe)
        self.appliquer_touche()
        threading.Thread(target=self._travail, daemon=True).start()
        self.connecter()
        if self.modeles:
            self.charger_modele()
        else:
            self.etat("Aucun modèle compatible pour l'instant : il en apparaît un à la 1re évaluation d'un essai.")
        self.r.after(400, self.surveiller)
        self.r.after(50, self.depiler)

    def depiler(self):
        """Toutes les 50 ms, dans le fil de la fenêtre : résultats des calculs et appui sur la touche
        (Tkinter ne doit être touché que depuis ce fil)."""
        try:
            while True:
                fin, r = self.retours.get_nowait()
                fin(r)
        except queue.Empty:
            pass
        if self.touche_appuyee.is_set():
            self.touche_appuyee.clear()
            self.accepter()
        if RAMENER.is_set():
            RAMENER.clear()
            self.r.deiconify(); self.r.lift(); self.r.focus_force()
        self.r.after(50, self.depiler)

    def calque(self):
        return next((c for l, c in CALQUES if l == self.v_calque.get()), "Eco2.User")

    def appliquer_touche(self):
        self.touche.vk = dict(TOUCHES).get(self.v_touche.get(), 0)

    def sauver_reglages(self):
        self.appliquer_touche()
        d = {"calque": self.calque(), "touche": self.v_touche.get(), "auto_selection": self.v_auto.get(),
             "auto_trace": self.v_trace.get(), "gpu": self.v_gpu.get(), "direct": self.v_direct.get(),
             "essais": int(self.v_essais.get() or 1), "retour": self.v_retour.get()}
        try:
            with open(REGLAGES, "w", encoding="utf-8") as f:
                json.dump(d, f, ensure_ascii=False, indent=1)
        except OSError as e:
            log("réglages :", e)

    # ------------------------------------------------------------------ outils
    def etat(self, texte):
        self.v_etat.set(texte)

    def chemin_modele(self):
        for l, p in self.modeles:
            if l == self.v_modele.get():
                return p
        return self.v_modele.get() if os.path.exists(self.v_modele.get()) else None

    def parcourir(self):
        p = filedialog.askopenfilename(title="Modèle .pt", filetypes=[("Modèle", "*.pt")], initialdir=os.path.join(PROJET, "essais"))
        if p:
            self.modeles.append((p, p))
            self.c_modele["values"] = [m[0] for m in self.modeles]
            self.v_modele.set(p)
            self.charger_modele()

    def connecter(self):
        try:
            self.pont = Pont()
            self.etat(f"Connecté à KiCad : {self.pont.nom_fichier()}")
        except Exception as e:  # noqa: BLE001
            self.pont = None
            self.etat("Impossible de joindre KiCad. Ouvrez l'éditeur de PCB, et vérifiez que l'API est activée "
                      f"(Préférences > Plugins). Détail : {e}")

    def _travail(self):
        """Fil de calcul : les propositions ne bloquent pas la fenêtre."""
        while True:
            f, fin = self.taches.get()
            try:
                r = f()
            except Exception as e:  # noqa: BLE001
                log(traceback.format_exc())
                r = e
            self.retours.put((fin, r))

    def lancer(self, f, fin):
        self.occupe = True

        def fin2(r):
            self.occupe = False
            fin(r)
        self.taches.put((f, fin2))

    # ------------------------------------------------------------------ actions
    def charger_modele(self):
        p = self.chemin_modele()
        if not p:
            return
        dev = "cuda" if self.v_gpu.get() else "cpu"
        self.etat("Chargement du modèle...")

        def f():
            from .proposition import Proposeur
            return Proposeur(p, dev)

        def fin(r):
            if isinstance(r, Exception):
                self.etat(f"Modèle refusé : {r}")
                return
            self.proposeur = r
            self.etat(f"Modèle prêt ({os.path.basename(os.path.dirname(p))}, vision {r.vision}, {dev}). "
                      "Sélectionnez une pastille ou le bout de votre piste.")
        self.lancer(f, fin)

    def surveiller(self):
        """Toutes les 0,4 s :
        - pendant le tracé : un nouveau morceau de piste apparaît (KiCad l'ajoute à chaque clic
          de l'outil de routage) -> on propose la suite depuis son bout libre ;
        - sélection : une pastille ou une piste vient d'être sélectionnée -> on propose.
        Si KiCad est occupé (outil en cours), il refuse la requête : on réessaie au tour suivant."""
        try:
            if self.pont and self.proposeur and not self.occupe:
                if self.v_trace.get():
                    pistes = self.pont.pistes()
                    if self.pistes_connues is None:
                        self.pistes_connues = set(pistes)
                    nouvelles = [p for k, p in pistes.items() if k not in self.pistes_connues]
                    self.pistes_connues = set(pistes)
                    if nouvelles:
                        self.derniere_sel = None
                        self.proposer(nouvelles[::-1], pendant_trace=True)
                        self.r.after(400, self.surveiller)
                        return
                else:
                    self.pistes_connues = None
                if self.v_auto.get():
                    sel = self.pont.selection()
                    cle = tuple(sorted(str(it.id.value) for it in sel))
                    if sel and cle != self.derniere_sel:
                        self.derniere_sel = cle
                        self.proposer(sel)
                    elif not sel:
                        self.derniere_sel = None
            self.tours += 1
            if self.pont and not self.occupe and self.tours % 5 == 0:
                self.pont.nettoyer()
            if self.kicad_occupe:
                self.kicad_occupe = False
                if self.v_etat.get().startswith("KiCad est occupé"):
                    self.etat("KiCad est de nouveau disponible.")
        except Exception as e:  # noqa: BLE001 : KiCad fermé ou occupé
            if "busy" in str(e):
                # Outil de routage (ou autre outil) actif : KiCad ne répond pas aux plugins
                if not self.kicad_occupe and not self.occupe:
                    self.etat("KiCad est occupé (outil de routage actif) : la proposition viendra dès qu'il "
                              "répond de nouveau : terminez la piste (double-clic) ou quittez l'outil (Échap).")
                self.kicad_occupe = True
            else:
                log("surveiller :", e)
        self.r.after(400, self.surveiller)

    def proposer(self, sel=None, pendant_trace=False):
        if not self.pont:
            self.connecter()
            if not self.pont:
                return
        if not self.proposeur:
            self.etat("Choisissez d'abord un modèle.")
            return
        pont, prop, calque, direct = self.pont, self.proposeur, self.calque(), self.v_direct.get()
        essais = int(self.v_essais.get() or 1)
        retour = self.v_retour.get()
        self.resultat = None        # l'ancienne proposition n'est plus valable
        self.etat("Calcul de la proposition...")

        def f():
            from kipy.board_types import Pad, Track
            from kipy.util.board_layer import canonical_name, is_copper_layer
            from . import proposition as P
            items = sel if sel is not None else pont.selection()
            if not items:
                return "Sélectionnez une pastille ou le dernier morceau de votre piste."
            it = items[0]
            t0 = time.perf_counter()
            regles = pont.classe(it.net)
            texte = pont.texte()
            t_kicad = time.perf_counter() - t0
            board = prop.carte_depuis_texte(texte, pont.nom_fichier(), regles.get("isolement"), pont.isolement_bord())
            noms = {v: k for k, v in board.nets.items()}
            net = noms.get(it.net.name)
            largeur = None

            def segment_de(t):
                c = canonical_name(t.layer)
                ext = {(round(t.start.x / NM, 4), round(t.start.y / NM, 4)), (round(t.end.x / NM, 4), round(t.end.y / NM, 4))}
                return next((s for s in board.segments if s.layer == c and
                             {(round(s.x1, 4), round(s.y1, 4)), (round(s.x2, 4), round(s.y2, 4))} == ext), None)
            if isinstance(it, Track):
                # Parmi les morceaux donnés, celui qui a un bout libre : c'est là que la piste continue
                x = None
                for t in [t for t in items if isinstance(t, Track)]:
                    seg = segment_de(t)
                    bout = P.bout_libre(board, seg, strict=True) if seg else None
                    if bout:
                        it, (x, y) = t, bout
                        break
                if x is None and pendant_trace:
                    pont.effacer()
                    return "Piste terminée (aucun bout libre) : pas de proposition."
                if x is None:
                    seg = segment_de(it)
                    x, y = P.bout_libre(board, seg) if seg else (it.end.x / NM, it.end.y / NM)
                largeur = it.width / NM
                couche = canonical_name(it.layer)
                net = noms.get(it.net.name)
            else:
                x, y = it.position.x / NM, it.position.y / NM
                couche = pont.couche_active()
                if isinstance(it, Pad):
                    couches = [canonical_name(l) for l in it.padstack.layers if is_copper_layer(l)]
                    if couches and couche not in couches:
                        couche = couches[0]
                largeur = regles.get("largeur") or P.largeur_par_defaut(board, net)
            via = (regles.get("via") or 0.6, regles.get("percage") or 0.3)
            largeur = largeur or P.largeur_par_defaut(board, net)
            pont._dessines = 0

            def en_direct(points):
                # La piste se dessine dans KiCad au fur et à mesure qu'elle est construite
                try:
                    pont.prolonger(points, largeur, via[0], calque)
                except Exception as e:  # noqa: BLE001 : KiCad occupé un instant, on continue
                    log("en direct :", e)
            r = prop.proposer(board, {"x": x, "y": y, "couche": couche, "net": net}, largeur=largeur, via=via,
                              progres=en_direct if direct else None, essais=essais, retour=retour)
            if "erreur" in r:
                return r["erreur"]
            t1 = time.perf_counter()
            pont.dessiner(r["chemin"], r["largeur"], via[0], calque)
            r.update(net_nom=it.net.name, via=via, ms_kicad=round(1000 * (t_kicad + time.perf_counter() - t1)),
                     ms_total=round(1000 * (time.perf_counter() - t0)))
            log(f"proposition : {r['ms_total']} ms dont KiCad {r['ms_kicad']} ms, IA {r['duree_ms']} ms, "
                f"{len(r['chemin'])} points, arrivée {r['arrive']}, {prop.device}")
            return r

        def fin(r):
            if isinstance(r, Exception):
                self.etat(f"Erreur : {r} (détails dans kicad_ia.log)")
            elif isinstance(r, str):
                self.etat(r)
            else:
                self.resultat = r
                self.etat(f"Proposition affichée en {r['ms_total'] / 1000:.1f} s (IA {r['duree_ms'] / 1000:.1f} s, "
                          f"échanges avec KiCad {r['ms_kicad'] / 1000:.1f} s), piste de {r['largeur']:g} mm : "
                          + (f"elle arrive sur la pastille. {self.v_touche.get()} ou « Accepter » pour la garder."
                             if r["arrive"] else "elle n'arrive pas jusqu'à la pastille (début de chemin seulement)."))
        self.lancer(f, fin)

    def accepter(self):
        r = self.resultat
        if not r or not self.pont:
            self.etat("Pas de proposition à accepter.")
            return
        pont = self.pont
        self.resultat = None

        def f():
            return pont.accepter(r["chemin"], r["largeur"], r["net_nom"], r["via"][0], r["via"][1])

        def fin(ids):
            if isinstance(ids, Exception):
                self.resultat = r           # on pourra réessayer (KiCad était peut-être occupé)
                self.etat(f"Erreur : {ids}. Terminez l'outil en cours dans KiCad (Échap), puis réessayez.")
                return
            if self.pistes_connues is not None:
                self.pistes_connues.update(ids)     # nos propres pistes ne relancent pas de proposition
            self.etat("Piste ajoutée (Ctrl+Z dans KiCad pour l'annuler).")
        self.lancer(f, fin)

    def effacer(self):
        if self.pont:
            pont = self.pont
            self.lancer(lambda: pont.effacer() or "Proposition effacée.", lambda m: self.etat(str(m)))
        self.resultat = None

    def fermer(self):
        try:
            if self.pont:
                self.pont.effacer()
        finally:
            self.r.destroy()


def instance_unique(racine):
    """Ouvre un petit port local : un 2e lancement ne crée pas de 2e fenêtre, il ramène celle-ci."""
    s = socket.socket()
    try:
        s.bind(("127.0.0.1", PORT_UNIQUE))
    except OSError:
        try:
            socket.create_connection(("127.0.0.1", PORT_UNIQUE), timeout=1).close()
        except OSError:
            pass
        return False
    s.listen(1)

    def ecouter():
        while True:
            c, _ = s.accept()
            c.close()
            RAMENER.set()           # traité par Fenetre.depiler, dans le fil de la fenêtre
    threading.Thread(target=ecouter, daemon=True).start()
    return True


def main():
    racine = tk.Tk()
    if not instance_unique(racine):
        racine.destroy()
        return 0
    try:
        Fenetre(racine)
    except Exception:  # noqa: BLE001
        log(traceback.format_exc())
        raise
    racine.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
