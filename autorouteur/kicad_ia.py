"""Fenêtre « Autorouteur IA » pour KiCad 10 : propose en grisé la piste à router.

Lancée par le plugin KiCad (dossier kicad_plugin), elle se connecte à l'éditeur de PCB ouvert
par l'API de KiCad (kicad-python). Utilisation :
1. sélectionnez une pastille, ou le dernier morceau de la piste que vous êtes en train de tracer ;
2. l'IA propose la suite de la piste jusqu'à la pastille la plus proche de la même
   équipotentielle qui n'y est pas encore reliée. La proposition est dessinée en gris
   (calque Dwgs.User), à l'épaisseur de la piste ;
3. « Accepter » la transforme en vraies pistes (et vias), « Effacer » la retire.
Avec « Proposer à chaque sélection », la proposition se met à jour toute seule.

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
        self.fantomes = []        # éléments gris de la proposition en cours
        self.derniere = None      # dernière proposition (pour « Accepter »)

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

    def dessiner(self, chemin, largeur, via_mm):
        """Proposition en gris : segments sur Dwgs.User à l'épaisseur de la piste, cercles aux vias."""
        from kipy.board_types import BoardCircle, BoardSegment
        from kipy.geometry import Vector2
        from kipy.proto.board.board_types_pb2 import BoardLayer
        self.effacer()
        items = []
        for a, b in zip(chemin, chemin[1:]):
            if a[2] != b[2]:
                c = BoardCircle()
                c.layer = BoardLayer.BL_Dwgs_User
                c.center = Vector2.from_xy(round(b[0] * NM), round(b[1] * NM))
                c.radius_point = Vector2.from_xy(round((b[0] + via_mm / 2) * NM), round(b[1] * NM))
                c.attributes.stroke.width = round(0.1 * NM)
                items.append(c)
                continue
            if abs(a[0] - b[0]) < 1e-6 and abs(a[1] - b[1]) < 1e-6:
                continue
            s = BoardSegment()
            s.layer = BoardLayer.BL_Dwgs_User
            s.start = Vector2.from_xy(round(a[0] * NM), round(a[1] * NM))
            s.end = Vector2.from_xy(round(b[0] * NM), round(b[1] * NM))
            s.attributes.stroke.width = round(largeur * NM)
            items.append(s)
        if items:
            self.fantomes = list(self.board.create_items(items))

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
        commit = self.board.begin_commit()
        try:
            self.effacer()
            self.board.create_items(items)
        except Exception:
            self.board.drop_commit(commit)
            raise
        self.board.push_commit(commit, "Piste proposée par l'IA")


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

        f = ttk.Frame(racine, padding=8)
        f.grid()
        ttk.Label(f, text="Modèle").grid(row=0, column=0, sticky="w")
        self.modeles = modeles_disponibles()
        self.v_modele = tk.StringVar(value=self.modeles[0][0] if self.modeles else "")
        self.c_modele = ttk.Combobox(f, textvariable=self.v_modele, values=[m[0] for m in self.modeles], width=44, state="readonly")
        self.c_modele.grid(row=0, column=1, columnspan=2, sticky="we")
        self.c_modele.bind("<<ComboboxSelected>>", lambda e: self.charger_modele())
        ttk.Button(f, text="Fichier...", command=self.parcourir).grid(row=0, column=3, padx=(4, 0))
        self.v_gpu = tk.BooleanVar(value=False)
        ttk.Checkbutton(f, text="Carte graphique (plus rapide, à éviter pendant un entraînement)", variable=self.v_gpu,
                        command=self.charger_modele).grid(row=1, column=0, columnspan=4, sticky="w", pady=(4, 0))
        self.v_auto = tk.BooleanVar(value=True)
        ttk.Checkbutton(f, text="Proposer à chaque sélection (pastille ou bout de piste)", variable=self.v_auto
                        ).grid(row=2, column=0, columnspan=4, sticky="w")
        b = ttk.Frame(f)
        b.grid(row=3, column=0, columnspan=4, pady=6, sticky="we")
        ttk.Button(b, text="Proposer", command=self.proposer).pack(side="left")
        ttk.Button(b, text="Accepter", command=self.accepter).pack(side="left", padx=4)
        ttk.Button(b, text="Effacer", command=self.effacer).pack(side="left")
        self.v_etat = tk.StringVar(value="")
        ttk.Label(f, textvariable=self.v_etat, wraplength=420, justify="left").grid(row=4, column=0, columnspan=4, sticky="w")
        racine.protocol("WM_DELETE_WINDOW", self.fermer)

        threading.Thread(target=self._travail, daemon=True).start()
        self.connecter()
        if self.modeles:
            self.charger_modele()
        else:
            self.etat("Aucun modèle compatible pour l'instant : il en apparaît un à la 1re évaluation d'un essai.")
        self.r.after(400, self.surveiller)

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
            self.r.after(0, fin, r)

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
        """Toutes les 0,4 s : si la sélection a changé et le mode automatique est coché, propose."""
        try:
            if self.v_auto.get() and self.pont and self.proposeur and not self.occupe:
                sel = self.pont.selection()
                cle = tuple(sorted(str(it.id.value) for it in sel))
                if sel and cle != self.derniere_sel:
                    self.derniere_sel = cle
                    self.proposer(sel)
                elif not sel:
                    self.derniere_sel = None
        except Exception as e:  # noqa: BLE001 : KiCad fermé ou occupé
            log("surveiller :", e)
        self.r.after(400, self.surveiller)

    def proposer(self, sel=None):
        if not self.pont:
            self.connecter()
            if not self.pont:
                return
        if not self.proposeur:
            self.etat("Choisissez d'abord un modèle.")
            return
        pont, prop = self.pont, self.proposeur
        self.etat("Calcul de la proposition...")

        def f():
            from kipy.board_types import Pad, Track
            from kipy.util.board_layer import canonical_name, is_copper_layer
            from . import proposition as P
            items = sel if sel is not None else pont.selection()
            if not items:
                return "Sélectionnez une pastille ou le dernier morceau de votre piste."
            it = items[0]
            regles = pont.classe(it.net)
            board = prop.carte_depuis_texte(pont.texte(), pont.nom_fichier(), regles.get("isolement"), pont.isolement_bord())
            noms = {v: k for k, v in board.nets.items()}
            net = noms.get(it.net.name)
            largeur = None
            if isinstance(it, Track):
                largeur = it.width / NM
                couche = canonical_name(it.layer)
                xa, ya, xb, yb = it.start.x / NM, it.start.y / NM, it.end.x / NM, it.end.y / NM
                seg = next((s for s in board.segments if s.layer == couche and
                            {(round(s.x1, 4), round(s.y1, 4)), (round(s.x2, 4), round(s.y2, 4))} ==
                            {(round(xa, 4), round(ya, 4)), (round(xb, 4), round(yb, 4))}), None)
                x, y = P.bout_libre(board, seg) if seg else (xb, yb)
            else:
                x, y = it.position.x / NM, it.position.y / NM
                couche = pont.couche_active()
                if isinstance(it, Pad):
                    couches = [canonical_name(l) for l in it.padstack.layers if is_copper_layer(l)]
                    if couches and couche not in couches:
                        couche = couches[0]
                largeur = regles.get("largeur") or P.largeur_par_defaut(board, net)
            via = (regles.get("via") or 0.6, regles.get("percage") or 0.3)
            r = prop.proposer(board, {"x": x, "y": y, "couche": couche, "net": net}, largeur=largeur, via=via)
            if "erreur" in r:
                return r["erreur"]
            pont.dessiner(r["chemin"], r["largeur"], via[0])
            r.update(net_nom=it.net.name, via=via)
            return r

        def fin(r):
            if isinstance(r, Exception):
                self.etat(f"Erreur : {r} (détails dans kicad_ia.log)")
            elif isinstance(r, str):
                self.etat(r)
            else:
                self.resultat = r
                self.etat(f"Proposition en gris ({r['duree_ms']} ms, piste de {r['largeur']:g} mm) : "
                          + ("elle arrive sur la pastille. « Accepter » pour la garder."
                             if r["arrive"] else "elle n'arrive pas jusqu'à la pastille (début de chemin seulement)."))
        self.lancer(f, fin)

    def accepter(self):
        r = self.resultat
        if not r or not self.pont:
            self.etat("Pas de proposition à accepter.")
            return
        pont = self.pont

        def f():
            pont.accepter(r["chemin"], r["largeur"], r["net_nom"], r["via"][0], r["via"][1])
            return "Piste ajoutée (Ctrl+Z dans KiCad pour l'annuler)."

        def fin(m):
            self.resultat = None
            self.etat(str(m) if not isinstance(m, Exception) else f"Erreur : {m}")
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
            racine.after(0, lambda: (racine.deiconify(), racine.lift(), racine.focus_force()))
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
