"""Images d'aperçu : un exercice, votre piste de référence et (plus tard) celle de l'IA."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon
import math

COULEURS = {"F.Cu": "#c83434", "In1.Cu": "#c2c200", "In2.Cu": "#c200c2", "B.Cu": "#4d7fc4"}


def draw_exercise(board, exercise, out_path, candidate=None, marge=4.0):
    ex = exercise if isinstance(exercise, dict) else exercise.to_dict()
    xs = [p[0] for p in ex["path"]]
    ys = [p[1] for p in ex["path"]]
    x0, x1 = min(xs) - marge, max(xs) + marge
    y0, y1 = min(ys) - marge, max(ys) + marge
    hidden = set(ex["segment_ids"])

    fig, ax = plt.subplots(figsize=(6, 6 * (y1 - y0) / max(x1 - x0, 1e-3) if x1 > x0 else 6))
    ax.set_facecolor("#101418")

    def inside(x, y, r=0):
        return x0 - r <= x <= x1 + r and y0 - r <= y <= y1 + r

    for s in board.segments:
        if s.id in hidden or not (inside(s.x1, s.y1, 5) or inside(s.x2, s.y2, 5)):
            continue
        ax.plot([s.x1, s.x2], [s.y1, s.y2], color=COULEURS.get(s.layer, "#888"), alpha=0.35,
                lw=max(0.5, s.width * 6 * 72 / (x1 - x0)), solid_capstyle="round")
    for p in board.pads:
        if not inside(p.x, p.y, 3):
            continue
        a = math.radians(p.angle)
        c, s_ = math.cos(a), -math.sin(a)
        pts = []
        for dx, dy in ((-p.w / 2, -p.h / 2), (p.w / 2, -p.h / 2), (p.w / 2, p.h / 2), (-p.w / 2, p.h / 2)):
            pts.append((p.x + dx * c - dy * s_, p.y + dx * s_ + dy * c))
        ax.add_patch(Polygon(pts, closed=True, color="#d9a53f" if p.net == ex["net"] else "#7a6a40", alpha=0.6))
    for v in board.vias:
        if inside(v.x, v.y, 1):
            ax.add_patch(Circle((v.x, v.y), v.size / 2, color="#bbbbbb", alpha=0.5))

    def draw_path(path, color, label, lw):
        first = True
        for a, b in zip(path, path[1:]):
            if a[2] == b[2]:
                # Contour de la couleur choisie, cœur de la couleur de la couche
                ax.plot([a[0], b[0]], [a[1], b[1]], color=color, lw=lw + 2, label=label if first else None,
                        solid_capstyle="round")
                ax.plot([a[0], b[0]], [a[1], b[1]], color=COULEURS.get(a[2], "#888"), lw=lw,
                        solid_capstyle="round")
                first = False
            else:
                ax.add_patch(Circle((a[0], a[1]), 0.3, fill=False, color=color, lw=1.5))

    draw_path(ex["path"], "#ffffff", "votre piste", 2.5)
    if candidate:
        draw_path(candidate, "#33dd77", "proposition IA", 1.5)
    ax.plot([ex["start"]["x"]], [ex["start"]["y"]], "o", color="#33aaff", label="départ")
    ax.plot([ex["end"]["x"]], [ex["end"]["y"]], "s", color="#ff9933", label="arrivée")
    ax.set_xlim(x0, x1)
    ax.set_ylim(y1, y0)  # Y vers le bas comme dans KiCad
    ax.set_aspect("equal")
    ax.legend(loc="upper right", fontsize=7)
    ax.set_title(f'{ex["board"]} · exercice {ex["index"]} · {ex["net_name"]} · {ex["length"]:.1f} mm', fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
