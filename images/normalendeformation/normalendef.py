import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# ----------------------------
# Beispielkurve gamma_0(t)
# ----------------------------
t = np.linspace(0, 2*np.pi, 500)

# Eine geschlossene, nichttriviale Kurve
x = np.cos(t) + 3 * np.cos(1 * t)
y = np.sin(t) + 1 * np.sin(1 * t)

# ----------------------------
# Ableitungen und Einheitsnormalen
# ----------------------------
dx = np.gradient(x, t)
dy = np.gradient(y, t)

speed = np.sqrt(dx**2 + dy**2)
tx = dx / speed
ty = dy / speed

# Linksnormale (um 90° gedrehter Tangentialvektor)
nx = -ty
ny = tx

# ----------------------------
# Skalares Feld f(t)
# ----------------------------
# Beispiel: glattes Vorzeichen wechselndes Feld entlang der Kurve
f = 0.2 * np.sin(2 * t) + 0.2 * np.cos(2 * t)

# ----------------------------
# Plot vorbereiten
# ----------------------------
fig, ax = plt.subplots(figsize=(7, 7))
ax.set_aspect("equal", adjustable="box")

# Ausgangskurve
line0, = ax.plot(x, y, lw=2, label=r"$\gamma_0$")
# deformierte Kurve
line, = ax.plot([], [], lw=2.5, label=r"$\gamma_s$")
# Normalenpfeile (ausgedünnt)
step = 20
quiver = ax.quiver(
    x[::step], y[::step],
    nx[::step] * f[::step], ny[::step] * f[::step],
    angles="xy", scale_units="xy", scale=1,
    width=0.004, alpha=0.7
)

# Achsengrenzen
pad = 1.2
xmin, xmax = min(x.min(), (x + 1.0).min()), max(x.max(), (x + 1.0).max())
ymin, ymax = min(y.min(), (y - 1.0).min()), max(y.max(), (y + 1.0).max())
ax.set_xlim(x.min() - pad, x.max() + pad)
ax.set_ylim(y.min() - pad, y.max() + pad)
ax.grid(True, alpha=0.25)
ax.legend(loc="upper right")

# ----------------------------
# Animation
# ----------------------------
s_vals = np.concatenate([
    np.linspace(0.0, 1.0, 60),
    np.linspace(1.0, -1.0, 120),
    np.linspace(-1.0, 0.0, 60)
])

def update(frame):
    s = s_vals[frame]
    x_s = x + s * f * nx
    y_s = y + s * f * ny
    line.set_data(x_s, y_s)
    ax.set_xlabel(fr"Parameter $s={s:.2f}$")
    return line,

ani = FuncAnimation(fig, update, frames=len(s_vals), interval=30, blit=True)

plt.show()

# Optional zum Speichern:
ani.save("normalendeformation.gif", writer="pillow", fps=60)