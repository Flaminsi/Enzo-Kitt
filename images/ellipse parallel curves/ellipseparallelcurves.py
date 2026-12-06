import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

#ellipse parameters
a = 3.5
b = 2.0

# Dense parameter grid for smooth curves
N = 2500
t = np.linspace(0.0, 2.0 * np.pi, N, endpoint=False)


def ellipse(t):
    return a * np.cos(t), b * np.sin(t)

def speed(t):
    # ||r'(t)|| = sqrt(a^2 sin^2 t + b^2 cos^2 t)
    return np.hypot(a * np.sin(t), b * np.cos(t))

def inward_unit_normal(t):
    # Outward unit normal for x=a cos t, y=b sin t is (b cos t, a sin t)/speed
    # So inward is its negative.
    s = speed(t)
    return -b * np.cos(t) / s, -a * np.sin(t) / s

def curvature_radius(t):
    # rho(t) = ||r'(t)||^3 / |x'y'' - y'x''| = speed^3 / (a b)
    s = speed(t)
    return (s ** 3) / (a * b)

def offset_curve(t, d):
    # Inward parallel curve at distance d
    x, y = ellipse(t)
    nx, ny = inward_unit_normal(t)
    return x + d * nx, y + d * ny

def evolute(t):
    # Evolute of the ellipse: locus of centers of curvature
    x = ((a * a - b * b) / a) * np.cos(t) ** 3
    y = ((b * b - a * a) / b) * np.sin(t) ** 3
    return x, y

def singular_parameters(d):
    """
    Solve rho(t) = d exactly for the ellipse.
    Since rho(t) = (a^2 sin^2 t + b^2 cos^2 t)^(3/2) / (ab),
    we get:
        a^2 sin^2 t + b^2 cos^2 t = (ab d)^(2/3) = q
    which yields sin^2 t = (q - b^2)/(a^2 - b^2).
    """
    q = (a * b * d) ** (2.0 / 3.0)

    # No singularities unless q lies between b^2 and a^2
    if q < b * b or q > a * a:
        return np.array([])

    u = (q - b * b) / (a * a - b * b)  # sin^2 t
    u = np.clip(u, 0.0, 1.0)

    s = np.sqrt(u)
    c = np.sqrt(1.0 - u)
    theta = np.arctan2(s, c)

    roots = np.array([
        theta,
        np.pi - theta,
        np.pi + theta,
        2.0 * np.pi - theta
    ])

    # Remove duplicates when theta is 0 or pi/2 etc.
    roots = np.unique(np.round(roots % (2.0 * np.pi), 10))
    return roots


# Precompute static curves
xE, yE = ellipse(t)
xV, yV = evolute(t)
rho = curvature_radius(t)

rho_min = rho.min()
rho_max = rho.max()

# Animate d from 0 up to a bit past the maximum curvature radius, then back.
d_max = 1.05 * rho_max
frames = 220


fig = plt.figure(figsize=(7, 7))
ax = fig.add_subplot(111, aspect='equal')

ax.set_aspect("equal", adjustable="box")
ax.set_title("Ellipse, parallel curve, singularities, and evolute")
ax.set_xlabel("x")
ax.set_ylabel("y")
lim = a +   d_max - 1.
ax.set_xlim(-lim, lim)
ax.set_ylim(-lim, lim)
ax.grid(True, alpha=0.25)


# Static reference curves
ax.plot(xE, yE, color="black", lw=2, label="ellipse")
ax.plot(xV, yV, color="tab:blue", lw=2, ls="--", label="evolute")


offset_line, = ax.plot([], [], color="tab:orange", lw=2.5, label="parallel curve")
#sing_pts, = ax.plot([], [], "o", color="crimson", ms=8, label="singularities")

d_text = ax.text(
    0.02, 0.98, "", transform=ax.transAxes,
    va="top", ha="left", fontsize=12,
    bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.8", alpha=0.9)
)

ax.legend(loc="lower left")

def update(frame):
    # Smooth sweep 0 -> d_max -> 0
    phase = frame / (frames - 1)
    if phase <= 0.5:
        d = 2.0 * phase * d_max
    else:
        d = 2.0 * (1.0 - phase) * d_max

    xo, yo = offset_curve(t, d)
    offset_line.set_data(xo, yo)

    # Singular points exist exactly when rho(t)=d
    ts = singular_parameters(d)
    
    d_text.set_text(
        f"offset distance d = {d:.3f}\n"
        f"curvature radius range: [{rho_min:.3f}, {rho_max:.3f}]"
    )

    return offset_line, d_text

ani = FuncAnimation(fig, update, frames=frames, interval=35, blit=False)

plt.tight_layout()
plt.show()

# To save as a GIF, uncomment the next line and install pillow:
ani.save("ellipse_parallel_curves.gif", writer="pillow", fps=60)