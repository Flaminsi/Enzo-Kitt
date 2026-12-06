import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation


# =========================
# Settings
# =========================
MODE = "involute"  # "roulette" or "involute"
BASE_KIND = "log_spiral"  # "circle", "sine", "line", "log_spiral"

# Parameters for the logarithmic spiral involute demo
spiral_a = 0.22
spiral_b = 0.22
spiral_t0 = 6.0 * np.pi   # large t_0 as requested
spiral_t1 = spiral_t0 + 6.0

# Parameters for the involute line (string) when MODE == "involute"
line_padding = 0.15  # extra length to make the tangent/string visible


# =========================
# Utilities
# =========================

# Funktion um Bogenlänge zu behandeln
def arc_length_sample(points):
    """points: (N,2) array. Returns cumulative arc-length array s (same length)."""
    diffs = np.diff(points, axis=0)
    d = np.hypot(diffs[:, 0], diffs[:, 1])
    s = np.concatenate(([0.0], np.cumsum(d)))
    return s


def interp_point(points, s_sample, s_query):
    """Linear interpolation of points by arc-length.
       points: (N,2), s_sample: (N,), s_query: scalar or array -> (M,2)
    """
    s_query = np.atleast_1d(s_query)
    x = np.interp(s_query, s_sample, points[:, 0])
    y = np.interp(s_query, s_sample, points[:, 1])
    return np.vstack((x, y)).T


def tangent_at(points, s_sample, s_query, eps=1e-3):
    """Numerical unit tangent with respect to arc-length."""
    s_query = np.atleast_1d(s_query)
    s_plus = np.clip(s_query + eps, s_sample[0], s_sample[-1])
    s_minus = np.clip(s_query - eps, s_sample[0], s_sample[-1])
    p_plus = interp_point(points, s_sample, s_plus)
    p_minus = interp_point(points, s_sample, s_minus)
    tang = p_plus - p_minus
    norms = np.linalg.norm(tang, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (tang / norms).squeeze()


def rotate(points, angle):
    """Rotation of a point cloud by an angle."""
    c = np.cos(angle)
    s = np.sin(angle)
    R = np.array([[c, -s], [s, c]])
    return points.dot(R.T)


# =========================
# Base curves
# =========================

# hier kurven für die rollkurve, f ... fixiert, r ... rollend

def f_func_(t):
    # t in [0,1], sine
    x = 5.0 * t
    y = 1.5 * np.sin(2 * np.pi * (t * 2.0))
    return np.vstack((x, y)).T


def f_func__(t):
    # line
    x = 5.0 * t
    y = 0.0 * t
    return np.vstack((x, y)).T


def f_func(t):
    # circle
    x = np.cos(4 * np.pi * t)
    y = np.sin(4 * np.pi * t)
    return np.vstack((x, y)).T


def log_spiral(theta, a=spiral_a, b=spiral_b):
    """Logarithmic spiral: r = a * exp(b * theta)."""
    r = a * np.exp(b * theta)
    x = r * np.cos(theta)
    y = r * np.sin(theta)
    return np.vstack((x, y)).T


def log_spiral_involute(theta, a=spiral_a, b=spiral_b, theta0=spiral_t0):
    """Exact involute of the logarithmic spiral r = a exp(b theta), unwound from theta0.

    Formula:
        I(theta) = p(theta) - s(theta) T(theta),
        s(theta) = a*sqrt(1+b^2)/b * (exp(b theta) - exp(b theta0))
    """
    e = np.exp
    x = a * e(b * theta0) * np.cos(theta) + (a / b) * (e(b * theta) - e(b * theta0)) * np.sin(theta)
    y = a * e(b * theta0) * np.sin(theta) - (a / b) * (e(b * theta) - e(b * theta0)) * np.cos(theta)
    return np.vstack((x, y)).T


def involute_from_samples(points, s_sample, s0=0.0):
    """Generic involute from a sampled base curve, using arc-length parameter s."""
    s_vals = np.linspace(s0, s_sample[-1], len(s_sample))
    p = interp_point(points, s_sample, s_vals)
    T = np.array([tangent_at(points, s_sample, si) for si in s_vals])
    inv = p - (s_vals - s0)[:, None] * T
    return inv


def r_func_(u):
    # u in [0,1]
    x = 2.0 * np.cos(2 * np.pi * u) + 0.5 * np.cos(6 * np.pi * u)
    y = 2.0 * np.sin(2 * np.pi * u) - 0.5 * np.sin(6 * np.pi * u)
    return np.vstack((x, y)).T


def r_func(u):
    # circle
    x = 0.25 * np.cos(8 * np.pi * u)
    y = 0.25 * np.sin(8 * np.pi * u)
    return np.vstack((x, y)).T


def r_line(u, length):
    """Rolling line segment for involutes."""
    x = length * u
    y = 0.0 * u
    return np.vstack((x, y)).T


# =========================
# Choose mode
# =========================

if BASE_KIND == "sine":
    base_func = f_func_
elif BASE_KIND == "line":
    base_func = f_func__
elif BASE_KIND == "circle":
    base_func = f_func
elif BASE_KIND == "log_spiral":
    def base_func(t):
        theta = spiral_t0 + (spiral_t1 - spiral_t0) * t
        return log_spiral(theta, a=spiral_a, b=spiral_b)
else:
    raise ValueError(f"Unknown BASE_KIND={BASE_KIND!r}")


# =========================
# Sample size and arc length
# =========================

Nf = 3000
tf = np.linspace(0, 1, Nf)
F_pts = base_func(tf)
sF = arc_length_sample(F_pts)
Lmax = sF[-1]

if MODE == "roulette":
    Nr = 1500
    tr = np.linspace(0, 1, Nr)
    R_pts = r_func(tr)
    sR = arc_length_sample(R_pts)
    R_dense_t = np.linspace(0, 1, 800)
    R_dense_pts = r_func(R_dense_t)
    track_param = 0.1
    track_s = np.interp(track_param, tr, sR)
elif MODE == "involute":
    # A straight line rolling on the base curve; the endpoint traces the involute.
    Nr = 2000
    tr = np.linspace(0, 1, Nr)
    line_length = Lmax * (1.0 + line_padding)
    R_pts = r_line(tr, line_length)
    sR = arc_length_sample(R_pts)
    R_dense_t = np.linspace(0, 1, 1200)
    R_dense_pts = r_line(R_dense_t, line_length)
    track_s = 0.0  # the free end of the string/line
else:
    raise ValueError(f"Unknown MODE={MODE!r}")


# =========================
# Plot initialisieren
# =========================

fig, ax = plt.subplots(figsize=(9, 5))
ax.set_aspect('equal', 'box')

# fixed curve
ax.plot(F_pts[:, 0], F_pts[:, 1], color='tab:gray', lw=1.5, label='fixed curve')

# Optional analytic involute overlay for the logarithmic spiral
if MODE == "involute" and BASE_KIND == "log_spiral":
    theta_plot = np.linspace(spiral_t0, spiral_t1, 1200)
    inv_ref = log_spiral_involute(theta_plot, a=spiral_a, b=spiral_b, theta0=spiral_t0)
    ax.plot(inv_ref[:, 0], inv_ref[:, 1], color='tab:orange', lw=1.3, ls='--', label='analytic involute')

base_line, = ax.plot([], [], color='tab:blue', lw=1.5)
trail_line, = ax.plot([], [], color='tab:red', lw=1.2)
rolling_line = [ax.plot([], [], color=(0.7, 0.7, 1.0), alpha=0.6)[0] for _ in range(8)]
tracked_dot, = ax.plot([], [], marker='o', markersize=4, color='green', zorder=7)

# limits for the image window
pad = 1.0
xmin = min(F_pts[:, 0].min(), R_dense_pts[:, 0].min()) - pad
xmax = max(F_pts[:, 0].max(), R_dense_pts[:, 0].max()) + pad
ymin = min(F_pts[:, 1].min(), R_dense_pts[:, 1].min()) - pad
ymax = max(F_pts[:, 1].max(), R_dense_pts[:, 1].max()) + pad

# include analytic involute in the limits if present
if MODE == "involute" and BASE_KIND == "log_spiral":
    xmin = min(xmin, inv_ref[:, 0].min()) - pad
    xmax = max(xmax, inv_ref[:, 0].max()) + pad
    ymin = min(ymin, inv_ref[:, 1].min()) - pad
    ymax = max(ymax, inv_ref[:, 1].max()) + pad

ax.set_xlim(xmin, xmax)
ax.set_ylim(ymin, ymax)
ax.legend(loc='best', frameon=False)

# animations parameter
frames = 600
s_values = np.linspace(0.0, Lmax, frames)

# rollkurve initialisieren
roulette = []


def init():
    roulette.clear()
    base_line.set_data([], [])
    trail_line.set_data([], [])
    tracked_dot.set_data([], [])
    return [base_line, trail_line, tracked_dot] + rolling_line


# update funktion für animation
def update(i):
    s_f_cur = s_values[i]

    # berührungspunkt auf f
    p_f = interp_point(F_pts, sF, s_f_cur)[0]
    T_f = tangent_at(F_pts, sF, s_f_cur)

    # berührungspunkt auf r
    s_r_cur = s_f_cur
    p_r = interp_point(R_pts, sR, s_r_cur)[0]
    T_r = tangent_at(R_pts, sR, s_r_cur)

    # rotation berechnen, damit r in richtung tangente von f zeigt
    ang_r = np.arctan2(T_r[1], T_r[0])
    ang_f = np.arctan2(T_f[1], T_f[0])
    phi = ang_f - ang_r

    R_rot = rotate(R_dense_pts, phi)
    p_r_rot = rotate(np.array([p_r]), phi)[0]
    trans = p_f - p_r_rot
    R_transformed = R_rot + trans

    base_line.set_data(F_pts[:, 0], F_pts[:, 1])
    base_line.set_color('tab:gray')

    # rollende kurve plotten
    rolling_line[0].set_data(R_transformed[:, 0], R_transformed[:, 1])
    rolling_line[0].set_alpha(1.0)
    rolling_line[0].set_color('tab:blue')

    # tracked point:
    p_tracked_local = interp_point(R_pts, sR, track_s)[0]
    p_tracked_world = rotate(np.array([p_tracked_local]), phi)[0] + trans
    roulette.append(p_tracked_world.copy())
    roulette_arr = np.array(roulette)
    trail_line.set_data(roulette_arr[:, 0], roulette_arr[:, 1])

    tracked_dot.set_data(p_tracked_world[0], p_tracked_world[1])

    return [base_line, trail_line, tracked_dot] + rolling_line


anim = FuncAnimation(fig, update, frames=frames, init_func=init, blit=True, interval=30)
anim.save('rolling_curve_involute.gif', writer='pillow', fps=900 // 30)

plt.show()
