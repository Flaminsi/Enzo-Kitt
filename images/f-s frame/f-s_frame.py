import argparse
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import sympy as sp


# Symbol used for parsing user expressions
t_sym = sp.Symbol("t")

#example curves
def helix(t: np.ndarray) -> np.ndarray:
    return np.column_stack((np.cos(t), np.sin(t), 0.25 * t))


def trefoil(t: np.ndarray) -> np.ndarray:
    return np.column_stack((
        np.sin(t) + 2 * np.sin(2 * t),
        np.cos(t) - 2 * np.cos(2 * t),
        -np.sin(3 * t),
    ))


def twisted_cubic(t: np.ndarray) -> np.ndarray:
    return np.column_stack((t, t**2, t**3 / 3.0))


CURVES = {
    "helix": (helix, 0.0, 8.0 * np.pi),
    "trefoil": (trefoil, 0.0, 2.0 * np.pi),
    "twisted_cubic": (twisted_cubic, -2.0, 2.0),
}


def make_custom_curve(x_expr: str, y_expr: str, z_expr: str):
    """
    Build a curve function from symbolic expressions in t.
    Example:
        x_expr = "cos(t)"
        y_expr = "sin(t)"
        z_expr = "t/4"
    """
    try:
        x = sp.sympify(x_expr)
        y = sp.sympify(y_expr)
        z = sp.sympify(z_expr)
    except sp.SympifyError as e:
        raise ValueError(f"Could not parse expression: {e}")

    fx = sp.lambdify(t_sym, x, modules="numpy")
    fy = sp.lambdify(t_sym, y, modules="numpy")
    fz = sp.lambdify(t_sym, z, modules="numpy")

    def curve(t: np.ndarray) -> np.ndarray:
        return np.column_stack((fx(t), fy(t), fz(t)))

    return curve


def frenet_frame(points: np.ndarray, t: np.ndarray):
    """
    Compute T, N, B numerically from sampled points.
    """
    dt = np.gradient(t)
    r1 = np.gradient(points, axis=0) / dt[:, None]
    r2 = np.gradient(r1, axis=0) / dt[:, None]

    eps = 1e-12
    speed = np.linalg.norm(r1, axis=1)
    T = r1 / np.clip(speed[:, None], eps, None)

    cross = np.cross(r1, r2)
    cross_norm = np.linalg.norm(cross, axis=1)
    B = np.zeros_like(points)

    valid = cross_norm > 1e-9
    B[valid] = cross[valid] / cross_norm[valid, None]

    for i in range(1, len(B)):
        if not valid[i]:
            B[i] = B[i - 1]
    for i in range(len(B) - 2, -1, -1):
        if not valid[i]:
            B[i] = B[i + 1]

    N = np.cross(B, T)
    N_norm = np.linalg.norm(N, axis=1)
    N = N / np.clip(N_norm[:, None], eps, None)

    return T, N, B


def set_axes_equal(ax, points):
    mins = points.min(axis=0)
    maxs = points.max(axis=0)
    center = (mins + maxs) / 2.0
    radius = 0.55 * np.max(maxs - mins)

    ax.set_xlim(center[0] - radius, center[0] + radius)
    ax.set_ylim(center[1] - radius, center[1] + radius)
    ax.set_zlim(center[2] - radius, center[2] + radius)


def main():
    parser = argparse.ArgumentParser(description="Animate the Frenet-Serret frame of a curve.")
    parser.add_argument(
        "--preset",
        choices=list(CURVES.keys()),
        default="helix",
        help="Built-in curve preset to use.",
    )
    parser.add_argument("--samples", type=int, default=1200, help="Number of sampled points.")
    parser.add_argument("--speed", type=float, default=1.0, help="Animation speed multiplier.")
    parser.add_argument("--t0", type=float, default=None, help="Start of parameter interval for custom curve.")
    parser.add_argument("--t1", type=float, default=None, help="End of parameter interval for custom curve.")
    parser.add_argument("--x", type=str, default=None, help='Custom x(t) expression, e.g. "cos(t)"')
    parser.add_argument("--y", type=str, default=None, help='Custom y(t) expression, e.g. "sin(t)"')
    parser.add_argument("--z", type=str, default=None, help='Custom z(t) expression, e.g. "t/4"')
    args = parser.parse_args()

    using_custom = args.x is not None or args.y is not None or args.z is not None

    if using_custom:
        if not (args.x and args.y and args.z):
            print("Error: for a custom curve, you must provide --x, --y, and --z.", file=sys.stderr)
            sys.exit(1)

        curve_fn = make_custom_curve(args.x, args.y, args.z)
        t0 = args.t0 if args.t0 is not None else 0.0
        t1 = args.t1 if args.t1 is not None else 2.0 * np.pi
        curve_name = "custom"
    else:
        curve_fn, t0, t1 = CURVES[args.preset]
        curve_name = args.preset

    t = np.linspace(t0, t1, args.samples)
    points = curve_fn(t)

    if points.shape != (args.samples, 3):
        raise ValueError("Curve function must return an array of shape (N, 3).")

    T, N, B = frenet_frame(points, t)

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")
    ax.set_title(f"Frenet-Serret frame: {curve_name}")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")

    ax.plot(points[:, 0], points[:, 1], points[:, 2], lw=1.5, alpha=0.6)

    trail, = ax.plot([], [], [], lw=2.0)
    point, = ax.plot([], [], [], "o", markersize=7)

    frame_artists = {"T": None, "N": None, "B": None}
    scale = 0.6 * np.max(np.ptp(points, axis=0)) / 10.0
    scale = max(scale, 0.25)

    set_axes_equal(ax, points)

    def draw_vector(name, origin, direction, color):
        artist = ax.quiver(
            origin[0], origin[1], origin[2],
            direction[0], direction[1], direction[2],
            length=scale,
            normalize=True,
            color=color,
            linewidth=2.0,
        )
        frame_artists[name] = artist

    def update(i):
        if i > 0:
            trail.set_data(points[:i + 1, 0], points[:i + 1, 1])
            trail.set_3d_properties(points[:i + 1, 2])
        else:
            trail.set_data([], [])
            trail.set_3d_properties([])

        p = points[i]
        point.set_data([p[0]], [p[1]])
        point.set_3d_properties([p[2]])

        for artist in frame_artists.values():
            if artist is not None:
                artist.remove()

        draw_vector("T", p, T[i], "tab:red")
        draw_vector("N", p, N[i], "tab:green")
        draw_vector("B", p, B[i], "tab:blue")

        return [trail, point] + [a for a in frame_artists.values() if a is not None]

    interval_ms = int(20 / max(args.speed, 1e-6))
    anim = FuncAnimation(fig, update, frames=len(points), interval=interval_ms, blit=False)

    plt.tight_layout()
    plt.show()
    return anim


if __name__ == "__main__":
    anim = main()
    anim.save("frenet_frame_animation.gif", writer="pillow", fps=30)