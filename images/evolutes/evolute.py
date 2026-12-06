import numpy as np
import sympy as sp
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Circle

# -----------------------------
# Helpers
# -----------------------------
def parse_parametric_curve():
    """
    Prompts the user for a planar parametric curve:
        x(t) = ...
        y(t) = ...
        t in [t_min, t_max]
    Returns symbolic expressions, numerical functions, and the t-range.
    """
    t = sp.symbols("t", real=True)

    print("Enter a planar parametric curve.")
    print("Use 't' as the parameter and standard math syntax.")
    print("Examples:")
    print("  x(t) = cos(t) + 0.5*cos(3*t)")
    print("  y(t) = sin(t) - 0.5*sin(3*t)")
    x_str = input("x(t) = ").strip()
    y_str = input("y(t) = ").strip()

    t_min = float(input("t_min = ").strip())
    t_max = float(input("t_max = ").strip())

    # SymPy parsing with a safe local dictionary
    local_dict = {
        "t": t,
        "sin": sp.sin, "cos": sp.cos, "tan": sp.tan,
        "asin": sp.asin, "acos": sp.acos, "atan": sp.atan,
        "sinh": sp.sinh, "cosh": sp.cosh, "tanh": sp.tanh,
        "exp": sp.exp, "log": sp.log, "sqrt": sp.sqrt,
        "pi": sp.pi, "E": sp.E, "Abs": sp.Abs
    }

    x_expr = sp.sympify(x_str, locals=local_dict)
    y_expr = sp.sympify(y_str, locals=local_dict)

    x1 = sp.diff(x_expr, t)
    y1 = sp.diff(y_expr, t)
    x2 = sp.diff(x1, t)
    y2 = sp.diff(y1, t)

    fx = sp.lambdify(t, x_expr, "numpy")
    fy = sp.lambdify(t, y_expr, "numpy")
    fx1 = sp.lambdify(t, x1, "numpy")
    fy1 = sp.lambdify(t, y1, "numpy")
    fx2 = sp.lambdify(t, x2, "numpy")
    fy2 = sp.lambdify(t, y2, "numpy")

    return (t, x_expr, y_expr, fx, fy, fx1, fy1, fx2, fy2, t_min, t_max)


def curvature_center(x, y, dx, dy, ddx, ddy, eps=1e-12):
    """
    Center of curvature for a parametric curve r(t) = (x(t), y(t)).

    Center formula:
        C = r + (x'^2 + y'^2) / (x' y'' - y' x'') * (-y', x')

    The osculating radius is the distance from r to C.

    Returns:
        ((cx, cy), radius) or (None, None) if undefined.
    """
    speed2 = dx * dx + dy * dy
    denom = dx * ddy - dy * ddx

    if abs(denom) < eps or speed2 < eps:
        return None, None

    factor = speed2 / denom
    cx = x + factor * (-dy)
    cy = y + factor * (dx)

    radius = np.hypot(cx - x, cy - y)
    return (cx, cy), radius


# -----------------------------
# Main
# -----------------------------
def main():
    _, x_expr, y_expr, fx, fy, fx1, fy1, fx2, fy2, t_min, t_max = parse_parametric_curve()

    # Sample the curve densely for plotting
    N = 1200
    ts = np.linspace(t_min, t_max, N)
    xs = np.array(fx(ts), dtype=float)
    ys = np.array(fy(ts), dtype=float)

    # Clean up any non-finite values
    mask = np.isfinite(xs) & np.isfinite(ys)
    ts = ts[mask]
    xs = xs[mask]
    ys = ys[mask]

    if len(ts) < 10:
        raise ValueError("Not enough valid points on the curve to animate.")

    # Figure setup
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.set_aspect("equal", adjustable="box")
    ax.set_title("Evolute via osculating circle and center of curvature")
    ax.set_xlabel("x")
    ax.set_ylabel("y")

    # Plot full curve
    ax.plot(xs, ys, lw=1.5, label="curve")

    # Artists for animation
    moving_point, = ax.plot([], [], "o", ms=6, label="point on curve")
    normal_line, = ax.plot([], [], lw=1.2, alpha=0.8, label="normal")
    center_point, = ax.plot([], [], "o", ms=6, label="center of curvature")
    evolute_trace, = ax.plot([], [], lw=1.8, label="evolute")

    circle_artist = Circle((0, 0), radius=1.0, fill=False, lw=1.2, alpha=0.8)
    ax.add_patch(circle_artist)

    evolute_x, evolute_y = [], []

    # Set plot limits with margin
    xmin, xmax = np.nanmin(xs), np.nanmax(xs)
    ymin, ymax = np.nanmin(ys), np.nanmax(ys)
    xpad = 0.15 * (xmax - xmin + 1e-9)
    ypad = 0.15 * (ymax - ymin + 1e-9)
    ax.set_xlim(1.5 * xmin - xpad, 1.5 * xmax + xpad)
    ax.set_ylim(1.5 * ymin - ypad, 1.5 * ymax + ypad)

    ax.legend(loc="best")

    # Choose animation frames
    frame_indices = np.linspace(0, len(ts) - 1, 300).astype(int)

    def init():
        moving_point.set_data([], [])
        normal_line.set_data([], [])
        center_point.set_data([], [])
        evolute_trace.set_data([], [])
        circle_artist.center = (0, 0)
        circle_artist.radius = 1.0
        return moving_point, normal_line, center_point, evolute_trace, circle_artist

    def update(frame_idx):
        i = frame_indices[frame_idx]
        t = ts[i]

        x = float(fx(t))
        y = float(fy(t))
        dx = float(fx1(t))
        dy = float(fy1(t))
        ddx = float(fx2(t))
        ddy = float(fy2(t))

        speed = np.hypot(dx, dy)
        if not np.isfinite(speed) or speed < 1e-10:
            return moving_point, normal_line, center_point, evolute_trace, circle_artist

        denom = dx * ddy - dy * ddx
        if abs(denom) < 1e-10:
            # Near an inflection or singular point; skip osculating circle and normal segment
            moving_point.set_data([x], [y])
            return moving_point, normal_line, center_point, evolute_trace, circle_artist

        # Center of curvature
        center, radius = curvature_center(x, y, dx, dy, ddx, ddy)
        if center is None or not np.isfinite(radius) or radius <= 0:
            moving_point.set_data([x], [y])
            return moving_point, normal_line, center_point, evolute_trace, circle_artist

        cx, cy = center

        # Unit normal direction (chosen to point toward the curvature center)
        nx = (cx - x) / radius
        ny = (cy - y) / radius

        # Draw the normal from the curve point to the center of curvature.
        # This segment has length equal to the curvature radius.
        normal_line.set_data([x, cx], [y, cy])

        # Point on curve
        moving_point.set_data([x], [y])

        # Center of curvature (evolute point)
        center_point.set_data([cx], [cy])
        evolute_x.append(cx)
        evolute_y.append(cy)
        evolute_trace.set_data(evolute_x, evolute_y)

        # Osculating circle
        circle_artist.center = (cx, cy)
        circle_artist.radius = radius

        return moving_point, normal_line, center_point, evolute_trace, circle_artist

    ani = FuncAnimation(
        fig,
        update,
        frames=len(frame_indices),
        init_func=init,
        interval=30,
        blit=True,
        repeat=True
    )

    plt.show()
    ani.save("ellipse.gif", writer="pillow", fps=60)


if __name__ == "__main__":
    main()