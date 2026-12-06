import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

# Logarithmic spiral
a = 0.35
b = 0.22

#figure setup
fig, ax = plt.subplots(figsize=(10, 10))

#spiral line if needed
theta_spiral = np.linspace(0.0, 7.5 * np.pi, 1200)
r_spiral = a * np.exp(b * theta_spiral)
x_spiral = r_spiral * np.cos(theta_spiral)
y_spiral = r_spiral * np.sin(theta_spiral)

#spiral_line, = ax.plot(x_spiral, y_spiral, lw=2.5, color="black", alpha=0.9)

ax.set_aspect("equal", adjustable="box")
ax.axis("off")
#plt.pause(1.0)  # show the spiral briefly, figure out how to control

#spiral_line.remove()

#osculating circles
#change last value if needed for more circles
theta_vals = np.linspace(0.5, 7.0 * np.pi, 500)

all_x = []
all_y = []

for t in theta_vals:
    r = a * np.exp(b * t)
    px = r * np.cos(t)
    py = r * np.sin(t)

    #first derivative
    dx = r * (b * np.cos(t) - np.sin(t))
    dy = r * (b * np.sin(t) + np.cos(t))

    #second derivative
    ddx = r * ((b**2 - 1) * np.cos(t) - 2 * b * np.sin(t))
    ddy = r * ((b**2 - 1) * np.sin(t) + 2 * b * np.cos(t))

    #curvature
    speed2 = dx**2 + dy**2
    cross = dx * ddy - dy * ddx
    kappa = cross / (speed2 ** 1.5)

    speed = np.sqrt(speed2)
    nx = -dy / speed
    ny = dx / speed

    rho = 1.0 / kappa
    cx = px + rho * nx
    cy = py + rho * ny

    radius = abs(rho)

    #draw circles
    ax.add_patch(
        Circle((cx, cy), radius, fill=False, lw=1.0, alpha=0.22)
    )

    #track bounds so the plot frame fits correctly
    all_x.extend([cx - radius, cx + radius])
    all_y.extend([cy - radius, cy + radius])

#window size
pad = 0.08 * max(max(all_x) - min(all_x), max(all_y) - min(all_y))
ax.set_xlim(min(all_x) - pad, max(all_x) + pad)
ax.set_ylim(min(all_y) - pad, max(all_y) + pad)

plt.show()