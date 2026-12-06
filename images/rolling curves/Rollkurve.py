import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation



# funktionen um bogenlänge zu behandeln
def arc_length_sample(points):  
    """points: (N,2) array. Returns cumulative arc-length array s (same length)."""
    diffs = np.diff(points, axis=0)  #diskrete differenzen
    d = np.hypot(diffs[:,0], diffs[:,1]) #hypotenusen längen
    s = np.concatenate(([0.0], np.cumsum(d))) 
    return s

def interp_point(points, s_sample, s_query):
    """Linear interpolation of points by arc-length.
       points: (N,2), s_sample: (N,), s_query: scalar or array -> (M,2)"""
    s_query = np.atleast_1d(s_query)
    x = np.interp(s_query, s_sample, points[:,0])
    y = np.interp(s_query, s_sample, points[:,1])
    return np.vstack((x,y)).T

#funktion um tangenten numerisch zu berechnen
def tangent_at(points, s_sample, s_query, eps=1e-3):
    # numeric tangent: (p(s+eps)-p(s-eps)) / (2 eps)
    s_query = np.atleast_1d(s_query)
    s_plus = np.clip(s_query + eps, s_sample[0], s_sample[-1])
    s_minus = np.clip(s_query - eps, s_sample[0], s_sample[-1])
    p_plus = interp_point(points, s_sample, s_plus)
    p_minus = interp_point(points, s_sample, s_minus)
    tang = p_plus - p_minus
    norms = np.linalg.norm(tang, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (tang / norms).squeeze()

#rotation of a pointcloud by an angle
def rotate(points, angle):
    c = np.cos(angle); s = np.sin(angle)
    R = np.array([[c, -s],[s, c]])
    return points.dot(R.T)

#hier kurven  für die rollkurve, f...fixiert, r...rollend
#möglicherweise könnte hier auch eine funktion eingelesen werden

def f_func_(t):
    # t in [0,1], sine
    x = 5.0 * t
    y = 1.5 * np.sin(2*np.pi*(t*2.0))
    return np.vstack((x,y)).T

def f_func__(t):
    # line
    x = 5.0 * t
    y = 0.0 * t
    return np.vstack((x,y)).T

def f_func(t):
    #circle
    x = np.cos(4*np.pi*t)   
    y = np.sin(4*np.pi*t)
    return np.vstack((x,y)).T


def r_func_(u):
    # u in [0,1]
    x = 2.0 * np.cos(2*np.pi*u) + 0.5*np.cos(6*np.pi*u)
    y = 2.0 * np.sin(2*np.pi*u) - 0.5*np.sin(6*np.pi*u)
    # shift so that r(0) at origin (optional)
    return np.vstack((x,y)).T

def r_func(u):
    # circle
    x = 0.25*np.cos(8*np.pi*u)
    y = 0.25*np.sin(8*np.pi*u)
    return np.vstack((x,y)).T 

def r_func__(t):
    # line
    x = 10.0 * t
    y = 0.0 * t
    return np.vstack((x,y)).T


#sample size und unit speed

Nf = 2000
Nr = 1500
tf = np.linspace(0, 1, Nf)
tr = np.linspace(0, 1, Nr)
F_pts = f_func(tf)
R_pts = r_func(tr)

sF = arc_length_sample(F_pts)
sR = arc_length_sample(R_pts)

Lmax = min(sF[-1], sR[-1])  

#alternative punkte weil manchmal sinnvoll für rechengeschwindigkeit
R_dense_t = np.linspace(0, 1, 800)
R_dense_pts = r_func(R_dense_t)


track_param = 0.1
track_s = np.interp(track_param, tr, sR)  


#plot initialisieren. f plotten
fig, ax = plt.subplots(figsize=(9,5))
ax.set_aspect('equal', 'box')
ax.plot(F_pts[:,0], F_pts[:,1], color='tab:gray', lw=1.4)

base_line, = ax.plot([], [], color='tab:blue', lw=1.5)
trail_line, = ax.plot([], [], color='tab:red', lw=1.2)
rolling_line = [ax.plot([], [], color=(0.7, 0.7, 1.0), alpha=0.6)[0] for _ in range(8)]
tracked_dot, = ax.plot([], [], marker='o', markersize=4, color='green', zorder=7)

#limits für bildfenster
pad = 1.0
xmin = min(F_pts[:,0].min(), R_dense_pts[:,0].min()) - pad
xmax = max(F_pts[:,0].max(), R_dense_pts[:,0].max()) + pad
ymin = min(F_pts[:,1].min(), R_dense_pts[:,1].min()) - pad
ymax = max(F_pts[:,1].max(), R_dense_pts[:,1].max()) + pad
ax.set_xlim(xmin, xmax)
ax.set_ylim(ymin, ymax)

#animations parameter
frames = 600
s_values = np.linspace(0.0, Lmax, frames)

#rollkurve initiolisieren
roulette = []

def init():
    base_line.set_data([], [])
    trail_line.set_data([], [])
    tracked_dot.set_data([], [])
    return [base_line, trail_line, tracked_dot] + rolling_line

#update funktion für animation
def update(i):
    s_f_cur = s_values[i]
    # berührungspunkt auf f
    p_f = interp_point(F_pts, sF, s_f_cur)[0]
    T_f = tangent_at(F_pts, sF, s_f_cur)
    # berührungspunkt auf r, da arrays gleich durchlafen werden "rutscht" die kurve nicht
    s_r_cur = s_f_cur  # durchlaufrichtung, zum umkehren vorzeichen ändern
    p_r = interp_point(R_pts, sR, s_r_cur)[0]
    T_r = tangent_at(R_pts, sR, s_r_cur)

    # rotation berechnen, damit r in richtung tangente von f zeigt
    ang_r = np.arctan2(T_r[1], T_r[0])
    ang_f = np.arctan2(T_f[1], T_f[0])
    phi = ang_f - ang_r
    
    R_rot = rotate(R_dense_pts, phi)          # dichte punkte von r rotieren weil effizienter
    p_r_rot = rotate(np.array([p_r]), phi)[0]
    trans = p_f - p_r_rot
    R_transformed = R_rot + trans
    
    base_line.set_data(F_pts[:,0], F_pts[:,1])
    base_line.set_color('tab:gray')
    
    #rollende kurve plotten
    rolling_line[0].set_data(R_transformed[:,0], R_transformed[:,1])
    rolling_line[0].set_alpha(1.0)
    rolling_line[0].set_color('tab:blue')
    
    
    #tracked point:
    p_tracked_local = interp_point(R_pts, sR, track_s)[0]
    p_tracked_world = rotate(np.array([p_tracked_local]), phi)[0] + trans
    roulette.append(p_tracked_world.copy())
    roulette_arr = np.array(roulette)
    trail_line.set_data(roulette_arr[:,0], roulette_arr[:,1])
    
    tracked_dot.set_data(p_tracked_world[0], p_tracked_world[1])
    
    return [base_line, trail_line, tracked_dot] + rolling_line


anim = FuncAnimation(fig, update, frames=frames, init_func=init, blit=True, interval=30)
anim.save('rolling_curve.gif', writer='pillow', fps=900//30)

plt.show()