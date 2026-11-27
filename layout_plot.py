##############################################################################
## H I N W E I S:
## NUR ZUR UNTERSTÜTZENDEN VISUALISIERUNG VON: _layout_ops.py
## NICHT TEIL DES LERNSPEKTRUMS
##############################################################################

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.widgets import Button
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

plt.ion()

# GLOBAL STATE
_history      = []
_index        = -1
_fig          = None
_ax           = None
_ax_btn       = None
_btn_state    = {'action': None}
_default_view = {'elev': None, 'azim': None}   # wird nach erstem Draw befüllt
_current_view = {'elev': None, 'azim': None}
_initial_view = None

# VIEW HELPERS
def _set_action(act):
    _btn_state['action'] = act

def _read_view():
    if _ax is None:
        return _current_view.copy()
    return {
        'elev': _ax.elev,
        'azim': _ax.azim,
        'roll': getattr(_ax, 'roll', 0),
        'dist': getattr(_ax, 'dist', 10),
    }

def _cache_view():
    global _current_view
    if _ax is None:
        return
    try:
        _current_view = _read_view()
    except Exception:
        pass

def _apply_view(view):
    if _ax is None or view.get('elev') is None:
        return
    try:
        roll = view.get('roll', 0)
        try:
            _ax.view_init(elev=view['elev'], azim=view['azim'], roll=roll)
        except TypeError:
            _ax.view_init(elev=view['elev'], azim=view['azim'])
        if view.get('dist') is not None:
            try:
                _ax.dist = view['dist']
            except Exception:
                pass
    except Exception:
        pass

def _reset_view(event):
    global _current_view
    if _initial_view is not None:
        _current_view = _initial_view.copy()
    _apply_view(_current_view)
    _fig.canvas.draw_idle()

# DRAW (originale Plot-Logik — unverändert)
def _draw_frame(data, view):
    global _ax, _ax_btn

    obj   = data['obj']
    title = data['title']

    X   = np.asarray(obj, dtype=float)
    X   = np.atleast_1d(X)
    shp = np.array(X.shape, dtype=int)
    d   = int(shp.size)

    sqr_alpha = 0.10 / max(1, d)
    lin_alpha = 0.05

    I = np.indices(shp).reshape(d, -1)
    k = np.arange(d)[::-1]
    p = (k % 3)
    beta = 1.7
    s   = beta ** k
    sig = (1 - 2*(k % 2))

    M = np.zeros((3, d), float)
    if d > 0:
        M[p, np.arange(d)] = sig * s
    P3 = M @ I if d > 0 else np.zeros((3, 0))

    if P3.size:
        P3 -= P3.min(axis=1, keepdims=True)
        rng = np.ptp(P3, axis=1, keepdims=True) + 1e-12
        P3 /= rng

    Xv = X.reshape(-1)
    C  = (Xv - np.nanmin(Xv)) / (np.nanmax(Xv) - np.nanmin(Xv) + 1e-12)

    # figure aufräumen aber wiederverwenden
    _fig.clear()
    _fig.suptitle(title, color='white', fontsize=18)
    _fig.patch.set_facecolor('black')

    _ax = _fig.add_subplot(111, projection="3d")
    _ax.set_facecolor('black')
    for axis in (_ax.xaxis, _ax.yaxis, _ax.zaxis):
        axis.pane.set_facecolor((0,0,0,0))
        axis.pane.set_edgecolor((0,0,0,0))
    _ax.grid(False)
    _ax.set_xticks([]); _ax.set_yticks([]); _ax.set_zticks([])
    _ax.set_xlabel(""); _ax.set_ylabel(""); _ax.set_zlabel("")

    sc = _ax.scatter(P3[0], P3[1], P3[2], c=C, cmap=cm.viridis,
                     s=9, depthshade=True, alpha=1.0)

    F = int(shp[-1]) if d > 0 else 0
    if F > 0:
        try:
            lines = P3.T.reshape(*shp, 3).reshape(-1, F, 3)
            L  = max(1, lines.shape[0])
            lw = float(np.clip(60.0 / (np.sqrt(L) + 1.0), 0.2, 1.5))
            for seg in lines:
                _ax.plot(seg[:,0], seg[:,1], seg[:,2],
                         lw=lw, color='white', alpha=lin_alpha)
        except ValueError:
            pass

    if d >= 3:
        jf = np.arange(max(1, d), dtype=float)
        base_col = np.stack([
            0.20 + 0.60 * (jf / max(1.0, (d-1)+1e-12)),
            0.30 + 0.50 * (1.0 - jf / max(1.0, (d-1)+1e-12)),
            0.82 - 0.62 * (jf / max(1.0, (d-1)+1e-12))
        ], axis=1)
        global_min = np.zeros(3); global_max = np.ones(3)
        for j in range(d):
            a = int(p[j]); b = int((a+1) % 3); c_= int((a+2) % 3)
            Dj = int(shp[::-1][j])
            if Dj <= 0:
                continue
            boundaries = np.linspace(0.0, 1.0, Dj + 1)
            col   = np.clip(base_col[j % base_col.shape[0]], 0, 1)
            inset = 0.0
            min_b = global_min[b] + inset; max_b = global_max[b] - inset
            min_c = global_min[c_] + inset; max_c = global_max[c_] - inset
            for pos in boundaries:
                quad = np.zeros((4, 3), float)
                quad[:, a] = pos
                quad[:, b] = [min_b, min_b, max_b, max_b]
                quad[:, c_] = [min_c, max_c, max_c, min_c]
                if pos not in boundaries[1:-1]:
                    _ax.add_collection3d(Poly3DCollection(
                        [quad], alpha=sqr_alpha,
                        facecolor=col, edgecolor="none", zorder=0
                    ))

    cb = _fig.colorbar(sc, ax=_ax, shrink=0.8, pad=0.02)
    cb.outline.set_visible(False)
    cb.ax.set_facecolor('black')
    cb.ax.tick_params(colors='white')
    for spine in cb.ax.spines.values():
        spine.set_visible(False)

    # view wiederherstellen oder default setzen
    if view.get('elev') is not None:
        _apply_view(view)
    else:
        N    = float(P3.shape[1]) if P3.size else 0.0
        elev = float(20 + 15*np.tanh(N/2000.0))
        azim = float(35 + 25*np.tanh(N/3000.0))
        _ax.view_init(elev=elev, azim=azim)

    _ax.set_box_aspect((1, 1, 1))

    # buttons neu zeichnen
    ax_reset = _fig.add_axes([0.30, 0.02, 0.17, 0.05])
    ax_back  = _fig.add_axes([0.50, 0.02, 0.17, 0.05])
    ax_next  = _fig.add_axes([0.69, 0.02, 0.17, 0.05])

    btn_reset = Button(ax_reset, 'Reset View', color='#222', hovercolor='#444')
    btn_back  = Button(ax_back,  '<< Zurück',  color='#222', hovercolor='#444')
    btn_next  = Button(ax_next,  'Weiter >>',  color='#222', hovercolor='#444')

    for b in [btn_reset, btn_back, btn_next]:
        b.label.set_color('w')
        for spine in b.ax.spines.values():
            spine.set_color('#40b3ff')

    btn_reset.on_clicked(_reset_view)
    btn_back.on_clicked(lambda e: (_cache_view(), _set_action('back')))
    btn_next.on_clicked(lambda e: (_cache_view(), _set_action('next')))

    _fig._btns = [btn_reset, btn_back, btn_next]
    _fig.canvas.draw_idle()

# MAIN PLOT FUNCTION
def _plot(obj, title=""):
    global _fig, _ax, _history, _index, _current_view, _initial_view

    print("-" * 100)
    print(title.split(":")[0].strip())
    print(title.split(":")[1].strip())

    _history.append({'obj': np.asarray(obj, dtype=float).copy(), 'title': title})
    _index = len(_history) - 1

    # fenster einmalig erstellen
    if _fig is None or not plt.fignum_exists(_fig.number if _fig else -1):
        _current_view = {'elev': None, 'azim': None}
        _initial_view = None
        _fig = plt.figure("tensor3d_viewer", figsize=(9, 7))

    # navigation loop
    while True:
        _draw_frame(_history[_index], _current_view)

        # nach erstem draw initial view cachen
        if _initial_view is None and _ax is not None:
            _initial_view = _read_view()
            if _current_view.get('elev') is None:
                _current_view = _initial_view.copy()

        _btn_state['action'] = None
        plt.show(block=False)

        while _btn_state['action'] is None:
            plt.pause(0.02)
            if not plt.fignum_exists(_fig.number):
                return

        if _btn_state['action'] == 'next':
            if _index == len(_history) - 1:
                break
            _index += 1
        elif _btn_state['action'] == 'back' and _index > 0:
            _index -= 1





