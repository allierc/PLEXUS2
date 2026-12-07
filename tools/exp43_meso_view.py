#!/usr/bin/env python
"""exp43 agent and field scales: a Plexus run of `motor_transport[anchor_spring]` (sets tubule + motor) or of `motor_field_transport` (one 5-channel grid) as
the paper's look -- KIF5B magenta, NCD cyan, additive on black -- at left as a microscope sees the motors, at right with the microtubules (green), archived as
a step of experiments/exp43_taxol_bundles (the watcher).

    python tools/exp43_meso_view.py active_matter/exp43_agent_v1 --why "..." [--fps 20] [--no-archive] [--replace N]
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import time

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
os.environ.setdefault("PLEXUS_BUILDER", os.path.join(REPO, "experiments", "exp43_taxol_bundles"))
MAGENTA, CYAN = np.array([1.0, 0.0, 1.0]), np.array([0.0, 0.9, 1.0])
GREEN_LINE, GREEN_TOP = "#1B5E20", np.array([0.26, 0.63, 0.28])
LABEL_PT = 32                                        # 44 px on the 1920 px frame at dpi 100


def load(run):
    """(trajectory npz, spec dict)."""
    from plexus.paths import graphs_data_path
    d = graphs_data_path(run)
    with open(os.path.join(d, "spec.yaml")) as f:
        return np.load(os.path.join(d, "trajectory.npz"), allow_pickle=True), yaml.safe_load(f)


def row_times(g, rows, cap_key, cap_default):
    """Simulated time (s) of each recorded row, from the engine's recording stride."""
    nf, cap = int(g["n_frames"]), int(g.get(cap_key, cap_default))
    st = max(1, (nf + cap) // cap)
    ticks = sorted(set(range(0, nf + 1, st)) | {nf})
    return np.asarray(ticks[:rows], float) * float(g["dt"])


def microscope(X, typ, L, pix=0.1, psf_px=1.5):
    """Two blurred periodic motor-count images [2, nb, nb] (KIF5B, NCD), rows = y."""
    from scipy.ndimage import gaussian_filter
    nb = int(round(L / pix))
    return np.stack([gaussian_filter(np.histogram2d(X[typ == k, 1], X[typ == k, 0], bins=nb, range=[[0, L], [0, L]])[0], psf_px, mode="wrap") for k in (0, 1)])


def composite(I, top, gamma=1.0):
    """KIF5B magenta + NCD cyan, each scaled by its `top`, to the power gamma."""
    k, n = (np.clip(I[i] / top[i], 0, 1) ** gamma for i in (0, 1))
    return np.clip(k[..., None] * MAGENTA + n[..., None] * CYAN, 0, 1)


def tubule_lines(Xr, n, L):
    """Polylines [F', n, 2] of every chain and its periodic images that overlap the box, and their plus ends [F', 2]."""
    C = Xr.reshape(-1, n, 2).astype(np.float64)
    d = np.diff(C, axis=1)
    d -= L * np.round(d / L)
    U = np.concatenate([C[:, :1], C[:, :1] + np.cumsum(d, 1)], 1)
    U -= (np.floor(U.mean(1) / L) * L)[:, None]
    out = []
    for ox in (-L, 0.0, L):
        for oy in (-L, 0.0, L):
            V = U + np.array([ox, oy])
            keep = (V[..., 0].max(1) > 0) & (V[..., 0].min(1) < L) & (V[..., 1].max(1) > 0) & (V[..., 1].min(1) < L)
            out.append(V[keep])
    V = np.concatenate(out)
    return V, V[:, -1]


def numbers_agent(z, typ, L, r, n):
    """Bound share per type, pile-up at each end, mix unevenness over 2 um squares, tubule straightness at row r."""
    b = z["motor__bound"][r, :, 0] > 0.5
    s = z["motor__s"][r, :, 0]
    Lf = float(np.median(z["tubule__rest"][r, :, 0])) * (n - 1)
    out = {}
    for k, nm in ((0, "KIF5B"), (1, "NCD")):
        m = b & (typ == k)
        h = np.histogram(s[m], bins=10, range=(0, Lf))[0] / max(m.sum() / 10, 1)
        out[nm] = {"bound_share": round(float(m.sum() / (typ == k).sum()), 3), "minus_end": round(float(h[0]), 2), "plus_end": round(float(h[-1]), 2)}
    X = z["motor__pos"][r]
    nb = int(L / 2.0)
    kk, nn = (np.histogram2d(X[typ == k, 0], X[typ == k, 1], bins=nb, range=[[0, L], [0, L]])[0] for k in (0, 1))
    out["mix_unevenness_2um"] = round(float(((kk - nn) / np.maximum(kk + nn, 1)).std()), 3)
    V, _ = tubule_lines(z["tubule__pos"][r], n, L)
    out["tubule_length_um"] = round(Lf, 2)
    out["end_to_end_over_length"] = round(float(np.median(np.linalg.norm(V[:, -1] - V[:, 0], axis=1)) / Lf), 3)
    return out


def numbers_field(G):
    """Mix unevenness over the grid cells, KIF5B peak over its mean, tubule density range, for one row [5, N, N]."""
    ck, cn, rho = G[0], G[1], G[2]
    return {"mix_unevenness_cell": round(float(((ck - cn) / np.maximum(ck + cn, 1e-9)).std()), 3), "KIF5B_peak_over_mean": round(float(ck.max() / ck.mean()), 1),
            "tubule_um_per_um2_min_max": [round(float(rho.min()), 2), round(float(rho.max()), 2)]}


def render(run, mp4, png, fps=20, px=960):
    """Every stored row of `run` to `mp4`, its last row to `png`. Returns the rows, the times and the numbers at the first and last row."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    import imageio.v2 as iio

    z, spec = load(run)
    g = spec["general"]
    L = float(g["world"][0])
    grid = next((k for k in z.files if k.endswith("__grid")), None)
    if grid is None:
        n = int(next(o for o in spec["seed"] if o.get("model") in ("tubule_seeds", "bead_chains") and o.get("at", "tubule") == "tubule")["nodes"])
        pix = 0.1 if L >= 40 else L / 480
        typ = np.asarray(z["motor__node_type"]).reshape(-1).astype(int)
        rows = z["motor__pos"].shape[0]
        t = row_times(g, rows, "record_cap", 10000)
        tops = np.max([[np.percentile(I, 99.7) for I in microscope(z["motor__pos"][r], typ, L, pix=pix)] for r in np.linspace(0, rows - 1, min(rows, 12)).astype(int)], 0)
        nums = [numbers_agent(z, typ, L, r, n) for r in (0, rows - 1)]
    else:
        G = z[grid]
        rows = G.shape[0]
        t = row_times(g, rows, "field_record_cap", 256)
        seed = next(o for o in spec["seed"] if o.get("model") == "tubules_and_motors")
        tops = [2.0 * float(seed["kif"]), 2.0 * float(seed["ncd"])]
        rho_top = 2.0 * float(seed["tubules"]) * float(seed.get("length", 3.5))
        nums = [numbers_field(G[r]) for r in (0, rows - 1)]
    fig = plt.figure(figsize=(2 * px / 100, px / 100), dpi=100)
    fig.patch.set_facecolor("black")
    axl, axr = fig.add_axes([0, 0, 0.5, 1]), fig.add_axes([0.5, 0, 0.5, 1])
    w = iio.get_writer(mp4, fps=fps, codec="libx264", quality=8, macro_block_size=1, ffmpeg_params=["-pix_fmt", "yuv420p"])
    ext = [0, L, 0, L]
    for r in range(rows):
        for a in (axl, axr):
            a.clear(); a.set_axis_off(); a.set_xlim(0, L); a.set_ylim(0, L); a.set_aspect("equal"); a.set_facecolor("black")
        if grid is None:
            img = composite(microscope(z["motor__pos"][r], typ, L, pix=pix), tops, gamma=0.6)
            axl.imshow(img, extent=ext, origin="lower", interpolation="bilinear")
            axr.imshow(0.75 * img, extent=ext, origin="lower", interpolation="bilinear")
            V, tip = tubule_lines(z["tubule__pos"][r], n, L)
            axr.add_collection(LineCollection(V, colors=GREEN_LINE, linewidths=1.0))
            axr.plot(tip[:, 0], tip[:, 1], ".", color="white", ms=1.2)
        else:
            img = composite(G[r][:2].transpose(0, 2, 1), tops)
            axl.imshow(img, extent=ext, origin="lower", interpolation="bilinear")
            rr = np.clip(G[r][2].T / rho_top, 0, 1)
            axr.imshow(rr[..., None] * GREEN_TOP, extent=ext, origin="lower", interpolation="bilinear")
        axl.text(0.03 * L, 0.93 * L, f"t = {t[r]:.0f} s" if t[-1] >= 10 else f"t = {1e3 * t[r]:.0f} ms", color="white", fontsize=LABEL_PT)
        bar = 20.0 if L > 100 else 10.0 if L >= 30 else 2.0
        x1 = 0.97 * L - max(0.0, 0.12 * L - bar) / 2
        axr.plot([x1 - bar, x1], [0.05 * L] * 2, color="white", lw=4)
        axr.text(x1 - 0.5 * bar, 0.07 * L, f"{bar:g} µm", color="white", fontsize=LABEL_PT, ha="center")
        fig.canvas.draw()
        fr = np.asarray(fig.canvas.buffer_rgba())[..., :3]
        w.append_data(fr)
        if r == rows - 1:
            iio.imwrite(png, fr)
    w.close(); plt.close(fig)
    return {"rows": rows, "seconds": float(t[-1]), "first": nums[0], "last": nums[1], "kind": "agent" if grid is None else "field"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--why", default="")
    ap.add_argument("--fps", type=int, default=20)
    ap.add_argument("--no-archive", action="store_true")
    ap.add_argument("--replace", type=int, default=0)
    a = ap.parse_args()
    t0 = time.time()
    tmp_mp4, tmp_png = f"/tmp/exp43_meso_{os.getpid()}.mp4", f"/tmp/exp43_meso_{os.getpid()}.png"
    info = render(a.run, tmp_mp4, tmp_png, fps=a.fps)
    info["wall_s"] = round(time.time() - t0)
    if a.no_archive:
        print({"mp4": tmp_mp4, "png": tmp_png, **info}); return
    import gui_drive as gd
    i = a.replace if a.replace else gd._next_index()
    shutil.copy(tmp_png, gd._path("png", i)); shutil.copy(tmp_mp4, gd._path("mp4", i))
    from plexus.paths import graphs_data_path
    shutil.copy(graphs_data_path(a.run, "spec.yaml"), gd._path("spec", i))
    look = ("left: motors as a microscope sees them; right: the same with the microtubules green, plus ends white" if info["kind"] == "agent"
            else "left: the two motor densities; right: microtubule length density, green")
    with open(gd._path("why", i), "w") as f:
        f.write(f"time   {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"run    {a.run} (tools/exp43_meso_view.py, Plexus engine run; KIF5B magenta, NCD cyan; {look})\n")
        f.write(f"numbers {{'rows': {info['rows']}, 'seconds': {info['seconds']:.4g}, 'first': {info['first']}, 'last': {info['last']}, 'wall_s': {info['wall_s']}}}\n")
        f.write(f"why    {a.why}\n")
    gd.note(f"  exp43_meso_view {i:04d}  {a.run}  -- {'REDRAWN IN PLACE: ' if a.replace else ''}{a.why}")
    print({"index": i, **info})


if __name__ == "__main__":
    main()
