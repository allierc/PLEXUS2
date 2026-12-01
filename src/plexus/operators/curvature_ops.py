"""cell_curvature[umbrella]: the curvature of a sheet of cells at each cell, written into a cell block, so a training can compare it with a target's.

    umbrella_curvature(X, edge_index, alive)   the estimate itself, differentiable in the cells' positions
    contact_edges(P, owner, reach)             the touching pairs of cell_neighbours[point_contact], from points (numpy; for a stored or played run)
    cell_curvature[umbrella]                   writes it into a cell block every tick

exp08 (2026-11-21, Cedric: "the four metrics that we plot now should be the ones used in the loss of the training"): the comparison movie plots the curvature of
target and model by ONE estimator (curvature_cells' umbrella curvature over the cells a cell touches). The same number is written here by the model at every
tick, and by play_model[mesh_cells] into the target (`curvature_block`), so a slot_mse term reads both.
"""
from __future__ import annotations

import numpy as np
import torch

from plexus.models.base import Structural
from plexus.models.registry import register_operator


def contact_edges(P, owner, reach):
    """The touching pairs of cell_neighbours[point_contact]: cells c != d with a point of c and a point of d closer than `reach` -> [2, E] int64, both directions.
    `P` [m, 3] the live points, `owner` [m] each point's cell."""
    from scipy.spatial import cKDTree
    pairs = cKDTree(P).query_pairs(float(reach), output_type="ndarray")
    a, b = owner[pairs[:, 0]], owner[pairs[:, 1]]
    k = a != b
    if not k.any():
        return np.zeros((2, 0), np.int64)
    e = np.unique(np.stack([a[k], b[k]], 1), axis=0)
    return np.concatenate([e, e[:, ::-1]], 0).T.astype(np.int64)


def _plane_normals(X, s_t, d_t, deg, c0):
    """The unit normal of the plane fitted through each cell and the cells it touches, turned away from `c0` -> [n, 3] (0 for a cell that touches none), ON THE
    TAPE of `X`. ONE batched eigen-decomposition of the 3 x 3 scatter matrices (the direction of least spread), in place of a Python loop of one SVD per cell:
    curvature_cells' loop was 11 ms of every tick at 400 cells (exp08, 2026-11-20). The gradient passes through the normal: with it held fixed the gradient of
    the curvature had the WRONG SIGN on an irregular sheet (0.146 against the finite difference -0.183, the first run of the test), because the neighbours'
    mean lies off the cell along the sheet too, and turning the normal changes the bracket at first order. A cell with ONE touching cell has no plane: the
    loop's rule is kept (the direction across the pair and the z axis). Only cells with two or more touching cells enter the decomposition: its backward
    pass divides by the gaps between eigenvalues, and a cell with none has three equal ones."""
    n = X.shape[0]
    Xd = X.double()
    S1 = torch.zeros(n, 3, device=X.device, dtype=torch.float64).index_add_(0, s_t, Xd[d_t])
    S2 = torch.zeros(n, 3, 3, device=X.device, dtype=torch.float64).index_add_(0, s_t, Xd[d_t][:, :, None] * Xd[d_t][:, None, :])
    N = deg + 1.0
    mean = (Xd + S1) / N[:, None]
    C = Xd[:, :, None] * Xd[:, None, :] + S2 - N[:, None, None] * mean[:, :, None] * mean[:, None, :]
    out = torch.zeros(n, 3, device=X.device, dtype=torch.float64)
    many = torch.nonzero(deg >= 2).flatten()
    if many.numel():
        v = torch.linalg.eigh(C[many])[1][:, :, 0]                     # eigenvalues ascending: column 0 is the direction of least spread
        out = out.index_copy(0, many, v)
    one = torch.nonzero(deg == 1).flatten()
    if one.numel():
        d = S1[one] - Xd[one]
        d = d / d.norm(dim=1, keepdim=True).clamp(min=1e-12)
        z = torch.tensor([0.0, 0.0, 1.0], device=X.device, dtype=torch.float64).expand_as(d)
        out = out.index_copy(0, one, torch.linalg.cross(d, z))
    sign = torch.where((out.detach() * (Xd.detach() - c0)).sum(1) < 0.0, -1.0, 1.0)
    out = out * sign[:, None]
    return (out / out.norm(dim=1, keepdim=True).clamp(min=1e-12)).to(X.dtype)


def umbrella_curvature(X, edge_index, alive, centre=None):
    """THE CURVATURE OF A SHEET OF CELLS AT EACH CELL -> [n] (0 for a cell that is not alive or touches none). `X` [n, 3] the cells' positions (a tensor: the
    tape is kept), `edge_index` [2, E] the touching pairs (receiver first), `alive` [n] bool.

        H_j = -2 (mean_k x_k - x_j) . n_j / L_j^2

    over the cells k touching j: L_j the mean distance to them, n_j the unit normal of the plane fitted (SVD) through j and its touching cells, turned away from
    the body's centre (`centre`, default the mean of the alive cells). The number of cell_chem_from_shape[curvature_cells] (1 / R on a sphere of radius R). The
    gradient passes through the positions in the bracket, in L and in the normal (only which way the normal points, in or out, is taken as given)."""
    n = int(X.shape[0])
    dev, dt = X.device, X.dtype
    out = torch.zeros(n, device=dev, dtype=dt)
    ei = edge_index.detach().cpu().numpy() if torch.is_tensor(edge_index) else np.asarray(edge_index)
    al = alive.detach().cpu().numpy().astype(bool) if torch.is_tensor(alive) else np.asarray(alive, bool)
    if ei.size == 0:
        return out
    src, dst = ei[0].astype(np.int64), ei[1].astype(np.int64)
    keep = al[src] & al[dst]
    src, dst = src[keep], dst[keep]
    if not len(src):
        return out
    deg = np.bincount(src, minlength=n).astype(np.float64)
    al_t = torch.as_tensor(al, device=dev)
    c0 = X.detach().double()[al_t].mean(0) if centre is None else torch.as_tensor(np.asarray(centre, np.float64), device=dev)
    s_t, d_t = torch.as_tensor(src, device=dev), torch.as_tensor(dst, device=dev)
    nrm = _plane_normals(X, s_t, d_t, torch.as_tensor(deg, device=dev), c0)
    deg_t = torch.as_tensor(deg, device=dev, dtype=dt).clamp(min=1.0)
    nb = torch.zeros(n, 3, device=dev, dtype=dt).index_add_(0, s_t, X[d_t]) / deg_t[:, None]
    L = torch.zeros(n, device=dev, dtype=dt).index_add_(0, s_t, (X[d_t] - X[s_t]).norm(dim=1)) / deg_t
    H = -2.0 * ((nb - X) * nrm).sum(1) / (L * L).clamp(min=1e-12)
    has = torch.as_tensor((deg > 0) & al, device=dev)
    return torch.where(has, H, out)


@register_operator("cell_curvature", model="umbrella", family="cell", set="cell", kind="structural",
                   title="write the curvature of the sheet at each cell into a cell block",
                   equation=r"""$$H_j=-\frac{2\,\big(\overline{\mathbf x}_k-\mathbf x_j\big)\cdot\mathbf n_j}{L_j^{2}}$$""")
class CellCurvatureUmbrella(Structural):
    r"""the curvature of a sheet of cells at each cell, written into a cell block at every tick, so a loss can read it beside a target's (exp08: one estimator for the model and the target).
    cell -> cell: reads the cells' `pos` and `edge_index` (cell_neighbours[point_contact]); writes `block` (width 1): H_j, 0 for a cell that touches none.

        H_j=-\frac{2\,\big(\overline{\mathbf x}_k-\mathbf x_j\big)\cdot\mathbf n_j}{L_j^{2}}
        x_j            the cell's position (the mean of its points, aggregate_centroid)
        \bar x_k       the mean position of the cells it touches
        n_j            the unit normal of the plane fitted through the cell and the cells it touches, turned away from the body's centre
        L_j            the mean distance to the cells it touches
        H_j            the curvature, per length: 1 / R on a sphere of radius R, above it where the sheet bulges out more, below where it is flatter

    The gradient reaches the positions through the bracket, L and the normal.
    Reference: Okuda, S. et al. (2018). Sci. Rep. 8:2386 (the curvature the vertex vesicle's chemistry reads); Plexus exp08 (this work, 2026-11-21)."""
    EXPLAIN = (
        r"The curvature of the sheet of cells at each cell, by the umbrella estimate curvature_cells uses: how far the mean position of the touching cells lies "
        r"behind the cell along the sheet's normal, over the squared spacing. Written into a cell block every tick so a training can compare it with the same "
        r"number of a target."
    )
    PARAM_UNITS = {}
    SYMBOLS = {'H_j': 'the curvature at cell j, per length', 'x_j': "the cell's position", '\\bar x_k': 'the mean position of the cells it touches',
               'n_j': 'the unit normal of the sheet at the cell', 'L_j': 'the mean distance to the cells it touches'}
    SUPPORTED_DIMS = [3]
    DIFFERENTIABLE = True
    MAY_MUTATE_INTEGRATED_STATE = True
    REQUIRES_PARAMS = []
    PARAM_ROLES = {"block": "cell_block_receiving_the_curvature"}
    MECHANISM_TAGS = ["curvature", "geometry", "readout"]
    REFERENCE = "Okuda, S. et al. (2018). Sci. Rep. 8:2386; Plexus exp08 (this work, 2026-11-21)."

    def __init__(self, params, device="cpu"):
        super().__init__(params, device)
        self.at = params.get("_at", "cell")
        self.block = str(params.get("block", "curv"))

    def forward(self, H, mask=None):
        C = H.level(self.at)
        if self.block not in C.state_schema:
            raise ValueError(f"cell_curvature[umbrella]: the cell set `{self.at}` has no `{self.block}` block")
        if C.state.dim() != 2:
            raise ValueError(f"cell_curvature[umbrella]: a batched run (state {tuple(C.state.shape)}) is not implemented: one body per run")
        a = C.state_schema[self.block][0]
        p0, p1 = C.state_schema["pos"]
        ei = getattr(C, "edge_index", None)
        cs = C.state.clone()
        if ei is None or ei.numel() == 0:
            cs[:, a] = 0.0
        else:
            cs[:, a] = umbrella_curvature(C.state[:, p0:p1], ei, C.occ.reshape(-1) > 0.5).to(cs.dtype)
        C.state = cs
        return {}
