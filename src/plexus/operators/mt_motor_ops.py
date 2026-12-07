"""Space partitioning by microtubules and two opposite lipid-bound motors (Suresh, Silberzan et al. 2026, bioRxiv 10.64898/2026.11.26.769438; the
mechanism of Utzschneider et al. 2024, PNAS 121 e2406985121): rigid microtubules lying on a supported lipid bilayer, a plus-end motor (KIF5B) and a minus-end
motor (NCD) anchored in the bilayer, which diffuse when free, bind a microtubule they lie under, walk along it, push it the opposite way, and detach. The motors
cannot leave the patterned patch (an ellipse, a disc when a = b); the microtubules can.

    seed_positions[mt_motor_patch]   microtubules (centre, angle, length) and free motors scattered over the patch
    motor_transport[lipid_tug]       one time step of the motors (diffusion, binding, walking, unbinding) and of the microtubules they push (force balance)

the agent scale (the paper's Cytosim rules, 1 ms steps, microtubules as node chains in a periodic box):

    seed_positions[tubule_seeds]          short microtubule seeds as node chains, free motors
    filament_mechanics[growing_chain]     overdamped chains: segment springs, bending, steric repulsion, growth slowed by compression
    motor_transport[anchor_spring]        membrane-anchored motors with one hand on a link spring: diffuse, bind, walk, pull, detach under load

the field scale (those rules averaged, five channels on a periodic grid):

    seed_field[tubules_and_motors]        tubule length and polarity densities, Poisson motor densities
    motor_field_transport[mean_agent_rules]  motors walk along the mean tangent, microtubules glide the other way

Units: length um, time s; a motor's drag `gamma` and a microtubule's drag per length `gamma_mt` share one arbitrary force unit, only their ratios matter.
"""
from __future__ import annotations

import math

import numpy as np
import torch

from plexus.models.base import Exchange, FieldUpdate, Lateral, Seed, Structural
from plexus.models.registry import register_operator

MOTORS = ("KIF5B", "NCD")


def _inside(X, c, ab):
    """Bool [n]: is each 2D point inside the ellipse of centre c and half axes ab."""
    return (((X - c) / ab) ** 2).sum(-1) <= 1.0


def _uniform_in(rng, n, c, ab):
    """n points uniform in the ellipse of centre c and half axes ab [n, 2]."""
    r = np.sqrt(rng.uniform(0.0, 1.0, n))
    t = rng.uniform(0.0, 2.0 * math.pi, n)
    return np.stack([c[0] + ab[0] * r * np.cos(t), c[1] + ab[1] * r * np.sin(t)], -1)


# ---- the seed ----------------------------------------------------------------------------------------------------------------------------------------------------
@register_operator("seed_positions", family="seed", set="particle", kind="seed", model="mt_motor_patch",
                   title="microtubules and free plus- and minus-end motors scattered over an elliptical lipid patch",
                   equation=r"""$$\frac{(x-c_x)^2}{a^2}+\frac{(y-c_y)^2}{b^2}\le 1$$""")
class SeedMtMotorPatch(Seed):
    r"""The patch is the ellipse of half axes (a, b) centred in the world. Microtubules: centres uniform in the patch, angles uniform, lengths `length` (um) with
    a relative spread `length_cv`. Motors: the motor set's particles (types KIF5B then NCD) uniform in the patch, all free.
    mt -> mt, motor: writes the microtubules' pos, angle and length, the motors' pos, bound (-1: free) and s.

        \frac{(x-c_x)^2}{a^2}+\frac{(y-c_y)^2}{b^2}\le 1
        a, b      `patch`, the half axes, um
        c         the world's centre

    Reference: Suresh, B., Silberzan, F. et al. (2026). bioRxiv 10.64898/2026.11.26.769438 (Fig. 1B, Fig. S1A)."""
    SUPPORTED_DIMS = [2]
    PARAM_UNITS = {"patch": "length", "length": "length"}
    SYMBOLS = {"a, b": "`patch`, the half axes", "c": "the world's centre"}
    PARAM_ROLES = {"patch": "ellipse_half_axes_um", "length": "microtubule_length_um", "length_cv": "relative_spread_of_lengths", "motors": "motor_set", "seed": "random_seed"}
    REQUIRES_PARAMS = ["patch"]

    def __init__(self, params, device="cpu"):
        super().__init__(params, device)
        self.at = params.get("_at", "mt")
        self.motors = params.get("motors", "motor")
        self.ab = np.asarray([float(v) for v in params["patch"]], float)
        self.length, self.cv = float(params.get("length", 5.0)), float(params.get("length_cv", 0.0))
        self.seed = int(params.get("seed", 1))

    def forward(self, H, mask=None):
        rng = np.random.default_rng(self.seed)
        c = 0.5 * np.asarray(torch.as_tensor(H.world_size[:2]).cpu(), float)
        M, Q = H.level(self.at), H.level(self.motors)
        nm, nq = M.state.shape[0], Q.state.shape[0]
        if list(getattr(Q, "type_names", []) or []) != list(MOTORS):
            raise ValueError(f"seed_positions[mt_motor_patch]: the set `{self.motors}` must declare the types {list(MOTORS)} in this order")
        dev, dt_ = M.state.device, M.state.dtype
        put = lambda P, name, v: P.state.__setitem__((slice(None), slice(*P.state_schema[name])), torch.as_tensor(np.asarray(v, float).reshape(P.state.shape[0], -1), device=dev, dtype=dt_))
        L = np.clip(self.length * (1.0 + self.cv * rng.standard_normal(nm)), 0.2 * self.length, None)
        put(M, "pos", _uniform_in(rng, nm, c, self.ab)); put(M, "angle", rng.uniform(-math.pi, math.pi, nm)); put(M, "length", L)
        put(Q, "pos", _uniform_in(rng, nq, c, self.ab)); put(Q, "bound", np.full(nq, -1.0)); put(Q, "s", np.zeros(nq))
        M.occ = torch.ones(nm, device=dev, dtype=dt_)
        Q.occ = torch.ones(nq, device=dev, dtype=dt_)
        return {}


# ---- the motors and the microtubules they push -------------------------------------------------------------------------------------------------------------------
@register_operator("motor_transport", model="lipid_tug", family="motility", set="particle", kind="structural",
                   title="lipid-bound plus- and minus-end motors diffuse, bind, walk and push the microtubules in a tug of war",
                   equation=r"""$$V_\parallel=\frac{F^{ext}_\parallel-\sum_{m}\gamma_m\sigma_m v_m}{\gamma_\parallel L+\sum_m\gamma_m},\qquad \dot s_m=\sigma_m v_m$$""")
class MotorTransportLipidTug(Structural):
    r"""One time step `dt` of the frame. A free motor diffuses (coefficient `diff`, um^2/s) and stays inside the patch (a step that leaves it is refused); a free
    motor lying within `capture` um of a microtubule binds it at the rate `k_on` of its type (one microtubule drawn among those in reach), at the arc position
    under it. A bound motor walks at `v` of its type toward its end (KIF5B to the plus end, sigma = +1; NCD to the minus end, sigma = -1), detaches at the rate
    `k_off` of its type, when its microtubule carries it out of the patch, and at the end it reaches: at once, or, with `k_end`, holding the end (no longer
    walking, only dragging) until it lets go at the rate `k_end` of its type (null: at once). Its lipid anchor is dragged through the bilayer with drag
    `gamma` of its type, so a microtubule moves along its axis at the velocity that balances its own drag, its motors' anchors and the steric push of the others:
    one motor type alone glides it at nearly v; both at the ends that suit them hold it in a tug of war. Across its axis and in rotation the bound anchors only
    resist. Microtubules repel within `steric` um (force `k_steric` at full overlap, falling linearly to 0), are `perp_drag` times draggier across than along
    their axis, and feel thermal kicks of energy `kT` (translation and rotation, through their drag plus their bound anchors'). Every `remove_every` s a
    microtubule whose centre lies outside the patch is removed (the paper's Cytosim event; 0: never).
    motor, mt -> motor, mt: rewrites the motors' pos, bound and s and the microtubules' pos and angle in place.

        V_\parallel=\frac{F^{ext}_\parallel-\sum_{m}\gamma_m\sigma_m v_m}{\gamma_\parallel L+\sum_m\gamma_m},\qquad \dot s_m=\sigma_m v_m
        V_\parallel     the microtubule's velocity along its plus-end direction
        F^{ext}         the steric force of the other microtubules
        \gamma_m        `gamma`, the drag of motor m's lipid anchor
        \sigma_m        +1 for KIF5B (plus end), -1 for NCD (minus end)
        v_m             `v`, the motor's walking speed along the microtubule
        \gamma_\parallel  `gamma_mt`, the microtubule's own drag per length
        L               the microtubule's length
        s_m             the motor's arc position from the microtubule's centre, plus end at +L/2

    Reference: Utzschneider, C. et al. (2024). PNAS 121, e2406985121 (force balance, Fig. 4); Suresh, B., Silberzan, F. et al. (2026). bioRxiv 10.64898/2026.11.26.769438."""
    SUPPORTED_DIMS = [2]
    PARAM_UNITS = {"patch": "length", "capture": "length", "steric": "length", "diff": "diffusivity"}
    SYMBOLS = {"V_\\parallel": "the microtubule's axial velocity", "F^{ext}": "the steric force", "\\gamma_m": "`gamma`, a motor anchor's drag",
               "\\sigma_m": "the motor's direction", "v_m": "`v`, the walking speed", "\\gamma_\\parallel": "`gamma_mt`, drag per length", "L": "the length",
               "s_m": "the motor's arc position"}
    PARAM_ROLES = {"rods": "microtubule_set", "patch": "ellipse_half_axes_um", "diff": "free_motor_diffusion_um2_per_s", "capture": "binding_reach_um",
                   "v": "walking_speed_per_type_um_per_s", "k_on": "binding_rate_per_type_per_s", "k_off": "unbinding_rate_per_type_per_s", "k_end": "end_release_rate_per_type_per_s",
                   "gamma": "anchor_drag_per_type", "gamma_mt": "microtubule_drag_per_length", "steric": "steric_range_um", "k_steric": "steric_stiffness",
                   "kT": "thermal_energy_pN_um", "perp_drag": "ratio_of_crosswise_to_lengthwise_drag", "seed": "random_seed", "add": "motors_switched_on_later_type_frame_count",
                   "remove_every": "seconds_between_removals_of_microtubules_outside_the_patch"}
    REQUIRES_PARAMS = ["patch"]

    def __init__(self, params, device="cpu"):
        super().__init__(params, device)
        self.at = params.get("_at", "motor")
        self.rods = params.get("rods", "mt")
        self.ab = [float(v) for v in params["patch"]]
        self.diff, self.capture = float(params.get("diff", 1.0)), float(params.get("capture", 0.05))
        per = lambda k, d: [float(x) for x in params.get(k, d)]
        self.v, self.k_on, self.k_off = per("v", [0.1, 0.03]), per("k_on", [2.0, 5.0]), per("k_off", [0.3, 2.0])
        self.gamma = per("gamma", [1.0, 1.0])
        ke = params.get("k_end", None)
        self.k_end = None if ke is None else [float("inf") if x is None else float(x) for x in ke]
        self.gamma_mt = float(params.get("gamma_mt", 0.2))
        self.steric, self.k_steric = float(params.get("steric", 0.1)), float(params.get("k_steric", 1.0))
        self.kT = float(params.get("kT", 0.0))
        self.perp = float(params.get("perp_drag", 1.0))
        self.seed = int(params.get("seed", 1))
        self.add = params.get("add", []) or []
        self.remove_every = float(params.get("remove_every", 0.0))
        self._g = None

    def forward(self, H, mask=None):
        Q, M = H.level(self.at), H.level(self.rods)
        dev, dt_ = Q.state.device, Q.state.dtype
        if self._g is None or self._g.device != dev:
            self._g = torch.Generator(device=dev).manual_seed(self.seed)
        g = self._g
        dt = float(getattr(H, "dt", 1.0))
        c = 0.5 * torch.as_tensor(H.world_size[:2]).to(dev, dt_)
        ab = torch.as_tensor(self.ab, device=dev, dtype=dt_)
        X = Q.get("pos").clone()
        b = torch.round(Q.get("bound")[:, 0]).long()
        s = Q.get("s")[:, 0].clone()
        typ = Q.node_type.long().to(dev)
        on = Q.occ > 0.5
        C, th, L = M.get("pos").clone(), M.get("angle")[:, 0].clone(), M.get("length")[:, 0]
        nm = C.shape[0]
        tick = int(getattr(H, "frame", 0) or 0)
        if self.remove_every > 0.0 and tick and tick % max(1, int(round(self.remove_every / dt))) == 0:
            M.occ[~_inside(C, c, ab)] = 0.0
        alive = M.occ > 0.5
        tv = lambda vals: torch.as_tensor(vals, device=dev, dtype=dt_)[typ]
        sig = torch.where(typ == 0, 1.0, -1.0).to(dt_)
        v, kon, koff, gam = tv(self.v), tv(self.k_on), tv(self.k_off), tv(self.gamma)
        U = torch.stack([torch.cos(th), torch.sin(th)], -1)
        Nrm = torch.stack([-U[:, 1], U[:, 0]], -1)
        rnd = lambda *shape: torch.rand(shape, device=dev, dtype=dt_, generator=g)

        # ---- 1) motors switched on later (the paper's sequential additions)
        for a in self.add:
            if int(a["frame"]) == tick:
                pick = torch.nonzero((typ == MOTORS.index(a["type"])) & ~on).squeeze(1)[: int(a["count"])]
                r = torch.sqrt(rnd(pick.numel())); t = 2.0 * math.pi * rnd(pick.numel())
                X[pick] = c + ab * torch.stack([r * torch.cos(t), r * torch.sin(t)], -1)
                b[pick] = -1; Q.occ[pick] = 1.0
                on = Q.occ > 0.5

        # ---- 2) bound motors walk, unbind at k_off, at their end, or outside the patch
        bd = on & (b >= 0)
        bj = b.clamp_min(0)
        s = torch.where(bd, s + sig * v * dt, s)
        Xb = C[bj] + s[:, None] * U[bj]
        past = s.abs() >= 0.5 * L[bj]
        if self.k_end is None:
            at_end = past
        else:
            kend = tv(self.k_end)
            at_end = past & (rnd(b.numel()) < 1.0 - torch.exp(-kend * dt))
        off = bd & ((rnd(b.numel()) < 1.0 - torch.exp(-koff * dt)) | at_end | ~_inside(Xb, c, ab) | ~alive[bj])
        s = torch.where(bd, s.clamp(-0.5 * L[bj], 0.5 * L[bj]), s)
        X = torch.where(bd[:, None], C[bj] + s[:, None] * U[bj], X)
        b = torch.where(off, -1, b)

        # ---- 3) free motors diffuse inside the patch, then bind a microtubule in reach
        fr = on & (b < 0) & ~off
        step = math.sqrt(2.0 * self.diff * dt) * torch.randn(X.shape, device=dev, dtype=dt_, generator=g)
        Xn = X + step
        X = torch.where((fr & _inside(Xn, c, ab))[:, None], Xn, X)
        fi = torch.nonzero(fr).squeeze(1)
        if fi.numel() and nm:
            for ch in torch.split(fi, 8192):
                R = X[ch][:, None, :] - C[None]                                       # [f, m, 2] motor minus centre
                t = (R * U[None]).sum(-1)
                d = (R * Nrm[None]).sum(-1).abs()
                reach = (d < self.capture) & (t.abs() < 0.5 * L[None]) & alive[None]
                any_ = reach.any(1)
                pick = torch.argmax(reach.to(dt_) * rnd(*reach.shape), 1)
                bind = any_ & (rnd(ch.numel()) < 1.0 - torch.exp(-kon[ch] * dt))
                bi = ch[bind]
                b[bi] = pick[bind]
                s[bi] = t[bind, pick[bind]]
                X[bi] = C[pick[bind]] + s[bi, None] * U[pick[bind]]

        # ---- 4) the microtubules: steric push of the others, then the force balance with their motors
        F = torch.zeros(nm, 2, device=dev, dtype=dt_)
        T = torch.zeros(nm, device=dev, dtype=dt_)
        if self.k_steric > 0.0 and nm > 1:
            K = 9
            q = torch.linspace(-0.5, 0.5, K, device=dev, dtype=dt_)
            Pts = C[:, None, :] + (q[None, :] * L[:, None])[..., None] * U[:, None, :]      # [m, K, 2] sample points of each microtubule
            R = Pts[:, :, None, :] - C[None, None]                                       # [m, K, m, 2] against every other microtubule's segment
            t = (R * U[None, None]).sum(-1).clamp(-0.5 * L[None, None], 0.5 * L[None, None])
            near = C[None, None] + t[..., None] * U[None, None]
            D = Pts[:, :, None, :] - near
            dist = D.norm(dim=-1).clamp_min(1e-9)
            eye = torch.eye(nm, device=dev, dtype=torch.bool)[:, None, :].expand_as(dist)
            f = (self.k_steric * (1.0 - dist / self.steric)).clamp_min(0.0).masked_fill(eye, 0.0) / K * (alive[:, None, None] & alive[None, None, :]).to(dt_)
            fv = f[..., None] * D / dist[..., None]                                     # on microtubule i at its sample point, away from j
            F = F + fv.sum((1, 2)) - fv.sum((0, 1))
            arm_i = Pts - C[:, None]
            T = T + (arm_i[:, :, None, 0] * fv[..., 1] - arm_i[:, :, None, 1] * fv[..., 0]).sum((1, 2))
            arm_j = near - C[None, None]
            T = T - (arm_j[..., 0] * fv[..., 1] - arm_j[..., 1] * fv[..., 0]).sum((0, 1))
        bd = on & (b >= 0)
        bj = torch.where(bd, b, 0)
        w = bd.to(dt_)
        walking = (sig * s < 0.5 * L[bj] - 1e-6).to(dt_)                                 # a motor holding its end no longer walks
        G = torch.zeros(nm, device=dev, dtype=dt_).index_add_(0, bj, w * gam)
        S = torch.zeros(nm, device=dev, dtype=dt_).index_add_(0, bj, w * gam * sig * v * walking)
        I = torch.zeros(nm, device=dev, dtype=dt_).index_add_(0, bj, w * gam * s * s)
        g_par = self.gamma_mt * L
        g_per = self.perp * g_par
        g_rot = g_per * L ** 2 / 12.0
        Vpar = ((F * U).sum(-1) - S) / (g_par + G)
        Vper = (F * Nrm).sum(-1) / (g_per + G)
        om = T / (g_rot + I)
        if self.kT > 0.0:
            z = torch.randn(nm, 3, device=dev, dtype=dt_, generator=g)
            Vpar = Vpar + torch.sqrt(2.0 * self.kT / ((g_par + G) * dt)) * z[:, 0]
            Vper = Vper + torch.sqrt(2.0 * self.kT / ((g_per + G) * dt)) * z[:, 1]
            om = om + torch.sqrt(2.0 * self.kT / ((g_rot + I) * dt)) * z[:, 2]
        C = C + dt * (Vpar[:, None] * U + Vper[:, None] * Nrm)
        th = th + dt * om
        th = torch.remainder(th + math.pi, 2.0 * math.pi) - math.pi
        U = torch.stack([torch.cos(th), torch.sin(th)], -1)
        X = torch.where(bd[:, None], C[bj] + s[:, None] * U[bj], X)

        Q.state[:, slice(*Q.state_schema["pos"])] = X
        Q.state[:, Q.state_schema["bound"][0]] = b.to(dt_)
        Q.state[:, Q.state_schema["s"][0]] = s
        M.state[:, slice(*M.state_schema["pos"])] = C
        M.state[:, M.state_schema["angle"][0]] = th
        if "nbound" in M.state_schema:
            nk = torch.zeros(nm, device=dev, dtype=dt_).index_add_(0, bj, w * (typ == 0).to(dt_))
            nn = torch.zeros(nm, device=dev, dtype=dt_).index_add_(0, bj, w * (typ == 1).to(dt_))
            M.state[:, slice(*M.state_schema["nbound"])] = torch.stack([nk, nn], -1)
        return {}


# ---- the agent scale: the paper's Cytosim rules, 1 ms steps, microtubules as node chains -----------------------------------------------------------------------
PI = math.pi


def _min_image(d, box):
    """Nearest-image difference vectors in a periodic box (box [2])."""
    return d - box * torch.round(d / box)


def _near_pairs(Qp, Pp, box, r):
    """(query index i, reference index j, nearest-image vector P_j - Q_i) for every pair closer than r in a periodic box: a GPU cell list of side >= r. The
    three y-neighbours of a cell are one run of the sorted references (the edge columns are repeated as ghosts), so a query reads three runs."""
    dev = Pp.device
    G = torch.clamp((box / r).floor().long(), min=3)
    cell = box / G
    Gx, Gy = int(G[0]), int(G[1])
    W = Gy + 2
    cp = torch.minimum((torch.remainder(Pp, box) / cell).long(), G - 1)
    lin = cp[:, 0] * W + cp[:, 1] + 1
    idx = torch.arange(Pp.shape[0], device=dev)
    lo, hi = cp[:, 1] == 0, cp[:, 1] == Gy - 1
    lin = torch.cat([lin, lin[lo] + Gy, lin[hi] - Gy])
    order = torch.cat([idx, idx[lo], idx[hi]])[torch.argsort(lin)]
    counts = torch.bincount(lin, minlength=Gx * W)
    cum = torch.zeros(Gx * W + 1, dtype=torch.long, device=dev)
    cum[1:] = torch.cumsum(counts, 0)
    c2 = counts.reshape(Gx, W)
    row = c2[:, :Gy] + c2[:, 1:Gy + 1] + c2[:, 2:]
    occ = (row + torch.roll(row, 1, 0) + torch.roll(row, -1, 0)) > 0
    cq = torch.minimum((torch.remainder(Qp, box) / cell).long(), G - 1)
    qs = torch.nonzero(occ[cq[:, 0], cq[:, 1]]).reshape(-1)
    cq = cq[qs]
    rx = cq[:, 0, None] + torch.tensor([-1, 0, 1], device=dev)
    rx = torch.where(rx < 0, rx + Gx, torch.where(rx >= Gx, rx - Gx, rx))
    a = (rx * W + cq[:, 1, None]).reshape(-1)
    s = cum[a]
    cnt = cum[a + 3] - s
    excl = torch.cumsum(cnt, 0) - cnt
    tot = int(cnt.sum())
    run = torch.repeat_interleave(torch.arange(a.numel(), device=dev), cnt, output_size=tot)
    qi = qs[run // 3]
    pj = order[s[run] + torch.arange(tot, device=dev) - excl[run]]
    dv = _min_image(Pp[pj] - Qp[qi], box)
    keep = (dv * dv).sum(-1) < r * r
    return qi[keep], pj[keep], dv[keep]


def _point_segment_d2(P, A, AB, box):
    """Squared distance from points P to segments A + t AB, nearest image."""
    ap = _min_image(P - A, box)
    t = ((ap * AB).sum(-1) / (AB * AB).sum(-1).clamp_min(1e-12)).clamp(0, 1)
    d = ap - t[:, None] * AB
    return (d * d).sum(-1)


def _chain_interp(n, per_seg, device):
    """Weights [m, n] of sample points evenly spaced along an n-node chain (`per_seg` per segment) and each point's fraction of the chain's length [m]."""
    m = (n - 1) * per_seg + 1
    q = torch.arange(m, device=device, dtype=torch.float32) / per_seg
    i = q.floor().clamp(max=n - 2).long()
    fr = q - i
    W = torch.zeros(m, n, device=device)
    W[torch.arange(m), i] = 1 - fr
    W[torch.arange(m), i + 1] += fr
    return W, q / (n - 1)


def _unwrapped_chains(X, n, box):
    """Chain nodes [F, n, 2] laid out continuously from node 0 (each segment by its nearest image), and the segment vectors [F, n-1, 2]."""
    Xc = X.reshape(-1, n, 2)
    e = _min_image(Xc[:, 1:] - Xc[:, :-1], box)
    return torch.cat([Xc[:, :1], Xc[:, :1] + torch.cumsum(e, 1)], 1), e


@register_operator("seed_positions", family="seed", set="particle", kind="seed", model="tubule_seeds",
                   title="short microtubule seeds as node chains and free motors, uniform in a periodic box",
                   equation=r"""$$\mathbf x_{f,k}=\mathbf c_f+\Big(k-\frac{n-1}{2}\Big)\,\frac{\ell_s}{n-1}\,\hat{\mathbf u}_f$$""")
class SeedTubuleSeeds(Seed):
    r"""Each microtubule is a chain of `nodes` nodes (node 0 the minus end), laid as a straight seed of length `seed_length` at a uniform centre and direction;
    each node carries the chain's segment rest length, which `filament_mechanics` grows. Motors (types KIF5B then NCD) uniform in the box, all free.
    tubule -> tubule, motor: writes the tubules' pos and rest, the motors' pos, bound (0), tubule (0) and s (0).

        \mathbf x_{f,k}=\mathbf c_f+\Big(k-\frac{n-1}{2}\Big)\,\frac{\ell_s}{n-1}\,\hat{\mathbf u}_f
        x_{f,k}    node k of microtubule f
        c_f        its centre, uniform in the box
        u_f        its direction toward the plus end, uniform
        n          `nodes`, nodes per microtubule
        \ell_s     `seed_length`, the seed's length, um

    Reference: Suresh, B., Silberzan, F. et al. (2026). bioRxiv 10.64898/2026.11.26.769438 (supplement, Cytosim: microtubules grow from 0.05 um seeds)."""
    SUPPORTED_DIMS = [2]
    PARAM_UNITS = {"seed_length": "length", "nodes": "count"}
    SYMBOLS = {"x_{f,k}": "node k of microtubule f", "c_f": "its centre", "u_f": "its direction", "n": "`nodes`", "\\ell_s": "`seed_length`"}
    PARAM_ROLES = {"motors": "motor_set", "nodes": "nodes_per_microtubule", "seed_length": "seed_length_um", "seed": "random_seed"}
    REQUIRES_PARAMS = ["nodes"]

    def __init__(self, params, device="cpu"):
        super().__init__(params, device)
        self.at = params.get("_at", "tubule")
        self.motors = params.get("motors", "motor")
        self.n = int(params["nodes"])
        self.ls = float(params.get("seed_length", 0.05))
        self.seed = int(params.get("seed", 1))

    def forward(self, H, mask=None):
        T, Q = H.level(self.at), H.level(self.motors)
        if list(getattr(Q, "type_names", []) or []) != list(MOTORS):
            raise ValueError(f"seed_positions[tubule_seeds]: the set `{self.motors}` must declare the types {list(MOTORS)} in this order")
        if T.state.shape[0] % self.n:
            raise ValueError(f"seed_positions[tubule_seeds]: the set `{self.at}` has {T.state.shape[0]} nodes, not a multiple of nodes = {self.n}")
        dev, dt_ = T.state.device, T.state.dtype
        box = torch.as_tensor(H.world_size[:2]).to(dev, dt_)
        g = torch.Generator(device=dev).manual_seed(self.seed)
        nF = T.state.shape[0] // self.n
        c = torch.rand(nF, 2, device=dev, dtype=dt_, generator=g) * box
        th = torch.rand(nF, device=dev, dtype=dt_, generator=g) * 2 * PI
        u = torch.stack([th.cos(), th.sin()], 1)
        r = (torch.arange(self.n, device=dev, dtype=dt_) - 0.5 * (self.n - 1)) * (self.ls / (self.n - 1))
        X = torch.remainder(c[:, None, :] + r[None, :, None] * u[:, None, :], box).reshape(-1, 2)
        T.state[:, slice(*T.state_schema["pos"])] = X
        T.state[:, slice(*T.state_schema["rest"])] = self.ls / (self.n - 1)
        Q.state[:, slice(*Q.state_schema["pos"])] = torch.rand(Q.state.shape[0], 2, device=dev, dtype=dt_, generator=g) * box
        for b in ("bound", "tubule", "s"):
            Q.state[:, slice(*Q.state_schema[b])] = 0.0
        T.occ = torch.ones(T.state.shape[0], device=dev, dtype=dt_)
        Q.occ = torch.ones(Q.state.shape[0], device=dev, dtype=dt_)
        return {}


@register_operator("filament_mechanics", model="growing_chain", family="mechanics", set="particle", kind="lateral",
                   title="overdamped microtubule chains: stiff segments, bending rigidity, steric repulsion, growth slowed by compression",
                   equation=r"""$$\dot{\mathbf x}_k=\mu\Big[\mathbf f^{s}_k-\frac{\kappa}{\ell^3}\big(\Delta^{4}\mathbf x\big)_k+\mathbf f^{st}_k\Big],\qquad \dot\ell_0=\frac{v_g}{n-1}\,e^{-\bar f_c/F_g}$$""")
class FilamentMechanicsGrowingChain(Lateral):
    r"""One overdamped step of every microtubule chain of `nodes` nodes. Segments are springs of rest length l0 (the node block `rest`) and stiffness
    k_s = `stretch_relax` / (mu dt), which relaxes that fraction of a length error per step; bending is the (-1, +2, -1) stencil of rigidity `kappa` over the
    full segment `seg`; sample points every seg / `steric_samples` of two different chains repel within `steric_r` with stiffness `steric_k` (pair list every
    `pair_every` steps within steric_r + 0.03 um). l0 grows at `grow_speed` / (n - 1) per s, slowed by the chain's mean compressive spring force (scale
    `F_grow`), until l0 = seg. Thermal noise is the `brownian` operator with the same mobility mu.
    tubule -> tubule: reads pos and rest, emits the nodes' velocity and the rate of rest.

        \dot{\mathbf x}_k=\mu\Big[\mathbf f^{s}_k-\frac{\kappa}{\ell^3}\big(\Delta^{4}\mathbf x\big)_k+\mathbf f^{st}_k\Big],\qquad \dot\ell_0=\frac{v_g}{n-1}\,e^{-\bar f_c/F_g}
        \mu          `mobility`, one node's mobility 1 / xi_node, um / (pN s); Cytosim's xi_node = 3 pi eta L / (ln(L / d) + 0.312) / n
        f^s          the segment spring forces
        \kappa       `kappa`, the bending rigidity, pN um^2
        \ell         `seg`, the full segment length, um
        f^{st}       the steric forces of other chains
        \ell_0       the segment rest length
        v_g          `grow_speed`, um / s at the plus end
        \bar f_c     the chain's mean compressive spring force, pN
        F_g          `F_grow`, pN

    Reference: Nedelec, F. & Foethke, D. (2007). New J. Phys. 9, 427 (Cytosim); Suresh, B., Silberzan, F. et al. (2026). bioRxiv 10.64898/2026.11.26.769438 (supplement)."""
    EMIT = "velocity"
    SUPPORTED_DIMS = [2]
    DIFFERENTIABLE = False
    PARAM_UNITS = {"seg": "length", "steric_r": "length", "grow_speed": "speed"}
    SYMBOLS = {"\\mu": "`mobility`", "f^s": "segment springs", "\\kappa": "`kappa`", "\\ell": "`seg`", "f^{st}": "steric", "\\ell_0": "rest",
               "v_g": "`grow_speed`", "\\bar f_c": "mean compression", "F_g": "`F_grow`"}
    PARAM_ROLES = {"nodes": "nodes_per_microtubule", "seg": "full_segment_length_um", "mobility": "node_mobility_um_per_pN_s", "kappa": "bending_rigidity_pN_um2",
                   "stretch_relax": "fraction_of_length_error_relaxed_per_step", "steric_k": "steric_stiffness_pN_per_um", "steric_r": "steric_range_um",
                   "steric_samples": "steric_points_per_segment", "pair_every": "steps_between_pair_lists", "grow_speed": "growth_speed_um_per_s",
                   "F_grow": "growth_force_scale_pN"}
    REQUIRES_PARAMS = ["nodes", "seg", "mobility"]

    def __init__(self, params, device="cpu"):
        super().__init__(params, device)
        self.at = params.get("_at", "tubule")
        self.n, self.seg, self.mu = int(params["nodes"]), float(params["seg"]), float(params["mobility"])
        self.kappa, self.relax = float(params.get("kappa", 10.0)), float(params.get("stretch_relax", 0.12))
        self.steric_k, self.steric_r = float(params.get("steric_k", 400.0)), float(params.get("steric_r", 0.04))
        self.per = int(params.get("steric_samples", 5))
        self.pair_every = int(params.get("pair_every", 50))
        self.vg, self.Fg = float(params.get("grow_speed", 0.1)), float(params.get("F_grow", 3.0))
        self.W = None
        self.pairs = None

    def _pairs(self, S, box):
        """Pairs [p, 2] of sample points of two different chains within steric_r + 0.03 um (periodic cKDTree on the CPU)."""
        from scipy.spatial import cKDTree
        bx = box.double().cpu().numpy()
        P = np.minimum(torch.remainder(S, box).double().cpu().numpy(), np.nextafter(bx, 0))
        pr = cKDTree(P, boxsize=bx).query_pairs(self.steric_r + 0.03, output_type="ndarray")
        m = self.W.shape[0]
        pr = pr[pr[:, 0] // m != pr[:, 1] // m]
        return torch.as_tensor(pr, dtype=torch.long, device=S.device)

    def forward(self, H, mask=None):
        T = H.level(self.at)
        dev, dt_ = T.state.device, T.state.dtype
        dt = float(getattr(H, "dt", 1.0))
        box = torch.as_tensor(H.world_size[:2]).to(dev, dt_)
        Xu, e = _unwrapped_chains(T.get("pos"), self.n, box)
        nF = Xu.shape[0]
        rest = T.get("rest").reshape(nF, self.n)[:, 0]
        k_s = self.relax / (self.mu * dt)
        k_b = self.kappa / self.seg ** 3
        ln = e.norm(dim=2, keepdim=True).clamp_min(1e-9)
        Fn = torch.zeros_like(Xu)

        # ---- growth of the rest length, slowed by compression, stopped at seg
        comp = (k_s * (rest[:, None, None] - ln).clamp_min(0)).mean(dim=(1, 2))
        grow = torch.minimum(self.vg * torch.exp(-comp / self.Fg) / (self.n - 1), (self.seg - rest).clamp_min(0) / dt)

        # ---- segment springs and bending
        fs = k_s * (ln - rest[:, None, None]) * e / ln
        Fn[:, :-1] += fs
        Fn[:, 1:] -= fs
        cv = e[:, 1:] - e[:, :-1]
        Fn[:, :-2] -= k_b * cv
        Fn[:, 1:-1] += 2 * k_b * cv
        Fn[:, 2:] -= k_b * cv

        # ---- steric repulsion between sample points of different chains
        if self.steric_k > 0:
            if self.W is None or self.W.device != dev:
                self.W = _chain_interp(self.n, self.per, dev)[0].to(dt_)
            S = torch.einsum("mn,fnc->fmc", self.W, Xu).reshape(-1, 2)
            if self.pairs is None or int(getattr(H, "frame", 0) or 0) % self.pair_every == 0:
                self.pairs = self._pairs(S, box)
            if self.pairs.shape[0]:
                I, J = self.pairs[:, 0], self.pairs[:, 1]
                dv = _min_image(S[J] - S[I], box)
                dn = dv.norm(dim=1, keepdim=True).clamp_min(1e-9)
                fp = self.steric_k * (self.steric_r - dn).clamp_min(0) * dv / dn
                Fp = torch.zeros_like(S).index_add_(0, J, fp).index_add_(0, I, -fp)
                Fn += torch.einsum("mn,fmc->fnc", self.W, Fp.reshape(nF, -1, 2))
        return {self.at: (self.mu * Fn).reshape(-1, 2), (self.at, "rest"): grow[:, None].expand(nF, self.n).reshape(-1, 1)}


@register_operator("motor_transport", model="anchor_spring", family="motility", set="particle", kind="structural",
                   title="membrane-anchored motors with one hand: diffuse, bind, walk against their link spring, pull the microtubule, detach under load",
                   equation=r"""$$v=v_0\Big(1+\frac{\mathrm{sgn}(v_0)\,\mathbf f\cdot\hat{\mathbf t}}{F_s}\Big)_{[0,2]},\qquad \mathbf f=k\,(\mathbf x_a-\mathbf x_h),\qquad k_{off}(f)=k_{off}\,e^{|\mathbf f|/F_d}$$""")
class MotorTransportAnchorSpring(Structural):
    r"""One time step `dt` of the paper's Cytosim motors. A free motor (its anchor in the membrane) diffuses with `diff`; within `capture` um of a sample
    point of a microtubule (points every seg / 10, looked up in a raster of capture-sized cells rebuilt every `raster_every` steps) it binds at `k_on` of its
    type, its hand at that point. A bound motor's hand walks at v (above) toward its end, the link spring of stiffness `k_link` joins hand and anchor; the anchor
    relaxes onto the hand by the exact Ornstein-Uhlenbeck step of its drag xi_m = kT / D, and the time-averaged spring force on the hand goes to the two nodes
    of its segment (converted to a velocity by the node `mobility`). It unbinds at k_off(f) of its type, or at either end of the microtubule; it waits one
    step before it can bind again.
    motor, tubule -> motor, tubule: rewrites the motors' bound, tubule and s; emits the anchors' velocity and the reaction velocity of the tubule nodes.

        v=v_0\Big(1+\frac{\mathrm{sgn}(v_0)\,\mathbf f\cdot\hat{\mathbf t}}{F_s}\Big)_{[0,2]},\qquad \mathbf f=k\,(\mathbf x_a-\mathbf x_h),\qquad k_{off}(f)=k_{off}\,e^{|\mathbf f|/F_d}
        v_0          `v` of the type, um / s, + toward the plus end (KIF5B), - toward the minus end (NCD)
        t            the unit tangent toward the plus end at the hand
        F_s          `F_stall`, pN
        k            `k_link`, pN / um
        x_a, x_h     the anchor and the hand
        k_{off}      `k_off` of the type, 1 / s
        F_d          `F_det`, pN

    Reference: Suresh, B., Silberzan, F. et al. (2026). bioRxiv 10.64898/2026.11.26.769438 (supplement, "Simulation and motor parameters")."""
    EMIT = "velocity"
    SUPPORTED_DIMS = [2]
    DIFFERENTIABLE = False
    PARAM_UNITS = {"capture": "length", "diff": "diffusivity"}
    SYMBOLS = {"v_0": "`v`", "t": "tangent", "F_s": "`F_stall`", "k": "`k_link`", "x_a, x_h": "anchor, hand", "k_{off}": "`k_off`", "F_d": "`F_det`"}
    PARAM_ROLES = {"rods": "microtubule_set", "nodes": "nodes_per_microtubule", "mobility": "node_mobility_um_per_pN_s", "kT": "thermal_energy_pN_um",
                   "diff": "motor_diffusion_um2_per_s", "capture": "binding_reach_um", "k_on": "binding_rate_per_type_per_s", "v": "walking_speed_per_type_um_per_s",
                   "k_off": "unbinding_rate_per_type_per_s", "k_link": "link_stiffness_pN_per_um", "F_stall": "stall_force_pN", "F_det": "detachment_force_pN",
                   "raster_every": "steps_between_binding_rasters", "seed": "random_seed"}
    REQUIRES_PARAMS = ["nodes", "mobility"]

    def __init__(self, params, device="cpu"):
        super().__init__(params, device)
        self.at = params.get("_at", "motor")
        self.rods = params.get("rods", "tubule")
        self.n, self.mu = int(params["nodes"]), float(params["mobility"])
        self.kT, self.D = float(params.get("kT", 0.00411)), float(params.get("diff", 0.75))
        self.capture = float(params.get("capture", 0.05))
        per = lambda k, d: [float(x) for x in params.get(k, d)]
        self.k_on, self.v, self.k_off = per("k_on", [5.0, 5.0]), per("v", [1.0, -0.2]), per("k_off", [0.1, 0.75])
        self.k_link, self.F_stall, self.F_det = float(params.get("k_link", 30.0)), float(params.get("F_stall", 6.0)), float(params.get("F_det", 10.0))
        self.raster_every = int(params.get("raster_every", 20))
        self.seed = int(params.get("seed", 1))
        self._g, self.Wr, self.cell_pid = None, None, None

    def _bind(self, H, Xu, Lf, xn, u, kon, box, dt, g):
        """Free motors `u` that bind this step -> (their indices, microtubule, arc position from the minus end): the nearest sample point within reach, one trial."""
        dev, dt_ = xn.device, xn.dtype
        P = torch.einsum("mn,fnc->fmc", self.Wr, Xu).reshape(-1, 2)
        G = (box / self.capture).floor().long()
        cell = box / G
        if self.cell_pid is None or int(getattr(H, "frame", 0) or 0) % self.raster_every == 0:
            Pw = torch.remainder(P, box)
            ci = torch.minimum((Pw / cell).long(), G - 1)
            self.cell_pid = torch.full((int(G[0] * G[1]),), -1, dtype=torch.long, device=dev)
            self.cell_pid[ci[:, 0] * G[1] + ci[:, 1]] = torch.arange(P.shape[0], device=dev)
        xw = torch.remainder(xn[u], box)
        cu = torch.minimum((xw / cell).long(), G - 1)
        best = torch.full((u.numel(),), 1e9, device=dev, dtype=dt_)
        bpid = torch.full((u.numel(),), -1, dtype=torch.long, device=dev)
        for ox in (-1, 0, 1):
            for oy in (-1, 0, 1):
                pid = self.cell_pid[((cu[:, 0] + ox) % G[0]) * G[1] + (cu[:, 1] + oy) % G[1]]
                dd = _min_image(P[pid.clamp(min=0)] - xn[u], box).norm(dim=1)
                dd = torch.where(pid >= 0, dd, torch.full_like(dd, 1e9))
                better = dd < best
                best, bpid = torch.where(better, dd, best), torch.where(better, pid, bpid)
        hit = (best <= self.capture) & (torch.rand(u.numel(), device=dev, dtype=dt_, generator=g) < 1 - torch.exp(-kon[u] * dt))
        ub, pb = u[hit], bpid[hit]
        mr = self.Wr.shape[0]
        fb = pb // mr
        return ub, fb, self.fr[pb % mr] * Lf[fb]

    def forward(self, H, mask=None):
        Q, T = H.level(self.at), H.level(self.rods)
        dev, dt_ = Q.state.device, Q.state.dtype
        if self._g is None or self._g.device != dev:
            self._g = torch.Generator(device=dev).manual_seed(self.seed)
            self.Wr, self.fr = (a.to(dt_) for a in _chain_interp(self.n, 10, dev))
        g = self._g
        dt = float(getattr(H, "dt", 1.0))
        box = torch.as_tensor(H.world_size[:2]).to(dev, dt_)
        Xu, _ = _unwrapped_chains(T.get("pos"), self.n, box)
        nF = Xu.shape[0]
        Lf = T.get("rest").reshape(nF, self.n)[:, 0] * (self.n - 1)
        rest = Lf / (self.n - 1)
        xa = Q.get("pos")
        xn = xa.clone()
        bound = Q.get("bound")[:, 0] > 0.5
        fid = Q.get("tubule")[:, 0].round().long()
        s = Q.get("s")[:, 0].clone()
        typ = Q.node_type.long().to(dev)
        tv = lambda vals: torch.as_tensor(vals, device=dev, dtype=dt_)[typ]
        v0, koff, kon = tv(self.v), tv(self.k_off), tv(self.k_on)
        xi_m = self.kT / self.D
        Fn = torch.zeros_like(Xu)

        # ---- 1) bound motors: link force, walking, anchor relaxing onto the hand, unbinding
        b = torch.nonzero(bound).flatten()
        if b.numel():
            q = (s[b] / rest[fid[b]]).clamp(0, self.n - 1 - 1e-4)
            i = q.floor().long()
            fr = (q - i)[:, None]
            x0, x1 = Xu[fid[b], i], Xu[fid[b], i + 1]
            ev = x1 - x0
            xh = x0 + fr * ev
            tan = ev / ev.norm(dim=1, keepdim=True).clamp_min(1e-9)
            d = _min_image(xa[b] - xh, box)
            f = self.k_link * d
            v = v0[b] * (1 + torch.sign(v0[b]) * (f * tan).sum(1) / self.F_stall).clamp(0, 2)
            s[b] += v * dt
            ex = math.exp(-self.k_link / xi_m * dt)
            Fh = (xi_m * (1 - ex) / dt) * d
            Fn.index_put_((fid[b], i), Fh * (1 - fr), accumulate=True)
            Fn.index_put_((fid[b], i + 1), Fh * fr, accumulate=True)
            xn[b] = xh + d * ex + math.sqrt(self.kT / self.k_link * (1 - ex * ex)) * torch.randn(b.numel(), 2, device=dev, dtype=dt_, generator=g)
            off = (torch.rand(b.numel(), device=dev, dtype=dt_, generator=g) < 1 - torch.exp(-koff[b] * torch.exp(f.norm(dim=1) / self.F_det) * dt)) \
                | (s[b] <= 0) | (s[b] >= Lf[fid[b]])
            bound[b[off]] = False

        # ---- 2) free motors (not those that unbound this step): diffusion, then binding to a microtubule within reach
        u = torch.nonzero(~(Q.get("bound")[:, 0] > 0.5)).flatten()
        xn[u] += math.sqrt(2 * self.D * dt) * torch.randn(u.numel(), 2, device=dev, dtype=dt_, generator=g)
        ub, fb, sb = self._bind(H, Xu, Lf, xn, u, kon, box, dt, g)
        fid[ub] = fb
        s[ub] = sb
        bound[ub] = True

        Q.state[:, Q.state_schema["bound"][0]] = bound.to(dt_)
        Q.state[:, Q.state_schema["tubule"][0]] = fid.to(dt_)
        Q.state[:, Q.state_schema["s"][0]] = s
        return {self.at: _min_image(xn - xa, box) / dt, self.rods: (self.mu * Fn).reshape(-1, 2)}


# ---- the field scale: the agent rules averaged, five channels on a periodic grid ----------------------------------------------------------------------------------
FIELD_CHANNELS = ("KIF5B", "NCD", "tubule", "polarity_x", "polarity_y")


def _roll(f, s, d):
    return torch.roll(f, s, d)


def _div_upwind(c, wx, wy, dx):
    """div(c w), first-order upwind on a periodic grid (axis 0 = x, axis 1 = y)."""
    fx, fy = 0.5 * (wx + _roll(wx, -1, 0)), 0.5 * (wy + _roll(wy, -1, 1))
    Fx = torch.where(fx > 0, c, _roll(c, -1, 0)) * fx
    Fy = torch.where(fy > 0, c, _roll(c, -1, 1)) * fy
    return (Fx - _roll(Fx, 1, 0) + Fy - _roll(Fy, 1, 1)) / dx


def _div_diff(c, D, dx):
    """div(D grad c), D averaged onto the faces."""
    Fx = 0.5 * (D + _roll(D, -1, 0)) * (_roll(c, -1, 0) - c)
    Fy = 0.5 * (D + _roll(D, -1, 1)) * (_roll(c, -1, 1) - c)
    return (Fx - _roll(Fx, 1, 0) + Fy - _roll(Fy, 1, 1)) / dx ** 2


def _div_central(Gx, Gy, dx):
    return (_roll(Gx, -1, 0) - _roll(Gx, 1, 0) + _roll(Gy, -1, 1) - _roll(Gy, 1, 1)) / (2 * dx)


@register_operator("seed_field", family="seed", set="field", kind="seed", model="tubules_and_motors",
                   title="tubule length and polarity densities of randomly placed straight microtubules, Poisson motor densities",
                   equation=r"""$$\rho=G_\sigma*\sum_f\delta_{L_f}(\mathbf x),\qquad \mathbf p=G_\sigma*\sum_f\hat{\mathbf u}_f\,\delta_{L_f}(\mathbf x),\qquad c_i\,\Delta x^2\sim\mathrm{Poisson}(\bar c_i\,\Delta x^2)$$""")
class SeedFieldTubulesAndMotors(Seed):
    r"""Writes the five channels of the grid field `at:` (KIF5B, NCD, tubule, polarity_x, polarity_y) in float64: `tubules` straight microtubules per um^2 of
    length `length` at uniform places and directions, deposited as length per area and smoothed by a Gaussian of `smooth` grid cells; each motor density a
    Poisson count per cell of mean `kif` / `ncd` per um^2.
    field -> field: writes every channel of the field `at:`.

        \rho=G_\sigma*\sum_f\delta_{L_f}(\mathbf x),\qquad \mathbf p=G_\sigma*\sum_f\hat{\mathbf u}_f\,\delta_{L_f}(\mathbf x),\qquad c_i\,\Delta x^2\sim\mathrm{Poisson}(\bar c_i\,\Delta x^2)
        \rho        tubule length per area, um / um^2
        p           polarity density: rho times the mean unit tangent toward the plus end
        G_\sigma    the Gaussian of `smooth` cells
        \delta_{L_f}  the line of microtubule f
        c_i         motor density of type i per um^2, mean `kif` / `ncd`

    Reference: Suresh, B., Silberzan, F. et al. (2026). bioRxiv 10.64898/2026.11.26.769438."""
    SUPPORTED_DIMS = [2]
    PARAM_UNITS = {"length": "length"}
    SYMBOLS = {"\\rho": "tubule length per area", "p": "polarity density", "G_\\sigma": "smoothing", "\\delta_{L_f}": "a tubule's line", "c_i": "motor density"}
    PARAM_ROLES = {"tubules": "microtubules_per_um2", "length": "microtubule_length_um", "kif": "KIF5B_per_um2", "ncd": "NCD_per_um2",
                   "smooth": "smoothing_in_grid_cells", "seed": "random_seed"}
    REQUIRES_PARAMS = ["tubules", "kif", "ncd"]

    def __init__(self, params, device="cpu"):
        super().__init__(params, device)
        self.field_name = params["_at"]
        self.tub, self.Lf = float(params["tubules"]), float(params.get("length", 3.5))
        self.kif, self.ncd = float(params["kif"]), float(params["ncd"])
        self.smooth = float(params.get("smooth", 1.0))
        self.seed = int(params.get("seed", 1))

    def forward(self, H, mask=None):
        from scipy.ndimage import gaussian_filter
        fld = H.fields[self.field_name]
        if fld.grid.shape[0] != len(FIELD_CHANNELS):
            raise ValueError(f"seed_field[tubules_and_motors]: field `{self.field_name}` needs components: {len(FIELD_CHANNELS)} {FIELD_CHANNELS}")
        if not getattr(fld, "periodic", False):
            raise ValueError("seed_field[tubules_and_motors]: the world must be periodic (general.boundary: periodic)")
        N = fld.grid.shape[1]
        L = float(H.world_size[0])
        dx = L / N
        rng = np.random.default_rng(self.seed)
        nt = int(round(self.tub * L * L))
        c = rng.uniform(0, L, (nt, 2)); th = rng.uniform(0, 2 * np.pi, nt); u = np.stack([np.cos(th), np.sin(th)], 1)
        K = 28
        s = (np.arange(K) + 0.5) / K * self.Lf - 0.5 * self.Lf
        pts = (c[:, None] + s[None, :, None] * u[:, None]) % L
        i, j = (pts[..., 0] / dx).astype(int) % N, (pts[..., 1] / dx).astype(int) % N
        w = self.Lf / K / dx ** 2
        rho, px, py = np.zeros((N, N)), np.zeros((N, N)), np.zeros((N, N))
        np.add.at(rho, (i, j), w); np.add.at(px, (i, j), w * u[:, None, 0].repeat(K, 1)); np.add.at(py, (i, j), w * u[:, None, 1].repeat(K, 1))
        rho, px, py = (gaussian_filter(f, self.smooth, mode="wrap") for f in (rho, px, py))
        cell = dx * dx
        ck, cn = rng.poisson(self.kif * cell, (N, N)) / cell, rng.poisson(self.ncd * cell, (N, N)) / cell
        fld.grid = torch.as_tensor(np.stack([ck, cn, rho, px, py]), dtype=torch.float64, device=fld.grid.device)
        return {}


@register_operator("motor_field_transport", family="fields", set="field", kind="field", model="mean_agent_rules",
                   title="motor and microtubule densities moved by the averaged agent rules: bound motors walk, microtubules glide the other way",
                   equation=r"""$$\partial_t c_i=\nabla\!\cdot\!\Big(D_i\nabla c_i-v_i\phi_i c_i\frac{\mathbf p}{\rho}\Big),\qquad u=-\frac{\xi_m\sum_i v_i\phi_i c_i}{\zeta\rho+\xi_m\sum_i\phi_i c_i},\qquad \partial_t\rho=\nabla\!\cdot\!\big(D_\rho\nabla\rho-u\,\mathbf p\big),\qquad \partial_t\mathbf p=\nabla\!\cdot\!\big(D_\rho\nabla\mathbf p-u\,\mathsf T\big)$$""")
class MotorFieldTransportMeanAgentRules(FieldUpdate):
    r"""One explicit finite-volume step of the five channels of the grid field `at:` (KIF5B c_k, NCD c_n, tubule length density rho, polarity p_x, p_y) on its
    periodic grid. A motor of type i is bound a share phi_i of the time; bound, it walks at v_i along the local mean tangent p / rho; free, it diffuses at D.
    The microtubules glide at u along their own axis, the velocity at which their drag zeta per length balances the bound motors' anchor drag xi_m = kT / D.
    Not in it: microtubules turning or aligning (their direction is only carried along), noise after the start.
    field -> field: writes the grid of `at:` in place, returns no delta.

        \partial_t c_i=\nabla\!\cdot\!\Big(D_i\nabla c_i-v_i\phi_i c_i\frac{\mathbf p}{\rho}\Big),\qquad u=-\frac{\xi_m\sum_i v_i\phi_i c_i}{\zeta\rho+\xi_m\sum_i\phi_i c_i}
        \partial_t\rho=\nabla\!\cdot\!\big(D_\rho\nabla\rho-u\,\mathbf p\big),\qquad \partial_t\mathbf p=\nabla\!\cdot\!\big(D_\rho\nabla\mathbf p-u\,\mathsf T\big)
        \phi_i      k_b rho / (k_b rho + k_out,i), k_b = k_on 2 `capture`, k_out,i = `k_off`_i + |v_i| / `length`
        D_i         D (1 - phi_i) + phi_i v_i^2 (1 - a^2) / (2 k_out,i), a = |p| / rho, D = `diff`
        v_i         `v` of the type, um / s, + toward the plus end
        \zeta       3 pi `eta` / (ln(`length` / `diameter`) + 0.312), pN s / um^2
        \xi_m       `kT` / `diff`, pN s / um
        D_\rho      `D_rho` (1 + (rho / `rho_c`)^3), um^2 / s: the microtubules' crowding spread
        \mathsf T   rho (1 - a^2) / 2 I + p p / rho

    Reference: Suresh, B., Silberzan, F. et al. (2026). bioRxiv 10.64898/2026.11.26.769438 (the agent rules); this averaging is Plexus's, not the paper's theory."""
    EMIT = None
    SUPPORTED_DIMS = [2]
    DIFFERENTIABLE = True
    PARAM_UNITS = {"capture": "length", "length": "length", "diameter": "length", "diff": "diffusivity", "D_rho": "diffusivity"}
    SYMBOLS = {"\\phi_i": "bound share", "D_i": "motor spread", "v_i": "`v`", "\\zeta": "tubule drag per length", "\\xi_m": "anchor drag",
               "D_\\rho": "tubule spread", "\\mathsf T": "polarity flux tensor"}
    PARAM_ROLES = {"v": "walking_speed_per_type_um_per_s", "k_on": "binding_rate_per_s", "k_off": "unbinding_rate_per_type_per_s", "capture": "binding_reach_um",
                   "diff": "motor_diffusion_um2_per_s", "kT": "thermal_energy_pN_um", "eta": "membrane_viscosity_pN_s_per_um2", "length": "microtubule_length_um",
                   "diameter": "microtubule_diameter_um", "D_rho": "tubule_spread_um2_per_s", "rho_c": "crowding_density_um_per_um2"}
    REQUIRES_PARAMS = []

    def __init__(self, params, device="cpu"):
        super().__init__(params, device)
        self.field_name = params["_at"]
        per = lambda k, d: [float(x) for x in params.get(k, d)]
        self.v, self.k_off = per("v", [1.0, -0.2]), per("k_off", [0.1, 0.75])
        self.k_on, self.capture = float(params.get("k_on", 5.0)), float(params.get("capture", 0.05))
        self.D, self.kT = float(params.get("diff", 0.75)), float(params.get("kT", 0.00411))
        self.eta, self.Lf, self.d = float(params.get("eta", 20.0)), float(params.get("length", 3.5)), float(params.get("diameter", 0.025))
        self.D_rho, self.rho_c = float(params.get("D_rho", 2e-3)), float(params.get("rho_c", 8.0))

    def forward(self, H, mask=None):
        fld = H.fields[self.field_name]
        ck, cn, rho, px, py = fld.grid
        dt = float(getattr(H, "dt", 1.0))
        dx = float(H.world_size[0]) / fld.grid.shape[1]
        kb = self.k_on * 2 * self.capture
        kout = [self.k_off[i] + abs(self.v[i]) / self.Lf for i in (0, 1)]
        xi_m = self.kT / self.D
        zeta = 3 * PI * self.eta / (math.log(self.Lf / self.d) + 0.312)
        re = rho.clamp_min(1e-6)
        hx, hy = px / re, py / re
        a2 = hx * hx + hy * hy
        sc = torch.where(a2 > 1, a2.sqrt(), torch.ones_like(a2))
        hx, hy, a2 = hx / sc, hy / sc, a2.clamp(max=1)
        phi = [kb * rho / (kb * rho + kout[i]) for i in (0, 1)]

        # ---- motors: bound share walks along the mean tangent, the rest diffuses
        new = []
        for i, c in ((0, ck), (1, cn)):
            Di = self.D * (1 - phi[i]) + phi[i] * self.v[i] ** 2 * (1 - a2) / (2 * kout[i])
            new.append(c + dt * (_div_diff(c, Di, dx) - _div_upwind(c, self.v[i] * phi[i] * hx, self.v[i] * phi[i] * hy, dx)))

        # ---- microtubules: glide at the force-balance speed u along their axis
        fk, fn = phi[0] * ck, phi[1] * cn
        u = -xi_m * (self.v[0] * fk + self.v[1] * fn) / (zeta * re + xi_m * (fk + fn))
        Dr = self.D_rho * (1 + (rho / self.rho_c) ** 3)
        iso = rho * (1 - a2) / 2
        nrho = rho + dt * (_div_diff(rho, Dr, dx) - _div_upwind(rho, u * hx, u * hy, dx))
        npx = px + dt * (_div_diff(px, Dr, dx) - _div_central(u * (iso + px * hx), u * (px * hy), dx))
        npy = py + dt * (_div_diff(py, Dr, dx) - _div_central(u * (py * hx), u * (iso + py * hy), dx))
        fld.grid = torch.stack([new[0].clamp_min(0), new[1].clamp_min(0), nrho.clamp_min(0), npx, npy])
        return {}


# ---- the field scale, isotropic: limited upwind fluxes on the axis and the diagonal lattices, 2/3 and 1/3 -----------------------------------------------------------
LATTICE = (((1, 0), 2.0 / 3.0), ((0, 1), 2.0 / 3.0), ((1, 1), 1.0 / 3.0), ((1, -1), 1.0 / 3.0))


def _minmod(a, b):
    return torch.where(a * b > 0, torch.sign(a) * torch.minimum(a.abs(), b.abs()), torch.zeros_like(a))


def _at(f, s):
    """f at the cell + s (periodic), s an integer lattice vector (x, y)."""
    return torch.roll(f, (-s[0], -s[1]), (0, 1))


def _faces(q, s):
    """Minmod-limited states of q on either side of the face between each cell and the cell + s."""
    m = -s[0], -s[1]
    sl = _minmod(q - _at(q, m), _at(q, s) - q)
    return q + 0.5 * sl, _at(q - 0.5 * sl, s)


def _div_iso(face_flux, dx):
    """div of a flux given per lattice direction: sum over the axis (weight 2/3) and diagonal (1/3) lattices of the outward face flux differences."""
    out = 0.0
    for s, wt in LATTICE:
        h = dx * math.hypot(*s)
        F = face_flux(s, (s[0] / math.hypot(*s), s[1] / math.hypot(*s)), h)
        out = out + wt * (F - _at(F, (-s[0], -s[1]))) / h
    return out


def _div_muscl_iso(c, wx, wy, dx):
    """div(c w), minmod-limited upwind on the axis and diagonal lattices."""
    def flux(s, n, h):
        wn = wx * n[0] + wy * n[1]
        wf = 0.5 * (wn + _at(wn, s))
        qL, qR = _faces(c, s)
        return wf * torch.where(wf > 0, qL, qR)
    return _div_iso(flux, dx)


def _div_diff_iso(c, D, dx):
    """div(D grad c) on the axis and diagonal lattices (the isotropic 9-point Laplacian for constant D)."""
    return _div_iso(lambda s, n, h: 0.5 * (D + _at(D, s)) * (_at(c, s) - c) / h, dx)


def _div_drift_iso(c, D, g, dx):
    """div(-D c grad g), c upwinded, on the axis and diagonal lattices."""
    def flux(s, n, h):
        wf = -0.5 * (D + _at(D, s)) * (_at(g, s) - g) / h
        return wf * torch.where(wf > 0, c, _at(c, s))
    return _div_iso(flux, dx)


def _gauss_fft(shape, sigma_cells, device, dtype):
    """FFT of a periodic isotropic Gaussian of `sigma_cells` (cells) on a grid of `shape`, for a convolution by multiplication."""
    k0 = torch.fft.fftfreq(shape[0], device=device, dtype=dtype)[:, None]
    k1 = torch.fft.rfftfreq(shape[1], device=device, dtype=dtype)[None, :]
    return torch.exp(-2 * PI ** 2 * sigma_cells ** 2 * (k0 ** 2 + k1 ** 2))


def _div_number_noise(c, D, dt, dx):
    """div of the conserved number noise of diffusing particles, sqrt(2 D c / (dt dx^2)) xi through every axis face (Dean-Kawasaki), xi ~ N(0, 1), c the
    smaller of the two cells and |J| <= c dx / (4 dt) so that no cell is emptied below zero."""
    out = 0.0
    for s in ((1, 0), (0, 1)):
        cf = torch.minimum(c, _at(c, s)).clamp_min(0)
        cap = 0.25 * cf * dx / dt
        J = (torch.sqrt(2 * 0.5 * (D + _at(D, s)) * cf / (dt * dx * dx)) * torch.randn_like(c)).clamp(-cap, cap)
        out = out + (J - _at(J, (-s[0], -s[1]))) / dx
    return out


def _tubule_flux(rho, px, py, u, n):
    """Flux of (rho, p_x, p_y) through a face of normal n for tubules gliding at u along their axis: u (p.n, (T n)_x, (T n)_y), T = rho (1 - a^2) / 2 I + p p / rho."""
    re = rho.clamp_min(1e-9)
    sc = (rho / (px * px + py * py).sqrt().clamp_min(1e-12)).clamp(max=1)
    px, py = px * sc, py * sc
    iso = 0.5 * (rho - (px * px + py * py) / re).clamp_min(0)
    pn = px * n[0] + py * n[1]
    return u * pn, u * (px * pn / re + iso * n[0]), u * (py * pn / re + iso * n[1])


def _div_tubules_iso(rho, px, py, u, dx):
    """div of the three tubule fluxes: limited reconstruction and a Rusanov face flux of wave speed |u|, on the axis and diagonal lattices."""
    cache = {}
    def face(s, n):
        if s not in cache:
            uf = 0.5 * (u + _at(u, s))
            L, R = zip(*(_faces(q, s) for q in (rho, px, py)))
            FL, FR = _tubule_flux(*L, uf, n), _tubule_flux(*R, uf, n)
            cache[s] = [0.5 * (FL[k] + FR[k]) - 0.5 * uf.abs() * (R[k] - L[k]) for k in range(3)]
        return cache[s]
    return [_div_iso(lambda s, n, h, k=k: face(s, n)[k], dx) for k in range(3)]


@register_operator("motor_field_transport", family="fields", set="field", kind="field", model="isotropic_aligning",
                   title="the averaged agent rules on isotropic fluxes, with membrane crowding, per-segment binding, motor number noise and steric turning of tubules",
                   equation=r"""$$\partial_t c_i=\nabla\!\cdot\!\Big(D_i\nabla c_i+D(1-\phi_i)\,c_i\nabla g-f v_i\phi_i c_i\frac{\mathbf p}{\rho}+\sqrt{2D_ic_i}\,\boldsymbol\xi_i\Big),\qquad \partial_t\rho=\nabla\!\cdot\!\big(D_\rho\nabla\rho-u\,\mathbf p\big),\qquad \partial_t\mathbf p=\nabla\!\cdot\!\big(D_\rho\nabla\mathbf p-u\,\mathsf T\big)+\frac{\Omega}{4}\,(1-a^2)\,\frac{\rho}{\bar\rho}\,\bar{\mathbf p}$$""")
class MotorFieldTransportIsotropicAligning(MotorFieldTransportMeanAgentRules):
    r"""One explicit step of the five channels of the grid field `at:` (KIF5B c_k, NCD c_n, tubule length density rho, polarity p_x, p_y), the agent rules of
    `motor_field_transport[mean_agent_rules]` (same u, D_i, D_rho, T) with four more terms and isotropic numerics. Crowding: the motors' anchors and the
    tubules share the membrane area, a free motor is pushed down the gradient of g = -ln f and a bound one steps only into free area (walking flux times f).
    Binding: one trial per tubule segment of length `segment` within `capture`, as Cytosim, so k_b counts the segments in reach. Noise: the number noise of
    diffusing motors. Turning: a gliding tubule that meets another within its length is turned toward that tubule's axis (steric, nematic), which grows the
    polarity along the mean polarity of the tubules within L / 2. Numerics: every divergence summed over the axis lattice (weight 2/3) and the diagonal lattice
    (1/3, spacing sqrt 2 dx), motor walking flux minmod-limited upwind, (rho, p) moved together as one hyperbolic system (limited reconstruction, Rusanov face
    flux of wave speed |u|), |p| <= rho kept after each step. Reads the substep dt when run in a substep block.
    field -> field: writes the grid of `at:` in place, returns no delta.

        \partial_t c_i=\nabla\!\cdot\!\Big(D_i\nabla c_i+D(1-\phi_i)\,c_i\nabla g-f v_i\phi_i c_i\frac{\mathbf p}{\rho}+\sqrt{2D_ic_i}\,\boldsymbol\xi_i\Big)
        \partial_t\rho=\nabla\!\cdot\!\big(D_\rho\nabla\rho-u\,\mathbf p\big),\qquad \partial_t\mathbf p=\nabla\!\cdot\!\big(D_\rho\nabla\mathbf p-u\,\mathsf T\big)+\frac{\Omega}{4}\,(1-a^2)\,\frac{\rho}{\bar\rho}\,\bar{\mathbf p}
        f           free membrane area fraction, 1 - (c_k + c_n) pi `footprint`^2 - rho `diameter`, floored at 0.25; 1 with `footprint` 0
        g           -ln f, the Flory-Huggins exclusion potential of the motors in units of kT
        k_b         k_on (2 `capture` + pi `capture`^2 / `segment`), per s per um of tubule per um^2: the segments within `capture` of a motor per unit rho
        \phi_i      k_b rho / (k_b rho + k_out,i), the bound share of motor type i, k_out,i as mean_agent_rules
        \xi_i       unit Gaussian white noise per axis face (Dean-Kawasaki), on with `noise`
        \Omega      (4 / pi) |u| rho, per s: the rate at which a tubule gliding at |u| meets tubules of length density rho
        a           |p| / rho, the polar order, 0 to 1
        \bar{\mathbf p}, \bar\rho   p and rho averaged by a Gaussian of `length` / 2: the tubules a tubule meets; on with `align`
        D_i, u, D_\rho, \mathsf T, \zeta, \xi_m    as `motor_field_transport[mean_agent_rules]`

    Reference: Suresh, B., Silberzan, F. et al. (2026). bioRxiv 10.64898/2026.11.26.769438 (the agent rules); Pattanayak, S. et al. (2026). arXiv:2604.01057
    (the motors' Flory-Huggins mixing free energy); Nedelec, F. & Foethke, D. (2007). New J. Phys. 9, 427 (Cytosim's per-segment binding); this averaging is
    Plexus's, not the papers' theory."""
    SYMBOLS = {**MotorFieldTransportMeanAgentRules.SYMBOLS, "f": "free membrane area fraction", "g": "exclusion potential", "k_b": "binding rate per tubule density",
               "\\xi_i": "number noise", "\\Omega": "tubule encounter rate", "a": "polar order", "\\bar{\\mathbf p}": "neighbours' polarity"}
    PARAM_UNITS = {**MotorFieldTransportMeanAgentRules.PARAM_UNITS, "footprint": "length", "segment": "length"}
    PARAM_ROLES = {**MotorFieldTransportMeanAgentRules.PARAM_ROLES, "footprint": "motor_footprint_radius_um", "segment": "cytosim_segment_length_um",
                   "align": "steric_turning_on", "noise": "motor_number_noise_on"}

    def __init__(self, params, device="cpu"):
        super().__init__(params, device)
        self.footprint = float(params.get("footprint", 0.02))
        self.segment = float(params.get("segment", 0.1))
        self.align = bool(params.get("align", True))
        self.noise = bool(params.get("noise", True))
        self._G = None

    def forward(self, H, mask=None):
        fld = H.fields[self.field_name]
        ck, cn, rho, px, py = fld.grid
        dt = float(getattr(H, "sub_dt", None) or getattr(H, "dt", 1.0))
        dx = float(H.world_size[0]) / fld.grid.shape[1]
        kb = self.k_on * (2 * self.capture + (PI * self.capture ** 2 / self.segment if self.segment > 0 else 0.0))
        kout = [self.k_off[i] + abs(self.v[i]) / self.Lf for i in (0, 1)]
        xi_m = self.kT / self.D
        zeta = 3 * PI * self.eta / (math.log(self.Lf / self.d) + 0.312)
        re = rho.clamp_min(1e-6)
        hx, hy = px / re, py / re
        a2 = hx * hx + hy * hy
        sc = torch.where(a2 > 1, a2.sqrt(), torch.ones_like(a2))
        hx, hy, a2 = hx / sc, hy / sc, a2.clamp(max=1)
        phi = [kb * rho / (kb * rho + kout[i]) for i in (0, 1)]

        # ---- motors: bound share walks along the mean tangent into free area, the rest diffuses out of crowded membrane
        free = torch.ones_like(rho)
        if self.footprint > 0:
            free = (1 - (ck + cn) * PI * self.footprint ** 2 - rho * self.d).clamp_min(0.25)
            g = -torch.log(free)
        new = []
        for i, c in ((0, ck), (1, cn)):
            Di = self.D * (1 - phi[i]) + phi[i] * self.v[i] ** 2 * (1 - a2) / (2 * kout[i])
            w = self.v[i] * phi[i] * free
            dc = _div_diff_iso(c, Di, dx) - _div_muscl_iso(c, w * hx, w * hy, dx)
            if self.footprint > 0:
                dc = dc - _div_drift_iso(c, self.D * (1 - phi[i]), g, dx)
            if self.noise:
                dc = dc - _div_number_noise(c, Di, dt, dx)
            new.append(c + dt * dc)

        # ---- microtubules: glide at the force-balance speed u along their axis
        fk, fn = phi[0] * ck, phi[1] * cn
        u = -xi_m * (self.v[0] * fk + self.v[1] * fn) / (zeta * re + xi_m * (fk + fn))
        Dr = self.D_rho * (1 + (rho / self.rho_c) ** 3)
        Fr, Fx, Fy = _div_tubules_iso(rho, px, py, u, dx)
        nrho = rho + dt * (_div_diff_iso(rho, Dr, dx) - Fr)
        npx = px + dt * (_div_diff_iso(px, Dr, dx) - Fx)
        npy = py + dt * (_div_diff_iso(py, Dr, dx) - Fy)

        # ---- microtubules: steric encounters turn each tubule toward the axis of the tubules it meets within its length
        if self.align:
            if self._G is None or self._G.shape[0] != rho.shape[0]:
                self._G = _gauss_fft(tuple(rho.shape), 0.5 * self.Lf / dx, rho.device, rho.dtype)
            sm = lambda f: torch.fft.irfft2(torch.fft.rfft2(f) * self._G, s=f.shape)
            gain = 0.25 * (4 / PI) * u.abs() * rho * (1 - a2) * rho / sm(rho).clamp_min(1e-6)
            npx = npx + dt * gain * sm(px)
            npy = npy + dt * gain * sm(py)
        nrho = nrho.clamp_min(0)
        sp = (nrho / (npx * npx + npy * npy).sqrt().clamp_min(1e-12)).clamp(max=1)
        fld.grid = torch.stack([new[0].clamp_min(0), new[1].clamp_min(0), nrho, npx * sp, npy * sp])
        return {}


# ---- the agent scale with Cytosim's numerics: one binding trial per segment in reach, implicit bending ------------------------------------------------------------
@register_operator("motor_transport", model="anchor_spring_segments", family="motility", set="particle", kind="structural",
                   title="membrane-anchored motors as anchor_spring, binding as Cytosim: one trial per microtubule segment in reach",
                   equation=r"""$$P_{bind}=1-(1-p)^{n_r},\qquad p=1-e^{-k_{on}\Delta t}$$""")
class MotorTransportAnchorSpringSegments(MotorTransportAnchorSpring):
    r"""`motor_transport[anchor_spring]` with Cytosim's binding rule (FiberGrid::tryToAttach): a free motor draws one trial of probability p for every
    microtubule segment whose closest point lies within `capture`, and binds, at that closest point, to one of the segments whose trial succeeded, picked
    uniformly. A motor beside n_r segments (two near a node, more in a bundle) therefore binds about n_r times faster. Segments are looked up in a grid of cells
    of side seg / 2 + capture on the GPU (segment midpoints), rebuilt every step.
    motor, tubule -> motor, tubule: as anchor_spring.

        P_{bind}=1-(1-p)^{n_r},\qquad p=1-e^{-k_{on}\Delta t}
        P_{bind}   the probability that a free motor binds in one step
        n_r        the number of segments within `capture` of it
        p          one segment's trial probability, k_on of its type times the step dt

    Reference: Nedelec, F. & Foethke, D. (2007). New J. Phys. 9, 427 (Cytosim, FiberGrid::tryToAttach); Suresh, B., Silberzan, F. et al. (2026). bioRxiv 10.64898/2026.11.26.769438."""
    SYMBOLS = {"P_{bind}": "binding probability per step", "n_r": "segments in reach", "p": "one trial's probability"}
    PARAM_ROLES = dict(MotorTransportAnchorSpring.PARAM_ROLES)

    def __init__(self, params, device="cpu"):
        super().__init__(params, device)
        self.last = {}

    def _bind(self, H, Xu, Lf, xn, u, kon, box, dt, g):
        """Free motors `u` that bind this step -> (their indices, microtubule, arc position from the minus end), one trial per segment in reach."""
        dev, dt_ = xn.device, xn.dtype
        n = Xu.shape[1]
        A, B = Xu[:, :-1].reshape(-1, 2), Xu[:, 1:].reshape(-1, 2)
        rest = Lf / (n - 1)
        x = xn[u]
        qi, sj, _ = _near_pairs(x, torch.remainder(0.5 * (A + B), box), box, 0.5 * float(rest.max()) + self.capture)
        ap = _min_image(x[qi] - A[sj], box)
        ab = B[sj] - A[sj]
        t = ((ap * ab).sum(-1) / (ab * ab).sum(-1).clamp_min(1e-12)).clamp(0, 1)
        r = ap - t[:, None] * ab
        p = 1 - torch.exp(-kon[u[qi]] * dt)
        ok = ((r * r).sum(-1) <= self.capture ** 2) & (torch.rand(qi.shape, device=dev, dtype=dt_, generator=g) < p)
        qi, sj, t = qi[ok], sj[ok], t[ok]
        perm = torch.randperm(qi.numel(), device=dev, generator=g)
        qs, order = torch.sort(qi[perm], stable=True)
        first = torch.ones_like(qs, dtype=torch.bool)
        first[1:] = qs[1:] != qs[:-1]
        k = perm[order[first]]
        f = sj[k] // (n - 1)
        self.last = {"pairs_tested": int(ok.numel()), "binding": int(k.numel())}
        return u[qi[k]], f, (sj[k] % (n - 1) + t[k]) * rest[f]


@register_operator("filament_mechanics", model="implicit_bending", family="mechanics", set="particle", kind="lateral",
                   title="overdamped microtubule chains as growing_chain, bending implicit on every velocity of the step, growth slowed by the force on the plus end",
                   equation=r"""$$\Big(\mathbf I+\Delta t\,\mu\,\frac{\kappa}{\ell_0^3}\,\mathsf D^{\!\top}\mathsf D\Big)\mathbf x'=\mathbf x+\Delta t\big(\mathbf V+\mu\,\mathbf f^{s}+\mu\,\mathbf f^{st}\big),\qquad \dot\ell_0=\frac{v_g}{n-1}\,e^{\min(f_+,0)/F_g}$$""")
class FilamentMechanicsImplicitBending(FilamentMechanicsGrowingChain):
    r"""`filament_mechanics[growing_chain]` with the bending solved implicitly, as Cytosim does, so a chain of 0.1 um segments stays stable at 1 ms steps
    (the explicit step needs dt mu kappa / l^3 * 16 < 2). The bending rigidity acts over the chain's current segment length l0 (the block `rest`), and the
    implicit step takes every velocity the other operators already emitted on the set this tick (V: motor reactions, thermal kicks), so this operator must be
    scheduled LAST for its set; it returns the difference to the solved displacement. D is the (n-2) x n second difference, diagonalised once. Growth is
    slowed by f_+, the steric force on the plus-end node along the last segment (negative when it pushes back), as Cytosim's growing_force; motors are
    added only after growth, so their force is not part of f_+.
    tubule -> tubule: reads pos, rest and the set's accumulated velocity, emits the nodes' velocity and the rate of rest.

        \Big(\mathbf I+\Delta t\,\mu\,\frac{\kappa}{\ell_0^3}\,\mathsf D^{\!\top}\mathsf D\Big)\mathbf x'=\mathbf x+\Delta t\big(\mathbf V+\mu\,\mathbf f^{s}+\mu\,\mathbf f^{st}\big),\qquad \dot\ell_0=\frac{v_g}{n-1}\,e^{\min(f_+,0)/F_g}
        x, x'        the chain's nodes now and after the step
        \mu          `mobility`, one node's mobility, um / (pN s)
        \kappa       `kappa`, the bending rigidity, pN um^2
        \ell_0       the chain's current segment rest length, um
        V            the velocity the earlier operators emitted on the nodes this tick
        f^s, f^{st}  the segment springs and the steric forces
        f_+          the steric force on the plus end along the last segment, pN
        v_g, F_g     `grow_speed` um / s and `F_grow` pN

    Reference: Nedelec, F. & Foethke, D. (2007). New J. Phys. 9, 427 (Cytosim: implicit integration, ClassicFiber growing_force)."""
    SYMBOLS = {"x, x'": "nodes now, after", "\\mu": "`mobility`", "\\kappa": "`kappa`", "\\ell_0": "rest", "V": "earlier velocities",
               "f^s, f^{st}": "springs, steric", "f_+": "plus-end force", "v_g, F_g": "growth"}

    def __init__(self, params, device="cpu"):
        super().__init__(params, device)
        self._eig = None

    def _pairs(self, S, box):
        """Pairs [p, 2] of sample points of two different chains within steric_r + 0.03 um: the segments that come that close first (GPU cell list over
        their midpoints), then the samples each of them carries."""
        m, per, dev = self.W.shape[0], self.per, S.device
        R = self.steric_r + 0.03
        N = S.reshape(-1, m, 2)[:, ::per]
        ns = N.shape[1] - 1
        A, B = N[:, :-1].reshape(-1, 2), N[:, 1:].reshape(-1, 2)
        AB = B - A
        lmax = float(AB.norm(dim=1).max())
        a, b, dm = _near_pairs(0.5 * (A + B), 0.5 * (A + B), box, R + lmax)
        k = (a // ns) < (b // ns)
        a, b, dm = a[k], b[k], dm[k]
        d2 = torch.minimum(torch.minimum(_point_segment_d2(A[a], A[b], AB[b], box), _point_segment_d2(B[a], A[b], AB[b], box)),
                           torch.minimum(_point_segment_d2(A[b], A[a], AB[a], box), _point_segment_d2(B[b], A[a], AB[a], box)))
        k = (d2 < R * R) | ((dm * dm).sum(-1) <= lmax * lmax)
        a, b = a[k], b[k]
        o = torch.arange(per + 1, device=dev)
        own = lambda g, sh: ((o < per).reshape(sh) | ((g % ns) == ns - 1)[:, None, None])
        ok = own(a, (1, -1, 1)) & own(b, (1, 1, -1))
        ia = (((a // ns) * m + (a % ns) * per)[:, None, None] + o[None, :, None]).expand(ok.shape)[ok]
        ib = (((b // ns) * m + (b % ns) * per)[:, None, None] + o[None, None, :]).expand(ok.shape)[ok]
        dv = _min_image(S[ib] - S[ia], box)
        keep = (dv * dv).sum(-1) < R * R
        return torch.stack([ia[keep], ib[keep]], 1)

    def forward(self, H, mask=None):
        T = H.level(self.at)
        dev, dt_ = T.state.device, T.state.dtype
        dt = float(getattr(H, "dt", 1.0))
        box = torch.as_tensor(H.world_size[:2]).to(dev, dt_)
        Xu, e = _unwrapped_chains(T.get("pos"), self.n, box)
        nF, n = Xu.shape[0], self.n
        rest = T.get("rest").reshape(nF, n)[:, 0]
        k_s = self.relax / (self.mu * dt)
        ln = e.norm(dim=2, keepdim=True).clamp_min(1e-9)
        Fn = torch.zeros_like(Xu)
        if self._eig is None or self._eig[0].device != dev:
            D = torch.zeros(n - 2, n, dtype=torch.float64)
            for k in range(n - 2):
                D[k, k], D[k, k + 1], D[k, k + 2] = 1.0, -2.0, 1.0
            lam, Qm = torch.linalg.eigh(D.T @ D)
            self._eig = (lam.clamp_min(0).to(dev, dt_), Qm.to(dev, dt_))
        lam, Qm = self._eig

        # ---- segment springs and steric repulsion, explicit
        fs = k_s * (ln - rest[:, None, None]) * e / ln
        Fn[:, :-1] += fs
        Fn[:, 1:] -= fs
        Fst = torch.zeros_like(Xu)
        if self.steric_k > 0:
            if self.W is None or self.W.device != dev:
                self.W = _chain_interp(n, self.per, dev)[0].to(dt_)
            S = torch.einsum("mn,fnc->fmc", self.W, Xu).reshape(-1, 2)
            if self.pairs is None or int(getattr(H, "frame", 0) or 0) % self.pair_every == 0:
                self.pairs = self._pairs(S, box)
            if self.pairs.shape[0]:
                I, J = self.pairs[:, 0], self.pairs[:, 1]
                dv = _min_image(S[J] - S[I], box)
                dn = dv.norm(dim=1, keepdim=True).clamp_min(1e-9)
                fp = self.steric_k * (self.steric_r - dn).clamp_min(0) * dv / dn
                Fp = torch.zeros_like(S).index_add_(0, J, fp).index_add_(0, I, -fp)
                Fst = torch.einsum("mn,fmc->fnc", self.W, Fp.reshape(nF, -1, 2))

        # ---- growth slowed by the steric force pushing back on the plus end
        f_plus = (Fst[:, -1] * (e[:, -1] / ln[:, -1])).sum(-1)
        grow = torch.minimum(self.vg * torch.exp(f_plus.clamp(max=0) / self.Fg) / (n - 1), (self.seg - rest).clamp_min(0) / dt)

        # ---- implicit bending over every velocity of this tick
        V = H.delta(self.at).reshape(nF, n, 2) if self.at in H._delta else torch.zeros_like(Xu)
        rhs = Xu + dt * (V + self.mu * (Fn + Fst))
        damp = 1.0 / (1.0 + dt * self.mu * (self.kappa / rest.clamp_min(1e-6) ** 3)[:, None] * lam[None, :])     # [F, n]
        Xn = torch.einsum("nk,fk,fkc->fnc", Qm, damp, torch.einsum("nk,fnc->fkc", Qm, rhs))
        return {self.at: ((Xn - Xu) / dt - V).reshape(-1, 2), (self.at, "rest"): grow[:, None].expand(nF, n).reshape(-1, 1)}


# ---- the agent scale, binding trials in one compiled pass over the free motors ---------------------------------------------------------------------------------
from plexus.operators.mpm_ops import HAVE_WARP, _wp_launch  # noqa: E402

if HAVE_WARP:
    import warp as wp

    @wp.kernel
    def _mt_bind_trials(X: wp.array(dtype=wp.vec2), P: wp.array(dtype=float), A: wp.array(dtype=wp.vec2), B: wp.array(dtype=wp.vec2),
                        START: wp.array(dtype=wp.int32), ORD: wp.array(dtype=wp.int32), gx: int, gy: int, cx: float, cy: float, Lx: float, Ly: float,
                        cap2: float, seed: int, SEG: wp.array(dtype=wp.int32), TT: wp.array(dtype=float)):
        """One trial per segment within reach of free motor i; SEG = one of the segments whose trial succeeded, picked uniformly (-1: none), TT = where on it."""
        i = wp.tid()
        x = X[i]
        ix = wp.min(int((x[0] - Lx * wp.floor(x[0] / Lx)) / cx), gx - 1)
        iy = wp.min(int((x[1] - Ly * wp.floor(x[1] / Ly)) / cy), gy - 1)
        st = wp.rand_init(seed, i)
        p = P[i]
        hits = int(0)
        sel = int(-1)
        ts = float(0.0)
        for ox in range(3):
            jx = (ix + ox - 1 + gx) % gx
            for oy in range(3):
                jy = (iy + oy - 1 + gy) % gy
                c = jx * gy + jy
                for q in range(START[c], START[c + 1]):
                    s = ORD[q]
                    a = A[s]
                    ab = B[s] - a
                    ap = x - a
                    ap = wp.vec2(ap[0] - Lx * wp.round(ap[0] / Lx), ap[1] - Ly * wp.round(ap[1] / Ly))
                    t = wp.clamp(wp.dot(ap, ab) / wp.max(wp.dot(ab, ab), 1.0e-12), 0.0, 1.0)
                    d = ap - t * ab
                    if wp.dot(d, d) <= cap2:
                        if wp.randf(st) < p:
                            hits += 1
                            if wp.randf(st) * float(hits) < 1.0:
                                sel = s
                                ts = t
        SEG[i] = sel
        TT[i] = ts


@register_operator("motor_transport", model="anchor_spring_segments_warp", family="motility", set="particle", kind="structural",
                   title="membrane-anchored motors as anchor_spring_segments, the binding trials of all free motors in one compiled pass",
                   equation=r"""$$P_{bind}=1-(1-p)^{n_r},\qquad p=1-e^{-k_{on}\Delta t}$$""")
class MotorTransportAnchorSpringSegmentsWarp(MotorTransportAnchorSpringSegments):
    r"""`motor_transport[anchor_spring_segments]`, same binding rule, computed by one warp kernel: every free motor walks the segments filed in the 3 x 3
    cells around it (cells of side half the longest segment + `capture` + a 0.04 um margin, segments filed by midpoint and filed again once one has moved 0.02 um), draws one trial per segment within `capture` and keeps
    one of the successes with equal chance. The random draws come from warp's generator, seeded each step from the operator's own: the same statistics as
    anchor_spring_segments, not the same numbers.
    motor, tubule -> motor, tubule: as anchor_spring.

        P_{bind}=1-(1-p)^{n_r},\qquad p=1-e^{-k_{on}\Delta t}
        P_{bind}   the probability that a free motor binds in one step
        n_r        the number of segments within `capture` of it
        p          one segment's trial probability, k_on of its type times the step dt

    Reference: Nedelec, F. & Foethke, D. (2007). New J. Phys. 9, 427 (Cytosim, FiberGrid::tryToAttach)."""
    SYMBOLS = dict(MotorTransportAnchorSpringSegments.SYMBOLS)
    PARAM_ROLES = dict(MotorTransportAnchorSpringSegments.PARAM_ROLES)
    SKIN = 0.02     # um a segment midpoint may move before the cells are filed again

    def __init__(self, params, device="cpu"):
        super().__init__(params, device)
        self._cells = None

    def _bind(self, H, Xu, Lf, xn, u, kon, box, dt, g):
        """Free motors `u` that bind this step -> (their indices, microtubule, arc position from the minus end)."""
        dev = xn.device
        n = Xu.shape[1]
        rest = Lf / (n - 1)
        f32 = lambda a: a.to(torch.float32).contiguous()
        A, B = f32(Xu[:, :-1].reshape(-1, 2)), f32(Xu[:, 1:].reshape(-1, 2))
        mid = 0.5 * (A + B)
        reach = 0.5 * float((B - A).norm(dim=1).max()) + self.capture
        c = self._cells
        if c is None or c["mid"].shape != mid.shape or reach + self.SKIN > c["side"] or float(_min_image(mid - c["mid"], box).norm(dim=1).max()) > self.SKIN:
            G = torch.clamp((box / (reach + 2 * self.SKIN)).floor().long(), min=3)
            cell = box / G
            cm = torch.minimum((torch.remainder(mid, box) / cell).long(), G - 1)
            lin = cm[:, 0] * int(G[1]) + cm[:, 1]
            start = torch.zeros(int(G[0] * G[1]) + 1, dtype=torch.int32, device=dev)
            start[1:] = torch.cumsum(torch.bincount(lin, minlength=int(G[0] * G[1])), 0)
            c = self._cells = {"mid": mid, "side": float(cell.min()), "G": (int(G[0]), int(G[1])), "cell": (float(cell[0]), float(cell[1])),
                               "start": start, "order": torch.argsort(lin).to(torch.int32)}
        (gx, gy), cell, start, order = c["G"], c["cell"], c["start"], c["order"]
        seg = torch.full((u.numel(),), -1, dtype=torch.int32, device=dev)
        tt = torch.zeros(u.numel(), dtype=torch.float32, device=dev)
        if u.numel():
            seed = int(torch.randint(0, 2 ** 31 - 1, (1,), device=dev, generator=g))
            _wp_launch(_mt_bind_trials, u.numel(), dev,
                       [wp.from_torch(f32(xn[u]), dtype=wp.vec2), wp.from_torch(f32(1 - torch.exp(-kon[u] * dt))), wp.from_torch(A, dtype=wp.vec2),
                        wp.from_torch(B, dtype=wp.vec2), wp.from_torch(start), wp.from_torch(order), gx, gy, cell[0], cell[1],
                        float(box[0]), float(box[1]), self.capture ** 2, seed, wp.from_torch(seg), wp.from_torch(tt)])
        k = torch.nonzero(seg >= 0).flatten()
        sj = seg[k].long()
        f = sj // (n - 1)
        self.last = {"binding": int(k.numel())}
        return u[k], f, (sj % (n - 1) + tt[k].to(rest.dtype)) * rest[f]


# ---- the agent scale, the whole motor step in compiled passes: bound motors walk, pull and unbind, free motors diffuse, then the binding trials -----------------
if HAVE_WARP:
    @wp.kernel
    def _mt_motor_step(XA: wp.array(dtype=wp.vec2), BOUND: wp.array(dtype=wp.int32), FID: wp.array(dtype=wp.int32), S: wp.array(dtype=float),
                       TYP: wp.array(dtype=wp.int32), V0: wp.array(dtype=float), KOFF: wp.array(dtype=float), XU: wp.array(dtype=wp.vec2),
                       REST: wp.array(dtype=float), LF: wp.array(dtype=float), n: int, k: float, xi: float, Fs: float, Fd: float, kT: float, D: float,
                       dt: float, Lx: float, Ly: float, seed: int, XN: wp.array(dtype=wp.vec2), FN: wp.array(dtype=wp.vec2)):
        """One step of motor i: bound, as anchor_spring (link force, walking slowed by the force, exact relaxation of the anchor, unbinding); free, diffusion.
        Writes XN (the new anchor, unwrapped next to the old one), BOUND and S in place, adds the hand's force to the two nodes of its segment in FN."""
        i = wp.tid()
        st = wp.rand_init(seed, i)
        xa = XA[i]
        if BOUND[i] == 1:
            f = FID[i]
            r = REST[f]
            q = wp.clamp(S[i] / r, 0.0, float(n - 1) - 1.0e-4)
            j = int(wp.floor(q))
            fr = q - float(j)
            x0 = XU[f * n + j]
            ev = XU[f * n + j + 1] - x0
            xh = x0 + fr * ev
            tan = ev / wp.max(wp.length(ev), 1.0e-9)
            d = xa - xh
            d = wp.vec2(d[0] - Lx * wp.round(d[0] / Lx), d[1] - Ly * wp.round(d[1] / Ly))
            F = k * d
            v0 = V0[TYP[i]]
            sg = wp.sign(v0)
            s = S[i] + v0 * wp.clamp(1.0 + sg * wp.dot(F, tan) / Fs, 0.0, 2.0) * dt
            ex = wp.exp(-k / xi * dt)
            Fh = (xi * (1.0 - ex) / dt) * d
            wp.atomic_add(FN, f * n + j, Fh * (1.0 - fr))
            wp.atomic_add(FN, f * n + j + 1, Fh * fr)
            sd = wp.sqrt(kT / k * (1.0 - ex * ex))
            xn = xh + d * ex + sd * wp.vec2(wp.randn(st), wp.randn(st))
            XN[i] = xa + wp.vec2((xn - xa)[0] - Lx * wp.round((xn - xa)[0] / Lx), (xn - xa)[1] - Ly * wp.round((xn - xa)[1] / Ly))
            S[i] = s
            if wp.randf(st) < 1.0 - wp.exp(-KOFF[TYP[i]] * wp.exp(wp.length(F) / Fd) * dt) or s <= 0.0 or s >= LF[f]:
                BOUND[i] = 0
        else:
            sd = wp.sqrt(2.0 * D * dt)
            XN[i] = xa + sd * wp.vec2(wp.randn(st), wp.randn(st))


@register_operator("motor_transport", model="anchor_spring_segments_fused", family="motility", set="particle", kind="structural",
                   title="membrane-anchored motors as anchor_spring_segments_warp, the step of every motor in one compiled pass before the binding trials",
                   equation=r"""$$v=v_0\Big(1+\frac{\mathrm{sgn}(v_0)\,\mathbf f\cdot\hat{\mathbf t}}{F_s}\Big)_{[0,2]},\qquad \mathbf f=k\,(\mathbf x_a-\mathbf x_h),\qquad k_{off}(f)=k_{off}\,e^{|\mathbf f|/F_d}$$""")
class MotorTransportAnchorSpringSegmentsFused(MotorTransportAnchorSpringSegmentsWarp):
    r"""`motor_transport[anchor_spring_segments_warp]`, same rules, with the bound motors' step (link force, walking, anchor relaxation, unbinding) and the free
    motors' diffusion in one warp kernel, one thread per motor, the hands' forces added to the tubule nodes atomically; the binding trials of the motors that
    were free at the start of the step follow as in the warp variant. The random draws come from warp's generator, seeded each step from the operator's own:
    the same statistics as anchor_spring_segments, not the same numbers.
    motor, tubule -> motor, tubule: as anchor_spring.

        v=v_0\Big(1+\frac{\mathrm{sgn}(v_0)\,\mathbf f\cdot\hat{\mathbf t}}{F_s}\Big)_{[0,2]},\qquad \mathbf f=k\,(\mathbf x_a-\mathbf x_h),\qquad k_{off}(f)=k_{off}\,e^{|\mathbf f|/F_d}
        every symbol as `motor_transport[anchor_spring]`

    Reference: as anchor_spring; Nedelec, F. & Foethke, D. (2007). New J. Phys. 9, 427 (Cytosim)."""
    SYMBOLS = dict(MotorTransportAnchorSpringSegmentsWarp.SYMBOLS)
    PARAM_ROLES = dict(MotorTransportAnchorSpringSegmentsWarp.PARAM_ROLES)

    def forward(self, H, mask=None):
        Q, T = H.level(self.at), H.level(self.rods)
        dev, dt_ = Q.state.device, Q.state.dtype
        if self._g is None or self._g.device != dev:
            self._g = torch.Generator(device=dev).manual_seed(self.seed)
            self.Wr, self.fr = (a.to(dt_) for a in _chain_interp(self.n, 10, dev))
        g = self._g
        dt = float(getattr(H, "dt", 1.0))
        box = torch.as_tensor(H.world_size[:2]).to(dev, dt_)
        Xu, _ = _unwrapped_chains(T.get("pos"), self.n, box)
        nF = Xu.shape[0]
        Lf = T.get("rest").reshape(nF, self.n)[:, 0] * (self.n - 1)
        rest = Lf / (self.n - 1)
        f32 = lambda a: a.to(torch.float32).contiguous()
        i32 = lambda a: a.to(torch.int32).contiguous()
        xa = f32(Q.get("pos"))
        was = Q.get("bound")[:, 0] > 0.5
        bound = i32(was)
        fid = i32(Q.get("tubule")[:, 0].round())
        s = f32(Q.get("s")[:, 0])
        typ = i32(Q.node_type.to(dev))
        xn = torch.empty_like(xa)
        Fn = torch.zeros(nF * self.n, 2, dtype=torch.float32, device=dev)
        seed = int(torch.randint(0, 2 ** 31 - 1, (1,), device=dev, generator=g))
        _wp_launch(_mt_motor_step, xa.shape[0], dev,
                   [wp.from_torch(xa, dtype=wp.vec2), wp.from_torch(bound), wp.from_torch(fid), wp.from_torch(s), wp.from_torch(typ),
                    wp.from_torch(torch.tensor(self.v, dtype=torch.float32, device=dev)), wp.from_torch(torch.tensor(self.k_off, dtype=torch.float32, device=dev)),
                    wp.from_torch(f32(Xu.reshape(-1, 2)), dtype=wp.vec2), wp.from_torch(f32(rest)), wp.from_torch(f32(Lf)), self.n, self.k_link,
                    self.kT / self.D, self.F_stall, self.F_det, self.kT, self.D, dt, float(box[0]), float(box[1]), seed,
                    wp.from_torch(xn, dtype=wp.vec2), wp.from_torch(Fn, dtype=wp.vec2)])
        xn = xn.to(dt_)
        u = torch.nonzero(~was).flatten()
        kon = torch.as_tensor(self.k_on, device=dev, dtype=dt_)[Q.node_type.long().to(dev)]
        ub, fb, sb = self._bind(H, Xu, Lf, xn, u, kon, box, dt, g)
        bound, fid, s = bound.to(dt_), fid.to(dt_), s.to(dt_)
        fid[ub] = fb.to(dt_)
        s[ub] = sb.to(dt_)
        bound[ub] = 1.0
        Q.state[:, Q.state_schema["bound"][0]] = bound
        Q.state[:, Q.state_schema["tubule"][0]] = fid
        Q.state[:, Q.state_schema["s"][0]] = s
        return {self.at: (xn - Q.get("pos")) / dt, self.rods: (self.mu * Fn.to(dt_)).reshape(-1, 2)}


# ---- the agent scale with a derivative: every motor carries d(position) / d(rates), no tape ------------------------------------------------------------------------
TANGENT_COLS = ("v", "k_on", "k_off", "diff")


@register_operator("motor_transport", model="anchor_spring_segments_tangent", family="motility", set="particle", kind="structural",
                   title="membrane-anchored motors as anchor_spring_segments, one set of random draws per motor, each motor carrying the derivative of its position with respect to the rates",
                   equation=r"""$$\frac{\partial\mathbf x}{\partial v}\mathrel{+}=\hat{\mathbf t}\,\ell\,\Delta t\ \ (\text{bound}),\qquad \frac{\partial\mathbf x}{\partial D}\mathrel{+}=\frac{\boldsymbol\xi}{2D}\ \ (\text{free}),\qquad \frac{\partial\mathbf x}{\partial k}=-\frac{1}{p}\frac{\partial p}{\partial k}\,(\mathbf y-\mathbf x)\ \ (\text{after an event of probability }p)$$""")
class MotorTransportAnchorSpringSegmentsTangent(MotorTransportAnchorSpringSegments):
    r"""The rules of `motor_transport[anchor_spring_segments]` with two changes. (1) The random numbers are drawn per motor and per step whatever the motor's state
    (two uniforms for unbinding and binding, one to pick the segment, two normal pairs), so two runs with the same seed and different rates differ only where an
    event differs; a free motor binds with P = 1 - (1 - p)^{n_r} to one of the n_r segments in reach picked uniformly, the law of one trial per segment. The same
    statistics as anchor_spring_segments, not the same numbers. (2) Every motor carries T = d(position) / d(v, k_on, k_off of its type, diff), [N, 2, 4], updated
    forward with the step, so no tape is kept and the horizon is free:
      walking    a bound motor adds t l dt to its v column (l the load factor of its speed); the sum since it bound is taken back when it runs off an end,
                 where it leaves from the end whatever v is;
      diffusion  a free motor adds its kick / (2 D) to its diff column;
      events     the yes/no draws stay hard. An event that happens leaves a ghost y, the motor had the event not happened: after an unbinding a hand that walks
                 on unloaded along the tubule's direction, after a binding a motor that diffuses on with the motor's own kicks. The ghost weighs
                 m = -(1 / p) dp / dk (p the event's probability, k the event's rate) and the motor's column of k holds m (y - x). A ghost ends when the motor's
                 state flips again, or at the population's own rate per step (unbindings per bound motor for a hand, bindings per free motor for a diffusing
                 ghost): the ghost then is in the motor's state, displaced, and m (y - x) stays in T.
    Not carried: the microtubules' own response to the rates (the motors' pull on them), and the load's dependence on the rates. `tangent(H)` returns T with the
    live ghosts, `ghosts(H)` the live ghosts themselves, `pos_with_grad(H)` the positions with T attached to the operator's rate tensors.
    motor, tubule -> motor, tubule: as anchor_spring.

        \frac{\partial\mathbf x}{\partial v}\mathrel{+}=\hat{\mathbf t}\,\ell\,\Delta t,\qquad \frac{\partial\mathbf x}{\partial D}\mathrel{+}=\frac{\boldsymbol\xi}{2D},\qquad \frac{\partial\mathbf x}{\partial k}=-\frac{1}{p}\frac{\partial p}{\partial k}\,(\mathbf y-\mathbf x)
        t          the unit tangent toward the plus end at the hand
        \ell       the load factor of the walking speed, 0 to 2
        \xi        the diffusion kick of the step, um
        p          the probability of the event that happened (unbinding: 1 - exp(-k_off e^{|f|/F_d} dt); binding: 1 - exp(-k_on n_r dt))
        y          the ghost: the motor's position had the event not happened

    Reference: as anchor_spring_segments; Plexus exp43 (this work)."""
    SYMBOLS = {"t": "tangent", "\\ell": "load factor", "\\xi": "diffusion kick", "p": "event probability", "y": "ghost position"}
    PARAM_ROLES = dict(MotorTransportAnchorSpringSegments.PARAM_ROLES, forget="memory_of_the_population_event_rates_per_step")
    LEARNABLE = ("v", "k_on", "k_off", "diff")

    def __init__(self, params, device="cpu"):
        super().__init__(params, device)
        self.diff = self.D
        for k in self.LEARNABLE:
            setattr(self, k, torch.as_tensor(getattr(self, k), dtype=torch.float64, device=device))
        self.forget = float(params.get("forget", 0.99))
        self.S = None

    def _memory(self, N, dev, dt_):
        """The tangent T, the ghost of each motor (weight m, y = a + K for a diffusing ghost, y = a + n c for a hand), the walk since binding ts, the summed kicks K,
        the step count n, and the events / motor-steps of the population [unbinding, binding][type]."""
        if self.S is None or self.S["T"].shape[0] != N:
            z = lambda *sh: torch.zeros(*sh, device=dev, dtype=dt_)
            self.S = {"T": z(N, 2, 4), "m": z(N), "a": z(N, 2), "c": z(N, 2), "ts": z(N), "K": z(N, 2), "n": 0, "ev": z(2, 2), "ex": z(2, 2)}
        return self.S

    def _bind_draws(self, Xu, Lf, x, kon, u_on, u_pick, box, dt):
        """Free motors at x that bind this step -> (mask over them, microtubule, arc position from the minus end, segments in reach [m], binding probability [m])."""
        n = Xu.shape[1]
        A, B = Xu[:, :-1].reshape(-1, 2), Xu[:, 1:].reshape(-1, 2)
        rest = Lf / (n - 1)
        qi, sj, _ = _near_pairs(x, torch.remainder(0.5 * (A + B), box), box, 0.5 * float(rest.max()) + self.capture)
        ap = _min_image(x[qi] - A[sj], box)
        ab = B[sj] - A[sj]
        t = ((ap * ab).sum(-1) / (ab * ab).sum(-1).clamp_min(1e-12)).clamp(0, 1)
        r = ap - t[:, None] * ab
        ok = (r * r).sum(-1) <= self.capture ** 2
        qi, sj, t = qi[ok], sj[ok], t[ok]
        o = torch.argsort(qi * A.shape[0] + sj)
        qi, sj, t = qi[o], sj[o], t[o]
        nr = torch.bincount(qi, minlength=x.shape[0])
        first = torch.cumsum(nr, 0) - nr
        P = 1 - torch.exp(-kon * dt * nr)
        hit = u_on < P
        j = first[hit] + torch.minimum((u_pick[hit] * nr[hit]).long(), nr[hit] - 1)
        f = sj[j] // (n - 1)
        return hit, f, (sj[j] % (n - 1) + t[j]) * rest[f], nr, P

    def forward(self, H, mask=None):
        Q, T = H.level(self.at), H.level(self.rods)
        dev, dt_ = Q.state.device, Q.state.dtype
        if self._g is None or self._g.device != dev:
            self._g = torch.Generator(device=dev).manual_seed(self.seed)
        g = self._g
        dt = float(getattr(H, "dt", 1.0))
        box = torch.as_tensor(H.world_size[:2]).to(dev, dt_)
        n = self.n
        Xu, _ = _unwrapped_chains(T.get("pos"), n, box)
        nF = Xu.shape[0]
        Lf = T.get("rest").reshape(nF, n)[:, 0] * (n - 1)
        rest = Lf / (n - 1)
        xa = Q.get("pos")
        N = xa.shape[0]
        was = Q.get("bound")[:, 0] > 0.5
        fid = Q.get("tubule")[:, 0].round().long()
        s = Q.get("s")[:, 0].clone()
        typ = Q.node_type.long().to(dev)
        own = lambda p: p.detach().to(dev, dt_)[typ]
        v0, kon, koff = own(self.v), own(self.k_on), own(self.k_off)
        D = float(self.diff)
        xi_m = self.kT / D
        u_off, u_on, u_pick = (torch.rand(N, device=dev, dtype=dt_, generator=g) for _ in range(3))
        z_b, z_f = (torch.randn(N, 2, device=dev, dtype=dt_, generator=g) for _ in range(2))
        kick = math.sqrt(2 * D * dt) * z_f
        S = self._memory(N, dev, dt_)
        S["K"] += kick
        S["n"] += 1
        Tx, m, a, c, ts, K, k = S["T"], S["m"], S["a"], S["c"], S["ts"], S["K"], float(S["n"])
        xn = xa.clone()
        bound = was.clone()
        Fn = torch.zeros_like(Xu)

        # ---- 1) bound motors: link force, walking, anchor relaxing onto the hand, unbinding
        b = torch.nonzero(was).flatten()
        q = (s[b] / rest[fid[b]]).clamp(0, n - 1 - 1e-4)
        i = q.floor().long()
        fr = (q - i)[:, None]
        x0, x1 = Xu[fid[b], i], Xu[fid[b], i + 1]
        ev = x1 - x0
        xh = x0 + fr * ev
        tan = ev / ev.norm(dim=1, keepdim=True).clamp_min(1e-9)
        d = _min_image(xa[b] - xh, box)
        f = self.k_link * d
        load = (1 + torch.sign(v0[b]) * (f * tan).sum(1) / self.F_stall).clamp(0, 2)
        s[b] += v0[b] * load * dt
        ex = math.exp(-self.k_link / xi_m * dt)
        Fh = (xi_m * (1 - ex) / dt) * d
        Fn.index_put_((fid[b], i), Fh * (1 - fr), accumulate=True)
        Fn.index_put_((fid[b], i + 1), Fh * fr, accumulate=True)
        xn[b] = xh + d * ex + math.sqrt(self.kT / self.k_link * (1 - ex * ex)) * z_b[b]
        p = 1 - torch.exp(-koff[b] * torch.exp(f.norm(dim=1) / self.F_det) * dt)
        end = (s[b] <= 0) | (s[b] >= Lf[fid[b]])
        off = (u_off[b] < p) | end
        bound[b[off]] = False

        # ---- 2) free motors (not those that unbound this step): diffusion, then binding to a microtubule within reach
        u = torch.nonzero(~was).flatten()
        xn[u] = xa[u] + kick[u]
        hit, fb, sb, nr, P = self._bind_draws(Xu, Lf, xn[u], kon[u], u_on[u], u_pick[u], box, dt)
        ub = u[hit]
        fid[ub] = fb
        s[ub] = sb
        bound[ub] = True

        # ---- 3) the tangent: walking and diffusion, then the ghosts (ended at the population's rates or by the motor's own flip, started by this step's events)
        count = lambda idx: torch.bincount(typ[idx], minlength=2).to(dt_)
        E, X = S["ev"], S["ex"]
        E *= self.forget
        X *= self.forget
        E[0] += count(b[off])
        X[0] += count(b)
        E[1] += count(ub)
        X[1] += count(u)
        r_un, r_bi = E[0] / X[0].clamp(min=1.0), E[1] / X[1].clamp(min=1.0)
        gap = lambda y, idx: _min_image(y - xn[idx], box)
        Tx[b, :, 0] += tan * (load * dt)[:, None]
        ts[b] += load * dt
        st, go = b[~off], b[off]
        r = r_bi[typ[st]]
        Tx[st, :, 1] += (r * m[st])[:, None] * gap(a[st] + K[st], st)
        m[st] *= 1 - r
        Tx[go, :, 1] += m[go][:, None] * gap(a[go] + K[go], go)
        e, tg, pg = end[off], tan[off], p[off]
        Tx[go, :, 0] -= torch.where(e, ts[go], torch.zeros_like(ts[go]))[:, None] * tg
        ts[go] = 0
        m[go] = torch.where(e, torch.zeros_like(pg), -(1 - pg) * (-torch.log1p(-pg)) / (pg * koff[go]))
        c[go] = (v0[go] * dt)[:, None] * tg
        a[go] = xn[go] - k * c[go]
        Tx[u, :, 3] += kick[u] / (2 * D)
        st = u[~hit]
        r = r_un[typ[st]]
        Tx[st, :, 2] += (r * m[st])[:, None] * gap(a[st] + k * c[st], st)
        m[st] *= 1 - r
        Tx[ub, :, 2] += m[ub][:, None] * gap(a[ub] + k * c[ub], ub)
        Ph = P[hit]
        m[ub] = -nr[hit] * dt * (1 - Ph) / Ph
        a[ub] = xn[ub] - K[ub]
        c[ub] = 0
        ts[ub] = 0

        Q.state[:, Q.state_schema["bound"][0]] = bound.to(dt_)
        Q.state[:, Q.state_schema["tubule"][0]] = fid.to(dt_)
        Q.state[:, Q.state_schema["s"][0]] = s
        return {self.at: _min_image(xn - xa, box) / dt, self.rods: (self.mu * Fn).reshape(-1, 2)}

    def ghosts(self, H):
        """The live ghost of every motor -> (position [N, 2], weight [N], column of TANGENT_COLS [N]: k_on for a bound motor's diffusing ghost, k_off for a free
        motor's hand). A motor without a ghost has weight 0."""
        Q, S = H.level(self.at), self.S
        bound = Q.get("bound")[:, 0] > 0.5
        y = torch.where(bound[:, None], S["a"] + S["K"], S["a"] + float(S["n"]) * S["c"])
        return y, S["m"], torch.where(bound, 1, 2)

    def tangent(self, H, live=True):
        """d(position) / d(v, k_on, k_off, diff) of each motor's own type, [N, 2, 4]; `live` adds each live ghost as m (y - x)."""
        Tx = self.S["T"].clone()
        if live:
            Q = H.level(self.at)
            box = torch.as_tensor(H.world_size[:2]).to(Tx.device, Tx.dtype)
            y, m, col = self.ghosts(H)
            Tx.scatter_add_(2, col[:, None, None].expand(-1, 2, 1), (m[:, None] * _min_image(y - Q.get("pos"), box))[:, :, None])
        return Tx

    def _rates(self, H):
        """The rate tensors of each motor's own type, [N, 4] in the order of TANGENT_COLS, and that minus its own value (zero, with the gradient)."""
        typ = H.level(self.at).node_type.long().to(self.v.device)
        th = torch.stack([self.v[typ], self.k_on[typ], self.k_off[typ], self.diff.expand(typ.shape[0])], 1)
        return typ, th - th.detach()

    def pos_with_grad(self, H, live=True):
        """The motors' positions [N, 2], the state's own values, with `tangent` attached to the operator's rate tensors (v, k_on, k_off of the motor's type, diff)."""
        _, dth = self._rates(H)
        return H.level(self.at).get("pos").detach() + (self.tangent(H, live).to(dth.dtype) * dth[:, None, :]).sum(-1)

    def cloud(self, H):
        """The motors as weighted points whose density carries the gradient -> (x [2N, 2], type [2N], weight [2N]): every motor at its position (the ended
        ghosts' displacements attached) with weight 1 - g, and its live ghost where it is with weight g; g is zero and carries d/d(rate) = the ghost's weight."""
        typ, dth = self._rates(H)
        y, m, col = self.ghosts(H)
        g = m.to(dth.dtype) * dth.gather(1, col[:, None])[:, 0]
        box = torch.as_tensor(H.world_size[:2]).to(y.device, y.dtype)
        return torch.cat([self.pos_with_grad(H, live=False), torch.remainder(y, box).to(dth.dtype)]), torch.cat([typ, typ]), torch.cat([1 - g, g])


# ---- the projection from the agent scale to the field scale -----------------------------------------------------------------------------------------------------
def _deposit_periodic(x, w, nx, ny, box):
    """Weights w [m, k] of points x [m, 2] shared bilinearly between the centres of the nx x ny cells of a periodic box -> [k, nx, ny], summed per cell
    (differentiable in x and w)."""
    g = torch.remainder(x, box) / (box / torch.tensor([nx, ny], device=x.device, dtype=x.dtype)) - 0.5
    i0 = g.floor().long()
    f = g - i0
    acc = torch.zeros(nx * ny, w.shape[1], device=x.device, dtype=w.dtype)
    for dx in (0, 1):
        for dy in (0, 1):
            wt = ((1 - f[:, 0]) if dx == 0 else f[:, 0]) * ((1 - f[:, 1]) if dy == 0 else f[:, 1])
            acc = acc.index_add(0, ((i0[:, 0] + dx) % nx) * ny + (i0[:, 1] + dy) % ny, wt[:, None].to(w.dtype) * w)
    return acc.T.reshape(-1, nx, ny)


def coarsen_tubules_and_motors(xm, typ, xt, n, box, nx, ny, wm=None):
    """The five field channels (FIELD_CHANNELS) [5, nx, ny] of an agent state: motors xm [N, 2] of type typ [N] (0 KIF5B, 1 NCD; `wm` [N] weighs them, default
    1) per um^2, and the microtubules xt [F n, 2] (chains of n nodes, node 0 the minus end) as length and as length toward the plus end per um^2."""
    area = float(box[0] / nx) * float(box[1] / ny)
    wm = torch.ones(xm.shape[0], device=xm.device, dtype=xm.dtype) if wm is None else wm
    one = torch.stack([wm * (typ == 0), wm * (typ == 1)], 1)
    Xu, e = _unwrapped_chains(xt, n, box)
    mid = (0.5 * (Xu[:, 1:] + Xu[:, :-1])).reshape(-1, 2)
    e = e.reshape(-1, 2)
    seg = torch.cat([e.norm(dim=1, keepdim=True), e], 1)
    return torch.cat([_deposit_periodic(xm, one, nx, ny, box), _deposit_periodic(mid, seg.to(one.dtype), nx, ny, box)]) / area


@register_operator("coarsen", family="fields", set="field", kind="exchange", model="tubules_and_motors",
                   title="the agent scale counted onto the cells of the field scale: motors per type, microtubule length, microtubule polarity",
                   equation=r"""$$c_i(\mathbf r)=\frac{1}{h^2}\sum_{m\in i}W(\mathbf r-\mathbf x_m),\qquad \rho(\mathbf r)=\frac{1}{h^2}\sum_s\ell_s\,W(\mathbf r-\mathbf x_s),\qquad \mathbf p(\mathbf r)=\frac{1}{h^2}\sum_s\boldsymbol\ell_s\,W(\mathbf r-\mathbf x_s)$$""")
class CoarsenTubulesAndMotors(Exchange):
    r"""The projection P from the agent scale to the field scale. Writes the five channels of the grid field `at:` (those of `seed_field[tubules_and_motors]`:
    KIF5B, NCD, tubule, polarity x, polarity y) from the motor set `motors` and the microtubule set `rods` (chains of `nodes` nodes, node 0 the minus end):
    every motor and every microtubule segment (at its midpoint) is shared bilinearly between the four nearest cell centres of the periodic box. The field's
    cells may be any size (its `res`); the box is the model's world.
    motor, tubule -> field: reads the motors' pos and type and the tubules' pos; writes every channel of the field `at:`.

        c_i(\mathbf r)=\frac{1}{h^2}\sum_{m\in i}W(\mathbf r-\mathbf x_m),\qquad \rho(\mathbf r)=\frac{1}{h^2}\sum_s\ell_s\,W(\mathbf r-\mathbf x_s),\qquad \mathbf p(\mathbf r)=\frac{1}{h^2}\sum_s\boldsymbol\ell_s\,W(\mathbf r-\mathbf x_s)
        c_i        motors of type i per um^2
        \rho       um of microtubule per um^2
        p          um of microtubule per um^2, as a vector toward the plus end (|p| <= rho)
        W          the bilinear share of a point between the cell centres
        h          the cell side, um
        \ell_s     segment s of a microtubule, as a length and as a vector toward the plus end

    Reference: Plexus exp43 (this work)."""
    EMIT = None
    SUPPORTED_DIMS = [2]
    SYMBOLS = {"c_i": "motor density", "\\rho": "tubule length density", "p": "tubule polarity density", "W": "bilinear share", "h": "cell side", "\\ell_s": "segment"}
    PARAM_ROLES = {"motors": "motor_set", "rods": "microtubule_set", "nodes": "nodes_per_microtubule"}
    REQUIRES_PARAMS = ["nodes"]

    def __init__(self, params, device="cpu"):
        super().__init__(params, device)
        self.field_name = params["_at"]
        self.motors, self.rods, self.n = params.get("motors", "motor"), params.get("rods", "tubule"), int(params["nodes"])

    def forward(self, H, mask=None):
        fld, Q, T = H.fields[self.field_name], H.level(self.motors), H.level(self.rods)
        if fld.grid.shape[0] != len(FIELD_CHANNELS):
            raise ValueError(f"coarsen[tubules_and_motors]: field `{self.field_name}` needs components: {len(FIELD_CHANNELS)} {FIELD_CHANNELS}")
        fld.grid = self.project(H, fld.grid.shape[1], fld.grid.shape[2]).to(fld.grid.dtype)
        return {}

    def project(self, H, nx, ny, cloud=None):
        """The five channels [5, nx, ny] of the model's present state; `cloud` (x, type, weight) stands in for the motors (a cloud that carries a gradient)."""
        Q, T = H.level(self.motors), H.level(self.rods)
        xm, typ, wm = cloud if cloud is not None else (Q.get("pos"), Q.node_type.long().to(Q.state.device), None)
        box = torch.as_tensor(H.world_size[:2]).to(xm.device, xm.dtype)
        return coarsen_tubules_and_motors(xm, typ, T.get("pos").to(xm.dtype), self.n, box, nx, ny, wm)


