"""Motors that walk on microtubules made of chains of bodies (exp43 micro scale: Suresh, Silberzan et al. 2026, KIF5B and NCD).

    motor_walk[chain_polarity]   a motor body bound to a microtubule body pushes itself along the tubule's axis, toward its plus or minus end by its type, and the
                                 tubule body back by the same force
    bond_binding[delta_g_motor_step]   bond_binding[delta_g_molecule] that releases a bond whose bodies no longer touch and steps a bound motor's bond to the next
                                 tubule body toward its end
    motor_walk[tubule_points]    a motor near a microtubule reads its axis and polarity off the tubule points within reach and is driven along it at its speed,
                                 the tubule points back by the same force
    membrane_anchor[plane]       bodies held at a height per type (motors on a membrane, tubules resting above it) and slowed in the plane by a drag per type

A microtubule is a chain of bodies laid in slot order (seed_positions[packed] `chains`); the cell block `molecule` holds each body's chain (the chain's first
slot). Its POLARITY is that order: a body's place along its chain is its slot minus the chain's first slot, the minus end is place 0, the plus end the last.
"""
from __future__ import annotations

import torch

from plexus.models.base import Exchange, Lateral
from plexus.models.registry import register_operator


@register_operator("motor_walk", model="chain_polarity", family="mechanics", set="particle", kind="exchange",
                   title="bound motors push themselves along the microtubule toward its plus or minus end, and the microtubule back",
                   equation=r"""$$\mathbf a_{p\in m}=+s_{\tau(m)}\,\hat{\mathbf u}_t,\qquad \mathbf a_{p\in t}=-s_{\tau(m)}\,\hat{\mathbf u}_t,\qquad \hat{\mathbf u}_t=\frac{\mathbf c_{t+1}-\mathbf c_{t-1}}{\lVert\mathbf c_{t+1}-\mathbf c_{t-1}\rVert}$$""")
class MotorWalkChainPolarity(Exchange):
    r"""For every held bond in contact (a junction row with bound share above `bound_at` and contact area above `min_area`) between a motor body m and a body t of a microtubule chain, the points of m get
    the acceleration s along the tubule's local axis u_t, toward the plus end for a type with s > 0 and the minus end for s < 0, and the points of t the opposite
    one (equal point masses, so equal and opposite forces: what moves is set by the two bodies' drag and what else holds them). The axis is the line from the
    chain's previous body to its next (one side at an end). Computed once per frame from the bodies' centres; the outer schedule's delta holds through the
    substeps. A motor bound by several of its bodies pushes through each bond.
    pt -> pt (reads junction, cell): emits an acceleration on the material points.

        a_{p in m} = + s_tau(m) u_t,   a_{p in t} = - s_tau(m) u_t,   u_t = (c_{t+1} - c_{t-1}) / |c_{t+1} - c_{t-1}|
        m, t      a motor body and the microtubule body it is bound to
        tau(m)    the type of m
        s_tau     `push[tau]`: the acceleration, length / time^2, positive toward the plus end
        c_t       the centre of body t; t +- 1 its neighbours in the chain (the same `molecule`)
        u_t       the tubule's local axis at t, pointing to the plus end (higher slots)

    Reference: Plexus exp43 (this work); a motor's step taken by its anchor and its filament in proportion to their mobility after Howard, J. (2001).
    Mechanics of Motor Proteins and the Cytoskeleton, Sinauer."""
    EMIT = "mpm_acceleration"
    SUPPORTED_DIMS = [3]
    SYMBOLS = {"m, t": "a motor body and the microtubule body it is bound to", "tau(m)": "the type of m", "s_tau": "the push of type tau, toward the plus end",
               "c_t": "the centre of body t", "u_t": "the tubule's local axis, toward its plus end"}
    PARAM_ROLES = {"cells": "the_body_set", "junctions": "the_junction_set", "track": "the_microtubule_type", "push": "acceleration_per_motor_type",
                   "molecule_block": "cell_block_with_each_body_s_chain", "bound_at": "least_bound_share_of_a_held_bond", "min_area": "least_contact_area_of_a_pushing_bond"}
    REQUIRES_PARAMS = ["cells", "junctions", "track", "push"]

    def __init__(self, params, device="cpu"):
        super().__init__(params, device)
        self.at = params.get("_at", "pt")
        self.cells, self.junctions = str(params["cells"]), str(params["junctions"])
        self.track = str(params["track"])
        self.push = {str(k): float(v) for k, v in dict(params["push"]).items()}
        self.molecule_block = str(params.get("molecule_block", "molecule"))
        self.bound_at = float(params.get("bound_at", 0.5))
        self.min_area = float(params.get("min_area", 0.0))
        self.last = {}

    def forward(self, H, mask=None):
        P, C, J = H.level(self.at), H.level(self.cells), H.level(self.junctions)
        X = P.get("pos")
        dev, dt_ = X.device, X.dtype
        acc = torch.zeros_like(X)
        nC = int(C.state.shape[0])
        names = list(C.type_names)
        nt = C.node_type.long()
        s_of = torch.zeros(len(names), device=dev, dtype=dt_)
        for k, v in self.push.items():
            s_of[names.index(k)] = v
        tid = names.index(self.track)
        live = (J.occ > 0.5) & (J.get("rho")[:, 0] > self.bound_at) & (J.get("area")[:, 0] > self.min_area)
        if not bool(live.any()):
            self.last = {"bonds": 0}
            return {self.at: acc}
        ca = J.get("ca")[:, 0][live].round().long().clamp(0, nC - 1)
        cb = J.get("cb")[:, 0][live].round().long().clamp(0, nC - 1)
        a_is_t = nt[ca] == tid
        t = torch.where(a_is_t, ca, cb)
        m = torch.where(a_is_t, cb, ca)
        keep = (nt[t] == tid) & (nt[m] != tid) & (s_of[nt[m]] != 0)
        t, m = t[keep], m[keep]
        if t.numel() == 0:
            self.last = {"bonds": 0}
            return {self.at: acc}
        mol = C.state[:, C.state_schema[self.molecule_block][0]].round().long()
        c = C.get("pos")
        nxt = torch.where((t + 1 < nC) & (mol[(t + 1).clamp(max=nC - 1)] == mol[t]), t + 1, t)
        prv = torch.where((t - 1 >= 0) & (mol[(t - 1).clamp(min=0)] == mol[t]), t - 1, t)
        u = c[nxt] - c[prv]
        u = u / u.norm(dim=-1, keepdim=True).clamp_min(1e-9)
        f = s_of[nt[m]][:, None] * u
        cell_acc = torch.zeros(nC, X.shape[-1], device=dev, dtype=dt_).index_add(0, m, f).index_add(0, t, -f)
        acc = cell_acc[H.lift_index(self.at, self.cells).long()] * (P.occ > 0.5).to(dt_)[:, None]
        self.last = {"bonds": int(t.numel()), "plus": int((f * u).sum(-1).gt(0).sum())}
        return {self.at: acc if mask is None else acc * mask[:, None].to(dt_)}


from plexus.operators.binding_delta_g_ops import JunctionKineticsDeltaGMolecule  # noqa: E402


@register_operator("bond_binding", implementation="delta_g_motor_step", family="mechanics", set="junction", kind="lateral",
                   title="bind by free energy, release a bond whose bodies no longer touch, and step bound motors along their microtubule",
                   equation=r"""$$P(t\to t+d_{\tau})=1-e^{-k_{\tau}\,\Delta t},\qquad \rho_J\to 0\ \text{when}\ A_J=0$$""")
class JunctionKineticsDeltaGMotorStep(JunctionKineticsDeltaGMolecule):
    r"""bond_binding[delta_g_molecule] with two more rules for motors on microtubules (chains of bodies, polarity from slot order as in motor_walk[chain_polarity]):
    a held bond whose two bodies are no longer in contact (contact area 0: no point pair closer than the contact finder's `bond_range`) is released, and a held bond
    between a motor body m and a microtubule body t steps, with probability 1 - exp(-k_tau dt) per frame, to t + d_tau, the next body toward the plus end (d = +1)
    or the minus end (d = -1): the bond of (m, t) is released and that of (m, t + d) bound, provided (m, t + d) is in contact and t + d holds fewer bonds than its
    valence. A step past the chain's end releases the bond (the motor falls off the end). The bond spring then pulls the motor onto its new body, and the tubule
    back by the same force.
    junction -> junction: as bond_binding[delta_g_molecule]; reads `track`, `step_rate`, `step_dir`.

        P(t -> t + d_tau) = 1 - exp(-k_tau dt)
        k_tau     `step_rate[tau]`, steps per time of a bound motor of type tau: its speed over the length of one microtubule body
        d_tau     `step_dir[tau]`, +1 toward the plus end (higher slots), -1 toward the minus end

    Reference: Plexus exp43 (this work); a motor's walk as a sequence of steps between binding sites after Howard, J. (2001). Mechanics of Motor Proteins and the
    Cytoskeleton, Sinauer."""
    PARAM_ROLES = dict(JunctionKineticsDeltaGMolecule.PARAM_ROLES, track="the_microtubule_type", step_rate="steps_per_time_per_motor_type",
                       step_dir="plus_or_minus_end_per_motor_type")
    OWN = JunctionKineticsDeltaGMolecule.OWN + ("track", "step_rate", "step_dir")

    def __init__(self, params, device="cpu"):
        super().__init__(params, device)
        self.track = str(params["track"])
        self.step_rate = {str(k): float(v) for k, v in dict(params.get("step_rate", {})).items()}
        self.step_dir = {str(k): int(v) for k, v in dict(params.get("step_dir", {})).items()}
        self._sgen = None
        self.last = {}

    def _rho_next(self, H):
        J, rho, rho_next, live = super()._rho_next(H)
        C = H.level(self.cells)
        nC = int(C.state.shape[0])
        dev = rho.device
        area = J.get("area")[:, 0]
        held = live & (rho_next > self.bound_at)
        lost = held & ~(area > 0)
        rho_next = torch.where(lost, torch.zeros_like(rho_next), rho_next)
        held = held & ~lost
        names = list(C.type_names)
        nt = C.node_type.long()
        tid = names.index(self.track)
        ca = J.get("ca")[:, 0].round().long().clamp(0, nC - 1)
        cb = J.get("cb")[:, 0].round().long().clamp(0, nC - 1)
        k_of = torch.zeros(len(names), device=dev, dtype=rho.dtype)
        d_of = torch.zeros(len(names), device=dev, dtype=torch.long)
        for k, v in self.step_rate.items():
            k_of[names.index(k)] = v
        for k, v in self.step_dir.items():
            d_of[names.index(k)] = v
        a_is_t = nt[ca] == tid
        t = torch.where(a_is_t, ca, cb)
        m = torch.where(a_is_t, cb, ca)
        cand = held & (nt[t] == tid) & (nt[m] != tid) & (k_of[nt[m]] > 0)
        if self._sgen is None or self._sgen.device != dev:
            self._sgen = torch.Generator(device=dev).manual_seed(self.seed + 7919)
        u = torch.rand(rho.shape, generator=self._sgen, device=dev, dtype=rho.dtype)
        dt = float(getattr(H, "dt", 1.0))
        go = cand & (u < 1.0 - torch.exp(-k_of[nt[m]] * dt))
        stat = {"held": int(held.sum()), "released_out_of_contact": int(lost.sum()), "tried": int(go.sum()), "stepped": 0, "fell_off_end": 0, "blocked": 0, "blocked_no_contact": 0, "blocked_taken": 0, "blocked_full": 0}
        if bool(go.any()):
            mol = C.state[:, C.state_schema[self.molecule_block][0]].round().long()
            val = C.get(self.valence_block)[:, 0].round().long() if self.valence_block else torch.full((nC,), 1 << 20, device=dev)
            rows = torch.nonzero(go).flatten()
            t2 = t[rows] + d_of[nt[m[rows]]]
            inside = (t2 >= 0) & (t2 < nC)
            t2c = t2.clamp(0, nC - 1)
            on_chain = inside & (mol[t2c] == mol[t[rows]]) & (nt[t2c] == tid)
            off_end = rows[~on_chain]
            rho_next[off_end] = 0.0
            stat["fell_off_end"] = int(off_end.numel())
            rows, t2 = rows[on_chain], t2c[on_chain]
            mm = m[rows]
            key = torch.minimum(ca, cb) * nC + torch.maximum(ca, cb)
            okrow = live & (area > 0)
            keys_ok = torch.where(okrow, key, torch.full_like(key, -1))
            order = torch.argsort(keys_ok)
            sk = keys_ok[order]
            want = torch.minimum(mm, t2) * nC + torch.maximum(mm, t2)
            pos = torch.searchsorted(sk, want).clamp(max=sk.numel() - 1)
            found = sk[pos] == want
            tgt = order[pos]
            n_on = torch.zeros(nC, device=dev, dtype=torch.long)
            hb = rho_next > self.bound_at
            n_on.index_add_(0, ca[hb], torch.ones_like(ca[hb])).index_add_(0, cb[hb], torch.ones_like(cb[hb]))
            done, why = 0, {"no_contact": 0, "taken": 0, "full": 0}
            for r, g, tt, f in zip(rows.tolist(), tgt.tolist(), t2.tolist(), found.tolist()):
                if not f or rho_next[g] > self.bound_at or n_on[tt] >= val[tt]:
                    why["no_contact" if not f else "taken" if rho_next[g] > self.bound_at else "full"] += 1
                    continue
                rho_next[r], rho_next[g] = 0.0, 1.0
                n_on[tt] += 1
                done += 1
            stat["stepped"] = done
            stat["blocked"] = int(rows.numel()) - done
            stat.update({f"blocked_{k}": v for k, v in why.items()})
        self.last = stat
        tot = getattr(self, "total", {})
        self.total = {k: tot.get(k, 0) + v for k, v in stat.items() if k != "held"}
        return J, rho, rho_next, live


@register_operator("motor_walk", model="tubule_points", family="mechanics", set="particle", kind="exchange",
                   title="motors near a microtubule read its direction and polarity off the tubule points around them and are driven along it at their speed",
                   equation=r"""$$\mathbf a_{p\in m}=\gamma\,(s_{\tau}v_{\tau}-\bar{\mathbf v}_m\cdot\hat{\mathbf u}_m)\,\hat{\mathbf u}_m,\qquad \hat{\mathbf u}_m\propto\sum_{k\in N_m}(r_k-\bar r)(\mathbf x_k-\bar{\mathbf x})$$""")
class MotorWalkTubulePoints(Exchange):
    r"""Each motor body m looks at the microtubule points within `reach` of its centre, keeps those of the tubule of the nearest one, and reads each point's place
    along that tubule, r_k (its body's slot minus the chain's first slot: 0 at the minus end). The tubule's local axis toward the plus end is the direction along
    which r grows, the covariance of the points' positions with their places. The points of m are driven toward the speed s_tau v_tau along that axis (s = +1 plus
    end, -1 minus end) at the rate `gain`, the acceleration capped at `max_accel`; the tubule points around m take the opposite force (equal point masses: the
    acceleration times the motor's point count, shared among them). A motor with no tubule point in reach, or whose points in reach all sit in one body (no
    polarity to read), is not driven. With `relative` the speed driven is the motor's over the mean velocity of the tubule points it sees (a walking head: with its
    anchor held, the tubule glides back), otherwise over the box. Computed once per frame; the outer schedule's delta holds through the substeps.
    pt -> pt (reads cell): emits an acceleration on the material points.

        a_{p in m} = gamma (s_tau v_tau - vbar_m . u_m) u_m,   u_m = sum_k (r_k - rbar)(x_k - xbar) / |...|
        N_m       the tubule points within `reach` of the centre of m, on the tubule of the nearest one
        r_k       the place of point k along its tubule, in bodies from the minus end
        x_k       its position
        vbar_m    the mean velocity of the points of m
        v_tau     `speed[tau]`, length / time; s_tau its sign, + toward the plus end
        gamma     `gain`, per time

    Reference: Plexus exp43 (this work); a motor's direction set by the polarity of the lattice it walks on, after Howard, J. (2001). Mechanics of Motor Proteins
    and the Cytoskeleton, Sinauer."""
    EMIT = "mpm_acceleration"
    SUPPORTED_DIMS = [3]
    SYMBOLS = {"N_m": "the tubule points within reach of motor m", "r_k": "the place of point k along its tubule", "v_tau": "the speed of type tau, + toward the plus end",
               "gamma": "the rate at which a motor is brought to its speed"}
    PARAM_ROLES = {"cells": "the_body_set", "track": "the_microtubule_type", "speed": "speed_per_motor_type", "reach": "distance_within_which_tubule_points_are_seen",
                   "gain": "rate_toward_the_speed", "max_accel": "largest_acceleration", "molecule_block": "cell_block_with_each_body_s_chain", "chunk": "motors_per_distance_block",
                   "relative": "speed_measured_over_the_tubule_s", "periodic": "x_and_y_wrap_with_the_world_box"}
    REQUIRES_PARAMS = ["cells", "track", "speed"]

    def __init__(self, params, device="cpu"):
        super().__init__(params, device)
        self.at = params.get("_at", "pt")
        self.cells, self.track = str(params["cells"]), str(params["track"])
        self.speed = {str(k): float(v) for k, v in dict(params["speed"]).items()}
        self.reach = float(params.get("reach", 0.9))
        self.gain = float(params.get("gain", 0.5))
        self.max_accel = float(params.get("max_accel", 0.05))
        self.molecule_block = str(params.get("molecule_block", "molecule"))
        self.chunk = int(params.get("chunk", 512))
        self.relative = bool(params.get("relative", False))
        self.periodic = bool(params.get("periodic", False))              # x and y periodic with the world box: motor-tubule distances to the nearest image
        self.last = {}

    def _dist(self, H, cm, xt):
        """Distances [motors, tubule points]; the nearest image along x and y when `periodic`."""
        if not self.periodic:
            return torch.cdist(cm, xt)
        d2 = torch.zeros(cm.shape[0], xt.shape[0], device=xt.device, dtype=xt.dtype)
        for ax in range(3):
            dd = xt[None, :, ax] - cm[:, None, ax]
            if ax < 2:
                L = float(H.world_size[ax])
                dd = dd - L * torch.round(dd / L)
            d2 += dd * dd
        return d2.sqrt()

    def forward(self, H, mask=None):
        P, C = H.level(self.at), H.level(self.cells)
        X, V = P.get("pos"), P.get("vel")
        dev, dt_ = X.device, X.dtype
        acc = torch.zeros_like(X)
        nC = int(C.state.shape[0])
        names = list(C.type_names)
        nt = C.node_type.long()
        tid = names.index(self.track)
        v_of = torch.zeros(len(names), device=dev, dtype=dt_)
        for k, v in self.speed.items():
            v_of[names.index(k)] = v
        body = H.lift_index(self.at, self.cells).long().reshape(-1)
        live = P.occ > 0.5
        mol = C.state[:, C.state_schema[self.molecule_block][0]].round().long()
        tp = torch.nonzero(live & (nt[body] == tid)).flatten()            # tubule points
        xt, chain_t, vtub = X[tp], mol[body[tp]], V[tp]
        rank_t = (body[tp] - chain_t).to(dt_)
        n_pts = torch.zeros(nC, device=dev, dtype=dt_).index_add(0, body[live], torch.ones_like(body[live], dtype=dt_))
        c = torch.zeros(nC, 3, device=dev, dtype=dt_).index_add(0, body[live], X[live]) / n_pts.clamp_min(1)[:, None]
        vb = torch.zeros(nC, 3, device=dev, dtype=dt_).index_add(0, body[live], V[live]) / n_pts.clamp_min(1)[:, None]
        motors = torch.nonzero((v_of[nt] != 0) & (n_pts > 0)).flatten()
        a_body = torch.zeros(nC, 3, device=dev, dtype=dt_)
        a_tub = torch.zeros(tp.numel(), 3, device=dev, dtype=dt_)
        driven, ratio = 0, {}
        for s in range(0, motors.numel(), self.chunk):
            mb = motors[s:s + self.chunk]
            d = self._dist(H, c[mb], xt)                                    # [m, T]
            dmin, jmin = d.min(1)
            W = ((d < self.reach) & (chain_t[None, :] == chain_t[jmin][:, None])).to(dt_)
            n = W.sum(1)
            rbar = (W @ rank_t) / n.clamp_min(1)
            xbar = (W @ xt) / n.clamp_min(1)[:, None]
            cov = (W @ (rank_t[:, None] * xt)) / n.clamp_min(1)[:, None] - rbar[:, None] * xbar
            spread = (W @ rank_t ** 2) / n.clamp_min(1) - rbar ** 2
            norm = cov.norm(dim=-1)
            ok = (dmin < self.reach) & (spread > 1e-3) & (norm > 1e-9)
            u = cov / norm.clamp_min(1e-12)[:, None]
            vt = v_of[nt[mb]]
            v_along = (vb[mb] * u).sum(-1)
            if self.relative:                                               # the motor's speed over the tubule's under it
                v_along = v_along - (((W @ vtub) / n.clamp_min(1)[:, None]) * u).sum(-1)
            a = (self.gain * (vt - v_along)).clamp(-self.max_accel, self.max_accel)[:, None] * u * ok.to(dt_)[:, None]
            a_body[mb] = a
            share = W * ok.to(dt_)[:, None] / n.clamp_min(1)[:, None]          # the motor's force shared among its tubule points
            a_tub -= share.T @ (a * n_pts[mb][:, None])
            driven += int(ok.sum())
            for ty in vt[ok].unique().tolist():
                sel = ok & (vt == ty)
                rec = ratio.setdefault(names[int(nt[mb][sel][0])], [0.0, 0])
                rec[0] += float(((vb[mb][sel] * u[sel]).sum(-1) / vt[sel]).sum()); rec[1] += int(sel.sum())
        acc = a_body[body] * live.to(dt_)[:, None]
        acc[tp] += a_tub
        self.last = {"motors_driven": driven, "motors": int(motors.numel()), "speed_over_target": {k: round(v[0] / max(v[1], 1), 3) for k, v in ratio.items()}}
        return {self.at: acc if mask is None else acc * mask[:, None].to(dt_)}


@register_operator("membrane_anchor", model="plane", family="mechanics", set="particle", kind="lateral",
                   title="bodies held at a height per type and slowed in the plane by a drag per type: motors anchored in a fluid membrane, tubules resting above it",
                   equation=r"""$$\mathbf a_{p\in b}=-k_{\tau}(z_b-h_{\tau})\,\hat{\mathbf z}-\zeta\,v_{b,z}\,\hat{\mathbf z}-\gamma_{\tau}\,\mathbf v_{b,\parallel}$$""")
class MembraneAnchorPlane(Lateral):
    r"""A supported lipid bilayer as a plane: every body b of a type listed in `height` is pulled toward the height h_tau above the plane's axis origin by a spring
    k_tau (`stiffness`) and damped across the plane at `z_damping`; a body of a type listed in `drag` is also slowed in the plane at gamma_tau, the membrane's
    viscous drag on a motor's anchor. In the plane the bodies move freely otherwise (diffuse, walk, glide). The acceleration is that of the body's centre, the
    same on all its points. Computed once per frame; the outer schedule's delta holds through the substeps.
    pt -> pt (reads cell): emits an acceleration on the material points.

        a_{p in b} = - k_tau (z_b - h_tau) z - zeta v_{b,z} z - gamma_tau v_{b,par}
        z_b, v_b   the height and the mean velocity of the points of body b
        h_tau      `height[tau]`, length
        k_tau      `stiffness[tau]`, per time squared (default `stiffness_default`)
        zeta       `z_damping`, per time
        gamma_tau  `drag[tau]`, per time: 0 for a body free in the plane

    Reference: Plexus exp43 (this work); motors bound to a supported lipid bilayer after Suresh, Silberzan et al. (2026), bioRxiv 10.64898/2026.11.26.769438,
    Supplementary "In silico experiments" (Cytosim gliding assay with membrane-bound motors)."""
    EMIT = "mpm_acceleration"
    SUPPORTED_DIMS = [3]
    SYMBOLS = {"z_b": "the height of body b", "h_tau": "the height of type tau", "k_tau": "the stiffness holding type tau at its height",
               "zeta": "the damping across the plane", "gamma_tau": "the drag in the plane on type tau"}
    PARAM_ROLES = {"cells": "the_body_set", "height": "height_per_type", "stiffness": "spring_per_type", "stiffness_default": "spring_of_an_unlisted_type",
                   "z_damping": "damping_across_the_plane", "drag": "drag_in_the_plane_per_type", "axis": "the_axis_across_the_plane"}
    REQUIRES_PARAMS = ["cells", "height"]

    def __init__(self, params, device="cpu"):
        super().__init__(params, device)
        self.at = params.get("_at", "pt")
        self.cells = str(params["cells"])
        self.height = {str(k): float(v) for k, v in dict(params["height"]).items()}
        self.k_default = float(params.get("stiffness_default", 0.2))
        self.stiffness = {str(k): float(v) for k, v in dict(params.get("stiffness", {})).items()}
        self.zeta = float(params.get("z_damping", 0.5))
        self.drag = {str(k): float(v) for k, v in dict(params.get("drag", {})).items()}
        self.axis = int(params.get("axis", 2))

    def forward(self, H, mask=None):
        P, C = H.level(self.at), H.level(self.cells)
        X, V = P.get("pos"), P.get("vel")
        dev, dt_ = X.device, X.dtype
        nC = int(C.state.shape[0])
        names = list(C.type_names)
        nt = C.node_type.long()
        if getattr(self, "_tab", None) is None or self._tab[0].device != dev:   # built once, outside any CUDA-graph capture
            h, k_, g, o = ([0.0] * len(names) for _ in range(4))
            for k, v in self.height.items():
                i = names.index(k); h[i], k_[i], o[i] = v, self.stiffness.get(k, self.k_default), 1.0
            for k, v in self.drag.items():
                g[names.index(k)] = v
            self._tab = tuple(torch.tensor(t, device=dev, dtype=dt_) for t in (h, k_, g, o))
            self._body = H.lift_index(self.at, self.cells).long().reshape(-1).clone()
        h_of, k_of, g_of, on = self._tab
        body = self._body
        live = (P.occ > 0.5).to(dt_)
        n = torch.zeros(nC, device=dev, dtype=dt_).index_add(0, body, live).clamp_min(1)
        c = torch.zeros(nC, 3, device=dev, dtype=dt_).index_add(0, body, X * live[:, None]) / n[:, None]
        v = torch.zeros(nC, 3, device=dev, dtype=dt_).index_add(0, body, V * live[:, None]) / n[:, None]
        ax = self.axis
        a = -g_of[nt][:, None] * v
        a[:, ax] = on[nt] * (-k_of[nt] * (c[:, ax] - h_of[nt]) - self.zeta * v[:, ax])
        acc = a[body] * live[:, None]
        return {self.at: acc if mask is None else acc * mask[:, None].to(dt_)}


# ---- pair_potential[cell_contact_warp_pp_groups] -------------------------------------------------------------------------------------------------------------------------
from plexus.operators.mpm_ops import HAVE_WARP, _wp_launch  # noqa: E402
from plexus.operators.substep_warp_ops import ApicalJunctionWarp, CellContactWarpPPFixed, _capturing, _in_block  # noqa: E402

if HAVE_WARP:
    import warp as wp

    from plexus.operators.substep_warp_ops import _bdw, _bw, _nd

    @wp.func
    def _phi_at(PHIB: wp.array2d(dtype=float), ORG: wp.array(dtype=wp.vec3i), q: int, ix: int, iy: int, iz: int, B: int) -> float:
        """Cell q's volume fraction at world node (ix, iy, iz): 0 off its block."""
        o = ORG[q]
        lx = ix - o[0]
        ly = iy - o[1]
        lz = iz - o[2]
        if lx < 0 or ly < 0 or lz < 0 or lx >= B or ly >= B or lz >= B:
            return 0.0
        return PHIB[q, (lx * B + ly) * B + lz]

    @wp.kernel
    def _ccg_square(PHIB: wp.array2d(dtype=float), ORG: wp.array(dtype=wp.vec3i), NXT: wp.array(dtype=wp.int32), nx: int, ny: int, nz: int, B: int, per: int,
                    S2: wp.array(dtype=float)):
        """One thread per (cell, block node): phi_A^2 + 2 phi_A phi_{A+1} (A+1 its next body in the chain, if any) onto the world's S2. Periodic: block origins in
        unwrapped node numbers, the world node wrapped."""
        c, r = wp.tid()
        v = PHIB[c, r]
        if v == 0.0:
            return
        lx = r // (B * B)
        ly = (r // B) - lx * B
        lz = r - (r // B) * B
        o = ORG[c]
        ix = _nd(o[0] + lx, nx, per)
        iy = _nd(o[1] + ly, ny, per)
        iz = _nd(o[2] + lz, nz, per)
        s = v * v
        if NXT[c] != 0:
            if per != 0:
                s = s + 2.0 * v * _phi_at(PHIB, ORG, c + 1, o[0] + lx, o[1] + ly, o[2] + lz, B)
            else:
                s = s + 2.0 * v * _phi_at(PHIB, ORG, c + 1, ix, iy, iz, B)
        wp.atomic_add(S2, (ix * ny + iy) * nz + iz, s)

    @wp.kernel
    def _ccg_force(STATE: wp.array2d(dtype=float), pa: int, OCC: wp.array(dtype=float), PV: wp.array(dtype=float), M: wp.array(dtype=float),
                   CID: wp.array(dtype=wp.int32), ORG: wp.array(dtype=wp.vec3i), NXT: wp.array(dtype=wp.int32), nx: int, ny: int, nz: int, B: int, dx: float,
                   per: int, k: float, c0: float, PHIB: wp.array2d(dtype=float), S1: wp.array(dtype=float), S2: wp.array(dtype=float), ACC: wp.array(dtype=wp.vec3)):
        """One thread per point of cell A: a_i = -V_i sum_n grad w_in dU(n) (S1(n) - phi_A(n) - phi_{A-1}(n) - phi_{A+1}(n)) / m_i, the chain neighbours' terms only
        where they are A's neighbours; dU(n) = k ((S1(n)^2 - S2(n)) / 2 - c0)^+. Adds onto ACC (0 for a dormant point)."""
        i = wp.tid()
        if OCC[i] <= 0.0:
            return
        gx = STATE[i, pa + 0] / dx
        gy = STATE[i, pa + 1] / dx
        gz = STATE[i, pa + 2] / dx
        bx = int(wp.floor(gx - 0.5))
        by = int(wp.floor(gy - 0.5))
        bz = int(wp.floor(gz - 0.5))
        fx = gx - float(bx)
        fy = gy - float(by)
        fz = gz - float(bz)
        c = CID[i]
        prv = int(0)
        if c > 0:
            prv = NXT[c - 1]
        nxt = NXT[c]
        F = wp.vec3(0.0, 0.0, 0.0)
        for a in range(3):
            ix = _nd(bx + a, nx, per)
            qx = ix
            if per != 0:
                qx = bx + a
            wa = _bw(fx, a)
            da = _bdw(fx, a, dx)
            for b in range(3):
                iy = _nd(by + b, ny, per)
                qy = iy
                if per != 0:
                    qy = by + b
                wb = _bw(fy, b)
                db = _bdw(fy, b, dx)
                for d in range(3):
                    iz = _nd(bz + d, nz, per)
                    qz = iz
                    if per != 0:
                        qz = bz + d
                    own = _phi_at(PHIB, ORG, c, qx, qy, qz, B)
                    if own > 0.0:
                        n = (ix * ny + iy) * nz + iz
                        s1 = S1[n]
                        du = k * wp.max(0.5 * (s1 * s1 - S2[n]) - c0, 0.0)
                        if du > 0.0:
                            g = s1 - own
                            if prv != 0:
                                g = g - _phi_at(PHIB, ORG, c - 1, qx, qy, qz, B)
                            if nxt != 0:
                                g = g - _phi_at(PHIB, ORG, c + 1, qx, qy, qz, B)
                            wd = _bw(fz, d)
                            dd = _bdw(fz, d, dx)
                            F = F + wp.vec3(da * wb * wd, wa * db * wd, wa * wb * dd) * (du * g)
        ACC[i] = ACC[i] + F * (-PV[i] / wp.max(M[i], 1.0e-30))


@register_operator("pair_potential", implementation="cell_contact_warp_pp_groups", family="interaction", set="particle", kind="exchange",
                   title="keep cells apart, except the next bodies of one chain and cells of different groups",
                   equation=r"""$$E=\Delta x^3\sum_G\sum_n\tfrac{k}{2}\,(P^G_n-s_0)_+^2,\quad P^G_n=\sum_{A<B\in G,\ (A,B)\ \mathrm{not\ chain\ neighbours}}\phi_A(n)\,\phi_B(n),\qquad \mathbf F_i=-\frac{\partial E}{\partial\mathbf x_i}$$""")
class CellContactWarpPPGroups(CellContactWarpPPFixed):
    r"""pair_potential[cell_contact_warp_pp_fixed] with two kinds of pairs left out of the overlap: two consecutive bodies of one chain (the same value of
    `chain_block`, slots c and c + 1), which the chain's own springs hold together, and two cells of different `groups` (lists of type names; one pass of the
    penalty per group, each over its own cells only). A chain's touching bodies then exert no net force on the chain whatever its place on the lattice.
    particle -> particle: emits `mpm_acceleration`; the parameters of cell_contact_warp_pp_fixed plus `chain_block` and `groups` (default: one group of every type).
    `periodic: true` as cell_contact_warp_pp_fixed (every axis, positions unwrapped; a chain's bodies stay neighbours in unwrapped coordinates).

        E = dx^3 sum_G sum_n k/2 (P^G_n - s_0)_+^2,   P^G_n = sum over pairs A < B of group G, not chain neighbours, of phi_A(n) phi_B(n)
        G              a group of `groups`; cells of different groups do not overlap-penalise each other
        phi_A(n)       cell A's volume fraction at lattice node n
        k, s_0, dx     `repulsion_strength`, `contact_slack`, the lattice spacing

    Reference: as cell_contact_warp_pp_fixed; Plexus exp43 (this work): motors as point anchors that do not push on microtubules, after Cytosim (Nedelec, F. & Foethke,
    D. (2007) New J. Phys. 9, 427)."""
    PARAM_UNITS = {**CellContactWarpPPFixed.PARAM_UNITS, "chain_block": "name", "groups": "type_names"}

    def __init__(self, params, device="cpu"):
        super().__init__({k: v for k, v in params.items() if k not in ("chain_block", "groups")}, device)
        self.chain_block = params.get("chain_block")
        self.groups = params.get("groups")

    def _setup(self, H, P):
        super()._setup(H, P)
        C = H.level(self.cells); b = self._b; dev = b["dev"]
        nC = int(C.state.shape[0]); names = list(C.type_names); nt = C.node_type.long()
        nxt = torch.zeros(nC, dtype=torch.int32, device=dev)
        if self.chain_block:
            ch = C.state[:, C.state_schema[self.chain_block][0]].round().long()
            nxt[:-1] = (ch[1:] == ch[:-1]).to(torch.int32)
        b["nxt"] = nxt.contiguous()
        groups = self.groups or [names]
        cell_g = torch.full((nC,), -1, dtype=torch.long, device=dev)
        for gi, g in enumerate(groups):
            for t in g:
                cell_g[nt == names.index(t)] = gi
        b["occ_g"] = [torch.zeros(int(P.n), dtype=torch.float32, device=dev) for _ in groups]
        b["pt_g"] = [(cell_g[b["cid"].long()] == gi).to(torch.float32) for gi in range(len(groups))]

    def forward(self, H, mask=None):
        P = H.level(self.at)
        if self._b is None:
            if _capturing():
                raise RuntimeError("pair_potential[cell_contact_warp_pp_groups]: first call inside a CUDA-graph capture")
            self._setup(H, P)
        frame = getattr(H, "frame", None)
        inb = _in_block(H)
        if not inb or frame is None or frame != self._frame:
            if _capturing():
                raise RuntimeError("pair_potential[cell_contact_warp_pp_groups]: name `pair_potential` in the schedule once BEFORE the substep block as well as inside it")
            self._frame_check(H, P)
            self._frame, self._at_frame_level = frame, not inb
        if not inb:
            return {}
        b = self._b
        dev, n, nC, B = b["dev"], b["n"], b["nC"], b["B"]
        nx, ny, nz = b["shape"]
        per = int(self.periodic)
        pa = int(P.state_schema["pos"][0])
        st = wp.from_torch(P.state)
        pv = wp.from_torch(P.p_vol if (P.p_vol.dtype == torch.float32 and P.p_vol.is_contiguous()) else P.p_vol.to(torch.float32).contiguous())
        m = wp.from_torch(P.mass if (P.mass.dtype == torch.float32 and P.mass.is_contiguous()) else P.mass.to(torch.float32).contiguous())
        cid = wp.from_torch(b["cid"])
        org3 = wp.from_torch(b["org"], dtype=wp.vec3i)
        nxt = wp.from_torch(b["nxt"])
        phib, s1, s2 = wp.from_torch(b["phib"]), wp.from_torch(b["s1"]), wp.from_torch(b["s2"])
        b["acc"].zero_()
        acc = wp.from_torch(b["acc"], dtype=wp.vec3)
        from plexus.operators.substep_warp_ops import _cc_deposit_g, _cc_origin
        for occ_t, sel in zip(b["occ_g"], b["pt_g"]):
            torch.mul(P.occ, sel, out=occ_t)
            occ = wp.from_torch(occ_t)
            b["org"].fill_(2 ** 30)
            b["phib"].zero_()
            b["s1"].zero_()
            b["s2"].zero_()
            _wp_launch(_cc_origin, n, dev, [st, pa, occ, cid, nx, ny, nz, b["dx"], per, wp.from_torch(b["org"])])
            _wp_launch(_cc_deposit_g, n, dev, [st, pa, occ, pv, cid, org3, nx, ny, nz, B, b["dx"], b["dx3"], per, phib, s1, wp.from_torch(b["span"])])
            _wp_launch(_ccg_square, (nC, B ** 3), dev, [phib, org3, nxt, nx, ny, nz, B, per, s2])
            _wp_launch(_ccg_force, n, dev, [st, pa, occ, pv, m, cid, org3, nxt, nx, ny, nz, B, b["dx"], per, b["k"], b["c0"], phib, s1, s2, acc])
        return {self.at: b["acc"] if mask is None else b["acc"] * mask[:, None].to(torch.float32)}


# ---- apical_junction[warp_chain] ----------------------------------------------------------------------------------------------------------------------------------------
@register_operator("apical_junction", implementation="warp_chain", family="mechanics", set="particle", kind="lateral",
                   title="the springs between consecutive bodies of a chain, one Warp kernel",
                   equation=r"""$$\mathbf F_{ij}=k\,(\lVert\mathbf x_j-\mathbf x_i\rVert-L^0_{ij})\,\frac{\mathbf x_j-\mathbf x_i}{\lVert\mathbf x_j-\mathbf x_i\rVert},\quad \mathbf a_i=\sum_j\mathbf F_{ij}/m_i$$""")
class ApicalJunctionWarpChain(ApicalJunctionWarp):
    r"""apical_junction[warp] keeping only the bonds between two consecutive bodies of one chain (slots c and c + 1 with the same value of `chain_block`): a reach wide
    enough to take in the diagonals across two touching faces (0.29 for points 0.2 apart) then holds the chain against shear without gluing two molecules seeded close.
    particle -> particle: as apical_junction[warp], plus `chain_block` (required).

        F_ij = k (|x_j - x_i| - L0_ij) (x_j - x_i) / |x_j - x_i|,   a_i = sum_j F_ij / m_i
        k        `k`, the spring stiffness
        L0_ij    the bond's rest length, its length at the first call
        m_i      the point's mass

    Reference: as apical_junction[warp]; Plexus exp43 (this work)."""
    PARAM_UNITS = {**ApicalJunctionWarp.PARAM_UNITS, "chain_block": "name"}

    def __init__(self, params, device="cpu"):
        super().__init__({k: v for k, v in params.items() if k != "chain_block"}, device)
        self.chain_block = str(params["chain_block"])

    def _build(self, H, P, X):
        super()._build(H, P, X)
        i, j, L0 = self.bonds
        C = H.level(self.cells)
        body = H.lift_index(self.at, self.cells).long().reshape(-1)
        ch = C.state[:, C.state_schema[self.chain_block][0]].round().long()
        ci, cj = body[i], body[j]
        keep = (ch[ci] == ch[cj]) & ((ci - cj).abs() == 1)
        self.bonds = (i[keep], j[keep], L0[keep])
        print(f"[apical_junction[warp_chain]] {int(keep.sum()):,} bonds kept between consecutive bodies of one chain, {int((~keep).sum()):,} dropped", flush=True)


# ---- motor_walk[tubule_points_warp] ---------------------------------------------------------------------------------------------------------------------------------------
if HAVE_WARP:

    @wp.func
    def _mw_rel(a: wp.vec3, c: wp.vec3, Lx: float, Ly: float, per: int) -> wp.vec3:
        """a - c, to the nearest image along x and y when `per`."""
        d = a - c
        if per != 0:
            d = wp.vec3(d[0] - Lx * wp.round(d[0] / Lx), d[1] - Ly * wp.round(d[1] / Ly), d[2])
        return d

    @wp.func
    def _mw_bin(u: int, n: int, per: int) -> int:
        """A bin index on one axis: wrapped when `per`, else -1 off the grid."""
        if per != 0:
            return ((u % n) + n) % n
        if u < 0 or u >= n:
            return -1
        return u

    @wp.kernel
    def _mw_gather(C: wp.array(dtype=wp.vec3), MB: wp.array(dtype=wp.int32), XT: wp.array(dtype=wp.vec3), VT: wp.array(dtype=wp.vec3),
                   RK: wp.array(dtype=float), CH: wp.array(dtype=wp.int32), START: wp.array(dtype=wp.int32), org: wp.vec3, h: float,
                   nbx: int, nby: int, Lx: float, Ly: float, per: int, reach: float,
                   DMIN: wp.array(dtype=float), CMIN: wp.array(dtype=wp.int32), S: wp.array2d(dtype=float)):
        """Motor m: the nearest tubule point in the 3 x 3 bins around its centre, then the sums over the points of that tubule within `reach`:
        S[m] = (n, sum r, sum r^2, sum x (3), sum r x (3), sum v (3)), positions relative to the motor's centre."""
        m = wp.tid()
        c = C[MB[m]]
        ix = int(wp.floor((c[0] - org[0]) / h))
        iy = int(wp.floor((c[1] - org[1]) / h))
        best = float(1.0e30)
        bc = int(-1)
        for ox in range(wp.min(3, nbx)):
            bx = _mw_bin(ix - 1 + ox, nbx, per)
            for oy in range(wp.min(3, nby)):
                by = _mw_bin(iy - 1 + oy, nby, per)
                if bx >= 0 and by >= 0:
                    b = bx * nby + by
                    for k in range(START[b], START[b + 1]):
                        d = wp.length(_mw_rel(XT[k], c, Lx, Ly, per))
                        if d < best:
                            best = d
                            bc = CH[k]
        DMIN[m] = best
        CMIN[m] = bc
        if best >= reach:
            return
        n = float(0.0)
        sr = float(0.0)
        srr = float(0.0)
        sx = wp.vec3(0.0, 0.0, 0.0)
        srx = wp.vec3(0.0, 0.0, 0.0)
        sv = wp.vec3(0.0, 0.0, 0.0)
        for ox in range(wp.min(3, nbx)):
            bx = _mw_bin(ix - 1 + ox, nbx, per)
            for oy in range(wp.min(3, nby)):
                by = _mw_bin(iy - 1 + oy, nby, per)
                if bx >= 0 and by >= 0:
                    b = bx * nby + by
                    for k in range(START[b], START[b + 1]):
                        if CH[k] == bc:
                            x = _mw_rel(XT[k], c, Lx, Ly, per)
                            if wp.length(x) < reach:
                                r = RK[k]
                                n += 1.0
                                sr += r
                                srr += r * r
                                sx += x
                                srx += r * x
                                sv += VT[k]
        S[m, 0] = n
        S[m, 1] = sr
        S[m, 2] = srr
        for a in range(3):
            S[m, 3 + a] = sx[a]
            S[m, 6 + a] = srx[a]
            S[m, 9 + a] = sv[a]

    @wp.kernel
    def _mw_react(C: wp.array(dtype=wp.vec3), MB: wp.array(dtype=wp.int32), XT: wp.array(dtype=wp.vec3), CH: wp.array(dtype=wp.int32),
                  START: wp.array(dtype=wp.int32), org: wp.vec3, h: float, nbx: int, nby: int, Lx: float, Ly: float, per: int, reach: float,
                  CMIN: wp.array(dtype=wp.int32), F: wp.array(dtype=wp.vec3), ATUB: wp.array(dtype=wp.vec3)):
        """Motor m's reaction F[m] (its acceleration x its point count / the tubule points it sees, zero when not driven) taken off each of those points."""
        m = wp.tid()
        f = F[m]
        if f[0] == 0.0 and f[1] == 0.0 and f[2] == 0.0:
            return
        c = C[MB[m]]
        bc = CMIN[m]
        ix = int(wp.floor((c[0] - org[0]) / h))
        iy = int(wp.floor((c[1] - org[1]) / h))
        for ox in range(wp.min(3, nbx)):
            bx = _mw_bin(ix - 1 + ox, nbx, per)
            for oy in range(wp.min(3, nby)):
                by = _mw_bin(iy - 1 + oy, nby, per)
                if bx >= 0 and by >= 0:
                    b = bx * nby + by
                    for k in range(START[b], START[b + 1]):
                        if CH[k] == bc:
                            if wp.length(_mw_rel(XT[k], c, Lx, Ly, per)) < reach:
                                wp.atomic_sub(ATUB, k, f)


@register_operator("motor_walk", implementation="tubule_points_warp", family="mechanics", set="particle", kind="exchange",
                   title="motor_walk[tubule_points] with the motor-tubule neighbours found on a grid of bins (warp kernels): the same terms, summed in another order")
class MotorWalkTubulePointsWarp(MotorWalkTubulePoints):
    """MotorWalkTubulePoints, the tubule points binned on an x-y grid of side >= `reach`, each motor looking only at the 3 x 3 bins around its centre;
    positions taken relative to the motor's centre. Equal to the dense version to round-off. Frame-level only (not inside a captured substep block)."""

    def forward(self, H, mask=None):
        P, C = H.level(self.at), H.level(self.cells)
        X, V = P.get("pos"), P.get("vel")
        dev, dt_ = X.device, X.dtype
        nC = int(C.state.shape[0])
        names = list(C.type_names)
        nt = C.node_type.long()
        tid = names.index(self.track)
        v_of = torch.zeros(len(names), device=dev, dtype=dt_)
        for k, v in self.speed.items():
            v_of[names.index(k)] = v
        body = H.lift_index(self.at, self.cells).long().reshape(-1)
        live = P.occ > 0.5
        mol = C.state[:, C.state_schema[self.molecule_block][0]].round().long()
        tp = torch.nonzero(live & (nt[body] == tid)).flatten()
        n_pts = torch.zeros(nC, device=dev, dtype=dt_).index_add(0, body[live], torch.ones_like(body[live], dtype=dt_))
        c = torch.zeros(nC, 3, device=dev, dtype=dt_).index_add(0, body[live], X[live]) / n_pts.clamp_min(1)[:, None]
        vb = torch.zeros(nC, 3, device=dev, dtype=dt_).index_add(0, body[live], V[live]) / n_pts.clamp_min(1)[:, None]
        motors = torch.nonzero((v_of[nt] != 0) & (n_pts > 0)).flatten()
        acc = torch.zeros_like(X)
        nm = int(motors.numel())
        if nm == 0 or tp.numel() == 0:
            self.last = {"motors_driven": 0, "motors": nm, "speed_over_target": {}}
            return {self.at: acc}
        # ---- bin the tubule points on an x-y grid
        xt = X[tp]
        if self.periodic:
            L = [float(H.world_size[0]), float(H.world_size[1])]
            nb = [max(1, int(L[a] // self.reach)) for a in range(2)]
            h = min(L[a] / nb[a] for a in range(2))
            nb = [max(1, int(round(L[a] / h))) for a in range(2)]
            org = [0.0, 0.0]
            ib = [torch.remainder(torch.floor(xt[:, a] / h).long(), nb[a]) for a in range(2)]
        else:
            L = [1.0, 1.0]
            pts = torch.cat([xt[:, :2], c[motors, :2]])
            lo, hi = pts.min(0).values, pts.max(0).values
            h = self.reach
            org = [float(lo[0]) - h, float(lo[1]) - h]
            nb = [int((float(hi[a]) - org[a]) // h) + 2 for a in range(2)]
            ib = [torch.floor((xt[:, a] - org[a]) / h).long() for a in range(2)]
        key = ib[0] * nb[1] + ib[1]
        order = torch.argsort(key)
        start = torch.zeros(nb[0] * nb[1] + 1, device=dev, dtype=torch.int64)
        start[1:] = torch.cumsum(torch.bincount(key, minlength=nb[0] * nb[1]), 0)
        tps = tp[order]
        chain_s = mol[body[tps]]
        rank_s = (body[tps] - chain_s).to(dt_)
        f32 = lambda t: t.to(torch.float32).contiguous()
        i32 = lambda t: t.to(torch.int32).contiguous()
        wC, wMB = wp.from_torch(f32(c), dtype=wp.vec3), wp.from_torch(i32(motors))
        wXT, wVT = wp.from_torch(f32(X[tps]), dtype=wp.vec3), wp.from_torch(f32(V[tps]), dtype=wp.vec3)
        wCH, wST = wp.from_torch(i32(chain_s)), wp.from_torch(i32(start))
        worg = wp.vec3(org[0], org[1], 0.0)
        per = int(self.periodic)
        dmin = torch.empty(nm, device=dev, dtype=torch.float32)
        cmin = torch.empty(nm, device=dev, dtype=torch.int32)
        S = torch.zeros(nm, 12, device=dev, dtype=torch.float32)
        _wp_launch(_mw_gather, nm, dev, [wC, wMB, wXT, wVT, wp.from_torch(f32(rank_s)), wCH, wST, worg, float(h), nb[0], nb[1], L[0], L[1], per,
                                         float(self.reach), wp.from_torch(dmin), wp.from_torch(cmin), wp.from_torch(S)])
        # ---- the drive per motor, as the dense version
        S = S.to(dt_)
        n = S[:, 0].clamp_min(1)
        rbar = S[:, 1] / n
        xbar = S[:, 3:6] / n[:, None]
        cov = S[:, 6:9] / n[:, None] - rbar[:, None] * xbar
        spread = S[:, 2] / n - rbar ** 2
        norm = cov.norm(dim=-1)
        ok = (dmin.to(dt_) < self.reach) & (spread > 1e-3) & (norm > 1e-9)
        u = cov / norm.clamp_min(1e-12)[:, None]
        vt = v_of[nt[motors]]
        v_along = (vb[motors] * u).sum(-1)
        if self.relative:
            v_along = v_along - ((S[:, 9:12] / n[:, None]) * u).sum(-1)
        a = (self.gain * (vt - v_along)).clamp(-self.max_accel, self.max_accel)[:, None] * u * ok.to(dt_)[:, None]
        a_body = torch.zeros(nC, 3, device=dev, dtype=dt_)
        a_body[motors] = a
        # ---- the reaction on the tubule points
        F = f32(a * n_pts[motors][:, None] / n[:, None])
        a_tub = torch.zeros(tps.numel(), 3, device=dev, dtype=torch.float32)
        _wp_launch(_mw_react, nm, dev, [wC, wMB, wXT, wCH, wST, worg, float(h), nb[0], nb[1], L[0], L[1], per, float(self.reach),
                                        wp.from_torch(cmin), wp.from_torch(F, dtype=wp.vec3), wp.from_torch(a_tub, dtype=wp.vec3)])
        acc = a_body[body] * live.to(dt_)[:, None]
        acc[tps] += a_tub.to(dt_)
        ratio = {}
        for ty in vt[ok].unique().tolist():
            sel = ok & (vt == ty)
            ratio[names[int(nt[motors][sel][0])]] = round(float(((vb[motors][sel] * u[sel]).sum(-1) / vt[sel]).mean()), 3)
        self.last = {"motors_driven": int(ok.sum()), "motors": nm, "speed_over_target": ratio}
        return {self.at: acc if mask is None else acc * mask[:, None].to(dt_)}
