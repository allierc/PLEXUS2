"""Gene–cluster visits in a shoe box of chromatin (Wachter, Gadzekpo et al. 2026, bioRxiv 10.64898/2026.11.29.770050, Methods "Molecular dynamics simulation of
gene–cluster visits"): two bead–spring chromatin chains anchored to opposite walls, recruited Pol II (Ser5P) and RNA-binding-protein particles, under Langevin dynamics.

    seed_positions[shoe_box]          the two chains (super-enhancer block, promoter-proximal affinity region, gene body), Ser5P and RBP particles
    pair_potential[soft_lj_typed]     the softened Lennard-Jones pair law, one (epsilon, a, b) per pair of species
    bonded_network[chain_harmonic]    harmonic bonds between consecutive beads of a chain
    tether[harmonic]                  springs holding each chain's two end beads at their wall sites
    confine[harmonic_box]             harmonic walls on the six faces of the box
    thermal_bath[langevin_md]         the Langevin thermostat: drag and random kicks on particles of unit mass
    species_reaction[engage_release]  the reaction layer: Ser5P switched on, RBP -> RNP, gene induction, activation above a Ser5P count, release

Units: length sigma (one 10 kb chromatin bead, 60 nm), energy kT, mass 1, one frame = one MD step of `dt`; every force operator emits an acceleration (F / m);
the reaction layer runs every `every` frames (one "Python step", 0.6 s in the paper).
"""
from __future__ import annotations

import math

import numpy as np
import torch

from plexus.models.base import Lateral, Seed, Structural
from plexus.models.registry import register_operator

SPECIES = ("IC", "SE", "P_off", "P_ind", "P_act", "G_ind", "G_act", "S5P_off", "S5P", "RBP", "RNP")
ROLE = {"IC": 0, "SE": 1, "P": 2, "G": 3, "S5P": 4, "RBP": 5}
SIZE = {"IC": 1.0, "SE": 1.0, "P_off": 1.0, "P_ind": 1.0, "P_act": 1.0, "G_ind": 1.0, "G_act": 1.0, "S5P_off": 0.3, "S5P": 0.3, "RBP": 0.3, "RNP": 1.0}
IC_LIKE = ("IC", "P_off")                                  # the inactive affinity region and the inactive gene body interact as inert chromatin
SOFT_C = 0.5 * (1.0 - 0.2) ** 2                            # alpha (1 - lambda)^2 of the softened core, alpha 0.5, lambda 0.2
DELTA = 2.0 - SOFT_C


def _sid(name):
    return SPECIES.index(name)


# ---- the seed ----------------------------------------------------------------------------------------------------------------------------------------------------
@register_operator("seed_positions", family="seed", set="particle", kind="seed", model="shoe_box",
                   title="two chromatin chains on opposite walls of a box, with Pol II and RNA-binding-protein particles",
                   equation=r"""$$\text{chain}_L=\mathrm{IC}^{n_1}\,\mathrm{SE}^{50}\,\mathrm{IC}^{n_1},\qquad \text{chain}_R=\mathrm{IC}^{m}\,\mathrm{P}^{L_p}\,\mathrm{G}^{5}\,\mathrm{IC}^{m'}$$""")
class SeedShoeBox(Seed):
    r"""The shoe-box layout of the paper's gene–cluster simulation. Each chain is anchored by its two ends to two points `anchor_inset` from its own wall, at mid z,
    `anchor_span` apart along y and centred (the paper's code: 2 and 7.5 bead diameters): a left chain of `n_left` beads carrying a central super-enhancer block of `se` beads, laid as a straight line between its
    two anchors, and a right chain of `n_right` beads carrying a central promoter-proximal affinity region of `lp` beads and a gene body of `gene` beads, laid as
    two straight lines from its anchors to the box's centre, where the gene sits. The beads start closer than their bond length; bonded_network[chain_harmonic]
    grows the rest length (`rest_start` to `rest`) so that the chains unfold into the box. `n_s5p` Ser5P particles at random in the left half of the box, `n_rbp`
    RBP particles at random in the whole box, none closer than its contact distance to a particle placed before.
    particle -> particle: writes pos, role, chain, anchor and anchored, and each particle's species as its node type (the set's types are SPECIES).

        \text{chain}_L=\mathrm{IC}^{n_1}\,\mathrm{SE}^{50}\,\mathrm{IC}^{n_1},\qquad \text{chain}_R=\mathrm{IC}^{m}\,\mathrm{P}^{L_p}\,\mathrm{G}^{5}\,\mathrm{IC}^{m'}
        IC             inert chromatin beads
        SE             the super-enhancer block, `se` beads
        P              the promoter-proximal affinity region, `lp` beads, in the middle of the right chain
        G              the gene body, `gene` beads, right after it
        L_p            `lp`

    Reference: Wachter, I., Gadzekpo, A. et al. (2026). bioRxiv 10.64898/2026.11.29.770050 (Methods, Box geometry and initial conditions)."""
    SUPPORTED_DIMS = [3]
    PARAM_UNITS = {"box": "length"}
    SYMBOLS = {"IC": "inert chromatin beads", "SE": "the super-enhancer block", "P": "the promoter-proximal affinity region", "G": "the gene body", "L_p": "`lp`"}
    PARAM_ROLES = {"box": "box_size_xyz_in_bead_diameters", "n_left": "beads_of_the_super_enhancer_chain", "n_right": "beads_of_the_gene_chain",
                   "se": "super_enhancer_beads", "lp": "affinity_region_beads", "gene": "gene_body_beads", "n_s5p": "ser5p_particles",
                   "n_rbp": "rbp_particles", "seed": "random_seed", "anchor_inset": "anchors_distance_from_their_wall", "anchor_span": "distance_between_a_chains_two_anchors"}
    REQUIRES_PARAMS = ["box"]

    def __init__(self, params, device="cpu"):
        super().__init__(params, device)
        self.at = params.get("_at", "bead")
        self.box = [float(v) for v in params["box"]]
        self.n_left, self.n_right = int(params.get("n_left", 123)), int(params.get("n_right", 246))
        self.se, self.lp, self.gene = int(params.get("se", 50)), int(params.get("lp", 2)), int(params.get("gene", 5))
        self.n_s5p, self.n_rbp = int(params.get("n_s5p", 370)), int(params.get("n_rbp", 550))
        self.seed = int(params.get("seed", 1))
        self.inset = float(params.get("anchor_inset", 1.0))
        self.span = float(params.get("anchor_span", 0.5 * self.box[1]))

    def forward(self, H, mask=None):
        rng = np.random.default_rng(self.seed)
        Lx, Ly, Lz = self.box
        line = lambda a, b, n: np.asarray(a, float)[None] + np.linspace(0.0, 1.0, n)[:, None] * (np.asarray(b, float) - np.asarray(a, float))[None]
        ins, y0, y1 = self.inset, 0.5 * (Ly - self.span), 0.5 * (Ly + self.span)
        aL, bL = (ins, y0, 0.5 * Lz), (ins, y1, 0.5 * Lz)
        aR, bR, c = (Lx - ins, y0, 0.5 * Lz), (Lx - ins, y1, 0.5 * Lz), (0.5 * Lx, 0.5 * Ly, 0.5 * Lz)
        left = line(aL, bL, self.n_left)
        m = self.n_right // 2 - self.lp // 2 + (self.lp + self.gene) // 2                    # the middle of the affinity region and gene body, at the centre
        right = np.concatenate([line(aR, c, m + 1)[:-1], line(c, bR, self.n_right - m)])
        sp = np.full(self.n_left + self.n_right, _sid("IC")); role = np.full_like(sp, ROLE["IC"])
        s0 = (self.n_left - self.se) // 2
        sp[s0:s0 + self.se], role[s0:s0 + self.se] = _sid("SE"), ROLE["SE"]
        p0 = self.n_left + self.n_right // 2 - self.lp // 2
        sp[p0:p0 + self.lp], role[p0:p0 + self.lp] = _sid("P_off"), ROLE["P"]
        role[p0 + self.lp:p0 + self.lp + self.gene] = ROLE["G"]                    # an inactive gene body is inert chromatin (species IC)
        chrom = np.concatenate([left, right])
        chain = np.r_[np.zeros(self.n_left), np.ones(self.n_right)]
        anchored = np.zeros(len(chrom))
        anchored[[0, self.n_left - 1, self.n_left, self.n_left + self.n_right - 1]] = 1.0
        placed, rad = [chrom], [np.full(len(chrom), 0.5)]

        def scatter(n, xmax, r):
            P = np.zeros((0, 3))
            allp, allr = np.concatenate(placed), np.concatenate(rad)
            while len(P) < n:
                c = rng.uniform([0.6, 0.6, 0.6], [xmax - 0.6, self.box[1] - 0.6, self.box[2] - 0.6], (4 * n, 3))
                q = np.concatenate([allp, P]); qr = np.r_[allr, np.full(len(P), r)]
                ok = []
                for k, x in enumerate(c):
                    d = np.linalg.norm(q - x, axis=1)
                    if (d > qr + r).all():
                        ok.append(x)
                        q = np.vstack([q, x]); qr = np.r_[qr, r]
                        if len(P) + len(ok) == n:
                            break
                P = np.vstack([P, np.array(ok).reshape(-1, 3)])
            return P
        s5p = scatter(self.n_s5p, 0.5 * Lx, 0.15)
        placed.append(s5p); rad.append(np.full(len(s5p), 0.15))
        rbp = scatter(self.n_rbp, Lx, 0.15)
        X = np.concatenate([chrom, s5p, rbp])
        sp = np.r_[sp, np.full(len(s5p), _sid("S5P_off")), np.full(len(rbp), _sid("RBP"))]
        role = np.r_[role, np.full(len(s5p), ROLE["S5P"]), np.full(len(rbp), ROLE["RBP"])]
        chain = np.r_[chain, np.full(len(s5p) + len(rbp), -1.0)]
        anchored = np.r_[anchored, np.zeros(len(s5p) + len(rbp))]
        P = H.level(self.at)
        if P.state.shape[0] != len(X):
            raise ValueError(f"seed_positions[shoe_box]: the set `{self.at}` holds {P.state.shape[0]} particles, the box {len(X)}")
        dev, dt_ = P.state.device, P.state.dtype
        put = lambda name, v: P.state.__setitem__((slice(None), slice(*P.state_schema[name])), torch.as_tensor(np.asarray(v, float).reshape(len(X), -1), device=dev, dtype=dt_))
        if list(getattr(P, "type_names", []) or []) != list(SPECIES):
            raise ValueError(f"seed_positions[shoe_box]: the set `{self.at}` must declare the types {list(SPECIES)} in this order (the particles' species)")
        put("pos", X); put("role", role); put("chain", chain); put("anchor", X); put("anchored", anchored)
        P.node_type = torch.as_tensor(sp, device=dev, dtype=torch.long)
        P.occ = torch.ones(len(X), device=dev, dtype=dt_)
        return {}


# ---- the pair law --------------------------------------------------------------------------------------------------------------------------------------------------
@register_operator("pair_potential", model="soft_lj_typed", family="interaction", set="particle", kind="exchange",
                   title="a softened Lennard-Jones pair law, one well depth and range per pair of species",
                   equation=r"""$$E(r)=4\varepsilon\big[x(r)^2-x(r)\big]-E(r_c),\quad x(r)=\frac{1}{\alpha(1-\lambda)^2+(r/s)^6},\quad s=a\,d_{ij}\Big(\frac{2}{\delta}\Big)^{1/6},\ r_c=b\,d_{ij}\,\delta^{1/6}$$""")
class PairSoftLJTyped(Lateral):
    r"""The paper's one family of non-bonded pair potentials: a Lennard-Jones law with a softened core (finite energy, about 27 epsilon, at full overlap, so that a
    particle whose species changes next to another is not blown apart), truncated and shifted at r_c. Each pair of species has its own epsilon, a and b
    (`pairs`, name pairs as "S5P-SE"; every pair not named is plain excluded volume, epsilon 1, a = b = 1); a = b gives a purely repulsive law (r_c below the
    minimum), b = 2.5 an attraction of depth about epsilon. A particle's species is its node type, read every call. Emits the
    acceleration F / m (unit mass), each particle's force capped at `f_max`.
    particle -> particle: emits an acceleration.

        E(r)=4\varepsilon\big[x(r)^2-x(r)\big]-E(r_c),\quad x(r)=\frac{1}{\alpha(1-\lambda)^2+(r/s)^6},\quad s=a\,d_{ij}\Big(\frac{2}{\delta}\Big)^{1/6},\ r_c=b\,d_{ij}\,\delta^{1/6}
        E(r)           the pair energy at distance r, kT
        \varepsilon    the pair's well depth (attractive) or strength (repulsive), kT
        \alpha, \lambda  the core's softening, 0.5 and 0.2
        s              the length scale; the minimum sits at 2^{1/6} a d_ij
        d_{ij}         the mean of the two species' diameters
        a, b           the pair's range factors
        \delta         2 - alpha (1 - lambda)^2
        r_c            the cut-off

    Reference: Wachter, I., Gadzekpo, A. et al. (2026). bioRxiv 10.64898/2026.11.29.770050 (Methods, Interaction potentials, Table 5); Beutler, T. C. et al. (1994). Chem. Phys. Lett. 222:529 (the soft core)."""
    SUPPORTED_DIMS = [3]
    EMIT = "acceleration"
    PARAM_UNITS = {"f_max": "force"}
    SYMBOLS = {"E(r)": "the pair energy at distance r, kT", "\\varepsilon": "the pair's well depth or strength, kT", "s": "the length scale",
               "d_{ij}": "the mean of the two species' diameters", "a, b": "the pair's range factors", "r_c": "the cut-off"}
    PARAM_ROLES = {"pairs": "species_pair_to_epsilon_a_b", "f_max": "cap_on_a_particles_force_a_guard"}
    REQUIRES_PARAMS = ["pairs"]

    def __init__(self, params, device="cpu"):
        super().__init__(params, device)
        self.at = params.get("_at", "bead")
        self.f_max = float(params.get("f_max", 80.0))
        S = len(SPECIES)
        eps, a, b = np.ones((S, S)), np.ones((S, S)), np.ones((S, S))
        for key, v in (params.get("pairs") or {}).items():
            p, q = (k.strip() for k in key.split("-"))
            for x in ([p] if p != "IC" else list(IC_LIKE)):
                for y in ([q] if q != "IC" else list(IC_LIKE)):
                    i, j = _sid(x), _sid(y)
                    e, aa, bb = float(v[0]), float(v[1]), float(v[2])
                    eps[i, j] = eps[j, i] = e
                    a[i, j] = a[j, i] = aa
                    b[i, j] = b[j, i] = bb
        d = np.array([SIZE[s] for s in SPECIES])
        dij = 0.5 * (d[:, None] + d[None, :])
        self.eps, self.s = eps, a * dij * (2.0 / DELTA) ** (1.0 / 6.0)
        self.rc = b * dij * DELTA ** (1.0 / 6.0)
        x = 1.0 / (SOFT_C + (self.rc / self.s) ** 6)
        self.e_rc = 4.0 * eps * (x * x - x)
        self._t = None

    def forward(self, H, mask=None):
        P = H.level(self.at)
        X = P.get("pos")
        dev, dt_ = X.device, X.dtype
        if self._t is None or self._t[0].device != dev:
            self._t = tuple(torch.as_tensor(v, device=dev, dtype=dt_) for v in (self.eps, self.s, self.rc))
        eps, s, rc = self._t
        k = P.node_type.long()
        D = X[:, None, :] - X[None, :, :]
        r2 = (D * D).sum(-1)
        sp = s[k][:, k]
        cut = (r2 < rc[k][:, k] ** 2) & (r2 > 0.0)
        u = (r2 / (sp * sp)) ** 3
        x = 1.0 / (SOFT_C + u)
        mag = 24.0 * eps[k][:, k] * (2.0 * x - 1.0) * x * x * u / r2.clamp_min(1e-12)           # -dE/dr / r
        F = ((mag * cut.to(dt_))[..., None] * D).sum(1)
        n = F.norm(dim=1, keepdim=True)
        F = F * (n.clamp(max=self.f_max) / n.clamp_min(1e-12))
        return {self.at: F * (P.occ > 0.5).to(dt_)[:, None]}


# ---- bonds, tethers, walls -----------------------------------------------------------------------------------------------------------------------------------------
@register_operator("bonded_network", model="chain_harmonic", family="mechanics", set="particle", kind="lateral",
                   title="harmonic bonds between consecutive beads of a chain",
                   equation=r"""$$\mathbf F_i=\sum_{j=i\pm1}k\,(\lvert\mathbf x_j-\mathbf x_i\rvert-\ell)\,\frac{\mathbf x_j-\mathbf x_i}{\lvert\mathbf x_j-\mathbf x_i\rvert}$$""")
class BondedChainHarmonic(Lateral):
    r"""A bead–spring polymer: every bead is joined to the next bead of its chain (the same value of the `chain` block, consecutive slots; -1 is no chain) by a
    harmonic spring of stiffness `k` and rest length `rest`; with `ramp` > 0 the rest length grows linearly from `rest_start` at frame 0 to `rest` at frame
    `ramp` (the paper's soft start: compressed chains unfold). Emits the acceleration F / m (unit mass).
    particle -> particle: emits an acceleration.

        \mathbf F_i=\sum_{j=i\pm1}k\,(\lvert\mathbf x_j-\mathbf x_i\rvert-\ell)\,\frac{\mathbf x_j-\mathbf x_i}{\lvert\mathbf x_j-\mathbf x_i\rvert}
        F_i            the bond force on bead i
        k              `k`, the spring stiffness, kT per length squared
        \ell           `rest`, the rest length

    Reference: Kremer, K. & Grest, G. S. (1990). J. Chem. Phys. 92:5057 (bead–spring polymers); Wachter, Gadzekpo et al. (2026), Methods."""
    SUPPORTED_DIMS = [3]
    EMIT = "acceleration"
    PARAM_UNITS = {"k": "stiffness", "rest": "length"}
    SYMBOLS = {"F_i": "the bond force on bead i", "k": "`k`, the spring stiffness", "\\ell": "`rest`, the rest length"}
    PARAM_ROLES = {"k": "bond_stiffness", "rest": "bond_rest_length", "rest_start": "rest_length_at_frame_0", "ramp": "frames_of_the_rest_length_ramp"}

    def __init__(self, params, device="cpu"):
        super().__init__(params, device)
        self.at = params.get("_at", "bead")
        self.k, self.rest = float(params.get("k", 100.0)), float(params.get("rest", 1.0))
        self.rest_start, self.ramp = float(params.get("rest_start", self.rest)), int(params.get("ramp", 0))
        self._ij = None

    def forward(self, H, mask=None):
        P = H.level(self.at)
        X = P.get("pos")
        if self._ij is None:
            c = P.get("chain")[:, 0]
            i = torch.nonzero((c[:-1] >= 0) & (c[:-1] == c[1:])).squeeze(1)
            self._ij = (i, i + 1)
        i, j = self._ij
        d = X[j] - X[i]
        r = d.norm(dim=1, keepdim=True).clamp_min(1e-9)
        u = min(1.0, int(getattr(H, "frame", 0) or 0) / self.ramp) if self.ramp > 0 else 1.0
        f = self.k * (r - (self.rest_start + u * (self.rest - self.rest_start))) / r * d
        F = torch.zeros_like(X).index_add(0, i, f).index_add(0, j, -f)
        return {self.at: F}


@register_operator("tether", model="harmonic", family="mechanics", set="particle", kind="lateral",
                   title="springs holding the flagged particles at their anchor sites",
                   equation=r"""$$\mathbf F_i=-k\,a_i\,(\mathbf x_i-\mathbf x_i^{0})$$""")
class TetherHarmonic(Lateral):
    r"""Each particle with `anchored` = 1 is pulled back to its site `anchor` (the seed's position, on the wall) by a spring of stiffness `k`. Emits the acceleration F / m (unit mass).
    particle -> particle: emits an acceleration.

        \mathbf F_i=-k\,a_i\,(\mathbf x_i-\mathbf x_i^{0})
        F_i            the tether force on particle i
        k              `k`, the stiffness, kT per length squared
        a_i            the particle's `anchored` flag
        x_i^0          its `anchor` site

    Reference: Wachter, Gadzekpo et al. (2026), Methods (chains anchored by both ends to their walls)."""
    SUPPORTED_DIMS = [3]
    EMIT = "acceleration"
    PARAM_UNITS = {"k": "stiffness"}
    SYMBOLS = {"F_i": "the tether force on particle i", "k": "`k`, the stiffness", "a_i": "the `anchored` flag", "x_i^0": "the `anchor` site"}
    PARAM_ROLES = {"k": "tether_stiffness"}

    def __init__(self, params, device="cpu"):
        super().__init__(params, device)
        self.at = params.get("_at", "bead")
        self.k = float(params.get("k", 50.0))

    def forward(self, H, mask=None):
        P = H.level(self.at)
        return {self.at: -self.k * P.get("anchored") * (P.get("pos") - P.get("anchor"))}


@register_operator("confine", model="harmonic_box", family="mechanics", set="particle", kind="lateral",
                   title="harmonic walls on the six faces of a box",
                   equation=r"""$$F_{i,d}=-k\,\big[(x_{i,d}-h_d)_+-(l_d-x_{i,d})_+\big]$$""")
class ConfineHarmonicBox(Lateral):
    r"""A harmonic wall on each face of the box [lo, hi]: a particle past a face is pushed back in proportion to how far it is past. Emits the acceleration F / m (unit mass).
    particle -> particle: emits an acceleration.

        F_{i,d}=-k\,\big[(x_{i,d}-h_d)_+-(l_d-x_{i,d})_+\big]
        F_{i,d}        the wall force on particle i along axis d
        k              `k`, the wall stiffness, kT per length squared
        l_d, h_d       `lo` and `hi` along axis d

    Reference: Wachter, Gadzekpo et al. (2026), Methods (harmonic walls on all six faces)."""
    SUPPORTED_DIMS = [3]
    EMIT = "acceleration"
    PARAM_UNITS = {"k": "stiffness", "lo": "length", "hi": "length"}
    SYMBOLS = {"F_{i,d}": "the wall force on particle i along axis d", "k": "`k`, the wall stiffness", "l_d, h_d": "`lo` and `hi` along axis d"}
    PARAM_ROLES = {"k": "wall_stiffness", "lo": "box_low_corner", "hi": "box_high_corner"}
    REQUIRES_PARAMS = ["lo", "hi"]

    def __init__(self, params, device="cpu"):
        super().__init__(params, device)
        self.at = params.get("_at", "bead")
        self.k = float(params.get("k", 50.0))
        self.lo, self.hi = [float(v) for v in params["lo"]], [float(v) for v in params["hi"]]

    def forward(self, H, mask=None):
        X = H.level(self.at).get("pos")
        lo, hi = torch.as_tensor(self.lo, device=X.device, dtype=X.dtype), torch.as_tensor(self.hi, device=X.device, dtype=X.dtype)
        return {self.at: -self.k * ((X - hi).clamp_min(0.0) - (lo - X).clamp_min(0.0))}


@register_operator("thermal_bath", implementation="langevin_md", family="mechanics", set="particle", kind="lateral",
                   title="the Langevin thermostat of a molecular-dynamics run",
                   equation=r"""$$\mathbf a_i=-\gamma\,\mathbf v_i+\sqrt{2\gamma\,k_BT/\Delta t}\;\boldsymbol\xi_i,\qquad \gamma=1/\tau_d$$""")
class ThermalBathLangevinMD(Lateral):
    r"""The Langevin thermostat of LAMMPS' fix langevin for particles of unit mass: a drag -gamma v with gamma = 1 / `damp` and a random acceleration of variance
    2 gamma kT / dt per frame, so the particles move at temperature kT and diffuse with D = kT / gamma at long times.
    particle -> particle: emits an acceleration.

        \mathbf a_i=-\gamma\,\mathbf v_i+\sqrt{2\gamma\,k_BT/\Delta t}\;\boldsymbol\xi_i,\qquad \gamma=1/\tau_d
        a_i            the acceleration of particle i
        \gamma         the drag rate
        \tau_d         `damp`, the damping time
        v_i            the particle's velocity
        k_BT           `kT`
        \Delta t       the frame step
        \xi_i          a standard normal vector

    Reference: Schneider, T. & Stoll, E. (1978). Phys. Rev. B 17:1302; Wachter, Gadzekpo et al. (2026), Methods (Langevin thermostat, temperature 1, damping 0.5)."""
    SUPPORTED_DIMS = [3]
    EMIT = "acceleration"
    PARAM_UNITS = {"damp": "time", "kT": "energy"}
    SYMBOLS = {"a_i": "the acceleration of particle i", "\\gamma": "the drag rate", "\\tau_d": "`damp`, the damping time", "v_i": "the particle's velocity",
               "k_BT": "`kT`", "\\Delta t": "the frame step", "\\xi_i": "a standard normal vector"}
    PARAM_ROLES = {"damp": "damping_time", "kT": "thermal_energy", "seed": "random_seed"}

    def __init__(self, params, device="cpu"):
        super().__init__(params, device)
        self.at = params.get("_at", "bead")
        self.gamma, self.kT, self.seed = 1.0 / float(params.get("damp", 0.5)), float(params.get("kT", 1.0)), int(params.get("seed", 1))
        self._g = None

    def forward(self, H, mask=None):
        P = H.level(self.at)
        V = P.get("vel")
        if self._g is None or self._g.device != V.device:
            self._g = torch.Generator(device=V.device).manual_seed(self.seed)
        dt = float(getattr(H, "dt", 1.0))
        z = torch.randn(V.shape, device=V.device, dtype=V.dtype, generator=self._g)
        return {self.at: (-self.gamma * V + math.sqrt(2.0 * self.gamma * self.kT / dt) * z) * (P.occ > 0.5).to(V.dtype)[:, None]}


# ---- the reaction layer --------------------------------------------------------------------------------------------------------------------------------------------
@register_operator("species_reaction", model="engage_release", family="chemistry", set="particle", kind="structural",
                   title="Pol II switched on, RNA build-up, gene induction, activation above a Pol II count and release",
                   equation=r"""$$P(\text{inactive}\to\text{active})=k_{act}\,\Delta t_{step}\ \ \text{while}\ \ N_{S5P}(\lvert\mathbf x-\mathbf x_P\rvert<r_{count})>T_{act}$$""")
class SpeciesReactionEngageRelease(Structural):
    r"""The paper's reaction network, evaluated every `every` frames (one reaction step, `step_s` seconds): from step `s5p_on` the Ser5P particles interact
    (S5P_off -> S5P); the RBP pool turns into RNP linearly to the share `rnp_final` at step `rnp_ramp` (random RBP picked); at step `induce` the affinity region
    and the gene body become induced (P_off -> P_ind, gene body IC -> G_ind); an induced gene with more than `t_act` Ser5P within `r_count` of its promoter (the
    middle bead of the affinity region) is activated with probability k_act step_s per step (`k_act` per minute); an active gene (P_act, G_act: repelled by
    Ser5P) returns to induced after `active_steps` steps. A species is a node type; the gene's state is written to the `gene_state` block of every particle
    (0 inactive, 1 induced, 2 active) and the Ser5P count to `s5p_near`.
    particle -> particle: rewrites the node types, gene_state and s5p_near in place.

        P(\text{inactive}\to\text{active})=k_{act}\,\Delta t_{step}\ \ \text{while}\ \ N_{S5P}(\lvert\mathbf x-\mathbf x_P\rvert<r_{count})>T_{act}
        k_{act}        `k_act`, the activation rate, per minute
        \Delta t_{step}  `step_s`, one reaction step, seconds
        N_{S5P}        the Ser5P particles within r_count of the promoter
        x_P            the promoter, the middle bead of the affinity region
        r_{count}      `r_count`
        T_{act}        `t_act`, the activation threshold

    Reference: Wachter, I., Gadzekpo, A. et al. (2026). bioRxiv 10.64898/2026.11.29.770050 (Methods, Reaction network and simulation timeline)."""
    SUPPORTED_DIMS = [3]
    PARAM_UNITS = {"r_count": "length", "step_s": "time"}
    SYMBOLS = {"k_{act}": "`k_act`, the activation rate, per minute", "\\Delta t_{step}": "`step_s`, one reaction step", "N_{S5P}": "the Ser5P particles near the promoter",
               "x_P": "the promoter", "r_{count}": "`r_count`", "T_{act}": "`t_act`, the activation threshold"}
    PARAM_ROLES = {"every": "frames_per_reaction_step", "step_s": "seconds_per_reaction_step", "s5p_on": "step_ser5p_interactions_start", "rnp_ramp": "step_rnp_share_reaches_final",
                   "rnp_final": "final_rnp_share_of_the_rbp_pool", "induce": "step_of_gene_induction", "t_act": "activation_threshold_ser5p_count",
                   "k_act": "activation_rate_per_minute", "r_count": "ser5p_counting_radius", "active_steps": "steps_a_gene_stays_active", "seed": "random_seed"}

    def __init__(self, params, device="cpu"):
        super().__init__(params, device)
        self.at = params.get("_at", "bead")
        self.every, self.step_s = int(params.get("every", 200)), float(params.get("step_s", 0.6))
        self.s5p_on, self.rnp_ramp, self.rnp_final = int(params.get("s5p_on", 15)), int(params.get("rnp_ramp", 500)), float(params.get("rnp_final", 0.9))
        self.induce, self.t_act, self.k_act = int(params.get("induce", 150)), int(params.get("t_act", 30)), float(params.get("k_act", 1.0))
        self.r_count, self.active_steps = float(params.get("r_count", 3.0)), int(params.get("active_steps", 50))
        self.rng = np.random.default_rng(int(params.get("seed", 1)))
        self.active_left = 0

    def forward(self, H, mask=None):
        tick = int(getattr(H, "frame", 0) or 0)
        if tick % self.every:
            return {}
        step = tick // self.every
        P = H.level(self.at)
        sp = P.node_type.long()
        role = torch.round(P.get("role")[:, 0]).long()
        new = sp.clone()
        if step >= self.s5p_on:
            new[sp == _sid("S5P_off")] = _sid("S5P")
        pool = role == ROLE["RBP"]
        want = int(round(self.rnp_final * int(pool.sum()) * min(1.0, step / max(self.rnp_ramp, 1))))
        have = int((new == _sid("RNP")).sum())
        if want > have:
            free = torch.nonzero(new == _sid("RBP")).squeeze(1).cpu().numpy()
            pick = self.rng.choice(free, size=min(want - have, len(free)), replace=False)
            new[torch.as_tensor(pick, device=new.device)] = _sid("RNP")
        Pm, Gm = role == ROLE["P"], role == ROLE["G"]
        pidx = torch.nonzero(Pm).squeeze(1)
        prom = P.get("pos")[pidx[len(pidx) // 2]]
        near = int(((P.get("pos")[new == _sid("S5P")] - prom).norm(dim=1) < self.r_count).sum())
        state = 0
        if step >= self.induce:
            if self.active_left > 0:
                self.active_left -= 1
                state = 2 if self.active_left > 0 else 1
            elif near > self.t_act and self.rng.random() < self.k_act / 60.0 * self.step_s:
                self.active_left, state = self.active_steps, 2
            else:
                state = 1
            new[Pm] = _sid("P_act") if state == 2 else _sid("P_ind")
            new[Gm] = _sid("G_act") if state == 2 else _sid("G_ind")
        P.node_type = new.to(P.node_type.dtype)
        P.state[:, P.state_schema["gene_state"][0]] = float(state)
        P.state[:, P.state_schema["s5p_near"][0]] = float(near)
        return {}
