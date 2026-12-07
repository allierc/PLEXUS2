# PLEXUS

![exp34_flat_vesicle](exp34_flat_vesicle.gif)

PLEXUS represents a biological dynamical system as a composition of graphs, states, coupling relationships, and differentiable functions. We define the system at time $t$ as:

$$
\mathcal{D}(t) = (\mathcal{F}, \mathbf{X}(t), \mathcal{G}(t), C(t))
$$

where:

- $\mathcal{F} = \{f_1, \ldots, f_m\}$ is a collection of functions governing state and structural evolution.
- $\mathbf{X}(t)$ is the collection of states associated with graph elements.
- $\mathcal{G}(t) = \{G_1(t), \ldots, G_n(t)\}$ is a collection of graphs.
- $C(t)$ describes the coupling relationships between graphs.

Graphs can be coupled through three types of relationships:
1. cross-graph edges: edges connecting nodes belonging to different graphs.
2. shared nodes: nodes belonging to multiple graphs.
3. supernodes: nodes containing an entire graph or subgraph.

### State evolution
State-evolution functions act on subsets of states, graphs, and coupling relationships, producing increments to the system state:

$$
\Delta \mathbf{X_i} = f_i(\mathbf{X_i}, G_i, C_i)
$$

where:
- $\mathbf{X_i} \subseteq \mathbf{X}$ is the subset of states accessed by the function.
- $G_i \subseteq \mathcal{G}$ is the subset of graphs involved.
- $C_i \subseteq C$ is the subset of coupling relationships involved.

The global state increment is obtained by summing the contributions of all state-evolution functions:

$$
\Delta \mathbf{X} = \sum_{i=1}^{m} \Delta \mathbf{X_i}
$$

The system evolves through Euler integration:

$$
\mathbf{X}(t+\Delta t) =
\mathbf{X}(t) +
\Delta t \sum_{i=1}^{m}
f_i(\mathbf{X_i},G_i,C_i)
$$

If the individual state-evolution functions are differentiable, their sum and the resulting Euler evolution map are also differentiable, provided the graph topology and coupling structure are fixed during the differentiation step. This allows the learnable parameters $\theta_i$ of the individual functions to be optimized jointly against target trajectories or energy functions using gradient-based optimization.

### Structural evolution

Structural-evolution functions modify the organization of graphs and coupling relationships, including graph topology, membership, and connectivity. Unlike state increments, structural transformations are applied sequentially, as their composition is generally noncommutative:

$$
\mathcal{D}_{k+1} = E_k(\mathcal{D}_k)
$$

where $E_k$ is a structural-evolution function acting on the system representation. In general, the order of structural transformations matters:

$$
E_2(E_1(\mathcal{D})) \neq E_1(E_2(\mathcal{D}))
$$

## Installation

```bash
conda env create -f envs/environment.linux.yaml   # or envs/environment.mac.yaml
conda activate plexus
```

## Run

```bash
python Plexus_Main.py -o generate tissue/exp34_ucb_flat_e000_h150_e07 --output_root <data root>   # run one spec of config/
```

Open the watcher in a browser with `python Plexus_gui.py` (it opens http://127.0.0.1:8799/watch); it shows the records of `experiments/`, one at a time (`?rec=experiments/<name>`).

![watcher](watcher.png)

## Microtubules and motors

Two simulations of microtubules moved by KIF5B and NCD motors, both steps of the record `experiments/exp43_taxol_bundles`. Set the data root to the repository first:

```bash
export PLEXUS_OUTPUT_ROOT=$PWD
```

Agents, Cytosim's rules (a 50 µm periodic square, 1 h at 1 ms steps, about 5.5 h on one GPU):

```bash
python Plexus_Main.py -o generate config/active_matter/exp43_agent_v2.yaml
python tools/exp43_meso_view.py active_matter/exp43_agent_v2     # draws its movie for the watcher
```

[![exp43_agent_model](exp43_agent_model.webp)](exp43_agent_model.mp4)

The full movie: [exp43_agent_model.mp4](exp43_agent_model.mp4).

Micro model, Material Point Method (a 9.6 µm periodic square, 132 microtubules, 1.5 s; about 20 h on an H200 GPU):

```bash
python Plexus_Main.py -o generate config/tissue/exp43_micro_membrane_v9.yaml
PLEXUS_BUILDER=experiments/exp43_taxol_bundles python tools/exp29_studio.py tissue/exp43_micro_membrane_v9 --dots 1.7 --cell-colours type --bond-lines --bond-pairs MT-KIF5B MT-NCD --chain-length KIF5B+NCD MT --body-size MT+KIF5B+NCD --mark-torn 2.0 --why micro     # draws its movie for the watcher, about 1 h
```

[![exp43_micro_model](exp43_micro_model.webp)](exp43_micro_model.mp4)

The full movie: [exp43_micro_model.mp4](exp43_micro_model.mp4).

Then open the watcher on this record: `python Plexus_gui.py`, and http://127.0.0.1:8799/watch?rec=experiments/exp43_taxol_bundles.

To start a new experiment, follow [`experiments/INSTRUCTION.md`](experiments/INSTRUCTION.md).
