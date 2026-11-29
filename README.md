# PLEXUS

![exp34_flat_vesicle](exp34_flat_vesicle.gif)

PLEXUS represents a cell tissue as a dynamical system composed of graphs, states, coupling relationships, and differentiable functions. We define the system at time $t$ as:

$$
\mathcal{D}(t) = (\mathcal{G}(t), \mathbf{X}(t), \mathcal{F}, C(t))
$$

where:

- $\mathcal{G}(t) = \{G_1(t), \ldots, G_n(t)\}$ is a collection of graphs.
- $\mathbf{X}(t)$ is the collection of states associated with graph elements.
- $\mathcal{F} = \{f_1, \ldots, f_m\}$ is a collection of functions governing state and structural evolution.
- $C(t)$ describes the coupling relationships between graphs.

Graphs can be coupled through three types of relationships:
1. cross-graph edges: edges connecting nodes belonging to different graphs.
2. shared nodes: nodes belonging to multiple graphs.
3. supernodes: nodes containing an entire graph or subgraph.

Each function acts on subsets of states, graphs, and coupling relationships, and produces a state increment:

$$
\Delta \mathbf{X_i} = f_i(\mathbf{X_i}, G_i, C_i; \theta_i)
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
f_i(\mathbf{X_i},G_i,C_i;\theta_i)
$$

Structural-evolution functions modify the organization of graphs and coupling relationships, including graph topology, membership, and connectivity. Unlike state increments, structural transformations are applied sequentially, as their composition is generally noncommutative:

$$
\mathcal{D}_{k+1} = E_k(\mathcal{D}_k)
$$

where $E_k$ is a structural-evolution function acting on the system representation. In general, the order of structural transformations matters:

$$
E_2(E_1(\mathcal{D})) \neq E_1(E_2(\mathcal{D}))
$$

Structural evolution can include the creation or removal of relationships, changes in graph membership, cell growth, division, and death.

If the individual state-evolution functions are differentiable, their sum and the resulting Euler evolution map are also differentiable, provided the graph topology and coupling structure are fixed during the differentiation step. This allows the learnable parameters $\theta_i$ of the individual functions to be optimized jointly against target trajectories or energy functions using gradient-based optimization.

Graph structures and coupling relationships can evolve during simulation. In particular, cells are represented as supernodes containing graphs of material points or vertices. Cell growth, division, and death can change graph membership and topology without changing the dimensions of the underlying state tensors. This is achieved using a fixed reservoir of material points or vertices, with active elements changing over time. Cell division, for example, partitions the parent cell's material points between its two daughter cells, preserving the underlying state tensor dimensions.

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

To start a new experiment, follow [`experiments/INSTRUCTION.md`](experiments/INSTRUCTION.md).
