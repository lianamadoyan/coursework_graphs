# Coursework Graphs

**Coursework:** Detection of structural patterns in network systems.

This project studies the structure of real-world networks, constructs graph models, calculates structural measures, and compares empirical networks with random graph models such as the Erdős–Rényi model. The practical work uses Python and NetworkX.

## Repository structure

- `data/raw/` — downloaded, original datasets.
- `data/processed/` — cleaned or transformed datasets.
- `docs/` — project description, methodology, references, and coursework documents.
- `notebooks/` — exploratory analysis and reproducible Jupyter notebooks.
- `results/` — generated figures, tables, and analysis outputs.
- `src/` — reusable project source code.
- `tests/` — automated tests.

## Getting started

1. Clone the repository.
2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Start Jupyter:

   ```bash
   jupyter notebook
   ```

4. Open `notebooks/airline_network.ipynb` and run its cells. The notebook downloads the OpenFlights route data into `data/raw/routes.dat` when needed.

## Networks and data sources

- **Airline network:** OpenFlights route database — [data page](https://openflights.org/data.html) and [GitHub source](https://github.com/jpatokal/openflights/tree/master/data). The dataset is distributed under the Open Database License (ODbL).
- **Internet AS topology:** SNAP [AS-733 dataset](https://snap.stanford.edu/data/as-733.html).
- **C. elegans neural network:** Netzschleuder [celegans_2019](https://networks.skewed.de/net/celegans_2019).

See [data/README.md](data/README.md), [docs/references.md](docs/references.md), and [docs/methodology.md](docs/methodology.md) for details.

## Main analysis

Depending on the selected network, the analysis may include degree and degree distribution, density, connected components, clustering coefficient, shortest paths, diameter, centrality measures, and comparison with an Erdős–Rényi random graph.

## Scope

This repository contains the coursework project on structural patterns in network systems. It is separate from the Parkinson’s disease brain-network diploma project.
