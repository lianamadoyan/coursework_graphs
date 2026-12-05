
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
from pathlib import Path
import random

# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# 1. Load the dataset

file_path = BASE_DIR / "data" / "raw" / "flights.txt"

columns = [
    "Airline",
    "Airline ID",
    "Source airport",
    "Source airport ID",
    "Destination airport",
    "Destination airport ID",
    "Codeshare",
    "Stops",
    "Equipment"
]

routes = pd.read_csv(
    file_path,
    header=None,
    names=columns
)


# 2. Initial data exploration

print("\n--- Dataset information ---")
print("Dataset shape:", routes.shape)

print("\nFirst 5 rows:")
print(routes.head())

print("\nMissing values:")
print(routes.isnull().sum())

print("Duplicate rows:", routes.duplicated().sum())
print("Total records:", len(routes))


# 3. Data cleaning

edges = routes[
    ["Source airport", "Destination airport"]
].copy()

edges = edges.replace(r"^\s*$", pd.NA, regex=True)
edges = edges.replace(r"^\\N$", pd.NA, regex=True)
edges = edges.dropna()

# Remove self-loops
edges = edges[
    edges["Source airport"] != edges["Destination airport"]
]

print("\n--- Data cleaning ---")
print("Valid route records:", len(edges))


# 4. Build an undirected graph

G = nx.Graph()

G.add_edges_from(
    edges.itertuples(index=False, name=None)
)

print("\n--- Network information ---")
print("Number of nodes:", G.number_of_nodes())
print("Number of edges:", G.number_of_edges())
print("Is directed:", G.is_directed())


# 5. Connected components

components = list(nx.connected_components(G))

largest_component = max(components, key=len)

LCC = G.subgraph(largest_component).copy()

print("\n--- Connected components ---")
print("Number of components:", len(components))
print("Largest component nodes:", LCC.number_of_nodes())
print("Largest component edges:", LCC.number_of_edges())


# 6. Standardized structural analysis

print("\n--- Standardized structural analysis ---")

rng = random.Random(42)

nodes = list(LCC.nodes())

# Average degree
average_degree = (
    sum(dict(LCC.degree()).values()) /
    LCC.number_of_nodes()
)

# Network density
density = nx.density(LCC)

# Average clustering coefficient (sample of 1000 nodes)
clustering_sample = rng.sample(
    nodes, min(1000, len(nodes))
)

average_clustering = nx.average_clustering(
    LCC, nodes=clustering_sample
)

# Average shortest path length (sample of 50 source nodes)
path_sample = rng.sample(
    nodes, min(50, len(nodes))
)

all_distances = []

for source in path_sample:
    distances = nx.single_source_shortest_path_length(
        LCC, source
    )
    all_distances.extend(distances.values())

average_path_length = (
    sum(all_distances) / len(all_distances)
)

# Sampled diameter lower bound
sampled_diameter = 0

for source in path_sample:
    distances = nx.single_source_shortest_path_length(
        LCC, source
    )
    sampled_diameter = max(
        sampled_diameter,
        max(distances.values())
    )

print("Average degree:", round(average_degree, 4))
print("Network density:", round(density, 6))
print("Average clustering coefficient:", round(average_clustering, 4))
print("Average shortest path length:", round(average_path_length, 4))
print("Sampled diameter lower bound:", sampled_diameter)


# 7. Save standardized structural metrics

metrics = pd.DataFrame({
    "Metric": [
        "Total number of nodes",
        "Total number of edges",
        "Number of connected components",
        "Largest component nodes",
        "Largest component edges",
        "Average degree",
        "Network density",
        "Average clustering coefficient",
        "Average shortest path length",
        "Sampled diameter lower bound"
    ],

    "Value": [
        G.number_of_nodes(),
        G.number_of_edges(),
        nx.number_connected_components(G),
        LCC.number_of_nodes(),
        LCC.number_of_edges(),
        average_degree,
        density,
        average_clustering,
        average_path_length,
        sampled_diameter
    ]
})

metrics.to_csv(
    BASE_DIR / "results" / "openflights_metrics.csv",
    index=False
)

print("\nStandardized metrics saved successfully!")


# 8. Network visualization

plt.figure(figsize=(14, 10))

pos = nx.spring_layout(
    LCC,
    seed=42,
    k=0.15,
    iterations=30
)

nx.draw_networkx_edges(
    LCC,
    pos,
    edge_color="gray",
    alpha=0.15,
    width=0.4
)

nx.draw_networkx_nodes(
    LCC,
    pos,
    node_size=5,
    node_color="steelblue",
    alpha=0.8
)

plt.title("OpenFlights Airport Network", fontsize=16)

plt.axis("off")
plt.tight_layout()

plt.savefig(
    BASE_DIR / "results" / "openflights_network.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nNetwork visualization saved successfully!")
