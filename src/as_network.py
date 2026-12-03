import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt


# 1. Load the dataset
file_path = "../data/raw/20261101.as-rel.txt"

with open(file_path, "r") as file:
    lines = file.readlines()

# 2. Inspect the dataset
print("--- Dataset information ---")
print("Total lines:", len(lines))

print("\nFirst 10 lines:")
for line in lines[:10]:
    print(line.strip())

# 3. Separate metadata from network records

data_lines = [
    line.strip()
    for line in lines
    if line.strip() and not line.lstrip().startswith("#")
]

metadata_lines = [
    line.strip()
    for line in lines
    if line.lstrip().startswith("#")
]

print("\n--- Data structure ---")
print("Metadata lines:", len(metadata_lines))
print("Network records:", len(data_lines))

print("\nFirst 10 network records:")
for line in data_lines[:10]:
    print(line)


# 4. Parse network records

relationships = []

for line in data_lines:
    parts = line.split("|")

    if len(parts) == 3:
        as1 = int(parts[0])
        as2 = int(parts[1])
        relationship_type = int(parts[2])

        if relationship_type in [-1, 0, 1]:
            relationships.append(
                (as1, as2, relationship_type)
            )

print("\n--- Parsed relationships ---")
print("Total relationships:", len(relationships))

print("\nFirst 10 relationships:")
for relationship in relationships[:10]:
    print(relationship)

# 5. Count relationship types

from collections import Counter

relationship_counts = Counter(
    relationship[2] for relationship in relationships
)

print("\n--- Relationship types ---")
print("Provider-Customer (-1):", relationship_counts[-1])
print("Peer-to-Peer (0):", relationship_counts[0])
print("Sibling-to-Sibling (1):", relationship_counts[1])

# 6. Build an undirected AS graph

G = nx.Graph()

for as1, as2, relationship_type in relationships:
    G.add_edge(
        as1,
        as2,
        relationship_type=relationship_type
    )

print("\n--- AS Network information ---")
print("Number of nodes:", G.number_of_nodes())
print("Number of edges:", G.number_of_edges())
print("Is directed:", G.is_directed())

# 7. Connected components

components = list(nx.connected_components(G))

largest_component = max(components, key=len)
LCC = G.subgraph(largest_component).copy()

print("\n--- Connected components ---")
print("Number of components:", len(components))
print("Largest component nodes:", LCC.number_of_nodes())
print("Largest component edges:", LCC.number_of_edges())


# 8. Structural analysis

print("\nCalculating average degree...", flush=True)
average_degree = sum(dict(G.degree()).values()) / G.number_of_nodes()
print("Average degree:", round(average_degree, 4), flush=True)

print("\nCalculating density...", flush=True)
density = nx.density(G)
print("Network density:", round(density, 6), flush=True)

# 8. Structural analysis

import random

# 8.1 Average degree
average_degree = sum(dict(G.degree()).values()) / G.number_of_nodes()

# 8.2 Network density
density = nx.density(G)

print("\n--- Structural analysis ---")
print("Average degree:", round(average_degree, 4))
print("Network density:", round(density, 6))


# 8.3 Approximate average clustering coefficient
random.seed(42)

sample_nodes = random.sample(list(G.nodes()), 1000)

clustering_values = nx.clustering(
    G,
    nodes=sample_nodes
)

average_clustering = sum(
    clustering_values.values()
) / len(clustering_values)

print("Approximate average clustering coefficient:",
      round(average_clustering, 4))


# 8.4 Approximate average shortest path length
path_sample = random.sample(list(G.nodes()), 50)

sample_distances = []
sample_eccentricities = []

for node in path_sample:
    distances = nx.single_source_shortest_path_length(G, node)

    sample_distances.extend(distances.values())
    sample_eccentricities.append(max(distances.values()))

average_path_length = sum(sample_distances) / len(sample_distances)

print("Approximate average shortest path length:",
      round(average_path_length, 4))


# 8.5 Sampled diameter lower bound
diameter_lower_bound = max(sample_eccentricities)

print("Sampled diameter lower bound:",
      diameter_lower_bound)

# 9. Network visualization

import matplotlib.pyplot as plt

# Select 300 nodes with the highest degree
top_nodes = sorted(
    G.degree(),
    key=lambda x: x[1],
    reverse=True
)[:300]

top_node_ids = [node for node, degree in top_nodes]

# Create a subgraph
visual_graph = G.subgraph(top_node_ids).copy()

# Calculate node positions
pos = nx.spring_layout(
    visual_graph,
    seed=42,
    iterations=30
)

# Draw the network
plt.figure(figsize=(14, 10))

nx.draw_networkx_edges(
    visual_graph,
    pos,
    edge_color="gray",
    alpha=0.3,
    width=0.5
)

nx.draw_networkx_nodes(
    visual_graph,
    pos,
    node_size=20,
    node_color="steelblue",
    alpha=0.8
)

plt.title("CAIDA AS Network - Top 300 Nodes", fontsize=16)
plt.axis("off")
plt.tight_layout()

plt.savefig(
    "../results/as_network.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# 10. Save structural metrics

import pandas as pd

metrics = pd.DataFrame({
    "Metric": [
        "Number of nodes",
        "Number of edges",
        "Number of connected components",
        "Average degree",
        "Network density",
        "Approximate average clustering coefficient",
        "Approximate average shortest path length",
        "Sampled diameter lower bound"
    ],
    "Value": [
        G.number_of_nodes(),
        G.number_of_edges(),
        len(components),
        average_degree,
        density,
        average_clustering,
        average_path_length,
        diameter_lower_bound
    ]
})

metrics.to_csv(
    "../results/as_network_metrics.csv",
    index=False
)

print("\nMetrics saved successfully!")

