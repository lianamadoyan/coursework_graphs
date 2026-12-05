
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import random
from pathlib import Path


# Project directory

BASE_DIR = Path(__file__).resolve().parent.parent

RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)


# 1. Load gene regulatory network data

file_path = BASE_DIR / "data" / "raw" / "genes.txt"

columns = [
    "Regulator",
    "Regulator_ID",
    "Target",
    "Target_ID",
    "Regulator_Type",
    "Target_Type"
]

df = pd.read_csv(
    file_path,
    sep="\t",
    header=None,
    names=columns,
    dtype=str
)


# 2. Dataset information

print("===== DATASET INFORMATION =====")
print("Dataset shape:", df.shape)
print("Total records:", len(df))

print("\n===== FIRST 10 RECORDS =====")
print(df.head(10))

print("\n===== REGULATOR TYPES =====")
print(df["Regulator_Type"].value_counts())

print("\n===== TARGET TYPES =====")
print(df["Target_Type"].value_counts())

print("\n===== MISSING VALUES =====")
print(df.isnull().sum())

print("\n===== DUPLICATE ROWS =====")
print("Duplicate rows:", df.duplicated().sum())


# 3. Build a directed graph

G = nx.DiGraph()

for _, row in df.iterrows():

    regulator = row["Regulator_ID"]
    target = row["Target_ID"]

    G.add_node(
        regulator,
        name=row["Regulator"],
        node_type=row["Regulator_Type"]
    )

    G.add_node(
        target,
        name=row["Target"],
        node_type=row["Target_Type"]
    )

    G.add_edge(regulator, target)


# 4. Basic graph information

print("\n===== DIRECTED GENE REGULATORY NETWORK =====")
print("Number of nodes:", G.number_of_nodes())
print("Number of edges:", G.number_of_edges())
print("Is directed:", G.is_directed())


# 5. Node types

node_types = {}

for node, attributes in G.nodes(data=True):

    node_type = attributes["node_type"]

    node_types[node_type] = node_types.get(node_type, 0) + 1

print("\n===== NODE TYPES =====")

for node_type, count in node_types.items():
    print(node_type, ":", count)


# 6. Connected components in directed graph

print("\n===== DIRECTED CONNECTED COMPONENTS =====")

print(
    "Weakly connected components:",
    nx.number_weakly_connected_components(G)
)

print(
    "Strongly connected components:",
    nx.number_strongly_connected_components(G)
)


# 7. Directed regulator-target visualization

# Select five regulators with the largest number of distinct targets

regulator_counts = (
    df.groupby("Regulator_ID")["Target_ID"]
    .nunique()
    .sort_values(ascending=False)
)

selected_regulators = regulator_counts.head(5).index.tolist()

regulator_nodes = set(selected_regulators)
selected_nodes = set(regulator_nodes)

for regulator in selected_regulators:

    targets = list(G.successors(regulator))
    selected_nodes.update(targets[:15])

H = G.subgraph(selected_nodes).copy()

print("\n===== DIRECTED SUBNETWORK =====")
print("Nodes:", H.number_of_nodes())
print("Edges:", H.number_of_edges())

pos = nx.bipartite_layout(
    H,
    nodes=list(regulator_nodes),
    align="vertical",
    scale=3
)

target_nodes = set(H.nodes()) - regulator_nodes

plt.figure(figsize=(16, 12))

nx.draw_networkx_edges(
    H,
    pos,
    edge_color="gray",
    width=0.7,
    alpha=0.6,
    arrows=True,
    arrowsize=12
)

nx.draw_networkx_nodes(
    H,
    pos,
    nodelist=list(target_nodes),
    node_color="skyblue",
    node_size=100,
    label="Target genes"
)

nx.draw_networkx_nodes(
    H,
    pos,
    nodelist=list(regulator_nodes),
    node_color="orange",
    node_size=500,
    label="Regulators"
)

labels = {
    node: G.nodes[node]["name"]
    for node in regulator_nodes
}

nx.draw_networkx_labels(
    H,
    pos,
    labels=labels,
    font_size=9,
    font_weight="bold"
)

plt.title("Gene Regulators and Their Target Genes")
plt.legend()
plt.axis("off")

plt.savefig(
    RESULTS_DIR / "gene_regulator_subnetwork.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# 8. Create an undirected projection

G_undirected = G.to_undirected()

components = list(nx.connected_components(G_undirected))

largest_component = max(components, key=len)

LCC = G_undirected.subgraph(largest_component).copy()

print("\n===== UNDIRECTED GENE REGULATORY NETWORK =====")
print("Number of nodes:", G_undirected.number_of_nodes())
print("Number of edges:", G_undirected.number_of_edges())
print("Number of connected components:", len(components))
print("Largest component nodes:", LCC.number_of_nodes())
print("Largest component edges:", LCC.number_of_edges())


# 9. Check isolated nodes

isolated_nodes = list(nx.isolates(G_undirected))

print("\n===== ISOLATED NODES =====")
print("Number of isolated nodes:", len(isolated_nodes))

if isolated_nodes:

    for node in isolated_nodes[:20]:

        print(
            node,
            G_undirected.nodes[node].get("name", "Unknown")
        )

else:
    print("No isolated nodes found.")


# 10. Undirected network visualization

# Find the node with the highest degree in the largest component

central_node = max(
    LCC.degree(),
    key=lambda x: x[1]
)[0]

# Select 200 connected nodes using BFS

bfs_nodes = list(
    nx.bfs_tree(LCC, source=central_node).nodes()
)

selected_nodes = bfs_nodes[:min(200, len(bfs_nodes))]

# Create an induced subgraph

H_undirected = LCC.subgraph(selected_nodes).copy()

print("\n===== UNDIRECTED VISUALIZATION SUBGRAPH =====")
print("Selected nodes:", H_undirected.number_of_nodes())
print("Selected edges:", H_undirected.number_of_edges())

print(
    "Connected components:",
    nx.number_connected_components(H_undirected)
)

# Draw the subgraph

plt.figure(figsize=(14, 11))

pos = nx.spring_layout(
    H_undirected,
    seed=42,
    k=0.35,
    iterations=100
)

nx.draw_networkx_edges(
    H_undirected,
    pos,
    edge_color="gray",
    width=0.7,
    alpha=0.5
)

nx.draw_networkx_nodes(
    H_undirected,
    pos,
    node_color="skyblue",
    node_size=45,
    alpha=0.9
)

plt.title("Human Gene Regulatory Network (Undirected Subgraph)")
plt.axis("off")

plt.savefig(
    RESULTS_DIR / "gene_undirected_network.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# 11. Standardized structural analysis

print("\n===== STANDARDIZED STRUCTURAL ANALYSIS =====")

rng = random.Random(42)

nodes = list(LCC.nodes())


# Average degree

comparison_average_degree = (
    sum(dict(LCC.degree()).values()) / LCC.number_of_nodes()
)


# Network density

comparison_density = nx.density(LCC)


# Average clustering coefficient
# Sample of up to 1000 nodes

clustering_sample = rng.sample(
    nodes,
    min(1000, len(nodes))
)

comparison_clustering = nx.average_clustering(
    LCC,
    nodes=clustering_sample
)


# Average shortest path length
# Sample of up to 50 source nodes

path_sample = rng.sample(
    nodes,
    min(50, len(nodes))
)

all_distances = []

for source in path_sample:

    distances = nx.single_source_shortest_path_length(
        LCC,
        source
    )

    all_distances.extend(distances.values())

comparison_average_path = (
    sum(all_distances) / len(all_distances)
)


# Sampled diameter lower bound

sampled_diameter = 0

for source in path_sample:

    distances = nx.single_source_shortest_path_length(
        LCC,
        source
    )

    sampled_diameter = max(
        sampled_diameter,
        max(distances.values())
    )


print("Average degree:", round(comparison_average_degree, 4))
print("Network density:", round(comparison_density, 6))
print("Average clustering coefficient:", round(comparison_clustering, 4))
print("Average shortest path length:", round(comparison_average_path, 4))
print("Sampled diameter lower bound:", sampled_diameter)


# 12. Save standardized network metrics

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
        G_undirected.number_of_nodes(),
        G_undirected.number_of_edges(),
        nx.number_connected_components(G_undirected),
        LCC.number_of_nodes(),
        LCC.number_of_edges(),
        comparison_average_degree,
        comparison_density,
        comparison_clustering,
        comparison_average_path,
        sampled_diameter
    ]
})


metrics.to_csv(
    RESULTS_DIR / "gene_network_metrics.csv",
    index=False
)


print("\n===== SAVED STANDARDIZED METRICS =====")
print(metrics)

print("\nStandardized metrics saved successfully!")
