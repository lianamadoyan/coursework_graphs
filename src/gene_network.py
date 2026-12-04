
import pandas as pd

# Load gene regulatory network data
file_path = "../data/raw/genes.txt"

columns = [
    "Regulator",
    "Regulator_ID",
    "Target",
    "Target_ID",
    "Regulator_Type",
    "Target_Type"
]

# Read the dataset
df = pd.read_csv(
    file_path,
    sep="\t",
    header=None,
    names=columns,
    dtype=str
)

# 1. Dataset information
print("===== DATASET INFORMATION =====")
print("Dataset shape:", df.shape)
print("Total records:", len(df))

# 2. First records
print("\n===== FIRST 10 RECORDS =====")
print(df.head(10))

# 3. Regulator types
print("\n===== REGULATOR TYPES =====")
print(df["Regulator_Type"].value_counts())

# 4. Target types
print("\n===== TARGET TYPES =====")
print(df["Target_Type"].value_counts())

# 5. Unique nodes
print("\n===== UNIQUE NODES =====")
print("Unique regulators:", df["Regulator"].nunique())
print("Unique targets:", df["Target"].nunique())

# 6. Duplicate interactions
print("\n===== DUPLICATE INTERACTIONS =====")
print("Duplicate rows:", df.duplicated().sum())

# 7. Missing values
print("\n===== MISSING VALUES =====")
print(df.isnull().sum())

import networkx as nx

# Create a directed graph
G = nx.DiGraph()

# Add regulatory interactions
for _, row in df.iterrows():

    regulator = row["Regulator_ID"]
    target = row["Target_ID"]

    # Add regulator node
    G.add_node(
        regulator,
        name=row["Regulator"],
        node_type=row["Regulator_Type"]
    )

    # Add target node
    G.add_node(
        target,
        name=row["Target"],
        node_type=row["Target_Type"]
    )

    # Add directed edge
    G.add_edge(regulator, target)

# Basic graph information
print("\n===== GENE REGULATORY NETWORK =====")
print("Number of nodes:", G.number_of_nodes())
print("Number of edges:", G.number_of_edges())
print("Is directed:", G.is_directed())

# Node types
node_types = {}

for node, attributes in G.nodes(data=True):
    node_type = attributes["node_type"]
    node_types[node_type] = node_types.get(node_type, 0) + 1

print("\n===== NODE TYPES =====")
for node_type, count in node_types.items():
    print(node_type, ":", count)

# Connected components
print("\nNumber of weakly connected components:",
      nx.number_weakly_connected_components(G))

print("Number of strongly connected components:",
      nx.number_strongly_connected_components(G))

# ===== STRUCTURAL METRICS =====

print("\n===== STRUCTURAL METRICS =====")

# Number of nodes and edges
print("Nodes:", G.number_of_nodes())
print("Edges:", G.number_of_edges())

# Average degree
degrees = dict(G.degree())
average_degree = sum(degrees.values()) / G.number_of_nodes()

print("Average degree:", average_degree)

# Network density
density = nx.density(G)
print("Network density:", density)

# Average in-degree and out-degree
in_degrees = dict(G.in_degree())
out_degrees = dict(G.out_degree())

average_in_degree = sum(in_degrees.values()) / G.number_of_nodes()
average_out_degree = sum(out_degrees.values()) / G.number_of_nodes()

print("Average in-degree:", average_in_degree)
print("Average out-degree:", average_out_degree)

# Highest out-degree regulators
top_regulators = sorted(
    G.out_degree(),
    key=lambda x: x[1],
    reverse=True
)[:10]

print("\n===== TOP 10 REGULATORS =====")

for node, degree in top_regulators:
    print(G.nodes[node]["name"], degree)

# Highest in-degree target genes
top_targets = sorted(
    G.in_degree(),
    key=lambda x: x[1],
    reverse=True
)[:10]

print("\n===== TOP 10 TARGETS =====")

for node, degree in top_targets:
    print(G.nodes[node]["name"], degree)

# Check duplicate regulator-target pairs by IDs

unique_pairs = df[
    ["Regulator_ID", "Target_ID"]
].drop_duplicates()

print("\n===== UNIQUE INTERACTIONS =====")
print("Total records:", len(df))
print("Unique interactions:", len(unique_pairs))
print("Repeated interactions:", len(df) - len(unique_pairs))

import matplotlib.pyplot as plt

# Degree distribution
in_degrees = [degree for _, degree in G.in_degree()]
out_degrees = [degree for _, degree in G.out_degree()]

plt.figure(figsize=(10, 6))

plt.hist(
    in_degrees,
    bins=50,
    alpha=0.6,
    label="In-degree"
)

plt.hist(
    out_degrees,
    bins=50,
    alpha=0.6,
    label="Out-degree"
)

plt.xlabel("Degree")
plt.ylabel("Number of nodes")
plt.title("Degree Distribution of Human Gene Regulatory Network")
plt.legend()
plt.grid(alpha=0.3)

plt.savefig("../results/gene_degree_distribution.png", dpi=300)
plt.show()



# ===== REGULATOR-TARGET VISUALIZATION =====

import matplotlib.pyplot as plt

# Select top 5 regulators by out-degree
top_regulators = sorted(
    G.out_degree(),
    key=lambda x: x[1],
    reverse=True
)[:5]

regulator_nodes = {node for node, degree in top_regulators}
selected_nodes = set(regulator_nodes)

# Select up to 15 targets for each regulator
for regulator, degree in top_regulators:
    targets = list(G.successors(regulator))
    selected_nodes.update(targets[:15])

# Create subgraph
H = G.subgraph(selected_nodes).copy()

print("\n===== REGULATOR-TARGET SUBGRAPH =====")
print("Nodes:", H.number_of_nodes())
print("Edges:", H.number_of_edges())

# Create a bipartite layout
pos = nx.bipartite_layout(
    H,
    nodes=list(regulator_nodes),
    align="vertical",
    scale=3
)

# Separate regulators and target genes
target_nodes = set(H.nodes()) - regulator_nodes

plt.figure(figsize=(16, 12))

# Draw edges
nx.draw_networkx_edges(
    H,
    pos,
    edge_color="gray",
    width=0.7,
    alpha=0.6,
    arrows=True,
    arrowsize=12
)

# Draw target genes
nx.draw_networkx_nodes(
    H,
    pos,
    nodelist=list(target_nodes),
    node_color="skyblue",
    node_size=100,
    label="Target genes"
)

# Draw regulators
nx.draw_networkx_nodes(
    H,
    pos,
    nodelist=list(regulator_nodes),
    node_color="orange",
    node_size=500,
    label="Regulators"
)

# Label regulators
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

plt.title("Top 5 Gene Regulators and Their Target Genes")
plt.legend()
plt.axis("off")

plt.savefig(
    "../results/gene_regulator_subnetwork.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# ===== SAVE GENE NETWORK METRICS =====

import pandas as pd

metrics = pd.DataFrame({
    "Metric": [
        "Number of nodes",
        "Number of edges",
        "Number of weakly connected components",
        "Number of strongly connected components",
        "Average degree",
        "Average in-degree",
        "Average out-degree",
        "Network density"
    ],
    "Value": [
        G.number_of_nodes(),
        G.number_of_edges(),
        nx.number_weakly_connected_components(G),
        nx.number_strongly_connected_components(G),
        average_degree,
        average_in_degree,
        average_out_degree,
        density
    ]
})

metrics.to_csv(
    "../results/gene_network_metrics.csv",
    index=False
)

print("\nMetrics saved successfully!")
print(metrics)

