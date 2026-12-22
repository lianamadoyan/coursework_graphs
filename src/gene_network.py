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

print("\n===== ՏՎՅԱԼՆԵՐԻ ԲԱԶԱՅԻ ՏԵՂԵԿՈՒԹՅՈՒՆՆԵՐ =====")

print("Տվյալների չափը:", df.shape)

print("Գրառումների ընդհանուր քանակ:", len(df))

print("\n===== ԱՌԱՋԻՆ 10 ԳՐԱՌՈՒՄՆԵՐԸ =====")

print(df.head(10))

print("\n===== ԿԱՐԳԱՎՈՐԻՉՆԵՐԻ ՏԵՍԱԿՆԵՐԸ =====")

print(df["Regulator_Type"].value_counts())

print("\n===== ԹԻՐԱԽ ԳԵՆԵՐԻ ՏԵՍԱԿՆԵՐԸ =====")

print(df["Target_Type"].value_counts())

print("\n===== ԲԱՑԱԿԱՅՈՂ ԱՐԺԵՔՆԵՐ =====")

print(df.isnull().sum())

print("\n===== ԿՐԿՆՎՈՂ ՏՈՂԵՐ =====")

print(
    "Կրկնվող տողերի քանակ:",
    df.duplicated().sum()
)


# Remove records with missing identifiers

df = df.dropna(
    subset=["Regulator_ID", "Target_ID"]
).copy()

print("\nՎավեր գրառումների քանակ:", len(df))


# 3. Build a directed graph

G = nx.DiGraph()

for row in df.itertuples(index=False):

    regulator = row.Regulator_ID

    target = row.Target_ID

    G.add_node(
        regulator,
        name=row.Regulator,
        node_type=row.Regulator_Type
    )

    G.add_node(
        target,
        name=row.Target,
        node_type=row.Target_Type
    )

    G.add_edge(regulator, target)


# 4. Basic graph information

print("\n===== ՈՒՂՂՈՐԴՎԱԾ ԳԵՆԵՐԻ ԿԱՐԳԱՎՈՐԻՉ ՑԱՆՑ =====")

print(
    "Գագաթների քանակ:",
    G.number_of_nodes()
)

print(
    "Կողերի քանակ:",
    G.number_of_edges()
)

print(
    "Ուղղորդված է:",
    G.is_directed()
)

print(
    "Ինքնահանգույցների քանակ:",
    nx.number_of_selfloops(G)
)


# 5. Node types

node_types = {}

for node, attributes in G.nodes(data=True):

    node_type = attributes["node_type"]

    node_types[node_type] = (
        node_types.get(node_type, 0) + 1
    )


print("\n===== ԳԱԳԱԹՆԵՐԻ ՏԵՍԱԿՆԵՐԸ =====")

for node_type, count in node_types.items():

    print(node_type, ":", count)


# 6. Connected components in directed graph

print(
    "\n===== ՈՒՂՂՈՐԴՎԱԾ ՑԱՆՑԻ "
    "ԿԱՊԱԿՑՎԱԾ ԲԱՂԱԴՐԻՉՆԵՐ ====="
)

print(
    "Թույլ կապակցված բաղադրիչների քանակ:",
    nx.number_weakly_connected_components(G)
)

print(
    "Ուժեղ կապակցված բաղադրիչների քանակ:",
    nx.number_strongly_connected_components(G)
)


# 7. Directed regulator-target visualization

# Select five regulators with the largest
# number of distinct targets

regulator_counts = (
    df.groupby("Regulator_ID")["Target_ID"]
    .nunique()
    .sort_values(ascending=False)
)

selected_regulators = (
    regulator_counts.head(5).index.tolist()
)

regulator_nodes = set(selected_regulators)

selected_nodes = set(regulator_nodes)


# Select up to 15 targets for each regulator

for regulator in selected_regulators:

    targets = list(G.successors(regulator))

    selected_nodes.update(targets[:15])


# Create an induced subgraph

H = G.subgraph(selected_nodes).copy()


print("\n===== ՈՒՂՂՈՐԴՎԱԾ ԵՆԹԱՑԱՆՑ =====")

print(
    "Գագաթների քանակ:",
    H.number_of_nodes()
)

print(
    "Կողերի քանակ:",
    H.number_of_edges()
)


# Calculate node positions

pos = nx.bipartite_layout(
    H,
    nodes=selected_regulators,
    align="vertical",
    scale=3
)

target_nodes = set(H.nodes()) - regulator_nodes


# Draw directed subgraph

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
    label="Թիրախ գեներ"
)

nx.draw_networkx_nodes(
    H,
    pos,
    nodelist=selected_regulators,
    node_color="orange",
    node_size=500,
    label="Կարգավորիչներ"
)


# Add labels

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

plt.title(
    "Գեների կարգավորիչներն ու դրանց թիրախ գեները",
    fontsize=16
)

plt.legend()

plt.axis("off")

plt.tight_layout()


# Save directed subgraph

plt.savefig(
    RESULTS_DIR / "gene_regulator_subnetwork.png",
    dpi=300,
    bbox_inches="tight"
)

print(
    "\nՈւղղորդված ենթացանցի պատկերը պահպանվել է։"
)

plt.show()


# 8. Create an undirected projection

G_undirected = G.to_undirected()


# Remove self-loops from the undirected graph

self_loops = list(
    nx.selfloop_edges(G_undirected)
)

G_undirected.remove_edges_from(self_loops)


# Find connected components

components = list(
    nx.connected_components(G_undirected)
)

largest_component = max(
    components,
    key=len
)

LCC = G_undirected.subgraph(
    largest_component
).copy()


print(
    "\n===== ՉՈՒՂՂՈՐԴՎԱԾ ԳԵՆԵՐԻ "
    "ԿԱՐԳԱՎՈՐԻՉ ՑԱՆՑ ====="
)

print(
    "Գագաթների ընդհանուր քանակ:",
    G_undirected.number_of_nodes()
)

print(
    "Կողերի ընդհանուր քանակ:",
    G_undirected.number_of_edges()
)

print(
    "Հեռացված ինքնահանգույցների քանակ:",
    len(self_loops)
)

print(
    "Կապակցված բաղադրիչների քանակ:",
    len(components)
)

print(
    "Ամենամեծ բաղադրիչի գագաթների քանակ:",
    LCC.number_of_nodes()
)

print(
    "Ամենամեծ բաղադրիչի կողերի քանակ:",
    LCC.number_of_edges()
)


# 9. Check isolated nodes

isolated_nodes = list(
    nx.isolates(G_undirected)
)

print("\n===== ՄԵԿՈՒՍԱՑՎԱԾ ԳԱԳԱԹՆԵՐ =====")

print(
    "Մեկուսացված գագաթների քանակ:",
    len(isolated_nodes)
)

if isolated_nodes:

    for node in isolated_nodes[:20]:

        print(
            node,
            G_undirected.nodes[node].get(
                "name", "Unknown"
            )
        )

else:

    print("Մեկուսացված գագաթներ չեն հայտնաբերվել։")


# 10. Undirected network visualization

# Find the node with the highest degree
# in the largest connected component

central_node = max(
    LCC.degree(),
    key=lambda x: x[1]
)[0]


# Select 200 connected nodes using BFS

bfs_nodes = list(
    nx.bfs_tree(
        LCC,
        source=central_node
    ).nodes()
)

selected_nodes = bfs_nodes[:200]


# Create an induced subgraph

H_undirected = LCC.subgraph(
    selected_nodes
).copy()


print(
    "\n===== ՉՈՒՂՂՈՐԴՎԱԾ ԵՆԹԱՑԱՆՑԻ ՊԱՏԿԵՐՈՒՄ ====="
)

print(
    "Ընտրված գագաթների քանակ:",
    H_undirected.number_of_nodes()
)

print(
    "Ընտրված կողերի քանակ:",
    H_undirected.number_of_edges()
)

print(
    "Կապակցված բաղադրիչների քանակ:",
    nx.number_connected_components(H_undirected)
)


# Draw undirected subgraph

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

plt.title(
    "Մարդու գեների կարգավորիչ ցանց "
    "(չուղղորդված ենթացանց)",
    fontsize=16
)

plt.axis("off")

plt.tight_layout()


# Save undirected subgraph

plt.savefig(
    RESULTS_DIR / "gene_undirected_network.png",
    dpi=300,
    bbox_inches="tight"
)

print(
    "\nՉուղղորդված ենթացանցի պատկերը պահպանվել է։"
)

plt.show()


# 11. Standardized structural analysis

print(
    "\n===== ԿԱՌՈՒՑՎԱԾՔԱՅԻՆ ՑՈՒՑԱՆԻՇՆԵՐԻ ՀԱՇՎԱՐԿ ====="
)


# Set random seed for reproducibility

rng = random.Random(42)

nodes = list(LCC.nodes())


# Average degree

comparison_average_degree = (
    sum(dict(LCC.degree()).values()) /
    LCC.number_of_nodes()
)


# Network density

comparison_density = nx.density(LCC)


# Average clustering coefficient
# Sample up to 1000 nodes

clustering_sample = rng.sample(
    nodes,
    min(1000, len(nodes))
)

comparison_clustering = nx.average_clustering(
    LCC,
    nodes=clustering_sample
)


# Average shortest path length
# Sampled diameter lower bound
# Sample up to 50 source nodes

path_sample = rng.sample(
    nodes,
    min(50, len(nodes))
)

all_distances = []

sampled_diameter = 0


for source in path_sample:

    distances = nx.single_source_shortest_path_length(
        LCC,
        source
    )

    # Exclude distance from a node to itself

    all_distances.extend(
        distance
        for target, distance in distances.items()
        if target != source
    )

    # Update sampled diameter lower bound

    sampled_diameter = max(
        sampled_diameter,
        max(distances.values())
    )


# Calculate average shortest path length

comparison_average_path = (
    sum(all_distances) / len(all_distances)
)


# Print structural metrics

print(
    "Միջին աստիճան:",
    round(comparison_average_degree, 4)
)

print(
    "Ցանցի խտություն:",
    round(comparison_density, 6)
)

print(
    "Միջին կլաստերացման գործակից:",
    round(comparison_clustering, 6)
)

print(
    "Միջին ամենակարճ ճանապարհի երկարություն:",
    round(comparison_average_path, 6)
)

print(
    "Ցանցի տրամագծի ստորին գնահատական:",
    sampled_diameter
)


# 12. Save standardized network metrics

metrics = pd.DataFrame({

    "Ցուցանիշ": [
        "Գագաթների ընդհանուր քանակ",
        "Կողերի ընդհանուր քանակ",
        "Կապակցված բաղադրիչների քանակ",
        "Ամենամեծ բաղադրիչի գագաթների քանակ",
        "Ամենամեծ բաղադրիչի կողերի քանակ",
        "Միջին աստիճան",
        "Ցանցի խտություն",
        "Միջին կլաստերացման գործակից",
        "Միջին ամենակարճ ճանապարհի երկարություն",
        "Ցանցի տրամագծի ստորին գնահատական"
    ],

    "Արժեք": [
        G_undirected.number_of_nodes(),
        G_undirected.number_of_edges(),
        len(components),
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
    index=False,
    encoding="utf-8-sig"
)


print(
    "\n===== ՊԱՀՊԱՆՎԱԾ ԿԱՌՈՒՑՎԱԾՔԱՅԻՆ ՑՈՒՑԱՆԻՇՆԵՐ ====="
)

print(metrics)

print(
    "\nԿառուցվածքային ցուցանիշները հաջողությամբ պահպանվել են։"
)