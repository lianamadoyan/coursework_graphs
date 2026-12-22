import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import random
from collections import Counter
from pathlib import Path


# Project directory

BASE_DIR = Path(__file__).resolve().parent.parent

RESULTS_DIR = BASE_DIR / "results"

RESULTS_DIR.mkdir(exist_ok=True)


# 1. Load the dataset

file_path = BASE_DIR / "data" / "raw" / "internet.txt"

with open(file_path, "r") as file:

    lines = file.readlines()


# 2. Inspect the dataset

print("\n--- ՏՎՅԱԼՆԵՐԻ ԲԱԶԱՅԻ ՏԵՂԵԿՈՒԹՅՈՒՆՆԵՐ ---")

print("Տողերի ընդհանուր քանակ:", len(lines))

print("\nԱռաջին 10 տողերը:")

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

print("\n--- ՏՎՅԱԼՆԵՐԻ ԿԱՌՈՒՑՎԱԾՔ ---")

print(
    "Մետատվյալներ պարունակող տողերի քանակ:",
    len(metadata_lines)
)

print(
    "Ցանցային գրառումների քանակ:",
    len(data_lines)
)

print("\nԱռաջին 10 ցանցային գրառումները:")

for line in data_lines[:10]:

    print(line)


# 4. Parse network records

relationships = []

invalid_records = 0

for line in data_lines:

    parts = line.split("|")

    # Check record structure

    if len(parts) != 3:

        invalid_records += 1
        continue

    try:

        as1 = int(parts[0])
        as2 = int(parts[1])
        relationship_type = int(parts[2])

    except ValueError:

        invalid_records += 1
        continue

    # Keep valid relationship types

    if relationship_type in [-1, 0, 1]:

        relationships.append(
            (as1, as2, relationship_type)
        )

    else:

        invalid_records += 1


print("\n--- ՄՇԱԿՎԱԾ ԿԱՊԵՐ ---")

print(
    "Կապերի ընդհանուր քանակ:",
    len(relationships)
)

print(
    "Անվավեր գրառումների քանակ:",
    invalid_records
)

print("\nԱռաջին 10 կապերը:")

for relationship in relationships[:10]:

    print(relationship)


# 5. Count relationship types

relationship_counts = Counter(
    relationship[2]
    for relationship in relationships
)

print("\n--- ԿԱՊԵՐԻ ՏԵՍԱԿՆԵՐ ---")

print(
    "Մատակարար-հաճախորդ (-1):",
    relationship_counts[-1]
)

print(
    "Հավասարազոր կապ (0):",
    relationship_counts[0]
)

print(
    "1 կոդով կապեր:",
    relationship_counts[1]
)


# 6. Build an undirected AS graph

G = nx.Graph()

for as1, as2, relationship_type in relationships:

    G.add_edge(
        as1,
        as2,
        relationship_type=relationship_type
    )


# Remove self-loops

self_loops = list(nx.selfloop_edges(G))

G.remove_edges_from(self_loops)


print("\n--- ԻՆՏԵՐՆԵՏԱՅԻՆ ՑԱՆՑԻ ՏԵՂԵԿՈՒԹՅՈՒՆՆԵՐ ---")

print(
    "Գագաթների քանակ:",
    G.number_of_nodes()
)

print(
    "Կողերի քանակ:",
    G.number_of_edges()
)

print(
    "Հեռացված ինքնահանգույցների քանակ:",
    len(self_loops)
)

print(
    "Ուղղորդված է:",
    G.is_directed()
)


# 7. Connected components

components = list(
    nx.connected_components(G)
)

largest_component = max(
    components,
    key=len
)

LCC = G.subgraph(largest_component).copy()


print("\n--- ԿԱՊԱԿՑՎԱԾ ԲԱՂԱԴՐԻՉՆԵՐ ---")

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


# 8. Standardized structural analysis

print("\n--- ԿԱՌՈՒՑՎԱԾՔԱՅԻՆ ՑՈՒՑԱՆԻՇՆԵՐԻ ՀԱՇՎԱՐԿ ---")


# Set random seed for reproducibility

rng = random.Random(42)

nodes = list(LCC.nodes())


# Average degree

average_degree = (
    sum(dict(LCC.degree()).values()) /
    LCC.number_of_nodes()
)


# Network density

density = nx.density(LCC)


# Average clustering coefficient
# Sample up to 1000 nodes

clustering_sample = rng.sample(
    nodes,
    min(1000, len(nodes))
)

average_clustering = nx.average_clustering(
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

average_path_length = (
    sum(all_distances) / len(all_distances)
)


# Print structural metrics

print(
    "Միջին աստիճան:",
    round(average_degree, 4)
)

print(
    "Ցանցի խտություն:",
    round(density, 6)
)

print(
    "Միջին կլաստերացման գործակից:",
    round(average_clustering, 4)
)

print(
    "Միջին ամենակարճ ճանապարհի երկարություն:",
    round(average_path_length, 6)
)

print(
    "Ցանցի տրամագծի ստորին գնահատական:",
    sampled_diameter
)


# 9. Save standardized structural metrics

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
        G.number_of_nodes(),
        G.number_of_edges(),
        len(components),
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
    RESULTS_DIR / "as_network_metrics.csv",
    index=False,
    encoding="utf-8-sig"
)


print("\n===== ՊԱՀՊԱՆՎԱԾ ԿԱՌՈՒՑՎԱԾՔԱՅԻՆ ՑՈՒՑԱՆԻՇՆԵՐ =====")

print(metrics)

print(
    "\nԿառուցվածքային ցուցանիշները հաջողությամբ պահպանվել են։"
)


# 10. Network visualization

# Select 300 nodes with the highest degree

top_nodes = sorted(
    G.degree(),
    key=lambda x: x[1],
    reverse=True
)[:300]

top_node_ids = [
    node for node, degree in top_nodes
]


# Create a subgraph

visual_graph = G.subgraph(
    top_node_ids
).copy()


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

plt.title(
    "Ինտերնետային ցանց (CAIDA AS)․ "
    "300 առավելագույն աստիճան ունեցող գագաթներ",
    fontsize=16
)

plt.axis("off")

plt.tight_layout()


# Save network visualization

plt.savefig(
    RESULTS_DIR / "as_network.png",
    dpi=300,
    bbox_inches="tight"
)

print(
    "\nՑանցի գրաֆիկական պատկերը հաջողությամբ պահպանվել է։"
)

plt.show()