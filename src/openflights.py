import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
from pathlib import Path
import random


# 1. Project directory

BASE_DIR = Path(__file__).resolve().parent.parent

RESULTS_DIR = BASE_DIR / "results"

RESULTS_DIR.mkdir(exist_ok=True)


# 2. Load dataset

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


# 3. Initial data inspection

print("\n--- Տվյալների նախնական ուսումնասիրություն ---")

print("Տվյալների չափը:", routes.shape)

print("\nԱռաջին 5 տողերը:")
print(routes.head())

print("\nԲացակայող արժեքներ:")
print(routes.isnull().sum())

print("Կրկնվող տողեր:", routes.duplicated().sum())

print("Գրառումների ընդհանուր քանակ:", len(routes))


# 4. Data cleaning

edges = routes[
    ["Source airport", "Destination airport"]
].copy()

# Remove missing values

edges = edges.replace(r"^\s*$", pd.NA, regex=True)

edges = edges.replace(r"^\\N$", pd.NA, regex=True)

edges = edges.dropna()

# Remove self-loops

edges = edges[
    edges["Source airport"] != edges["Destination airport"]
]

print("\n--- Տվյալների մաքրում ---")

print("Վավեր երթուղիների քանակ:", len(edges))


# 5. Build undirected graph

G = nx.Graph()

G.add_edges_from(
    edges.itertuples(index=False, name=None)
)

print("\n--- Ցանցի ընդհանուր տեղեկություններ ---")

print("Գագաթների քանակ:", G.number_of_nodes())

print("Կողերի քանակ:", G.number_of_edges())

print("Ուղղորդված է:", G.is_directed())


# 6. Find connected components

components = list(
    nx.connected_components(G)
)

largest_component = max(
    components,
    key=len
)

LCC = G.subgraph(largest_component).copy()

print("\n--- Կապակցված բաղադրիչներ ---")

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


# 7. Calculate structural metrics

print("\n--- Կառուցվածքային ցուցանիշների հաշվարկ ---")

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


# 8. Save structural metrics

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
    RESULTS_DIR / "openflights_metrics.csv",
    index=False,
    encoding="utf-8-sig"
)

print(
    "\nԿառուցվածքային ցուցանիշները հաջողությամբ պահպանվել են։"
)


# 9. Visualize network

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

plt.title(
    "Օդային տրանսպորտային ցանց (OpenFlights)",
    fontsize=16
)

plt.axis("off")

plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "openflights_network.png",
    dpi=300,
    bbox_inches="tight"
)

print(
    "\nՑանցի գրաֆիկական պատկերը հաջողությամբ պահպանվել է։"
)

plt.show()