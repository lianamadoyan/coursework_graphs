
import pandas as pd
import networkx as nx
import random
import matplotlib.pyplot as plt
from pathlib import Path


# 1. Project paths

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "raw"
RESULTS_DIR = BASE_DIR / "results"

RESULTS_DIR.mkdir(exist_ok=True)


# 2. Load OpenFlights network

def load_openflights():

    columns = [
        "Airline", "Airline ID",
        "Source", "Source ID",
        "Destination", "Destination ID",
        "Codeshare", "Stops", "Equipment"
    ]

    df = pd.read_csv(
        DATA_DIR / "flights.txt",
        header=None,
        names=columns
    )

    df = df[
        (df["Source ID"] != "\\N") &
        (df["Destination ID"] != "\\N")
    ].copy()

    df["Source ID"] = pd.to_numeric(
        df["Source ID"], errors="coerce"
    )

    df["Destination ID"] = pd.to_numeric(
        df["Destination ID"], errors="coerce"
    )

    df = df.dropna(
        subset=["Source ID", "Destination ID"]
    )

    df["Source ID"] = df["Source ID"].astype(int)
    df["Destination ID"] = df["Destination ID"].astype(int)

    G = nx.from_pandas_edgelist(
        df,
        source="Source ID",
        target="Destination ID"
    )

    return G


# 3. Load CAIDA AS network

def load_caida():

    possible_files = [
        DATA_DIR / "internet.txt",
        DATA_DIR / "20261101.as-rel.txt"
    ]

    file_path = next(
        (path for path in possible_files if path.exists()),
        None
    )

    if file_path is None:
        raise FileNotFoundError(
            "CAIDA dataset was not found in data/raw"
        )

    G = nx.Graph()

    with open(file_path, "r") as file:

        for line in file:

            line = line.strip()

            if not line or line.startswith("#"):
                continue

            parts = line.split("|")

            if len(parts) == 3:

                as1 = int(parts[0])
                as2 = int(parts[1])
                relationship_type = int(parts[2])

                if relationship_type in [-1, 0, 1]:

                    G.add_edge(
                        as1,
                        as2,
                        relationship_type=relationship_type
                    )

    return G


# 4. Load Human Gene Regulatory Network

def load_gene_network():

    file_path = DATA_DIR / "genes.txt"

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

    G = nx.DiGraph()

    for _, row in df.iterrows():

        regulator = row["Regulator_ID"]
        target = row["Target_ID"]

        G.add_edge(regulator, target)

    # Convert directed graph to undirected projection

    return G.to_undirected()


# 5. Keep largest connected component

def get_largest_component(G):

    largest_component = max(
        nx.connected_components(G),
        key=len
    )

    return G.subgraph(largest_component).copy()


# 6. Random and targeted removal

def analyze_robustness(G, network_name):

    print(f"\n===== {network_name} =====")

    G = get_largest_component(G)

    initial_nodes = G.number_of_nodes()

    print("Initial nodes:", initial_nodes)
    print("Initial edges:", G.number_of_edges())

    # Use the same initial network for both experiments

    random_nodes = list(G.nodes())
    random.Random(42).shuffle(random_nodes)

    targeted_nodes = sorted(
        G.degree(),
        key=lambda x: x[1],
        reverse=True
    )

    targeted_nodes = [
        node for node, degree in targeted_nodes
    ]

    results = []

    # Initial state: no nodes removed

    results.append({
        "Network": network_name,
        "Method": "Random",
        "Removed nodes (%)": 0,
        "Largest component (%)": 100
    })

    results.append({
        "Network": network_name,
        "Method": "Targeted",
        "Removed nodes (%)": 0,
        "Largest component (%)": 100
    })

    # Run both removal experiments

    for method, removal_order in [
        ("Random", random_nodes),
        ("Targeted", targeted_nodes)
    ]:

        current_graph = G.copy()

        # Remove nodes in batches of approximately 1%

        batch_size = max(1, initial_nodes // 100)

        for start in range(0, initial_nodes, batch_size):

            batch = removal_order[
                start:start + batch_size
            ]

            current_graph.remove_nodes_from(batch)

            if current_graph.number_of_nodes() == 0:

                largest_size = 0

            else:

                largest_size = max(
                    len(component)
                    for component in nx.connected_components(
                        current_graph
                    )
                )

            removed_percentage = min(
                100,
                round(
                    min(start + len(batch), initial_nodes)
                    / initial_nodes * 100,
                    2
                )
            )

            largest_percentage = round(
                largest_size / initial_nodes * 100,
                2
            )

            results.append({
                "Network": network_name,
                "Method": method,
                "Removed nodes (%)": removed_percentage,
                "Largest component (%)": largest_percentage
            })

    print("Random and targeted removal completed!")

    return results


# 7. Load all three networks

networks = {
    "OpenFlights": load_openflights(),
    "CAIDA AS": load_caida(),
    "Human GRN": load_gene_network()
}


# 8. Run robustness analysis

all_results = []

for network_name, G in networks.items():

    network_results = analyze_robustness(
        G,
        network_name
    )

    all_results.extend(network_results)


# 9. Save all results

results_df = pd.DataFrame(all_results)

results_df.to_csv(
    RESULTS_DIR / "robustness_comparison.csv",
    index=False
)

print("\n===== ROBUSTNESS ANALYSIS COMPLETED =====")
print(results_df.head(10))

print("\nResults saved:")
print("results/robustness_comparison.csv")
