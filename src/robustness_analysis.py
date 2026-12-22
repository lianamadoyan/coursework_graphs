import pandas as pd
import networkx as nx
import random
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

    # Select airport codes

    edges = df[
        ["Source", "Destination"]
    ].copy()

    # Remove missing values

    edges = edges.replace(r"^\s*$", pd.NA, regex=True)
    edges = edges.replace(r"^\\N$", pd.NA, regex=True)

    edges = edges.dropna()

    # Remove self-loops

    edges = edges[
        edges["Source"] != edges["Destination"]
    ]

    # Build undirected graph

    G = nx.Graph()

    G.add_edges_from(
        edges.itertuples(index=False, name=None)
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

    # Remove self-loops

    G.remove_edges_from(
        list(nx.selfloop_edges(G))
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

    # Remove missing values

    df = df.dropna(
        subset=["Regulator_ID", "Target_ID"]
    )

    # Build directed graph

    G = nx.DiGraph()

    for row in df.itertuples(index=False):

        regulator = row.Regulator_ID
        target = row.Target_ID

        G.add_edge(regulator, target)

    # Convert directed graph to undirected projection

    G_undirected = G.to_undirected()

    # Remove self-loops

    G_undirected.remove_edges_from(
        list(nx.selfloop_edges(G_undirected))
    )

    return G_undirected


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

    # Number of random experiments

    num_trials = 10

    results = []

    # Targeted removal based on initial degree

    targeted_nodes = sorted(
        G.nodes(),
        key=lambda node: G.degree(node),
        reverse=True
    )

    # Run random and targeted experiments

    for method in ["Random", "Targeted"]:

        trials = num_trials if method == "Random" else 1

        experiment_results = []

        for trial in range(trials):

            print(
                f"{method} experiment: {trial + 1}/{trials}"
            )

            # Create a copy of the initial graph

            current_graph = G.copy()

            # Define removal order

            if method == "Random":

                removal_order = list(G.nodes())

                random.Random(42 + trial).shuffle(
                    removal_order
                )

            else:

                removal_order = targeted_nodes

            # Initial state: no nodes removed

            trial_results = [100.0]

            previous_count = 0

            # Remove approximately 1% at each step

            for percentage in range(1, 101):

                removed_count = round(
                    initial_nodes * percentage / 100
                )

                batch = removal_order[
                    previous_count:removed_count
                ]

                current_graph.remove_nodes_from(batch)

                previous_count = removed_count

                # Find the largest connected component

                if current_graph.number_of_nodes() == 0:

                    largest_size = 0

                else:

                    largest_size = max(
                        len(component)
                        for component in nx.connected_components(
                            current_graph
                        )
                    )

                # Calculate relative component size

                largest_percentage = (
                    largest_size / initial_nodes * 100
                )

                trial_results.append(
                    largest_percentage
                )

            experiment_results.append(
                trial_results
            )

        # Calculate mean and standard deviation

        experiments_df = pd.DataFrame(
            experiment_results
        )

        mean_values = experiments_df.mean(axis=0)

        std_values = experiments_df.std(
            axis=0
        ).fillna(0)

        # Save results for each removal percentage

        for percentage in range(101):

            removed_count = round(
                initial_nodes * percentage / 100
            )

            removed_percentage = (
                removed_count / initial_nodes * 100
            )

            results.append({
                "Network": network_name,

                "Method": method,

                "Removed nodes (%)": round(
                    removed_percentage, 2
                ),

                "Largest component (%)": round(
                    mean_values[percentage], 2
                ),

                "SD": round(
                    std_values[percentage], 2
                )
            })

    print(
        "Random and targeted removal completed!"
    )

    return results


# 7. Load all three networks

print("Loading networks...")

networks = {
    "OpenFlights": load_openflights(),
    "CAIDA AS": load_caida(),
    "Human GRN": load_gene_network()
}

print("All networks loaded successfully!")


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
    index=False,
    encoding="utf-8-sig"
)

print("\n===== ROBUSTNESS ANALYSIS COMPLETED =====")

print(results_df.head(10))

print("\nTotal number of result rows:", len(results_df))

print("\nResults saved:")
print("results/robustness_comparison.csv")