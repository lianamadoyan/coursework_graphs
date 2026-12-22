import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path


# 1. Project directory

BASE_DIR = Path(__file__).resolve().parent.parent

RESULTS_DIR = BASE_DIR / "results"


# 2. Load robustness results

file_path = RESULTS_DIR / "robustness_comparison.csv"

df = pd.read_csv(
    file_path,
    encoding="utf-8-sig"
)


# 3. Define network colors

colors = {
    "OpenFlights": "#0072B2",
    "CAIDA AS": "#D55E00",
    "Human GRN": "#00865F"
}


# 4. Define plot titles

titles = {
    "Random": "Գագաթների պատահական հեռացում",
    "Targeted": "Գագաթների նպատակային հեռացում"
}


# 5. Create separate plots

for method, title in titles.items():

    fig, ax = plt.subplots(figsize=(12, 7))

    network_values = {}


    # Plot individual networks

    for network, color in colors.items():

        data = df[
            (df["Method"] == method) &
            (df["Network"] == network)
        ].sort_values("Removed nodes (%)")

        if len(data) != 101:

            raise ValueError(
                f"Ստուգիր {network} ցանցի տվյալները։"
            )

        x = data["Removed nodes (%)"].to_numpy(
            dtype=float
        )

        y = data["Largest component (%)"].to_numpy(
            dtype=float
        )

        network_values[network] = y


        # Solid lines for individual networks

        ax.plot(
            x,
            y,
            color=color,
            label=network,
            linewidth=2.2,
            linestyle="-"
        )


    # 6. Calculate average only for random removal

    if method == "Random":

        comparison = pd.DataFrame(network_values)

        average_values = comparison.mean(axis=1)

        ax.plot(
            range(101),
            average_values,
            color="black",
            linestyle="--",
            linewidth=2.5,
            label="Երեք ցանցերի միջին"
        )

    # 7. Format plot

    ax.set_title(
        title,
        fontsize=16,
        pad=15
    )

    ax.set_xlabel(
        "Հեռացված գագաթների տոկոսը (%)",
        fontsize=12
    )

    ax.set_ylabel(
        "Ամենամեծ կապակցված բաղադրիչի հարաբերական չափը (%)",
        fontsize=12
    )

    ax.set_xticks(range(0, 101, 10))

    ax.set_yticks(range(0, 101, 10))

    ax.set_xlim(0, 100)

    ax.set_ylim(0, 100)

    ax.grid(
        True,
        alpha=0.3
    )

    ax.legend(
        loc="upper right",
        fontsize=11
    )

    plt.tight_layout()


    # 8. Save visualization

    output_path = (
        RESULTS_DIR / f"robustness_{method.lower()}.png"
    )

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    print("Պահպանվել է", output_path)


plt.show()