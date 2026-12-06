import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent

RESULTS_DIR = BASE_DIR / "results"

# Load robustness results
file_path = RESULTS_DIR / "robustness_comparison.csv"

df = pd.read_csv(file_path)

# Create separate plots for each removal method
methods = ["Random", "Targeted"]

for method in methods:

    plt.figure(figsize=(10, 6))

    method_data = df[df["Method"] == method]

    for network in method_data["Network"].unique():

        network_data = method_data[
            method_data["Network"] == network
        ]

        plt.plot(
            network_data["Removed nodes (%)"],
            network_data["Largest component (%)"],
            label=network,
            linewidth=2
        )

    plt.xlabel("Հեռացված գագաթների տոկոսը (%)", fontsize=12)
    plt.ylabel("Ամենամեծ կապակցված բաղադրիչի չափը (%)", fontsize=12)

    title = "Պատահական հեռացում" if method == "Random" else "Նպատակային հեռացում"

    plt.title(f"Ցանցերի կայունությունը․ {title}", fontsize=14)

    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.tight_layout()

    output_path = RESULTS_DIR / f"robustness_{method.lower()}.png"

    plt.savefig(output_path, dpi=300)
    plt.show()

    print(f"Saved: {output_path}")