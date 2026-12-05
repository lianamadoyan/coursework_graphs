
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)


# 1. Load network metrics
openflights = pd.read_csv(RESULTS_DIR / "openflights_metrics.csv")
caida = pd.read_csv(RESULTS_DIR / "as_network_metrics.csv")
gene = pd.read_csv(RESULTS_DIR / "gene_network_metrics.csv")


# 2. Add network names
openflights["Network"] = "OpenFlights"
caida["Network"] = "CAIDA AS"
gene["Network"] = "Human GRN"


# 3. Combine all metrics
all_metrics = pd.concat(
    [openflights, caida, gene],
    ignore_index=True
)


# 4. Create comparison table
comparison = all_metrics.pivot(
    index="Metric",
    columns="Network",
    values="Value"
)

comparison = comparison[
    ["OpenFlights", "CAIDA AS", "Human GRN"]
]


# 5. Display comparison table
print("\n===== FINAL NETWORK COMPARISON =====")
print(comparison.round(4))


# 6. Check missing values
print("\n===== MISSING VALUES =====")
print(comparison.isnull().sum())


# 7. Save comparison as CSV
comparison.to_csv(
    RESULTS_DIR / "network_comparison.csv",
    encoding="utf-8-sig"
)


# 8. Create comparison table using Matplotlib
fig, ax = plt.subplots(figsize=(13, 7))

ax.axis("off")

table_data = comparison.round(4).reset_index()

table = ax.table(
    cellText=table_data.values,
    colLabels=table_data.columns,
    cellLoc="center",
    loc="center"
)

table.auto_set_font_size(False)
table.set_fontsize(9)
table.scale(1.2, 1.8)

plt.title(
    "Structural Comparison of Real-World Networks",
    fontsize=14,
    pad=20
)

plt.savefig(
    RESULTS_DIR / "network_comparison_table.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nComparison files saved successfully!")
