
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path


# 1. Project directory

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)


# 2. Load network metrics

openflights = pd.read_csv(RESULTS_DIR / "openflights_metrics.csv")
caida = pd.read_csv(RESULTS_DIR / "as_network_metrics.csv")
gene = pd.read_csv(RESULTS_DIR / "gene_network_metrics.csv")


# 3. Add network names

openflights["Network"] = "OpenFlights"
caida["Network"] = "CAIDA AS"
gene["Network"] = "Human GRN"


# 4. Combine all metrics

all_metrics = pd.concat(
    [openflights, caida, gene],
    ignore_index=True
)


# 5. Create comparison table

comparison = all_metrics.pivot(
    index="Metric",
    columns="Network",
    values="Value"
)

comparison = comparison[
    ["OpenFlights", "CAIDA AS", "Human GRN"]
]


# 6. Translate metric names into Armenian

metric_names = {
    "Average clustering coefficient": "Միջին կլաստերացման գործակից",
    "Average degree": "Միջին աստիճան",
    "Average shortest path length": "Միջին ամենակարճ ճանապարհի երկարություն",
    "Largest component edges": "Ամենամեծ բաղադրիչի կողերի քանակ",
    "Largest component nodes": "Ամենամեծ բաղադրիչի գագաթների քանակ",
    "Network density": "Ցանցի խտություն",
    "Number of connected components": "Կապակցված բաղադրիչների քանակ",
    "Sampled diameter lower bound": "Ցանցի տրամագծի ստորին գնահատական",
    "Total number of edges": "Կողերի ընդհանուր քանակ",
    "Total number of nodes": "Գագաթների ընդհանուր քանակ"
}

comparison = comparison.rename(index=metric_names)


# 7. Translate network names into Armenian

network_names = {
    "OpenFlights": "OpenFlights",
    "CAIDA AS": "CAIDA AS",
    "Human GRN": "Մարդու գենետիկական կարգավորող ցանց"
}

comparison = comparison.rename(columns=network_names)

comparison.index.name = "Ցուցանիշ"


# 8. Display comparison table

print("\n===== ԻՐԱԿԱՆ ՑԱՆՑԵՐԻ ԿԱՌՈՒՑՎԱԾՔԱՅԻՆ ՀԱՄԵՄԱՏՈՒԹՅՈՒՆ =====")
print(comparison.round(4).to_string())


# 9. Check missing values

print("\n===== ԲԱՑԱԿԱՅՈՂ ԱՐԺԵՔՆԵՐ =====")
print(comparison.isnull().sum())


# 10. Save comparison as CSV

comparison.to_csv(
    RESULTS_DIR / "network_comparison.csv",
    encoding="utf-8-sig"
)


# 11. Create comparison table using Matplotlib

fig, ax = plt.subplots(figsize=(16, 7))

ax.axis("off")

table_data = comparison.round(4).reset_index()

table = ax.table(
    cellText=table_data.values,
    colLabels=table_data.columns,
    cellLoc="center",
    loc="center"
)

table.auto_set_font_size(False)
table.set_fontsize(8)
table.scale(1.2, 1.8)

plt.title(
    "Իրական ցանցերի կառուցվածքային համեմատություն",
    fontsize=14,
    pad=20
)

plt.savefig(
    RESULTS_DIR / "network_comparison_table.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nՀամեմատական աղյուսակը հաջողությամբ պահպանվել է։")
