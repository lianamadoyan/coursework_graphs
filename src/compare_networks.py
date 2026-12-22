import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path


# 1. Project directory

BASE_DIR = Path(__file__).resolve().parent.parent

RESULTS_DIR = BASE_DIR / "results"

RESULTS_DIR.mkdir(exist_ok=True)


# 2. Load network metrics

openflights = pd.read_csv(
    RESULTS_DIR / "openflights_metrics.csv",
    encoding="utf-8-sig"
)

caida = pd.read_csv(
    RESULTS_DIR / "as_network_metrics.csv",
    encoding="utf-8-sig"
)

gene = pd.read_csv(
    RESULTS_DIR / "gene_network_metrics.csv",
    encoding="utf-8-sig"
)


# 3. Add network names

openflights["Ցանց"] = "OpenFlights"

caida["Ցանց"] = "CAIDA AS"

gene["Ցանց"] = "Human GRN"


# 4. Combine all metrics

all_metrics = pd.concat(
    [openflights, caida, gene],
    ignore_index=True
)


# 5. Create comparison table

comparison = all_metrics.pivot(
    index="Ցուցանիշ",
    columns="Ցանց",
    values="Արժեք"
)


# Set network order

comparison = comparison[
    ["OpenFlights", "CAIDA AS", "Human GRN"]
]


# 6. Set metric order

metric_order = [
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
]

comparison = comparison.reindex(metric_order)

comparison.index.name = "Ցուցանիշ"

comparison.columns.name = None


# 7. Check missing values

print("\n===== ԲԱՑԱԿԱՅՈՂ ԱՐԺԵՔՆԵՐ =====")

print(comparison.isnull().sum())

if comparison.isnull().values.any():

    raise ValueError(
        "Համեմատական աղյուսակում կան բացակայող արժեքներ։"
    )

else:

    print("\nԲացակայող արժեքներ չեն հայտնաբերվել։")


# 8. Format numerical values

integer_metrics = [
    "Գագաթների ընդհանուր քանակ",
    "Կողերի ընդհանուր քանակ",
    "Կապակցված բաղադրիչների քանակ",
    "Ամենամեծ բաղադրիչի գագաթների քանակ",
    "Ամենամեծ բաղադրիչի կողերի քանակ",
    "Ցանցի տրամագծի ստորին գնահատական"
]


# Create a formatted copy for display

formatted_comparison = comparison.astype(object)


for metric in comparison.index:

    for network in comparison.columns:

        value = comparison.loc[metric, network]

        if metric in integer_metrics:

            formatted_comparison.loc[
                metric, network
            ] = str(int(value))

        else:

            formatted_comparison.loc[
                metric, network
            ] = f"{value:.6f}"


# 9. Display comparison table

print(
    "\n===== ԻՐԱԿԱՆ ՑԱՆՑԵՐԻ "
    "ԿԱՌՈՒՑՎԱԾՔԱՅԻՆ ՀԱՄԵՄԱՏՈՒԹՅՈՒՆ ====="
)

print(formatted_comparison.to_string())


# 10. Save comparison as CSV

# Preserve original numerical precision

comparison.to_csv(
    RESULTS_DIR / "network_comparison.csv",
    encoding="utf-8-sig"
)

print("\nՀամեմատական CSV ֆայլը պահպանվել է։")


# 11. Create comparison table using Matplotlib

fig, ax = plt.subplots(figsize=(16, 8))

ax.axis("off")


# Prepare table data

table_data = formatted_comparison.reset_index()


# Create table

table = ax.table(
    cellText=table_data.values,
    colLabels=table_data.columns,
    cellLoc="center",
    colLoc="center",
    colWidths=[0.49, 0.17, 0.17, 0.17],
    loc="center"
)


# Set font size and row height

table.auto_set_font_size(False)

table.set_fontsize(11)

table.scale(1, 2.3)


# 12. Format table appearance

for (row, col), cell in table.get_celld().items():

    cell.set_edgecolor("#7A8A99")

    cell.set_linewidth(0.7)

    # Header row

    if row == 0:

        cell.set_facecolor("#24476B")

        cell.set_text_props(
            color="white",
            weight="bold"
        )

    # Metric names

    elif col == 0:

        cell.set_facecolor("#DCE6F1")

        cell.set_text_props(
            weight="bold",
            ha="left"
        )

    # Alternating row colors

    elif row % 2 == 0:

        cell.set_facecolor("#EDF3F8")

    else:

        cell.set_facecolor("white")


# Add title

plt.title(
    "Իրական ցանցերի կառուցվածքային համեմատություն",
    fontsize=17,
    fontweight="bold",
    pad=15
)

plt.tight_layout()


# 13. Save comparison table as an image

plt.savefig(
    RESULTS_DIR / "network_comparison_table.png",
    dpi=300,
    bbox_inches="tight",
    facecolor="white"
)


print(
    "\nՀամեմատական աղյուսակը հաջողությամբ պահպանվել է։"
)

print("\nՊահպանված ֆայլերը՝")

print("results/network_comparison.csv")

print("results/network_comparison_table.png")


plt.show()