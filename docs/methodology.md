# Methodology

## 1. Network construction

For each selected real-world system, define what entities represent graph nodes and what relationships represent edges. Document whether the graph is directed or undirected, weighted or unweighted, and whether preprocessing removes self-loops, duplicate edges, or isolates.

## 2. Structural analysis

Depending on the dataset and graph type, calculate:

- number of nodes and edges;
- degree and degree distribution;
- average degree and network density;
- connected components and the largest connected component;
- clustering coefficient;
- shortest-path lengths and diameter (on an appropriate connected component);
- degree, closeness, and betweenness centrality.

State clearly which graph or component each metric describes.

## 3. Comparison with random networks

Compare empirical network properties with suitable random graph baselines, including the Erdős–Rényi model where appropriate. When matching the number of nodes and edges, report the number of random samples and summarize the distribution or mean of the measured metrics. Use fixed random seeds where reproducibility is needed.

## 4. Interpretation

Interpret metrics in the context of the represented real system. Avoid treating a metric as evidence of causation. Note dataset limitations, sampling bias, missing values, and modeling assumptions.

## 5. Reproducibility

Record data sources, preprocessing decisions, package versions, parameters, and random seeds. Keep raw data unchanged and save derived data and outputs in their designated folders.
