# Premier League Player Scouting System (2024/25)

An interactive machine learning web application that classifies Premier League outfield players into tactical archetypes and identifies statistically similar player replacements using per-90 performance data.

**Live Demo:** [View Deployed App](https://YOUR-APP-NAME.streamlit.app) <!-- Update after deploying -->

<!-- ![Dashboard Preview](assets/dashboard.png) -->

---

## Key Features
* **Similarity Search Engine:** Ranks the closest statistical matches for any of the 341 Premier League outfield players (600+ minutes) using **Cosine Similarity**.
* **Scouting Filters:** Filter replacement candidates by **Position**, **Age Range** (e.g., U-23 targets), and **Minimum 90s Played**.
* **Tactical Archetype Clustering:** Groups players into 5 playing styles using **K-Means Clustering** validated via Elbow & Silhouette analysis.
* **Interactive Visualizations:** Explore the full league in a 2D **PCA Tactical Landscape** (`Plotly`) and compare any two players head-to-head on a **0–100 Premier League Percentile Radar Chart** (`Matplotlib`).

---

## Methodology & Technical Decisions

1. **Data Engineering (`src/preprocess.py`)**
   * Filtered out goalkeepers and sub-600-minute cameos to prevent extreme per-90 rate distortion.
   * Aggregated counting stats across clubs for mid-season transfers before recomputing per-90 rates.
   * Removed redundant composite metrics (e.g., `G+A`, `npxG+xAG`) to avoid double-weighting features in distance calculations.

2. **Feature Scaling & Modeling (`src/model.py`)**
   * **Z-Score Standardization (`StandardScaler`):** Normalized all 8 per-90 features (`G-PK`, `Ast`, `npxG`, `xAG`, `PrgC`, `PrgP`, `PrgR`, `CrdY`) so high-volume metrics like Progressive Receptions do not overpower lower-volume metrics like `xAG`.
   * **K-Means Clustering ($k = 5$):** Identified 5 distinct tactical roles (*Center-Backs & Holding Midfielders*, *Attacking Full-Backs & Wing-Backs*, *Creative Wingers & Forwards*, *Classic Strikers & Poachers*, and *Playmakers & Progressive Passers*).
   * **Cosine Similarity:** Measures the *directional profile* (proportion of stats) rather than raw magnitude alone, surfacing stylistically comparable players across different teams.
   * **PCA Projection:** Compresses the 8-dimensional feature space into 2 principal components capturing **66.4%** of total variance (`PC1`: 46.6%, `PC2`: 19.8%).

---