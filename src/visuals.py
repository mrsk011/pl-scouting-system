import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
from sklearn.decomposition import PCA

from src.model import FEATURE_COLS

STAT_LABELS = {
    "G-PK_per90": "Non-Pen Goals",
    "Ast_per90": "Assists",
    "npxG_per90": "npxG",
    "xAG_per90": "xAG",
    "PrgC_per90": "Prog. Carries",
    "PrgP_per90": "Prog. Passes",
    "PrgR_per90": "Prog. Rec",
    "CrdY_per90": "Yellow Cards",
}


def plot_pca_clusters(
    df: pd.DataFrame,
    selected_player: str,
    similar_df: pd.DataFrame,
    pca: PCA,
) -> go.Figure:
    # Interactive 2D PCA scatter plot highlighting the searched player and top matches.
    var_pc1 = round(float(pca.explained_variance_ratio_[0]) * 100, 1)
    var_pc2 = round(float(pca.explained_variance_ratio_[1]) * 100, 1)

    fig = px.scatter(
        df,
        x="PC1",
        y="PC2",
        color="Playing_Style",
        hover_name="Player",
        hover_data={
            "Squad": True,
            "Primary_Pos": True,
            "Age": True,
            "90s": True,
            "PC1": False,
            "PC2": False,
        },
        opacity=0.65,
        title="Premier League Tactical Landscape (PCA Projection)",
        labels={
            "PC1": f"PC1 ({var_pc1}% variance)",
            "PC2": f"PC2 ({var_pc2}% variance)",
            "Playing_Style": "Playing Style",
        },
    )

    # Highlight Top Similar Matches
    match_names = similar_df["Player"].tolist()
    match_rows = df[df["Player"].isin(match_names)]
    fig.add_trace(
        go.Scatter(
            x=match_rows["PC1"],
            y=match_rows["PC2"],
            mode="markers+text",
            text=match_rows["Player"],
            textposition="top center",
            textfont=dict(size=10),
            marker=dict(
                size=12,
                color="rgba(0,0,0,0)",
                line=dict(width=2.5, color="#FFFFFF"),
            ),
            name="Top Matches",
            hoverinfo="skip",
        )
    )

    # Highlight Searched Player with a Gold Star
    target_row = df[df["Player"] == selected_player]
    fig.add_trace(
        go.Scatter(
            x=target_row["PC1"],
            y=target_row["PC2"],
            mode="markers+text",
            text=target_row["Player"],
            textposition="bottom center",
            textfont=dict(size=12, color="#FFD700"),
            marker=dict(
                size=18,
                symbol="star",
                color="#FFD700",
                line=dict(width=1.5, color="#000000"),
            ),
            name=f"Selected: {selected_player}",
            hoverinfo="skip",
        )
    )

    fig.update_layout(
        height=520,
        legend=dict(orientation="h", yanchor="bottom", y=-0.3, xanchor="center", x=0.5),
        margin=dict(l=20, r=20, t=50, b=20),
    )
    return fig


def plot_radar_comparison(
    df: pd.DataFrame,
    player_a: str,
    player_b: str,
) -> plt.Figure:
    # Matplotlib radar chart comparing two players' percentiles (0-100).
    pct_cols = [f"{c}_pct" for c in FEATURE_COLS]
    labels = [STAT_LABELS[c] for c in FEATURE_COLS]

    row_a = df[df["Player"] == player_a].iloc[0]
    row_b = df[df["Player"] == player_b].iloc[0]

    vals_a = [float(row_a[c]) for c in pct_cols]
    vals_b = [float(row_b[c]) for c in pct_cols]

    # Close the radar polygon
    num_vars = len(labels)
    angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()
    angles += angles[:1]
    vals_a += vals_a[:1]
    vals_b += vals_b[:1]

    fig, ax = plt.subplots(figsize=(6, 6), subplot_kw=dict(polar=True))
    fig.patch.set_facecolor("#0E1117")
    ax.set_facecolor("#0E1117")

    # Plot Player A (Searched Player)
    ax.plot(angles, vals_a, color="#FFD700", linewidth=2.2, label=f"{player_a} ({row_a['Squad']})")
    ax.fill(angles, vals_a, color="#FFD700", alpha=0.22)

    # Plot Player B (Comparison Match)
    ax.plot(angles, vals_b, color="#00D4FF", linewidth=2.2, label=f"{player_b} ({row_b['Squad']})")
    ax.fill(angles, vals_b, color="#00D4FF", alpha=0.22)

    # Styling & grid
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, color="#FAFAFA", fontsize=9.5, fontweight="bold")
    ax.set_ylim(0, 100)
    ax.set_yticks([25, 50, 75, 100])
    ax.set_yticklabels(["25", "50", "75", "100"], color="#A0A0A0", fontsize=8)
    ax.grid(color="#3A3F4B", linestyle="--", linewidth=0.7)
    ax.spines["polar"].set_color("#3A3F4B")

    ax.set_title(
        "Per-90 Percentile Comparison (PL Outfield Players)",
        color="#FAFAFA",
        fontsize=12,
        fontweight="bold",
        pad=22,
    )
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.08),
        ncol=1,
        frameon=False,
        labelcolor="#FAFAFA",
        fontsize=9.5,
    )

    plt.tight_layout()
    return fig


if __name__ == "__main__":
    from src.model import build_scouting_model, get_similar_players

    model_df, sim_matrix, pca = build_scouting_model()
    matches = get_similar_players("Mohamed Salah", model_df, sim_matrix, top_n=5)

    pca_fig = plot_pca_clusters(model_df, "Mohamed Salah", matches, pca)
    radar_fig = plot_radar_comparison(model_df, "Mohamed Salah", matches.iloc[0]["Player"])
    print("Charts generated successfully! Top match plotted:", matches.iloc[0]["Player"])
    plt.close(radar_fig)
