import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.model import FEATURE_COLS, build_scouting_model, get_similar_players
from src.visuals import STAT_LABELS, plot_pca_clusters, plot_radar_comparison

st.set_page_config(
    page_title="Premier League Scouting System",
    page_icon="⚽",
    layout="wide",
)


@st.cache_resource
def load_model_artifacts():
    return build_scouting_model()


df, sim_matrix, pca = load_model_artifacts()

# --- Header ---
st.title("⚽ Premier League Player Scouting System")
st.caption(
    "2024/25 FBref outfield player dataset (min. 600 minutes) • "
    "Z-score standardization, K-Means tactical clustering & Cosine Similarity."
)

# --- Sidebar Controls ---
st.sidebar.header("Scouting Filters")

player_list = sorted(df["Player"].tolist())
default_idx = player_list.index("Mohamed Salah") if "Mohamed Salah" in player_list else 0
selected_player = st.sidebar.selectbox("Target Player", player_list, index=default_idx)

top_n = st.sidebar.slider("Number of Similar Players", min_value=3, max_value=15, value=5)

positions = sorted(df["Primary_Pos"].dropna().unique().tolist())
pos_filter = st.sidebar.multiselect("Candidate Positions", positions, default=positions)

min_age, max_age = int(df["Age"].min()), int(df["Age"].max())
age_range = st.sidebar.slider(
    "Candidate Age Range",
    min_value=min_age,
    max_value=max_age,
    value=(min_age, max_age),
)

min_90s = st.sidebar.slider(
    "Minimum 90s Played (Candidates)",
    min_value=0.0,
    max_value=30.0,
    value=6.0,
    step=1.0,
)

# Target Player Profile Cards
player_row = df[df["Player"] == selected_player].iloc[0]

c1, c2, c3, c4 = st.columns(4)
c1.metric("Club", player_row["Squad"], border=True)
c2.metric("Position / Age", f"{player_row['Primary_Pos']} • {int(player_row['Age'])} yrs", border=True)
c3.metric("90s Played", f"{player_row['90s']:.1f}", border=True)
c4.metric("Playing Style", player_row["Playing_Style"], border=True)

st.divider()

# Similarity Search
similar_df = get_similar_players(
    player_name=selected_player,
    df=df,
    sim_matrix=sim_matrix,
    top_n=top_n,
    position_filter=pos_filter if pos_filter else None,
    age_range=age_range,
    min_90s=min_90s,
)

st.subheader(f"Top Statistical Matches for {selected_player}")

if similar_df.empty:
    st.warning("No players match your current sidebar filters. Try widening the age or position range.")
    st.stop()

display_df = similar_df.copy()
display_df["Age"] = display_df["Age"].astype(int)
st.dataframe(display_df, hide_index=True, width="stretch")

st.divider()

# Visualizations (Two Columns)
left_col, right_col = st.columns([1.25, 1])

with left_col:
    st.subheader("Tactical Landscape (PCA)")
    pca_fig = plot_pca_clusters(df, selected_player, similar_df, pca)
    st.plotly_chart(pca_fig, width="stretch")

with right_col:
    st.subheader("Head-to-Head Percentile Radar")
    compare_player = st.selectbox(
        "Compare against:",
        similar_df["Player"].tolist(),
        index=0,
    )
    radar_fig = plot_radar_comparison(df, selected_player, compare_player)
    st.pyplot(radar_fig)
    plt.close(radar_fig)

# Expandable Raw Per-90 Breakdown
with st.expander(f"Per-90 Stat Breakdown: {selected_player} vs. {compare_player}"):
    comp_row = df[df["Player"] == compare_player].iloc[0]
    breakdown = pd.DataFrame(
        {
            "Metric (per 90)": [STAT_LABELS[c] for c in FEATURE_COLS],
            selected_player: [round(float(player_row[c]), 2) for c in FEATURE_COLS],
            compare_player: [round(float(comp_row[c]), 2) for c in FEATURE_COLS],
        }
    )
    st.dataframe(breakdown, hide_index=True, width="stretch")
