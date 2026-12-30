
import streamlit as st
import pandas as pd
import plotly.express as px

from src.data_loader import (
    get_available_seasons,
    get_season_races,
    load_race_data
)

from src.predict import (
    predict_race,
    load_model
)


# ==========================================================
# PAGE CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="ApexPredict | F1 Race Predictor",
    page_icon="🏎️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================================
# CUSTOM CSS
# ==========================================================

st.markdown(
    """
    <style>
    .stApp {
        background-color: #0b0d12;
        color: #f5f5f5;
    }

    .main-title {
        font-size: 42px;
        font-weight: 800;
        color: #ffffff;
        letter-spacing: -1px;
    }

    .subtitle {
        color: #a5a7ad;
        font-size: 16px;
        margin-bottom: 25px;
    }

    .section-title {
        font-size: 23px;
        font-weight: 700;
        margin-top: 25px;
        margin-bottom: 15px;
        color: #ffffff;
    }

    div[data-testid="stMetric"] {
        background: #171a22;
        padding: 18px;
        border-radius: 12px;
        border: 1px solid #292d38;
    }

    div[data-testid="stDataFrame"] {
        border: 1px solid #292d38;
        border-radius: 10px;
    }

    .info-text {
        color: #a5a7ad;
        font-size: 13px;
    }
    </style>
    """,
    unsafe_allow_html=True
)


# ==========================================================
# HEADER
# ==========================================================

st.markdown(
    '<div class="main-title">🏎️ ApexPredict</div>',
    unsafe_allow_html=True
)

st.markdown(
    """
    <div class="subtitle">
        AI-Powered Formula 1 Race Outcome Prediction System
        <br>
        Predict. Analyse. Compete.
    </div>
    """,
    unsafe_allow_html=True
)

st.divider()


# ==========================================================
# LOAD MODEL
# ==========================================================

@st.cache_resource
def get_model_info():
    return load_model()


try:
    model, metadata = get_model_info()
    model_name = metadata["selected_model"]

except Exception as error:
    st.error(f"Unable to load trained model: {error}")
    st.stop()


# ==========================================================
# SIDEBAR
# ==========================================================

st.sidebar.title("🏁 Race Configuration")

st.sidebar.markdown(
    "Select a historical Formula 1 race."
)

try:
    available_seasons = get_available_seasons()

except Exception as error:
    st.error(f"Unable to load seasons: {error}")
    st.stop()


if not available_seasons:
    st.warning("No historical seasons available.")
    st.stop()


selected_year = st.sidebar.selectbox(
    "Select Season",
    available_seasons,
    index=len(available_seasons) - 1
)


# Load races for selected season.
try:
    season_races = get_season_races(selected_year)

except Exception as error:
    st.error(f"Unable to load races: {error}")
    st.stop()


if season_races.empty:
    st.warning("No races found for this season.")
    st.stop()


# Create readable race labels.
race_options = {}

for _, race in season_races.iterrows():

    race_id = int(race["raceId"])

    if "grand_prix" in season_races.columns:
        grand_prix = race["grand_prix"]
    else:
        grand_prix = f"Race {int(race['round'])}"

    if pd.isna(grand_prix):
        grand_prix = f"Race {int(race['round'])}"

    label = (
        f"Round {int(race['round'])} - {grand_prix}"
    )

    race_options[label] = race_id


selected_race_label = st.sidebar.selectbox(
    "Select Grand Prix",
    list(race_options.keys())
)

selected_race_id = race_options[selected_race_label]


st.sidebar.divider()

st.sidebar.caption(
    f"Model: {model_name}"
)

st.sidebar.caption(
    "Prediction mode: Historical simulation"
)

generate_button = st.sidebar.button(
    "🏁 Generate Predictions",
    use_container_width=True,
    type="primary"
)


# ==========================================================
# LOAD SELECTED RACE
# ==========================================================

try:

    race_data, race_metadata = load_race_data(
        selected_race_id
    )

except Exception as error:

    st.error(
        f"Unable to load selected race: {error}"
    )

    st.stop()


# ==========================================================
# RACE OVERVIEW
# ==========================================================

st.markdown(
    '<div class="section-title">Race Overview</div>',
    unsafe_allow_html=True
)

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Season",
    race_metadata["year"]
)

col2.metric(
    "Race Round",
    race_metadata["round"]
)

col3.metric(
    "Circuit ID",
    race_metadata["circuitId"]
)

col4.metric(
    "Drivers",
    race_metadata["number_of_drivers"]
)


if race_metadata.get("date"):
    st.caption(
        f"Race date: {race_metadata['date']}"
    )


st.info(
    "This dashboard simulates predictions for a historical race "
    "using the pre-race features stored in the project dataset."
)


# ==========================================================
# PARTICIPANT LIST
# ==========================================================

with st.expander("View Race Participants"):

    participant_columns = [
        "driverId",
        "driver_name",
        "constructor_name",
        "grid_position"
    ]

    available_columns = [
        col for col in participant_columns
        if col in race_data.columns
    ]

    st.dataframe(
        race_data[available_columns],
        use_container_width=True,
        hide_index=True
    )


# ==========================================================
# GENERATE PREDICTIONS
# ==========================================================

if generate_button:

    try:

        with st.spinner(
            "ApexPredict is analysing driver and constructor performance..."
        ):

            predictions = predict_race(race_data)

        st.session_state["predictions"] = predictions
        st.session_state["prediction_race_id"] = selected_race_id

        st.success(
            "Race predictions generated successfully!"
        )

    except Exception as error:

        st.error(
            f"Prediction failed: {error}"
        )


# ==========================================================
# DISPLAY PREDICTIONS
# ==========================================================

if (
    "predictions" in st.session_state
    and st.session_state.get("prediction_race_id") == selected_race_id
):

    predictions = st.session_state["predictions"]

    st.divider()

    st.markdown(
        '<div class="section-title">🏆 Predicted Race Leaderboard</div>',
        unsafe_allow_html=True
    )

    # Add readable finishing-position labels.
    leaderboard = predictions.copy()

    leaderboard = leaderboard.rename(
        columns={
            "predicted_position": "Predicted Position",
            "driver_name": "Driver",
            "constructor_name": "Constructor",
            "grid_position": "Grid Position",
            "predicted_position_score": "Model Score"
        }
    )

    display_columns = [
        "Predicted Position",
        "Driver",
        "Constructor",
        "Grid Position",
        "Model Score"
    ]

    display_columns = [
        col for col in display_columns
        if col in leaderboard.columns
    ]

    leaderboard_display = leaderboard[display_columns].copy()

    if "Model Score" in leaderboard_display.columns:
        leaderboard_display["Model Score"] = (
            leaderboard_display["Model Score"].round(2)
        )

    # Top three drivers.
    top_three = leaderboard_display.head(3)

    col1, col2, col3 = st.columns(3)

    if len(top_three) >= 1:
        col1.metric(
            "🥇 Predicted Winner",
            str(top_three.iloc[0]["Driver"])
        )

    if len(top_three) >= 2:
        col2.metric(
            "🥈 Predicted P2",
            str(top_three.iloc[1]["Driver"])
        )

    if len(top_three) >= 3:
        col3.metric(
            "🥉 Predicted P3",
            str(top_three.iloc[2]["Driver"])
        )


    # Full leaderboard.
    st.dataframe(
        leaderboard_display,
        use_container_width=True,
        hide_index=True
    )


    # ======================================================
    # VISUALIZATION
    # ======================================================

    st.markdown(
        '<div class="section-title">Prediction Analysis</div>',
        unsafe_allow_html=True
    )

    chart_data = predictions.copy()

    chart_data = chart_data.sort_values(
        "predicted_position"
    )

    if "driver_name" in chart_data.columns:

        fig = px.bar(
            chart_data,
            x="driver_name",
            y="predicted_position_score",
            color="predicted_position",
            color_continuous_scale="Turbo",
            title="Predicted Finishing-Position Scores",
            labels={
                "driver_name": "Driver",
                "predicted_position_score": "Predicted Position Score",
                "predicted_position": "Predicted Position"
            }
        )

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#0b0d12",
            plot_bgcolor="#171a22",
            font_color="white",
            xaxis_tickangle=-45
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )


    # ======================================================
    # DOWNLOAD PREDICTIONS
    # ======================================================

    st.markdown(
        '<div class="section-title">Export Predictions</div>',
        unsafe_allow_html=True
    )

    csv_data = predictions.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="⬇️ Download Race Predictions CSV",
        data=csv_data,
        file_name=(
            f"apexpredict_{selected_year}_"
            f"race_{selected_race_id}.csv"
        ),
        mime="text/csv"
    )


# ==========================================================
# FOOTER
# ==========================================================

st.divider()

st.markdown(
    """
    <div style="text-align:center; color:#777; padding:15px;">
        <b>ApexPredict</b> | AI-Powered F1 Race Prediction System
        <br>
        Built with Python, Scikit-learn, XGBoost and Streamlit
        <br>
        <span style="font-size:12px;">
            Historical race simulations — predictions are estimates,
            not official race results.
        </span>
    </div>
    """,
    unsafe_allow_html=True
)
