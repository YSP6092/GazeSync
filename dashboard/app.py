import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import numpy as np
import config

# ─── Page Config ──────────────────────────────────────────────────
st.set_page_config(
    page_title="GazeSync Dashboard",
    page_icon="👁",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── Custom CSS ───────────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #0e1117; }
    .metric-card {
        background: #1a1d2e;
        border-radius: 12px;
        padding: 1rem 1.2rem;
        border: 1px solid #2d3047;
        margin-bottom: 0.5rem;
    }
    .metric-label {
        font-size: 12px;
        color: #888;
        margin-bottom: 4px;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .metric-value {
        font-size: 28px;
        font-weight: 600;
        color: #fff;
    }
    .metric-sub {
        font-size: 12px;
        color: #666;
        margin-top: 2px;
    }
    .load-low      { color: #00c864; }
    .load-medium   { color: #ffd700; }
    .load-high     { color: #ff6400; }
    .load-overload { color: #ff2020; }
    div[data-testid="stMetricValue"] { font-size: 2rem; }
</style>
""", unsafe_allow_html=True)

# ─── Color Maps ───────────────────────────────────────────────────
LOAD_COLORS_HEX = {
    "Low":      "#00c864",
    "Medium":   "#ffd700",
    "High":     "#ff6400",
    "Overload": "#ff2020"
}

LOAD_ORDER = ["Low", "Medium", "High", "Overload"]

# ─── Data Loading ─────────────────────────────────────────────────
@st.cache_data
def load_session(path):
    """Load and preprocess session CSV."""
    df = pd.read_csv(path)
    df["load_label"] = pd.Categorical(
        df["load_label"],
        categories=LOAD_ORDER,
        ordered=True
    )
    df["load_color"] = df["load_label"].map(LOAD_COLORS_HEX)
    return df

def get_available_sessions():
    """List all session CSV files in outputs folder."""
    output_dir = config.OUTPUT_DIR
    if not os.path.exists(output_dir):
        return []
    files = [
        f for f in os.listdir(output_dir)
        if f.endswith(".csv")
    ]
    return sorted(files, reverse=True)

# ─── Sidebar ──────────────────────────────────────────────────────
def render_sidebar():
    st.sidebar.image(
        "https://img.icons8.com/fluency/96/eye.png",
        width=60
    )
    st.sidebar.title("GazeSync")
    st.sidebar.caption("Cognitive Load Analytics")
    st.sidebar.divider()

    sessions = get_available_sessions()

    if not sessions:
        st.sidebar.warning("No session files found in outputs/")
        st.sidebar.info(
            "Run main.py and press S or Q to save a session first."
        )
        return None

    selected = st.sidebar.selectbox(
        "Select session",
        sessions,
        index=0
    )

    st.sidebar.divider()
    st.sidebar.subheader("Display options")

    smooth = st.sidebar.slider(
        "Smoothing window",
        min_value=1,
        max_value=30,
        value=5,
        help="Rolling average window for signal smoothing"
    )

    show_raw = st.sidebar.checkbox(
        "Show raw signals",
        value=False
    )

    st.sidebar.divider()
    st.sidebar.caption("Built with MediaPipe + PyTorch + Streamlit")

    return {
        "path":     os.path.join(config.OUTPUT_DIR, selected),
        "smooth":   smooth,
        "show_raw": show_raw,
        "name":     selected
    }

# ─── KPI Cards ────────────────────────────────────────────────────
def render_kpi_row(df):
    """Render top row of key metric cards."""
    duration   = df["timestamp"].max()
    avg_blinks = df["blink_rate"].mean()
    avg_saccade= df["saccade_vel"].mean()
    dom_load   = df["load_label"].mode()[0]
    total_blinks = df["total_blinks"].max()
    avg_perclos  = df["perclos"].mean()

    dist = df["load_label"].value_counts(normalize=True) * 100

    col1, col2, col3, col4, col5, col6 = st.columns(6)

    with col1:
        st.metric("Duration", f"{duration:.1f}s")
    with col2:
        st.metric("Total blinks", int(total_blinks))
    with col3:
        st.metric("Avg blink rate", f"{avg_blinks:.1f}/min")
    with col4:
        st.metric("Avg saccade vel", f"{avg_saccade:.1f}px/s")
    with col5:
        st.metric("PERCLOS", f"{avg_perclos:.3f}")
    with col6:
        color_class = f"load-{dom_load.lower()}"
        st.metric(
            "Dominant load",
            dom_load,
            delta=f"{dist.get(dom_load, 0):.1f}% of session"
        )

# ─── Load Timeline ────────────────────────────────────────────────
def render_load_timeline(df, smooth):
    """Render the main cognitive load timeline chart."""
    st.subheader("Cognitive load timeline")

    # Rolling mode for smoother label timeline
    df["load_smooth"] = (
        df["load_class"]
        .rolling(window=smooth, center=True)
        .mean()
        .fillna(df["load_class"])
    )

    fig = go.Figure()

    # Colored background bands per load level
    thresholds = [
        (0.0, 0.5, "Low",      "rgba(0, 200, 100, 0.08)"),
        (0.5, 1.5, "Medium",   "rgba(255, 215, 0, 0.08)"),
        (1.5, 2.5, "High",     "rgba(255, 100, 0, 0.08)"),
        (2.5, 3.5, "Overload", "rgba(255, 32, 32, 0.08)"),
    ]
    for y0, y1, label, color in thresholds:
        fig.add_hrect(
            y0=y0, y1=y1,
            fillcolor=color,
            line_width=0,
            annotation_text=label,
            annotation_position="left",
            annotation_font_color=LOAD_COLORS_HEX[label],
            annotation_font_size=11
        )

    # Main load line
    fig.add_trace(go.Scatter(
        x=df["timestamp"],
        y=df["load_smooth"],
        mode="lines",
        name="Cognitive load",
        line=dict(width=2.5, color="#00aaff"),
        fill="tozeroy",
        fillcolor="rgba(0,170,255,0.08)"
    ))

    # Blink markers
    blink_frames = df[df["total_blinks"].diff() > 0]
    fig.add_trace(go.Scatter(
        x=blink_frames["timestamp"],
        y=blink_frames["load_smooth"],
        mode="markers",
        name="Blink detected",
        marker=dict(
            symbol="triangle-up",
            size=8,
            color="#00ffcc",
            opacity=0.7
        )
    ))

    fig.update_layout(
        height=320,
        paper_bgcolor="#0e1117",
        plot_bgcolor="#0e1117",
        font_color="#ccc",
        margin=dict(l=60, r=20, t=20, b=40),
        xaxis=dict(
            title="Time (seconds)",
            gridcolor="#1e2130",
            color="#888"
        ),
        yaxis=dict(
            title="Load level",
            tickvals=[0, 1, 2, 3],
            ticktext=["Low", "Medium", "High", "Overload"],
            gridcolor="#1e2130",
            color="#888",
            range=[-0.2, 3.7]
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            bgcolor="rgba(0,0,0,0)"
        )
    )

    st.plotly_chart(fig, use_container_width=True)

# ─── Signal Charts ────────────────────────────────────────────────
def render_signal_charts(df, smooth, show_raw):
    """Render the 3 signal charts: pupil, blink, saccade."""
    st.subheader("Raw signal breakdown")

    fig = make_subplots(
        rows=3, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        subplot_titles=(
            "Pupil dilation (relative change)",
            "Eye aspect ratio (EAR) + blink rate",
            "Saccade velocity + PERCLOS"
        )
    )

    # ── Pupil signals ─────────────────────────────────────────────
    for col, name, color in [
        ("pupil_left",  "Left pupil",  "#7b68ee"),
        ("pupil_right", "Right pupil", "#00c8ff")
    ]:
        smoothed = df[col].rolling(smooth).mean()
        if show_raw:
            fig.add_trace(go.Scatter(
                x=df["timestamp"], y=df[col],
                mode="lines", name=f"{name} raw",
                line=dict(width=0.8, color=color, dash="dot"),
                opacity=0.3, showlegend=False
            ), row=1, col=1)
        fig.add_trace(go.Scatter(
            x=df["timestamp"], y=smoothed,
            mode="lines", name=name,
            line=dict(width=1.8, color=color)
        ), row=1, col=1)

    # Zero reference line
    fig.add_hline(y=0, line_dash="dash",
        line_color="#444", row=1, col=1)

    # ── EAR signals ───────────────────────────────────────────────
    ear_smooth = df["ear_left"].rolling(smooth).mean()
    fig.add_trace(go.Scatter(
        x=df["timestamp"], y=ear_smooth,
        mode="lines", name="EAR",
        line=dict(width=1.8, color="#ffd700")
    ), row=2, col=1)

    # EAR threshold reference
    fig.add_hline(y=config.EAR_THRESHOLD,
        line_dash="dash", line_color="#ff4040",
        annotation_text="Blink threshold",
        annotation_font_color="#ff4040",
        row=2, col=1)

    # Blink rate secondary axis
    blink_smooth = df["blink_rate"].rolling(smooth).mean()
    fig.add_trace(go.Scatter(
        x=df["timestamp"], y=blink_smooth / 40.0,
        mode="lines", name="Blink rate (norm)",
        line=dict(width=1.5, color="#ff9900", dash="dot")
    ), row=2, col=1)

    # ── Saccade + PERCLOS ─────────────────────────────────────────
    saccade_smooth = df["saccade_vel"].rolling(smooth).mean()
    fig.add_trace(go.Scatter(
        x=df["timestamp"], y=saccade_smooth / 300.0,
        mode="lines", name="Saccade vel (norm)",
        line=dict(width=1.8, color="#00e676")
    ), row=3, col=1)

    perclos_smooth = df["perclos"].rolling(smooth).mean()
    fig.add_trace(go.Scatter(
        x=df["timestamp"], y=perclos_smooth,
        mode="lines", name="PERCLOS",
        line=dict(width=1.8, color="#ff5252")
    ), row=3, col=1)

    fig.add_hline(y=0.08, line_dash="dash",
        line_color="#ff5252",
        annotation_text="Drowsy threshold",
        annotation_font_color="#ff5252",
        row=3, col=1)

    # ── Layout ────────────────────────────────────────────────────
    fig.update_layout(
        height=600,
        paper_bgcolor="#0e1117",
        plot_bgcolor="#0e1117",
        font_color="#ccc",
        margin=dict(l=60, r=20, t=40, b=40),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            bgcolor="rgba(0,0,0,0)",
            font_size=11
        )
    )
    fig.update_xaxes(
        gridcolor="#1e2130", color="#888",
        title_text="Time (seconds)", row=3, col=1
    )
    fig.update_yaxes(gridcolor="#1e2130", color="#888")

    st.plotly_chart(fig, use_container_width=True)

# ─── Load Distribution ────────────────────────────────────────────
def render_distribution(df):
    """Render load distribution pie and bar charts."""
    st.subheader("Load distribution")

    col1, col2 = st.columns(2)

    dist = df["load_label"].value_counts().reindex(LOAD_ORDER).fillna(0)

    with col1:
        fig_pie = go.Figure(go.Pie(
            labels=dist.index.tolist(),
            values=dist.values.tolist(),
            marker_colors=[LOAD_COLORS_HEX[l] for l in dist.index],
            hole=0.45,
            textinfo="label+percent",
            textfont_size=13
        ))
        fig_pie.update_layout(
            height=300,
            paper_bgcolor="#0e1117",
            font_color="#ccc",
            margin=dict(l=20, r=20, t=20, b=20),
            showlegend=False
        )
        st.plotly_chart(fig_pie, use_container_width=True)

    with col2:
        fig_bar = go.Figure(go.Bar(
            x=dist.index.tolist(),
            y=dist.values.tolist(),
            marker_color=[LOAD_COLORS_HEX[l] for l in dist.index],
            text=[f"{v/dist.sum()*100:.1f}%" for v in dist.values],
            textposition="auto"
        ))
        fig_bar.update_layout(
            height=300,
            paper_bgcolor="#0e1117",
            plot_bgcolor="#0e1117",
            font_color="#ccc",
            margin=dict(l=20, r=20, t=20, b=40),
            xaxis=dict(gridcolor="#1e2130", color="#888"),
            yaxis=dict(
                gridcolor="#1e2130",
                color="#888",
                title="Frames"
            )
        )
        st.plotly_chart(fig_bar, use_container_width=True)

# ─── Correlation Heatmap ──────────────────────────────────────────
def render_correlation(df):
    """Render feature correlation heatmap."""
    st.subheader("Feature correlations")

    cols = [
        "pupil_left", "pupil_right", "ear_left",
        "ear_right", "blink_rate", "saccade_vel",
        "perclos", "load_class"
    ]
    labels = [
        "Pupil L", "Pupil R", "EAR L",
        "EAR R", "Blink rate", "Saccade vel",
        "PERCLOS", "Load class"
    ]

    corr = df[cols].corr()

    fig = go.Figure(go.Heatmap(
        z=corr.values,
        x=labels,
        y=labels,
        colorscale="RdBu",
        zmid=0,
        text=np.round(corr.values, 2),
        texttemplate="%{text}",
        textfont=dict(size=11),
        colorbar=dict(
            tickfont=dict(color="#ccc"),
            title=dict(text="r", font=dict(color="#ccc"))
        )
    ))

    fig.update_layout(
        height=400,
        paper_bgcolor="#0e1117",
        plot_bgcolor="#0e1117",
        font_color="#ccc",
        margin=dict(l=80, r=20, t=20, b=80),
        xaxis=dict(color="#aaa"),
        yaxis=dict(color="#aaa")
    )

    st.plotly_chart(fig, use_container_width=True)

# ─── Raw Data Table ───────────────────────────────────────────────
def render_data_table(df):
    """Render scrollable raw data table."""
    with st.expander("Raw session data", expanded=False):
        display_cols = [
            "timestamp", "frame", "load_label",
            "pupil_left", "pupil_right",
            "ear_left", "blink_rate",
            "saccade_vel", "perclos",
            "total_blinks"
        ]
        st.dataframe(
            df[display_cols].round(4),
            use_container_width=True,
            height=300
        )

        csv = df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download full CSV",
            data=csv,
            file_name="gazesync_session.csv",
            mime="text/csv"
        )

# ─── Main App ─────────────────────────────────────────────────────
def main():
    options = render_sidebar()

    if options is None:
        st.title("GazeSync Dashboard")
        st.info(
            "No session data found. Run `python main.py` first, "
            "then press **S** or **Q** to save your session."
        )
        return

    # Load data
    try:
        df = load_session(options["path"])
    except Exception as e:
        st.error(f"Failed to load session: {e}")
        return

    # Header
    st.title("GazeSync — Cognitive Load Analytics")
    st.caption(f"Session: {options['name']}  |  "
               f"{len(df)} frames  |  "
               f"{df['timestamp'].max():.1f}s duration")

    st.divider()

    # Render all sections
    render_kpi_row(df)
    st.divider()

    render_load_timeline(df, options["smooth"])
    st.divider()

    render_signal_charts(df, options["smooth"], options["show_raw"])
    st.divider()

    render_distribution(df)
    st.divider()

    render_correlation(df)
    st.divider()

    render_data_table(df)

    # Auto-refresh toggle
    st.sidebar.divider()
    if st.sidebar.button("Refresh data"):
        st.cache_data.clear()
        st.rerun()


if __name__ == "__main__":
    main()