#!/usr/bin/env python3
"""Enterprise BMS Operations Dashboard (Streamlit + Plotly)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from bms_engine import FEATURE_COLS, BMSEngine

ROOT = Path(__file__).resolve().parent
MATR_FEATURES_DIR = ROOT / "data" / "processed_data" / "features"
HUST_FEATURES_DIR = ROOT / "data" / "processed_data" / "hust_features"
MODEL_DIR = ROOT / "models"

# Industrial theme tokens
BG = "#1E1E1E"
PANEL = "#252526"
BORDER = "#3E3E42"
TEXT = "#F3F3F3"
MUTED = "#A0A0A0"
GREEN = "#2ECC71"
YELLOW = "#F1C40F"
RED = "#E74C3C"
BLUE = "#3B82F6"
ACCENT = "#4FC3F7"


st.set_page_config(
    layout="wide",
    page_title="Enterprise BMS Health & Prognostics",
    initial_sidebar_state="expanded",
)


def inject_css() -> None:
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-color: {BG};
            color: {TEXT};
        }}
        section[data-testid="stSidebar"] {{
            background-color: #171717;
            border-right: 1px solid {BORDER};
        }}
        div[data-testid="stMetric"] {{
            background-color: {PANEL};
            border: 1px solid {BORDER};
            padding: 12px 14px;
            border-radius: 4px;
        }}
        div[data-testid="stMetric"] label {{
            color: {MUTED} !important;
        }}
        .cell-card {{
            border: 1px solid {BORDER};
            border-left-width: 5px;
            border-radius: 4px;
            padding: 10px 12px;
            margin-bottom: 8px;
            background: {PANEL};
            min-height: 92px;
            font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
        }}
        .cell-id {{
            font-size: 0.78rem;
            color: {MUTED};
            letter-spacing: 0.02em;
        }}
        .cell-soh {{
            font-size: 1.25rem;
            font-weight: 650;
            color: {TEXT};
            margin-top: 4px;
        }}
        .cell-rul {{
            font-size: 0.85rem;
            color: {MUTED};
        }}
        .status-badge {{
            display: inline-block;
            padding: 6px 12px;
            border-radius: 3px;
            font-weight: 700;
            letter-spacing: 0.04em;
            font-size: 0.85rem;
        }}
        .rec-box {{
            background: {PANEL};
            border: 1px solid {BORDER};
            border-left: 4px solid {ACCENT};
            padding: 14px 16px;
            color: {TEXT};
            font-size: 0.95rem;
            line-height: 1.45;
        }}
        h1, h2, h3, h4 {{
            color: {TEXT} !important;
            letter-spacing: 0.01em;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner="Loading BMS models…")
def get_engine() -> BMSEngine:
    return BMSEngine(model_dir=MODEL_DIR)


@st.cache_data(show_spinner="Indexing cell feature libraries…")
def list_available_cells() -> dict[str, Path]:
    cells: dict[str, Path] = {}
    for directory in (MATR_FEATURES_DIR, HUST_FEATURES_DIR):
        if not directory.exists():
            continue
        for path in sorted(directory.glob("*.parquet")):
            cells[path.stem] = path
    return cells


@st.cache_data(show_spinner=False)
def load_cell_table(cell_id: str) -> pd.DataFrame:
    path = list_available_cells()[cell_id]
    df = pd.read_parquet(path).sort_values("cycle_number").reset_index(drop=True)
    df["cell_id"] = cell_id
    return df


def status_colors(status: str) -> tuple[str, str]:
    s = (status or "").lower()
    if "defect" in s or s == "eol" or "maintenance" in s:
        return RED, "#3A1515"
    if "warning" in s or "balancing" in s:
        return YELLOW, "#3A3210"
    return GREEN, "#14301F"


def pack_status_badge(status: str) -> str:
    s = (status or "Safe").upper()
    if "MAINTENANCE" in s or "DEFECT" in s:
        label, color, bg = "MAINTENANCE REQUIRED / DEFECT DETECTED", RED, "#3A1515"
    elif "BALANCING" in s:
        label, color, bg = "BALANCING REQUIRED", YELLOW, "#3A3210"
    else:
        label, color, bg = "SAFE", GREEN, "#14301F"
    return (
        f'<span class="status-badge" style="color:{color};background:{bg};'
        f'border:1px solid {color};">{label}</span>'
    )


def shap_recommendation(diagnostics: list[dict]) -> str:
    if not diagnostics:
        return (
            "Insufficient SHAP attribution for the weakest cell. "
            "Continue monitoring pack imbalance and thermal margins."
        )
    top = max(diagnostics, key=lambda d: abs(float(d.get("abs_shap", d.get("shap_value", 0)))))
    feature = str(top.get("feature", ""))
    mapping = {
        "R_internal": (
            "High internal-resistance attribution detected. "
            "Schedule physical inspection of cell tab welds and busbar torque; "
            "restrict peak discharge until contact resistance is verified."
        ),
        "dT_dt": (
            "Thermal-slope contribution is elevated. "
            "Cap fast-charging C-rate to 0.5C and verify coolant flow / inlet temperature."
        ),
        "EFC_k": (
            "Aging odometer (EFC) dominates the prediction. "
            "Behavior is consistent with normal calendar/cycle wear — "
            "log lifecycle and plan replacement near EOL."
        ),
        "Early_Capacity": (
            "Early-life capacity signature is influential. "
            "Cross-check formation quality and first-100-cycle retention vs fleet baseline."
        ),
        "Capacity_Delta": (
            "Capacity-delta trend is a primary driver. "
            "Increase SOH sampling frequency and prepare module rebalancing or retirement."
        ),
        "CC_CV_Ratio": (
            "CC/CV charge-time ratio indicates rising polarization. "
            "Limit aggressive DC fast-charge sessions and monitor CV dwell growth."
        ),
        "Abuse_Flag": (
            "Operational abuse signal is contributing. "
            "Enforce thermal/C-rate policy for this pack and flag the vehicle for duty-cycle review."
        ),
        "Variance": (
            "Differential-capacity variance is elevated (loss of active material signature). "
            "Schedule module balancing and inspect for localized degradation."
        ),
        "Minimum": (
            "ΔQ(V) minimum moment is influential. "
            "Check for localized phase-transition shift; verify voltage sensor calibration."
        ),
        "Skewness": (
            "ΔQ(V) skewness attribution is high. "
            "Inspect asymmetric electrode utilization; consider cell-level impedance sweep."
        ),
        "Kurtosis": (
            "ΔQ(V) kurtosis attribution is high (localized degradation peak). "
            "Recommend automated cell rebalancing or module retirement planning."
        ),
    }
    return mapping.get(
        feature,
        f"Primary SHAP driver is `{feature}`. "
        "Review weakest-cell telemetry trends and apply standard BMS derating until root cause is cleared.",
    )


def build_pack_snapshot(cell_ids: list[str], cycle_k: int) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    tables: dict[str, pd.DataFrame] = {cid: load_cell_table(cid) for cid in cell_ids}
    rows = []
    for cid, table in tables.items():
        # Use nearest available cycle <= k
        eligible = table.loc[table["cycle_number"] <= cycle_k]
        if eligible.empty:
            row = table.iloc[0].copy()
        else:
            row = eligible.iloc[-1].copy()
        row["cell_id"] = cid
        rows.append(row)
    pack = pd.DataFrame(rows).set_index("cell_id")
    # Ensure model feature columns exist
    for col in FEATURE_COLS:
        if col not in pack.columns:
            pack[col] = 0.0
        else:
            pack[col] = pack[col].astype(float).fillna(0.0)
    return pack, tables


def historical_pack_soh(tables: dict[str, pd.DataFrame], cycle_k: int) -> pd.DataFrame:
    """Weakest-cell pack SOH trajectory from measured feature SOH up to cycle k."""
    frames = []
    for cid, table in tables.items():
        sub = table.loc[table["cycle_number"] <= cycle_k, ["cycle_number", "EFC_k", "SOH"]].copy()
        sub["cell_id"] = cid
        frames.append(sub)
    long = pd.concat(frames, ignore_index=True)
    grouped = (
        long.groupby("cycle_number", as_index=False)
        .agg(EFC_k=("EFC_k", "mean"), SOH=("SOH", "min"))
        .sort_values("cycle_number")
    )
    return grouped


def render_cell_grid(cell_details: dict, pack_size: int) -> None:
    cols_per_row = 4 if pack_size == 8 else 4
    cell_ids = list(cell_details.keys())
    # Pad if needed
    while len(cell_ids) < pack_size:
        cell_ids.append(f"EMPTY_{len(cell_ids)}")

    for start in range(0, pack_size, cols_per_row):
        cols = st.columns(cols_per_row)
        for i, col in enumerate(cols):
            cid = cell_ids[start + i]
            detail = cell_details.get(cid)
            with col:
                if detail is None:
                    st.markdown(
                        f'<div class="cell-card" style="border-left-color:{BORDER};opacity:0.45;">'
                        f'<div class="cell-id">{cid}</div>'
                        f'<div class="cell-soh">—</div>'
                        f'<div class="cell-rul">No telemetry</div></div>',
                        unsafe_allow_html=True,
                    )
                    continue
                status = str(detail.get("status", "Healthy"))
                border, _ = status_colors(status)
                soh = detail.get("soh")
                rul = detail.get("rul")
                soh_txt = f"{100.0 * float(soh):.1f}%" if soh is not None else "N/A"
                rul_txt = f"RUL {float(rul):.0f} cyc" if rul is not None else status
                st.markdown(
                    f'<div class="cell-card" style="border-left-color:{border};">'
                    f'<div class="cell-id">{cid} · {status}</div>'
                    f'<div class="cell-soh">{soh_txt}</div>'
                    f'<div class="cell-rul">{rul_txt}</div></div>',
                    unsafe_allow_html=True,
                )


def shap_bar_chart(diagnostics: list[dict]) -> go.Figure:
    if not diagnostics:
        fig = go.Figure()
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor=PANEL,
            plot_bgcolor=PANEL,
            title="No SHAP diagnostics available",
            height=320,
        )
        return fig

    feats = [d["feature"] for d in diagnostics][::-1]
    vals = [float(d["shap_value"]) for d in diagnostics][::-1]
    colors = [RED if v < 0 else ACCENT for v in vals]
    fig = go.Figure(
        go.Bar(
            x=vals,
            y=feats,
            orientation="h",
            marker_color=colors,
            text=[f"{v:+.4f}" for v in vals],
            textposition="outside",
        )
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor=PANEL,
        plot_bgcolor=PANEL,
        title="Top SHAP Attributions (Weakest Cell · SOH XGBoost)",
        xaxis_title="SHAP value (impact on predicted SOH)",
        yaxis_title="",
        height=340,
        margin=dict(l=20, r=40, t=50, b=40),
        font=dict(color=TEXT),
    )
    fig.update_xaxes(gridcolor=BORDER, zeroline=True, zerolinecolor=MUTED)
    fig.update_yaxes(gridcolor=BORDER)
    return fig


def degradation_chart(
    history: pd.DataFrame,
    pack_soh: float | None,
    pack_rul: float | None,
) -> go.Figure:
    fig = go.Figure()
    if history.empty:
        fig.update_layout(template="plotly_dark", paper_bgcolor=PANEL, plot_bgcolor=PANEL)
        return fig

    fig.add_trace(
        go.Scatter(
            x=history["EFC_k"],
            y=history["SOH"],
            mode="lines",
            name="Historical Pack SOH",
            line=dict(color=BLUE, width=2.5),
        )
    )

    if pack_soh is not None and pack_rul is not None and len(history):
        efc_now = float(history["EFC_k"].iloc[-1])
        soh_now = float(pack_soh)
        efc_eol = efc_now + max(float(pack_rul), 0.0)
        fig.add_trace(
            go.Scatter(
                x=[efc_now, efc_eol],
                y=[soh_now, 0.80],
                mode="lines",
                name="RUL Forecast to EOL",
                line=dict(color=RED, width=2.5, dash="dot"),
            )
        )

    fig.add_hline(
        y=0.80,
        line_dash="dash",
        line_color=RED,
        annotation_text="End of Life (EOL) Threshold",
        annotation_position="bottom right",
        annotation_font_color=RED,
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor=PANEL,
        plot_bgcolor=PANEL,
        title="Pack Degradation & RUL Forecast",
        xaxis_title="Equivalent Full Cycles (EFC)",
        yaxis_title="State of Health (SOH)",
        height=420,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        margin=dict(l=20, r=20, t=60, b=40),
        font=dict(color=TEXT),
        yaxis=dict(range=[0.75, 1.05], gridcolor=BORDER),
        xaxis=dict(gridcolor=BORDER),
    )
    return fig


def main() -> None:
    inject_css()
    st.title("Enterprise BMS Health & Prognostics")
    st.caption(
        "Two-tier pack inference · Tier-1 infant-mortality filter · "
        "Tier-2 chained SOH/RUL stack · weakest-cell physics · SHAP diagnostics"
    )

    cells = list_available_cells()
    if not cells:
        st.error("No feature parquet files found under data/processed_data/features or hust_features.")
        st.stop()

    matr_ids = sorted([c for c in cells if c.startswith("MATR_")])
    hust_ids = sorted([c for c in cells if c.startswith("HUST_")])
    default_pack = (matr_ids[:8] if len(matr_ids) >= 8 else list(cells.keys())[:8])

    with st.sidebar:
        st.header("Telemetry Controls")
        pack_size = st.selectbox("Pack size", options=[8, 16], index=0)
        dataset_filter = st.radio("Cell library", options=["MATR", "HUST", "Mixed"], index=0)
        if dataset_filter == "MATR":
            pool = matr_ids
        elif dataset_filter == "HUST":
            pool = hust_ids or matr_ids
        else:
            pool = matr_ids + hust_ids

        selected = st.multiselect(
            "Pack selector (cells)",
            options=pool,
            default=(default_pack[:pack_size] if dataset_filter != "HUST" else pool[:pack_size]),
            help="Select cells to assemble a simulated pack module.",
        )
        if len(selected) < pack_size:
            st.warning(f"Select {pack_size} cells for a full module (currently {len(selected)}).")
        selected = selected[:pack_size]

        # Cycle range limited by shortest selected cell
        max_cycle = 800
        if selected:
            max_cycle = int(
                min(
                    800,
                    min(load_cell_table(cid)["cycle_number"].max() for cid in selected),
                )
            )
        cycle_k = st.slider(
            "Telemetry cycle k",
            min_value=1,
            max_value=max(1, max_cycle),
            value=min(100, max(1, max_cycle)),
            help="Simulate real-time progression through pack cycle index.",
        )
        run = st.button("Run Live Telemetry Ping", type="primary", use_container_width=True)
        st.divider()
        st.markdown(
            f'<span style="color:{MUTED};font-size:0.85rem;">'
            f"Models: <code>models/</code> · Cells indexed: {len(cells)}"
            f"</span>",
            unsafe_allow_html=True,
        )

    if not selected:
        st.info("Select pack cells in the sidebar to begin.")
        st.stop()

    if "last_result" not in st.session_state:
        st.session_state.last_result = None
        st.session_state.last_history = None
        st.session_state.last_meta = None

    if run:
        engine = get_engine()
        engine.reset_state()
        with st.spinner(f"Processing pack telemetry at cycle {cycle_k}…"):
            pack_df, tables = build_pack_snapshot(selected, cycle_k)
            # Replay early-life cycles for Tier-1 persistence state when k is early
            early_end = min(cycle_k, 25)
            for cyc in range(1, early_end):
                snap, _ = build_pack_snapshot(selected, cyc)
                engine.process_pack(snap[FEATURE_COLS])
            result = engine.process_pack(pack_df[FEATURE_COLS])
            history = historical_pack_soh(tables, cycle_k)
        st.session_state.last_result = result
        st.session_state.last_history = history
        st.session_state.last_meta = {
            "cycle_k": cycle_k,
            "selected": selected,
            "pack_size": pack_size,
        }

    result = st.session_state.last_result
    history = st.session_state.last_history
    if result is None:
        st.info('Configure the pack, set cycle k, then press **Run Live Telemetry Ping**.')
        st.stop()

    summary = result["pack_summary"]
    details = result["cell_details"]

    # --- KPI row ---
    k1, k2, k3, k4 = st.columns([1, 1, 1, 1.35])
    pack_soh = summary.get("pack_soh")
    pack_rul = summary.get("pack_rul")
    imbalance = summary.get("cell_imbalance_pct")
    with k1:
        st.metric(
            "Pack State of Health (SOH)",
            f"{100.0 * pack_soh:.1f}%" if pack_soh is not None else "N/A",
        )
    with k2:
        st.metric(
            "Pack Remaining Useful Life (RUL)",
            f"{pack_rul:.0f} cycles" if pack_rul is not None else "N/A",
        )
    with k3:
        st.metric(
            "Cell Imbalance",
            f"{imbalance:.2f}%" if imbalance is not None else "N/A",
        )
    with k4:
        st.markdown("**Pack System Status**")
        st.markdown(pack_status_badge(str(summary.get("pack_status", "Safe"))), unsafe_allow_html=True)
        meta = st.session_state.last_meta or {}
        st.caption(
            f"Cycle k={meta.get('cycle_k')} · Weakest cell: "
            f"`{summary.get('weakest_cell_id')}` · Defective: {summary.get('n_defective', 0)}"
        )

    st.divider()

    # --- Cell grid ---
    st.subheader("Pack Cell Grid")
    st.caption("Module layout colored by cell health status (weakest-cell physics applied at pack level).")
    render_cell_grid(details, pack_size=int((st.session_state.last_meta or {}).get("pack_size", pack_size)))

    st.divider()

    left, right = st.columns([1.05, 1.2])
    with left:
        st.subheader("Weakest Cell SHAP Diagnostics")
        weakest = summary.get("weakest_cell_id")
        st.markdown(
            f"Focus cell: **`{weakest}`** · "
            f"Pack SOH governed by minimum cell health."
        )
        diagnostics = summary.get("weakest_cell_diagnostics") or []
        st.plotly_chart(shap_bar_chart(diagnostics), use_container_width=True)
        st.markdown("**BMS Recommendation**")
        st.markdown(
            f'<div class="rec-box">{shap_recommendation(diagnostics)}</div>',
            unsafe_allow_html=True,
        )

    with right:
        st.subheader("Degradation & RUL Forecast")
        hist = history if isinstance(history, pd.DataFrame) else pd.DataFrame()
        st.plotly_chart(
            degradation_chart(hist, pack_soh, pack_rul),
            use_container_width=True,
        )

    with st.expander("Raw pack response (JSON)"):
        st.json(result)


if __name__ == "__main__":
    main()
