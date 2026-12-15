from __future__ import annotations

import html
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ==============================================================================
# KONFIGURASI HALAMAN & KONSTANTA
# ==============================================================================
BASE_DIR = Path(__file__).resolve().parent
LOGO_FILE = BASE_DIR / "logo mayora.png"

st.set_page_config(
    page_title="Mayora | Analisis & Proyeksi Saham",
    page_icon=str(LOGO_FILE),
    layout="wide",
    initial_sidebar_state="expanded",
)

HIST_FILE = BASE_DIR / "Dataset - Harga Saham Mayora.csv"
HIST_DASH_FILE = BASE_DIR / "hasil_historis_dashboard.csv"
ARIMA_FILE = BASE_DIR / "hasil_forecast_arima.csv"
HORIZON_FILE = BASE_DIR / "hasil_ringkasan_horizon.csv"
GARCH_FILE = BASE_DIR / "hasil_forecast_garch.csv"

# Palet Mayora: disesuaikan dengan merah logo Mayora (#DF2A2A)
INK = "#29262B"
MAYORA_RED = "#DF2A2A"
MAYORA_RED_DARK = "#C22121"
SLATE = "#716B70"
GOLD = "#C59636"
NAVY = INK
BLUE = "#5C5058"
ORANGE = GOLD
RED = MAYORA_RED
RED_FILL_95 = "rgba(223, 42, 42, 0.11)"
ORANGE_FILL_80 = "rgba(197, 150, 54, 0.20)"
GREEN = "#27815B"
GRID_COLOR = "#EAE5DF"

# Ikon SVG tipis (24x24, stroke 1.9) untuk Scorecard & Kartu Skenario
SVG_ICONS: dict[str, str] = {
    "price": (
        '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">'
        '<rect x="2" y="6" width="20" height="12" rx="2"/><circle cx="12" cy="12" r="2"/>'
        '<path d="M6 12h.01M18 12h.01"/></svg>'
    ),
    "trend_up": (
        '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">'
        '<polyline points="22 7 13.5 15.5 8.5 10.5 2 17"/>'
        '<polyline points="16 7 22 7 22 13"/></svg>'
    ),
    "trend_down": (
        '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">'
        '<polyline points="22 17 13.5 8.5 8.5 13.5 2 7"/>'
        '<polyline points="16 17 22 17 22 11"/></svg>'
    ),
    "activity": (
        '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">'
        '<polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/></svg>'
    ),
    "volume": (
        '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">'
        '<line x1="18" y1="20" x2="18" y2="10"/><line x1="12" y1="20" x2="12" y2="4"/>'
        '<line x1="6" y1="20" x2="6" y2="14"/></svg>'
    ),
    "calendar": (
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">'
        '<rect x="3" y="4" width="18" height="18" rx="2" ry="2"/>'
        '<line x1="16" y1="2" x2="16" y2="6"/><line x1="8" y1="2" x2="8" y2="6"/>'
        '<line x1="3" y1="10" x2="21" y2="10"/></svg>'
    ),
    "shield": (
        '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/></svg>'
    ),
    "candles": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"><path d="M7 3v4m0 8v6M5 7h4v8H5zM17 3v7m0 4v7m-2-11h4v4h-4z"/></svg>',
    "bars": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"><path d="M4 20V11m5 9V5m5 15v-7m5 7V8"/></svg>',
    "timeline": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M3 17l6-6 4 4 8-9"/><circle cx="3" cy="17" r="1"/><circle cx="21" cy="6" r="1"/></svg>',
    "table": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="4" width="18" height="16" rx="2"/><path d="M3 10h18M9 10v10m6-10v10"/></svg>',
    "download": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4M7 10l5 5 5-5M12 15V3"/></svg>',
    "warning": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M10.3 3.9 2.5 18a2 2 0 0 0 1.7 3h15.6a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z"/><path d="M12 9v4m0 4h.01"/></svg>',
}

st.markdown(
    """
    <style>
    :root {
        --mayora-red: #DF2A2A;
        --mayora-red-dark: #C22121;
        --mayora-red-soft: #FDF1F1;
        --mayora-ink: #29262B;
        --mayora-paper: #F7F5F1;
    }
    .stApp, [data-testid="stAppViewContainer"] {
        background: var(--mayora-paper);
        color: var(--mayora-ink);
    }
    [data-testid="stHeader"] { background: transparent; }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: #252329;
        border-right: 1px solid #3A363D;
    }
    [data-testid="stSidebar"] * { color: #F7F4EF; }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color: #C9C2C8; }

    /* Tombol Navigasi Sidebar: Rata Kiri & Ukuran Font Normal */
    [data-testid="stSidebar"] div.stButton > button {
        width: 100% !important;
        display: flex !important;
        align-items: center !important;
        justify-content: flex-start !important;
        text-align: left !important;
        border-radius: 10px !important;
        padding: 9px 12px !important;
        margin: 3px 0 !important;
        box-shadow: none !important;
    }
    [data-testid="stSidebar"] div.stButton > button > div,
    [data-testid="stSidebar"] div.stButton > button [data-testid="stMarkdownContainer"] {
        width: 100% !important;
        display: flex !important;
        align-items: center !important;
        justify-content: flex-start !important;
        text-align: left !important;
    }
    [data-testid="stSidebar"] div.stButton > button p {
        font-size: 0.98rem !important;
        line-height: 1.4 !important;
        text-align: left !important;
        margin: 0 !important;
    }
    [data-testid="stSidebar"] div.stButton > button span[data-testid="stIconMaterial"] {
        font-size: 1.15rem !important;
        margin-right: 6px !important;
    }

    /* State Non-Aktif */
    [data-testid="stSidebar"] div.stButton > button[kind="secondary"],
    [data-testid="stSidebar"] div.stButton > button[data-testid="stBaseButton-secondary"] {
        background: transparent !important;
        background-color: transparent !important;
        border: none !important;
        color: #E6E0E5 !important;
    }
    [data-testid="stSidebar"] div.stButton > button[kind="secondary"] p,
    [data-testid="stSidebar"] div.stButton > button[data-testid="stBaseButton-secondary"] p {
        color: #E6E0E5 !important;
        font-weight: 450 !important;
    }
    [data-testid="stSidebar"] div.stButton > button[kind="secondary"]:hover,
    [data-testid="stSidebar"] div.stButton > button[data-testid="stBaseButton-secondary"]:hover {
        background: #353139 !important;
        background-color: #353139 !important;
    }

    /* State Aktif (Solid Merah Logo Mayora) */
    [data-testid="stSidebar"] div.stButton > button[kind="primary"],
    [data-testid="stSidebar"] div.stButton > button[data-testid="stBaseButton-primary"] {
        background: var(--mayora-red) !important;
        background-color: var(--mayora-red) !important;
        border: none !important;
        color: #FFFFFF !important;
        box-shadow: none !important;
    }
    [data-testid="stSidebar"] div.stButton > button[kind="primary"] *,
    [data-testid="stSidebar"] div.stButton > button[data-testid="stBaseButton-primary"] * {
        color: #FFFFFF !important;
        font-weight: 700 !important;
    }

    [data-testid="stSidebar"] hr { border-color: #48434A; }
    [data-testid="stSidebar"] img {
        width: auto;
        max-width: 100%;
        height: auto;
        border-radius: 0 !important;
        object-fit: contain !important;
        clip-path: none !important;
        background: transparent !important;
    }
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] { color: #BEB8BD; }

    /* Tata Letak Konten Utama */
    .block-container { max-width: 1480px; padding-top: 2rem; padding-bottom: 3rem; }
    h1, h2, h3 { color: var(--mayora-ink); letter-spacing: -.025em; }
    h1 { font-weight: 750; margin-top: 0; }

    [data-testid="stPlotlyChart"] { border-radius: 14px; overflow: hidden; }
    [data-testid="stVerticalBlockBorderWrapper"] {
        border-color: #EAE5DF;
        border-radius: 15px;
    }
    [data-testid="stExpander"] {
        background: #FFFFFF;
        border: 1px solid #EAE5DF;
        border-radius: 12px;
    }

    /* Tombol Unduh & Segmented Control */
    div.stDownloadButton > button {
        border-radius: 9px;
        border: 1px solid var(--mayora-red);
        color: var(--mayora-red-dark);
        background-color: #FFFFFF;
        font-weight: 600;
        box-shadow: none !important;
    }
    div.stDownloadButton > button:hover {
        background-color: var(--mayora-red);
        border-color: var(--mayora-red);
        color: #FFFFFF;
    }
    [data-baseweb="button-group"] button[aria-checked="true"],
    [data-testid="stSegmentedControl"] button[aria-pressed="true"] {
        background-color: var(--mayora-red) !important;
        color: #FFFFFF !important;
        border-color: var(--mayora-red) !important;
    }

    /* Tabel dengan Header Solid Merah Logo Mayora */
    .mayora-table-wrap {
        width: 100%;
        max-height: 430px;
        overflow: auto;
        border: 1px solid #EAE5DF;
        border-radius: 10px;
        background: #FFFFFF;
    }
    table.mayora-table {
        width: 100%;
        border-collapse: collapse;
        font-size: 0.88rem;
        color: #29262B;
    }
    table.mayora-table thead th {
        position: sticky;
        top: 0;
        z-index: 2;
        background-color: var(--mayora-red);
        color: #FFFFFF;
        font-weight: 700;
        text-align: left;
        padding: 11px 14px;
        white-space: nowrap;
        border-bottom: 1px solid var(--mayora-red-dark);
    }
    table.mayora-table tbody td {
        padding: 9px 14px;
        border-bottom: 1px solid #F0ECE6;
        white-space: nowrap;
    }
    table.mayora-table tbody tr:nth-child(even) {
        background-color: #FAF8F5;
    }
    table.mayora-table tbody tr:hover {
        background-color: #F4EFEA;
    }

    /* Kartu KPI & Skenario dengan Badge Ikon Vektor */
    .brand-name { font-size: 1.02rem; font-weight: 760; letter-spacing: -.025em; color: #FFFFFF; line-height: 1.2; }
    .brand-sub { color: #C9C2C8; font-size: .76rem; margin-top: 4px; }
    .page-description { color: #716B70; font-size: 1rem; margin-top: -.55rem; margin-bottom: 1.3rem; }
    .kpi-card {
        min-height: 136px;
        background: #FFFFFF;
        border: 1px solid #EAE5DF;
        border-radius: 14px;
        padding: 16px 19px 15px;
    }
    .kpi-top {
        display: flex;
        align-items: center;
        justify-content: flex-start;
        gap: 8px;
    }
    .kpi-label { color: #716B70; font-size: .83rem; font-weight: 650; line-height: 1.3; }
    .kpi-icon {
        width: 20px;
        height: 20px;
        color: var(--mayora-red);
        display: inline-flex;
        align-items: center;
        justify-content: center;
        flex-shrink: 0;
    }
    .kpi-icon svg { width: 17px; height: 17px; }
    .kpi-icon.positive {
        color: #27815B;
    }
    .kpi-value { color: #29262B; font-size: clamp(1.35rem, 1.9vw, 2rem); font-weight: 760; letter-spacing: -.035em; line-height: 1.2; margin-top: 10px; overflow-wrap: anywhere; }
    .kpi-detail { color: #8A8388; font-size: .79rem; line-height: 1.35; margin-top: 8px; }
    .scenario-card {
        min-height: 136px;
        box-sizing: border-box;
        background: #FFFFFF;
        border: 1px solid #EAE5DF;
        border-radius: 14px;
        padding: 16px 20px 15px;
    }
    .scenario-top {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 8px;
    }
    .scenario-period { color: #716B70; font-size: .82rem; font-weight: 700; }
    .scenario-range-main { color: #29262B; font-size: clamp(1.05rem, 1.35vw, 1.38rem); font-weight: 760; letter-spacing: -.025em; margin-top: 14px; white-space: nowrap; }
    .scenario-change { color: #716B70; font-size: .82rem; line-height: 1.4; margin-top: 9px; }
    .forecast-section-gap { height: 20px; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==============================================================================
# FUNGSI UTILITAS & PEMUATAN DATA
# ==============================================================================
def _format_rp(value: float, decimals: int = 0) -> str:
    """Format angka ke format Rupiah Indonesia."""
    if pd.isna(value):
        return "-"
    formatted = f"{value:,.{decimals}f}"
    formatted = formatted.replace(",", "_").replace(".", ",").replace("_", ".")
    return f"Rp {formatted}"


def _apply_plotly_layout(fig: go.Figure, height: int = 380, **kwargs: Any) -> go.Figure:
    """Tata letak grafik Plotly berlatar putih bersih dan mudah dibaca."""
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        height=height,
        margin=dict(l=16, r=16, t=34, b=16),
        font=dict(color=NAVY, size=12),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            bgcolor="rgba(255,255,255,0.9)",
        ),
        hovermode="x unified",
        **kwargs,
    )
    fig.update_xaxes(showgrid=True, gridcolor=GRID_COLOR, zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor=GRID_COLOR, zeroline=False)
    return fig


def render_styled_table(df: pd.DataFrame, formatters: dict[str, str] | None = None) -> None:
    """Merender tabel dengan header solid merah Mayora dan teks putih."""
    display_df = df.copy()
    if formatters:
        for col, fmt in formatters.items():
            if col in display_df.columns:
                display_df[col] = display_df[col].map(
                    lambda x: "-" if pd.isna(x) else fmt.format(x)
                )

    headers = "".join(f"<th>{html.escape(str(col))}</th>" for col in display_df.columns)
    rows_html: list[str] = []
    for row in display_df.itertuples(index=False):
        cells = "".join(f"<td>{html.escape(str(val))}</td>" for val in row)
        rows_html.append(f"<tr>{cells}</tr>")

    table_html = (
        '<div class="mayora-table-wrap">'
        '<table class="mayora-table">'
        f"<thead><tr>{headers}</tr></thead>"
        f"<tbody>{''.join(rows_html)}</tbody>"
        "</table>"
        "</div>"
    )
    st.markdown(table_html, unsafe_allow_html=True)


@st.cache_data(show_spinner="Memuat data historis dan hasil pemodelan MYOR...")
def load_all_data() -> tuple[pd.DataFrame, ...]:
    """Membaca data olahan dan hasil analisis yang diekspor oleh R."""
    files = [HIST_DASH_FILE, ARIMA_FILE, HORIZON_FILE, GARCH_FILE]
    for file in files:
        if not file.exists():
            raise FileNotFoundError(
                f"Berkas hasil analisis tidak ditemukan: `{file.name}`. Jalankan `Analisis.R` untuk memperbarui keluaran dashboard."
            )
    frames = [pd.read_csv(file) for file in files]
    for frame_index, frame in enumerate(frames):
        for column in ["Date", "Estimasi_Tanggal"]:
            if column in frame.columns:
                frame[column] = pd.to_datetime(frame[column])
        frames[frame_index] = frame.rename(columns={"Estimasi_Tanggal": "Estimasi Tanggal"})
    return tuple(frames)


# ==============================================================================
# LOAD DATA DENGAN PENANGANAN EXCEPTION
# ==============================================================================
try:
    hist_df, arima_df, horizon_df, garch_df = load_all_data()
except FileNotFoundError as exc:
    st.error(
        f"{exc}\n\nPastikan seluruh berkas CSV berada di direktori yang sama dengan `app.py`.",
        title="Berkas Data Tidak Ditemukan",
    )
    st.stop()
except Exception as exc:
    st.error(
        f"Terjadi kesalahan saat memuat data: {exc}",
        title="Gagal Memuat Data",
    )
    st.stop()


# ==============================================================================
# HEADER HALAMAN & KPI
# ==============================================================================
def render_page_header(section_title: str, section_desc: str) -> None:
    """Header ringkas untuk halaman aktif."""
    st.title(section_title)
    st.markdown(f'<div class="page-description">{html.escape(section_desc)}</div>', unsafe_allow_html=True)


def render_kpi_cards(items: list[tuple[str, str, str, str, str]]) -> None:
    """Kartu KPI dengan badge ikon vektor (label, value, detail, icon_key, tone)."""
    columns = st.columns(len(items), gap="medium")
    for column, (label, value, detail, icon_key, tone) in zip(columns, items):
        icon_svg = SVG_ICONS.get(icon_key, "")
        tone_cls = " positive" if tone == "positive" else ""
        card = (
            '<div class="kpi-card">'
            '<div class="kpi-top">'
            f'<div class="kpi-icon{tone_cls}">{icon_svg}</div>'
            f'<div class="kpi-label">{html.escape(label)}</div>'
            '</div>'
            f'<div class="kpi-value">{html.escape(value)}</div>'
            f'<div class="kpi-detail">{html.escape(detail)}</div>'
            '</div>'
        )
        column.markdown(card, unsafe_allow_html=True)


RISK_HORIZON_OPTIONS = {
    "5 hari bursa": 5,
    "10 hari bursa": 10,
}


# ==============================================================================
# HALAMAN 1: RINGKASAN PASAR & PERGERAKAN HARGA
# ==============================================================================
def page_overview() -> None:
    render_page_header(
        "Ringkasan Pasar MYOR",
        "Kinerja harga penutupan, imbal hasil harian, dan tren historis saham PT Mayora Indah Tbk.",
    )

    date_range = st.date_input(
        "Periode pengamatan",
        value=(hist_df["Date"].min().date(), hist_df["Date"].max().date()),
        min_value=hist_df["Date"].min().date(),
        max_value=hist_df["Date"].max().date(),
        key="overview_date_range",
        help="Filter rentang tanggal untuk grafik dan tabel pada halaman Ringkasan Pasar.",
    )
    if date_range is None:
        date_range = ()
    elif not isinstance(date_range, (tuple, list)):
        date_range = (date_range,)
    if len(date_range) == 0 or date_range[0] is None:
        st.info("Pilih tanggal awal periode.")
        return
    if len(date_range) < 2 or date_range[1] is None:
        st.info("Pilih tanggal akhir periode untuk menampilkan data.")
        return
    start_d, end_d = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
    filtered = hist_df[(hist_df["Date"] >= start_d) & (hist_df["Date"] <= end_d)].copy()
    if filtered.empty:
        st.info("Tidak tersedia data perdagangan pada rentang tanggal yang dipilih.")
        return

    latest = filtered.iloc[-1]
    last_price = float(latest["Price"])
    last_change = float(latest["Change_Pct"])
    vol_daily = float(latest["Rolling_Vol_20_Pct"])
    last_vol = str(latest["Volume_Label"])

    change_icon = "trend_up" if last_change >= 0 else "trend_down"
    change_tone = "positive" if last_change >= 0 else "default"

    render_kpi_cards(
        [
            ("Harga Penutupan", _format_rp(last_price), filtered["Date"].iloc[-1].strftime("Per %d %b %Y"), "price", "default"),
            ("Perubahan Harian", f"{last_change:+.2f}%".replace(".", ","), "Terhadap penutupan sebelumnya", change_icon, change_tone),
            ("Volatilitas 20 Hari", f"{vol_daily:.2f}%".replace(".", ","), "Simpangan baku return harian", "activity", "default"),
            ("Volume Perdagangan", last_vol, filtered["Date"].iloc[-1].strftime("Sesi %d %b %Y"), "volume", "default"),
        ]
    )

    # Grafik 1 (Utama): Tren Harga Saham + Garis Rata-Rata 20 Hari
    with st.container(border=True):
        c_hdr, c_tgl = st.columns([3, 1], vertical_alignment="center")
        with c_hdr:
            st.markdown(f'{SVG_ICONS["candles"]} **Tren Harga Saham**', unsafe_allow_html=True)
            st.caption("Harga penutupan harian dan Moving Average 20 hari (MA20)")
        with c_tgl:
            chart_mode = st.segmented_control(
                "Jenis grafik",
                options=["Garis", "Candlestick"],
                default="Garis",
                label_visibility="collapsed",
                key="price_chart_mode",
            )

        fig_price = go.Figure()
        if chart_mode == "Candlestick":
            fig_price.add_trace(
                go.Candlestick(
                    x=filtered["Date"],
                    open=filtered["Open"],
                    high=filtered["High"],
                    low=filtered["Low"],
                    close=filtered["Price"],
                    name="Harga Harian (OHLC)",
                    increasing_line_color=GREEN,
                    decreasing_line_color=RED,
                )
            )
        else:
            fig_price.add_trace(
                go.Scatter(
                    x=filtered["Date"],
                    y=filtered["Price"],
                    mode="lines",
                    name="Harga Penutupan",
                    line=dict(color=BLUE, width=2.2),
                )
            )

        fig_price.add_trace(
            go.Scatter(
                x=filtered["Date"],
                y=filtered["MA20"],
                mode="lines",
                name="Moving Average 20 Hari (MA20)",
                line=dict(color=GOLD, width=2.1),
            )
        )
        _apply_plotly_layout(
            fig_price,
            height=390,
            xaxis_title="Tanggal",
            yaxis_title="Harga (Rp)",
            xaxis_rangeslider_visible=False,
        )
        st.plotly_chart(
            fig_price,
            width="stretch",
            alt="Grafik tren harga saham MYOR dan garis Moving Average 20 hari",
        )

    # Grafik 2 (Esensial): Imbal Hasil Harian (%)
    with st.container(border=True):
        st.markdown(f'{SVG_ICONS["bars"]} **Imbal Hasil Harian**', unsafe_allow_html=True)
        st.caption("Persentase perubahan harga terhadap penutupan hari bursa sebelumnya")
        ret_df = filtered.dropna(subset=["Daily_Return_Pct"]).copy()
        ret_pct = ret_df["Daily_Return_Pct"]
        colors = [GREEN if v >= 0 else RED for v in ret_pct]

        fig_ret = go.Figure()
        fig_ret.add_trace(
            go.Bar(
                x=ret_df["Date"],
                y=ret_pct,
                name="Return Harian",
                marker_color=colors,
            )
        )
        fig_ret.add_hline(y=0, line_color=SLATE, line_width=1.2)
        _apply_plotly_layout(
            fig_ret, height=300, xaxis_title="Tanggal", yaxis_title="Return (%)"
        )
        st.plotly_chart(
            fig_ret,
            width="stretch",
            alt="Grafik imbal hasil harian saham MYOR",
        )

    with st.expander("Data Historis Perdagangan"):
        historical_view = filtered[["Date", "Open", "High", "Low", "Price", "Volume_Label", "Change_Pct"]].copy()
        historical_view["Date"] = historical_view["Date"].dt.strftime("%d %b %Y")
        historical_view = historical_view.rename(
            columns={
                "Date": "Tanggal",
                "Open": "Pembukaan (Rp)",
                "High": "Tertinggi (Rp)",
                "Low": "Terendah (Rp)",
                "Price": "Penutupan (Rp)",
                "Volume_Label": "Volume",
                "Change_Pct": "Perubahan (%)",
            }
        )
        render_styled_table(
            historical_view,
            formatters={
                "Pembukaan (Rp)": "{:,.0f}",
                "Tertinggi (Rp)": "{:,.0f}",
                "Terendah (Rp)": "{:,.0f}",
                "Penutupan (Rp)": "{:,.0f}",
                "Perubahan (%)": "{:+.2f}%",
            },
        )


# ==============================================================================
# HALAMAN 2: PROYEKSI HARGA KE DEPAN (ARIMA)
# ==============================================================================
def page_forecast_price() -> None:
    render_page_header(
        "Proyeksi Harga MYOR",
        "Estimasi pergerakan harga dan interval kepercayaan untuk horizon 5, 10, dan 14 hari bursa.",
    )

    last_price = float(hist_df["Price"].iloc[-1])
    st.caption(f"Harga penutupan terakhir: {_format_rp(last_price)} | {hist_df['Date'].iloc[-1].strftime('%d %b %Y')}")

    horizon_columns = st.columns(3, gap="medium")
    for column, (_, scenario) in zip(horizon_columns, horizon_df.iterrows()):
        days = int(scenario["Hari_Bursa"])
        lower_change = f"{scenario['Perubahan_Bawah_Pct']:+.1f}%".replace(".", ",")
        upper_change = f"{scenario['Perubahan_Atas_Pct']:+.1f}%".replace(".", ",")
        card = (
            '<div class="scenario-card">'
            f'<div class="scenario-period">Horizon {days} hari bursa · {scenario["Estimasi Tanggal"].strftime("%d %b %Y")}</div>'
            f'<div class="scenario-range-main">{_format_rp(float(scenario["Batas_Bawah"]))} – {_format_rp(float(scenario["Batas_Atas"]))}</div>'
            f'<div class="scenario-change">{lower_change} s.d. {upper_change} dari harga terakhir</div>'
            '</div>'
        )
        column.markdown(card, unsafe_allow_html=True)

    st.markdown('<div class="forecast-section-gap"></div>', unsafe_allow_html=True)
    arima_view = arima_df.copy()
    with st.container(border=True):
        st.markdown(f'{SVG_ICONS["timeline"]} **Data Historis dan Proyeksi Harga**', unsafe_allow_html=True)
        hist_90 = hist_df.tail(90).copy()
        last_hist_date = hist_90["Date"].iloc[-1]
        last_hist_price = float(hist_90["Price"].iloc[-1])

        fc_dates = [last_hist_date] + arima_view["Estimasi Tanggal"].tolist()
        fc_point = [last_hist_price] + arima_view["Point Forecast"].tolist()
        fc_lo95 = [last_hist_price] + arima_view["Lo 95"].tolist()
        fc_hi95 = [last_hist_price] + arima_view["Hi 95"].tolist()
        fc_lo80 = [last_hist_price] + arima_view["Lo 80"].tolist()
        fc_hi80 = [last_hist_price] + arima_view["Hi 80"].tolist()

        fig_arima = go.Figure()
        fig_arima.add_trace(
            go.Scatter(
                x=fc_dates + fc_dates[::-1],
                y=fc_hi95 + fc_lo95[::-1],
                fill="toself",
                fillcolor=RED_FILL_95,
                line=dict(color="rgba(255,255,255,0)"),
                hoverinfo="skip",
                name="Interval Kepercayaan 95%",
            )
        )
        fig_arima.add_trace(
            go.Scatter(
                x=fc_dates + fc_dates[::-1],
                y=fc_hi80 + fc_lo80[::-1],
                fill="toself",
                fillcolor=ORANGE_FILL_80,
                line=dict(color="rgba(255,255,255,0)"),
                hoverinfo="skip",
                name="Interval Kepercayaan 80%",
            )
        )
        fig_arima.add_trace(
            go.Scatter(
                x=hist_90["Date"],
                y=hist_90["Price"],
                mode="lines",
                name="Harga Historis",
                line=dict(color=BLUE, width=2.3),
            )
        )
        fig_arima.add_trace(
            go.Scatter(
                x=fc_dates,
                y=fc_point,
                mode="lines+markers",
                name="Estimasi Titik",
                line=dict(color=RED, width=2.4, dash="dash"),
                marker=dict(size=5, color=RED),
            )
        )
        _apply_plotly_layout(fig_arima, height=410, xaxis_title="Tanggal", yaxis_title="Harga (Rp)")
        st.plotly_chart(
            fig_arima,
            width="stretch",
            alt="Grafik harga historis saham MYOR dan proyeksi harga ke depan",
        )

    with st.container(border=True):
        disp_a = pd.DataFrame(
            {
                "Hari ke-": arima_view["Hari"],
                "Tanggal Bursa": arima_view["Estimasi Tanggal"].dt.strftime("%d %b %Y"),
                "Estimasi Harga (Rp)": arima_view["Point Forecast"],
                "Batas Bawah 95% (Rp)": arima_view["Lo 95"],
                "Batas Atas 95% (Rp)": arima_view["Hi 95"],
            }
        )
        h_col, b_col = st.columns([3, 1], vertical_alignment="center")
        with h_col:
            st.markdown(f'{SVG_ICONS["table"]} **Rincian Proyeksi 14 Hari Bursa**', unsafe_allow_html=True)
        with b_col:
            st.download_button(
                label="Unduh CSV",
                data=disp_a.to_csv(index=False).encode("utf-8"),
                file_name="proyeksi_harga_myor.csv",
                mime="text/csv",
                width="stretch",
                key="dl_arima_csv",
            )

        render_styled_table(
            disp_a,
            formatters={
                "Estimasi Harga (Rp)": "{:,.2f}",
                "Batas Bawah 95% (Rp)": "{:,.2f}",
                "Batas Atas 95% (Rp)": "{:,.2f}",
            },
        )


# ==============================================================================
# HALAMAN 3: ANALISIS VOLATILITAS & RISIKO (GARCH)
# ==============================================================================
def page_forecast_risk() -> None:
    render_page_header(
        "Analisis Volatilitas MYOR",
        "Proyeksi imbal hasil harian dan tingkat fluktuasi risiko harga saham.",
    )

    horizon_label = st.segmented_control(
        "Horizon proyeksi",
        options=list(RISK_HORIZON_OPTIONS.keys()),
        default="10 hari bursa",
        key="risk_forecast_horizon",
        help="Pilih jumlah hari bursa untuk menampilkan proyeksi return dan volatilitas.",
    )
    horizon = RISK_HORIZON_OPTIONS[horizon_label]
    garch_horizon = min(horizon, len(garch_df))
    garch_view = garch_df.head(garch_horizon).copy()
    if horizon > len(garch_df):
        st.caption(f"Data proyeksi tersedia hingga {len(garch_df)} hari bursa; menampilkan seluruh horizon yang tersedia.")

    hist_60 = hist_df.dropna(subset=["Daily_Return_Pct"]).tail(60).copy()
    last_date = hist_60["Date"].iloc[-1]
    last_ret = float(hist_60["Daily_Return_Pct"].iloc[-1])
    last_sigma = float(hist_60["Rolling_Vol_20_Pct"].iloc[-1])
    last_garch = garch_view.iloc[-1]

    fc_ret_val = float(last_garch["Return_Forecast_Pct"])
    ret_icon = "trend_up" if fc_ret_val >= 0 else "trend_down"
    ret_tone = "positive" if fc_ret_val >= 0 else "default"

    render_kpi_cards(
        [
            ("Volatilitas Terkini", f"{last_sigma:.2f}%".replace(".", ","), "Volatilitas bergulir 20 hari", "activity", "default"),
            ("Proyeksi Return Harian", f"{fc_ret_val:+.3f}%".replace(".", ","), f"Hari bursa ke-{garch_horizon}", ret_icon, ret_tone),
            ("Proyeksi Volatilitas", f"{float(last_garch['Sigma_Forecast_Pct']):.2f}%".replace(".", ","), f"Per sesi · hari ke-{garch_horizon}", "shield", "default"),
        ]
    )

    fc_dates_g = [last_date] + garch_view["Estimasi Tanggal"].tolist()
    fc_ret_pct = [last_ret] + garch_view["Return_Forecast_Pct"].tolist()
    fc_sig_pct = [last_sigma] + garch_view["Sigma_Forecast_Pct"].tolist()

    # 2 Grafik Utama Berdampingan
    col_l, col_r = st.columns(2)
    with col_l:
        with st.container(border=True):
            st.markdown(f'{SVG_ICONS["trend_up"]} **Proyeksi Imbal Hasil Harian · {garch_horizon} Hari Bursa**', unsafe_allow_html=True)
            st.caption("Menunjukkan estimasi perubahan persentase harian (daily return), bukan level harga.")
            fig_g_ret = go.Figure()
            fig_g_ret.add_trace(
                go.Scatter(
                    x=hist_60["Date"],
                    y=hist_60["Daily_Return_Pct"],
                    mode="lines",
                    name="Return Historis",
                    line=dict(color=BLUE, width=1.8),
                )
            )
            fig_g_ret.add_trace(
                go.Scatter(
                    x=fc_dates_g,
                    y=fc_ret_pct,
                    mode="lines+markers",
                    name="Proyeksi Return",
                    line=dict(color=ORANGE, width=2.4, dash="dash"),
                    marker=dict(size=6, color=ORANGE),
                )
            )
            fig_g_ret.add_hline(y=0, line_dash="dot", line_color=RED, line_width=1.2)
            _apply_plotly_layout(
                fig_g_ret, height=350, xaxis_title="Tanggal", yaxis_title="Return Harian (%)"
            )
            st.plotly_chart(
                fig_g_ret,
                width="stretch",
                alt="Grafik proyeksi imbal hasil harian saham MYOR",
            )

    with col_r:
        with st.container(border=True):
            st.markdown(f'{SVG_ICONS["activity"]} **Proyeksi Volatilitas Harian · {garch_horizon} Hari Bursa**', unsafe_allow_html=True)
            st.caption("Nilai lebih tinggi mengindikasikan fluktuasi harga harian yang lebih lebar.")
            fig_g_sig = go.Figure()
            fig_g_sig.add_trace(
                go.Scatter(
                    x=hist_60["Date"],
                    y=hist_60["Rolling_Vol_20_Pct"],
                    mode="lines",
                    name="Volatilitas Historis",
                    line=dict(color=SLATE, width=1.8),
                )
            )
            fig_g_sig.add_trace(
                go.Scatter(
                    x=fc_dates_g,
                    y=fc_sig_pct,
                    mode="lines+markers",
                    name="Proyeksi Volatilitas",
                    line=dict(color=RED, width=2.5),
                    marker=dict(size=6, color=RED),
                )
            )
            _apply_plotly_layout(
                fig_g_sig, height=350, xaxis_title="Tanggal", yaxis_title="Volatilitas (%)"
            )
            st.plotly_chart(
                fig_g_sig,
                width="stretch",
                alt="Grafik proyeksi volatilitas harian saham MYOR",
            )

    # Tabel Proyeksi yang Mudah Dibaca
    with st.container(border=True):
        disp_g = pd.DataFrame(
            {
                "Hari ke-": garch_view["Hari"],
                "Tanggal Bursa": garch_view["Estimasi Tanggal"].dt.strftime("%d %b %Y"),
                "Proyeksi Return Harian (%)": garch_view["Return_Forecast_Pct"],
                "Proyeksi Volatilitas (%)": garch_view["Sigma_Forecast_Pct"],
            }
        )
        hdr_g, btn_g = st.columns([3, 1], vertical_alignment="center")
        with hdr_g:
            st.markdown(f'{SVG_ICONS["table"]} **Rincian Proyeksi Return dan Volatilitas · {garch_horizon} Hari Bursa**', unsafe_allow_html=True)
        with btn_g:
            st.download_button(
                label="Unduh CSV",
                data=disp_g.to_csv(index=False).encode("utf-8"),
                file_name="proyeksi_volatilitas_myor.csv",
                mime="text/csv",
                width="stretch",
                key="dl_garch_csv",
            )

        render_styled_table(
            disp_g,
            formatters={
                "Proyeksi Return Harian (%)": "{:+.4f}%",
                "Proyeksi Volatilitas (%)": "{:.4f}%",
            },
        )


# ==============================================================================
# NAVIGASI & SIDEBAR
# ==============================================================================
pages = [
    st.Page(
        page_overview,
        title="Ringkasan Pasar",
        icon=":material/home:",
        url_path="ikhtisar",
        default=True,
        help="Kinerja harga dan volume perdagangan historis saham MYOR.",
    ),
    st.Page(
        page_forecast_price,
        title="Proyeksi Harga",
        icon=":material/trending_up:",
        url_path="prediksi-harga",
        help="Estimasi harga dan interval kepercayaan ke depan.",
    ),
    st.Page(
        page_forecast_risk,
        title="Analisis Volatilitas",
        icon=":material/show_chart:",
        url_path="gejolak-harga",
        help="Proyeksi imbal hasil harian dan fluktuasi risiko saham.",
    ),
]

current_page = st.navigation(pages, position="hidden")

NAV_ITEMS = [
    (pages[0], "Ringkasan Pasar", ":material/home:", "nav_overview"),
    (pages[1], "Proyeksi Harga", ":material/trending_up:", "nav_price"),
    (pages[2], "Analisis Volatilitas", ":material/show_chart:", "nav_risk"),
]

with st.sidebar:
    logo_column, brand_column = st.columns([0.82, 2.5], vertical_alignment="center")
    if LOGO_FILE.exists():
        logo_column.image(str(LOGO_FILE), width=68)
    brand_column.markdown(
        '<div class="brand-name">Mayora | Saham &amp; Proyeksi</div><div class="brand-sub">Dasbor Analisis Saham MYOR</div>',
        unsafe_allow_html=True,
    )
    st.divider()
    for page_obj, label, icon_name, btn_key in NAV_ITEMS:
        is_active = current_page == page_obj
        if st.button(
            label,
            icon=icon_name,
            key=btn_key,
            type="primary" if is_active else "secondary",
            use_container_width=True,
        ):
            st.switch_page(page_obj)
    st.divider()
    st.caption(
        f"Pembaruan data · {hist_df['Date'].iloc[-1].strftime('%d %b %Y')}\n\n"
        f"{len(hist_df)} hari bursa"
    )

current_page.run()
