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
    page_icon=str(LOGO_FILE) if LOGO_FILE.exists() else "📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

HIST_FILE = BASE_DIR / "Dataset - Harga Saham Mayora.csv"
HIST_DASH_FILE = BASE_DIR / "hasil_historis_dashboard.csv"
ARIMA_FILE = BASE_DIR / "hasil_forecast_arima.csv"
HORIZON_FILE = BASE_DIR / "hasil_ringkasan_horizon.csv"
GARCH_FILE = BASE_DIR / "hasil_forecast_garch.csv"

# Palet Mayora: merah merek, arang, dan latar hangat
INK = "#29262B"
MAYORA_RED = "#D71920"
SLATE = "#716B70"
GOLD = "#C59636"
NAVY = INK
BLUE = "#5C5058"
ORANGE = GOLD
RED = MAYORA_RED
RED_FILL_95 = "rgba(215, 25, 32, 0.10)"
ORANGE_FILL_80 = "rgba(197, 150, 54, 0.20)"
GREEN = "#27815B"
GRID_COLOR = "#EAE5DF"

st.markdown(
    """
    <style>
    :root { --mayora-red: #D71920; --mayora-ink: #29262B; --mayora-paper: #F7F5F1; }
    .stApp, [data-testid="stAppViewContainer"] { background: var(--mayora-paper); color: var(--mayora-ink); }
    [data-testid="stHeader"] { background: transparent; }
    [data-testid="stSidebar"] { background: #252329; border-right: 1px solid #3A363D; }
    [data-testid="stSidebar"] * { color: #F7F4EF; }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color: #C9C2C8; }
    [data-testid="stSidebar"] [data-testid="stPageLink-NavLink"] { border-radius: 10px; margin: 3px 0; padding: 9px 12px; }
    [data-testid="stSidebar"] [data-testid="stPageLink-NavLink"] p { font-size: .98rem; }
    [data-testid="stSidebar"] a[aria-current="page"], [data-testid="stSidebar"] [aria-current="page"] { background: #D71920 !important; border-radius: 10px; color: #FFFFFF !important; }
    [data-testid="stSidebar"] a[aria-current="page"] *, [data-testid="stSidebar"] [aria-current="page"] * { color: #FFFFFF !important; font-weight: 700; }
    [data-testid="stSidebar"] hr { border-color: #48434A; }
    [data-testid="stSidebar"] img { width: auto; max-width: 100%; height: auto; border-radius: 0 !important; object-fit: contain !important; clip-path: none !important; background: transparent !important; }
    [data-testid="stSidebar"] [data-baseweb="select"] > div { background: #353139; border-color: #514B53; }
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] { color: #BEB8BD; }
    .block-container { max-width: 1480px; padding-top: 2rem; padding-bottom: 3rem; }
    h1, h2, h3 { color: var(--mayora-ink); letter-spacing: -.025em; }
    h1 { font-weight: 750; }
    [data-testid="stPlotlyChart"] { border-radius: 14px; overflow: hidden; }
    [data-testid="stVerticalBlockBorderWrapper"] { border-color: #EAE5DF; border-radius: 15px; }
    [data-testid="stExpander"] { background: #FFFFFF; border: 1px solid #EAE5DF; border-radius: 12px; }
    div.stButton > button, div.stDownloadButton > button { border-radius: 9px; }
    div.stDownloadButton > button { border-color: #D71920; color: #B5141A; }
    .brand-name { font-size: 1.02rem; font-weight: 760; letter-spacing: -.025em; color: #FFFFFF; line-height: 1.2; }
    .brand-sub { color: #C9C2C8; font-size: .76rem; margin-top: 4px; }
    .page-kicker { color: #B3181E; font-size: .76rem; font-weight: 750; letter-spacing: .12em; text-transform: uppercase; margin: 0 0 .35rem; }
    .page-description { color: #716B70; font-size: 1rem; margin-top: -.55rem; margin-bottom: 1.3rem; }
    .kpi-card { min-height: 132px; background: #FFFFFF; border: 1px solid #EAE5DF; border-radius: 14px; padding: 17px 19px 15px; box-shadow: 0 5px 18px rgba(41,38,43,.035); }
    .kpi-label { color: #716B70; font-size: .82rem; font-weight: 650; line-height: 1.3; }
    .kpi-value { color: #29262B; font-size: clamp(1.35rem, 1.9vw, 2rem); font-weight: 760; letter-spacing: -.035em; line-height: 1.2; margin-top: 12px; overflow-wrap: anywhere; }
    .kpi-detail { color: #8A8388; font-size: .79rem; line-height: 1.35; margin-top: 8px; }
    .scenario-card { min-height: 132px; box-sizing: border-box; background: #FFFFFF; border: 1px solid #EAE5DF; border-radius: 14px; padding: 17px 20px 15px; box-shadow: 0 5px 18px rgba(41,38,43,.035); }
    .scenario-period { color: #716B70; font-size: .82rem; font-weight: 700; }
    .scenario-range-main { color: #29262B; font-size: clamp(1.05rem, 1.35vw, 1.38rem); font-weight: 760; letter-spacing: -.025em; margin-top: 19px; white-space: nowrap; }
    .scenario-change { color: #716B70; font-size: .82rem; line-height: 1.4; margin-top: 9px; }
    .forecast-section-gap { height: 20px; }
    .section-label { color: #B3181E; font-size: .73rem; font-weight: 750; letter-spacing: .1em; text-transform: uppercase; }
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
        icon=":material/error:",
    )
    st.stop()
except Exception as exc:
    st.error(
        f"Terjadi kesalahan saat memuat data: {exc}",
        title="Gagal Memuat Data",
        icon=":material/warning:",
    )
    st.stop()


# ==============================================================================
# HEADER HALAMAN
# ==============================================================================
def render_page_header(section_title: str, section_desc: str) -> None:
    """Header ringkas untuk halaman aktif."""
    st.title(section_title)
    st.markdown(f'<div class="page-description">{html.escape(section_desc)}</div>', unsafe_allow_html=True)


def render_kpi_cards(items: list[tuple[str, str, str]]) -> None:
    """Kartu KPI dengan ruang cukup dan hierarki angka yang jelas."""
    columns = st.columns(len(items), gap="medium")
    for column, (label, value, detail) in zip(columns, items):
        card = (
            '<div class="kpi-card">'
            f'<div class="kpi-label">{html.escape(label)}</div>'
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

    render_kpi_cards(
        [
            ("Harga Penutupan", _format_rp(last_price), filtered["Date"].iloc[-1].strftime("Per %d %b %Y")),
            ("Perubahan Harian", f"{last_change:+.2f}%".replace(".", ","), "Terhadap penutupan sebelumnya"),
            ("Volatilitas 20 Hari", f"{vol_daily:.2f}%".replace(".", ","), "Simpangan baku return harian"),
            ("Volume Perdagangan", last_vol, filtered["Date"].iloc[-1].strftime("Sesi %d %b %Y")),
        ]
    )

    # Grafik 1 (Utama): Tren Harga Saham + Garis Rata-Rata 20 Hari
    with st.container(border=True):
        c_hdr, c_tgl = st.columns([3, 1], vertical_alignment="center")
        with c_hdr:
            st.markdown("**Tren Harga Saham**")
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
        st.markdown("**Imbal Hasil Harian (Daily Return)**")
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
        historical_view = filtered[["Date", "Open", "High", "Low", "Price", "Volume_Label", "Change_Pct"]].rename(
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
        st.dataframe(historical_view, hide_index=True, width="stretch", alt="Tabel data historis perdagangan saham MYOR")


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
            f'<div class="scenario-period">Horizon {days} hari bursa | {scenario["Estimasi Tanggal"].strftime("%d %b %Y")}</div>'
            f'<div class="scenario-range-main">{_format_rp(float(scenario["Batas_Bawah"]))} – {_format_rp(float(scenario["Batas_Atas"]))}</div>'
            f'<div class="scenario-change">{lower_change} s.d. {upper_change} dari harga terakhir</div>'
            '</div>'
        )
        column.markdown(card, unsafe_allow_html=True)

    st.markdown('<div class="forecast-section-gap"></div>', unsafe_allow_html=True)
    arima_view = arima_df.copy()
    with st.container(border=True):
        st.markdown("**Data Historis dan Proyeksi Harga**")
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
            st.markdown("**Rincian Proyeksi 14 Hari Bursa**")
        with b_col:
            st.download_button(
                label="Unduh CSV",
                data=disp_a.to_csv(index=False).encode("utf-8"),
                file_name="proyeksi_harga_myor.csv",
                mime="text/csv",
                icon=":material/download:",
                width="stretch",
                key="dl_arima_csv",
            )

        st.dataframe(
            disp_a,
            hide_index=True,
            width="stretch",
            column_config={
                "Estimasi Harga (Rp)": st.column_config.NumberColumn(format="%.2f"),
                "Batas Bawah 95% (Rp)": st.column_config.NumberColumn(format="%.2f"),
                "Batas Atas 95% (Rp)": st.column_config.NumberColumn(format="%.2f"),
            },
            alt="Tabel rincian proyeksi harga dan batas interval kepercayaan 95% untuk 14 hari bursa",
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

    render_kpi_cards(
        [
            ("Volatilitas Terkini", f"{last_sigma:.2f}%".replace(".", ","), "Volatilitas bergulir 20 hari"),
            ("Proyeksi Return Harian", f"{float(last_garch['Return_Forecast_Pct']):+.3f}%".replace(".", ","), f"Hari bursa ke-{garch_horizon}"),
            ("Proyeksi Volatilitas", f"{float(last_garch['Sigma_Forecast_Pct']):.2f}%".replace(".", ","), f"Per sesi · hari ke-{garch_horizon}"),
        ]
    )

    fc_dates_g = [last_date] + garch_view["Estimasi Tanggal"].tolist()
    fc_ret_pct = [last_ret] + garch_view["Return_Forecast_Pct"].tolist()
    fc_sig_pct = [last_sigma] + garch_view["Sigma_Forecast_Pct"].tolist()

    # 2 Grafik Utama Berdampingan
    col_l, col_r = st.columns(2)
    with col_l:
        with st.container(border=True):
            st.markdown(f"**Proyeksi Imbal Hasil Harian · {garch_horizon} Hari Bursa**")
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
            st.markdown(f"**Proyeksi Volatilitas Harian · {garch_horizon} Hari Bursa**")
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
            st.markdown(f"**Rincian Proyeksi Return dan Volatilitas · {garch_horizon} Hari Bursa**")
        with btn_g:
            st.download_button(
                label="Unduh CSV",
                data=disp_g.to_csv(index=False).encode("utf-8"),
                file_name="proyeksi_volatilitas_myor.csv",
                mime="text/csv",
                icon=":material/download:",
                width="stretch",
                key="dl_garch_csv",
            )

        st.dataframe(
            disp_g,
            hide_index=True,
            width="stretch",
            column_config={
                "Proyeksi Return Harian (%)": st.column_config.NumberColumn(format="%.4f%%"),
                "Proyeksi Volatilitas (%)": st.column_config.NumberColumn(format="%.4f%%"),
            },
            alt="Tabel rincian proyeksi return dan volatilitas harian saham MYOR",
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

with st.sidebar:
    logo_column, brand_column = st.columns([0.82, 2.5], vertical_alignment="center")
    if LOGO_FILE.exists():
        logo_column.image(str(LOGO_FILE), width=68)
    brand_column.markdown(
        '<div class="brand-name">Mayora | Saham &amp; Proyeksi</div><div class="brand-sub">Dasbor Analisis Saham MYOR</div>',
        unsafe_allow_html=True,
    )
    st.divider()
    st.page_link(pages[0], label="Ringkasan Pasar", icon=":material/home:")
    st.page_link(pages[1], label="Proyeksi Harga", icon=":material/trending_up:")
    st.page_link(pages[2], label="Analisis Volatilitas", icon=":material/show_chart:")
    st.divider()
    st.caption(
        f"Pembaruan data · {hist_df['Date'].iloc[-1].strftime('%d %b %Y')}\n\n"
        f"{len(hist_df)} hari bursa"
    )

current_page.run()