"""Aplikasi Web Streamlit untuk Klasifikasi Kematangan Buah Apel, Pisang, dan Mangga."""

from __future__ import annotations

import base64
from pathlib import Path
import html
from PIL import Image
import streamlit as st

from src.predictor import load_model_bundle, predict_image

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
ASSETS_DIR = BASE_DIR / "assets"
HERO_IMAGE_PATH = ASSETS_DIR / "hero_fruits.jpg"

st.set_page_config(
    page_title="Klasifikasi Kematangan Buah | Apel, Pisang & Mangga",
    page_icon="🥭",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(show_spinner=False)
def _load_image_base64(image_path: Path) -> str:
    """Konversi aset gambar menjadi base64 untuk disematkan ke CSS/HTML."""
    if not image_path.exists():
        return ""
    return base64.b64encode(image_path.read_bytes()).decode("ascii")


@st.cache_resource(show_spinner=False)
def _get_model_bundle():
    """Muat pipeline model SVM dan metadata sekali per sesi server."""
    return load_model_bundle(MODELS_DIR)


def _inject_custom_css(hero_b64: str) -> None:
    """Terapkan gaya visual organik yang terinspirasi dari kolase buah."""
    hero_bg = (
        f"url('data:image/jpeg;base64,{hero_b64}')"
        if hero_b64
        else "linear-gradient(135deg, #1B4332 0%, #D97706 100%)"
    )
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,600;9..144,700&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

        html, body, [class*="css"] {{
            font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
        }}

        .stApp {{
            background: radial-gradient(circle at top right, #FFF9EB 0%, #FAF6EE 55%, #F2EFE6 100%);
            color: #1C2B22;
        }}

        /* Perkecil padding atas bawaan Streamlit agar hero banner tampil proporsional */
        .block-container {{
            padding-top: 1.5rem;
            padding-bottom: 3rem;
            max-width: 1240px;
        }}

        /* Sidebar styling */
        section[data-testid="stSidebar"] {{
            background: linear-gradient(180deg, #F5EFE2 0%, #EFE7D6 100%);
            border-right: 1px solid #E4D7BF;
        }}

        /* Hero Banner menggunakan gambar kolase buah lampiran user */
        .fruit-hero {{
            position: relative;
            border-radius: 24px;
            overflow: hidden;
            min-height: 250px;
            padding: 2.2rem 2.5rem;
            margin-bottom: 1.6rem;
            background-image:
                linear-gradient(105deg, rgba(20, 48, 32, 0.90) 0%, rgba(27, 67, 50, 0.80) 48%, rgba(180, 83, 9, 0.56) 100%),
                {hero_bg};
            background-size: cover;
            background-position: center 42%;
            box-shadow: 0 18px 40px -18px rgba(27, 67, 50, 0.45);
            border: 1px solid rgba(255, 255, 255, 0.22);
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 2rem;
        }}

        .fruit-hero-content {{
            max-width: 760px;
            color: #FFFDF7;
        }}

        .hero-pill {{
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            padding: 0.36rem 0.9rem;
            border-radius: 999px;
            background: rgba(255, 253, 247, 0.16);
            backdrop-filter: blur(8px);
            border: 1px solid rgba(255, 253, 247, 0.28);
            font-size: 0.80rem;
            font-weight: 600;
            letter-spacing: 0.02em;
            color: #FEF3C7;
            margin-bottom: 0.85rem;
        }}

        .fruit-hero h1 {{
            font-family: 'Fraunces', Georgia, serif;
            font-size: clamp(1.85rem, 3.2vw, 2.65rem);
            font-weight: 700;
            line-height: 1.15;
            margin: 0 0 0.65rem 0;
            color: #FFFFFF;
            text-shadow: 0 2px 12px rgba(0, 0, 0, 0.25);
        }}

        .fruit-hero p {{
            font-size: 0.98rem;
            line-height: 1.6;
            margin: 0 0 1.2rem 0;
            color: #F4F1E8;
            max-width: 660px;
        }}

        .hero-chips {{
            display: flex;
            flex-wrap: wrap;
            gap: 0.55rem;
        }}

        .hero-chip {{
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            padding: 0.34rem 0.72rem;
            border-radius: 10px;
            font-size: 0.80rem;
            font-weight: 600;
            color: #FFFFFF;
            background: rgba(255, 255, 255, 0.14);
            border: 1px solid rgba(255, 255, 255, 0.24);
            backdrop-filter: blur(6px);
            white-space: nowrap;
        }}

        .hero-showcase-card {{
            width: 215px;
            flex-shrink: 0;
            background: rgba(255, 253, 247, 0.14);
            backdrop-filter: blur(10px);
            border: 1px solid rgba(255, 255, 255, 0.28);
            border-radius: 18px;
            padding: 0.65rem;
            text-align: center;
            color: #FFFDF7;
        }}

        .hero-showcase-card img {{
            width: 100%;
            height: 145px;
            object-fit: cover;
            border-radius: 12px;
            display: block;
            margin-bottom: 0.5rem;
        }}

        .hero-showcase-caption {{
            font-size: 0.76rem;
            font-weight: 600;
            color: #FEF3C7;
            letter-spacing: 0.01em;
        }}

        @media (max-width: 900px) {{
            .hero-showcase-card {{
                display: none;
            }}
            .fruit-hero {{
                padding: 1.6rem 1.4rem;
            }}
        }}

        /* Surface cards */
        .orchard-card {{
            background: #FFFFFF;
            border-radius: 20px;
            border: 1px solid #E7DCC6;
            padding: 1.35rem 1.45rem;
            box-shadow: 0 10px 26px -18px rgba(45, 58, 45, 0.25);
            margin-bottom: 1rem;
        }}

        .section-title {{
            font-family: 'Fraunces', Georgia, serif;
            font-size: 1.25rem;
            font-weight: 700;
            color: #1B4332;
            margin: 0 0 0.25rem 0;
            display: flex;
            align-items: center;
            gap: 0.5rem;
        }}

        .section-subtitle {{
            font-size: 0.88rem;
            color: #5C6B61;
            margin: 0 0 1rem 0;
        }}

        /* Prediction result card */
        .result-banner {{
            border-radius: 20px;
            padding: 1.45rem 1.55rem;
            background: linear-gradient(135deg, #FFFFFF 0%, #FFFBF2 100%);
            border: 1px solid #E5D6B8;
            box-shadow: 0 14px 30px -20px rgba(180, 83, 9, 0.35);
            margin-bottom: 1rem;
        }}

        .result-header {{
            display: flex;
            align-items: flex-start;
            justify-content: space-between;
            gap: 1rem;
            flex-wrap: wrap;
        }}

        .result-fruit-title {{
            font-family: 'Fraunces', Georgia, serif;
            font-size: 1.75rem;
            font-weight: 700;
            color: #1B4332;
            line-height: 1.15;
            margin: 0.2rem 0 0.35rem 0;
        }}

        .ripeness-badge {{
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            padding: 0.38rem 0.85rem;
            border-radius: 999px;
            font-size: 0.85rem;
            font-weight: 700;
        }}

        .confidence-pill {{
            text-align: right;
            background: #F4EFE4;
            border: 1px solid #E3D6BE;
            border-radius: 14px;
            padding: 0.55rem 0.9rem;
        }}

        .confidence-pill .label {{
            font-size: 0.72rem;
            font-weight: 600;
            color: #637067;
            text-transform: uppercase;
            letter-spacing: 0.03em;
        }}

        .confidence-pill .val {{
            font-size: 1.35rem;
            font-weight: 700;
            color: #1B4332;
        }}

        .recommendation-box {{
            margin-top: 1rem;
            background: #F3F8F4;
            border-left: 4px solid #2D6A4F;
            border-radius: 12px;
            padding: 0.85rem 1rem;
            font-size: 0.90rem;
            line-height: 1.55;
            color: #21382B;
        }}

        /* Score bars */
        .score-row {{
            margin-bottom: 0.62rem;
        }}

        .score-row-top {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            font-size: 0.86rem;
            margin-bottom: 0.22rem;
        }}

        .score-track {{
            width: 100%;
            height: 9px;
            border-radius: 999px;
            background: #EFE9DC;
            overflow: hidden;
        }}

        .score-fill {{
            height: 100%;
            border-radius: 999px;
            transition: width 0.35s ease;
        }}

        /* Ready state fruit grid */
        .fruit-guide-grid {{
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 0.8rem;
            margin-top: 0.85rem;
        }}

        @media (max-width: 768px) {{
            .fruit-guide-grid {{
                grid-template-columns: 1fr;
            }}
        }}

        .fruit-guide-item {{
            border-radius: 16px;
            padding: 1rem;
            border: 1px solid #E8DEC9;
            background: #FFFDF9;
        }}

        .fruit-guide-item h4 {{
            margin: 0 0 0.35rem 0;
            font-size: 1rem;
            color: #1B4332;
        }}

        .fruit-guide-item p {{
            margin: 0;
            font-size: 0.82rem;
            color: #5C6B61;
            line-height: 1.45;
        }}

        .stage-legend {{
            display: flex;
            flex-wrap: wrap;
            gap: 0.5rem;
            margin-top: 1rem;
        }}

        .sidebar-thumb {{
            border-radius: 16px;
            overflow: hidden;
            border: 2px solid #DFD1B7;
            margin-bottom: 0.85rem;
            box-shadow: 0 8px 18px -12px rgba(27, 67, 50, 0.35);
        }}

        .sidebar-thumb img {{
            width: 100%;
            height: 135px;
            object-fit: cover;
            display: block;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_hero_banner(hero_b64: str) -> None:
    """Tampilkan hero banner bertema buah sesuai lampiran gambar user."""
    showcase_html = ""
    if hero_b64:
        showcase_html = f"""
        <div class="hero-showcase-card">
            <img src="data:image/jpeg;base64,{hero_b64}" alt="Referensi Buah Segar" />
            <div class="hero-showcase-caption">Apel • Pisang • Mangga</div>
        </div>
        """

    st.markdown(
        f"""
        <div class="fruit-hero">
            <div class="fruit-hero-content">
                <div class="hero-pill">🌿 Citra Digital &amp; Visi Komputer • SVM Classifier</div>
                <h1>Klasifikasi Kematangan Buah</h1>
                <p>
                    Unggah foto buah <strong>Apel</strong>, <strong>Pisang</strong>, atau <strong>Mangga</strong>
                    untuk mendeteksi tingkat kematangan secara otomatis ke dalam 9 kelas
                    (<em>Mentah</em>, <em>Matang</em>, dan <em>Terlalu Matang</em>) berbasis fitur warna
                    HSV/RGB serta tekstur GLCM.
                </p>
                <div class="hero-chips">
                    <span class="hero-chip">🍎 Apel (3 Kelas)</span>
                    <span class="hero-chip">🍌 Pisang (3 Kelas)</span>
                    <span class="hero-chip">🥭 Mangga (3 Kelas)</span>
                </div>
            </div>
            {showcase_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_sidebar(hero_b64: str) -> float:
    """Bangun sidebar berisi pengaturan crop dan panduan foto."""
    with st.sidebar:
        if hero_b64:
            st.markdown(
                f"""
                <div class="sidebar-thumb">
                    <img src="data:image/jpeg;base64,{hero_b64}" alt="Tema Buah Segar" />
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("### ⚙️ Pengaturan Analisis")
        use_center_crop = st.toggle(
            "Fokus Tengah (Center Crop)",
            value=False,
            help="Aktifkan jika foto buah memiliki latar belakang yang luas agar ekstraksi lebih terfokus pada buah di tengah frame.",
        )
        crop_ratio = 1.0
        if use_center_crop:
            crop_pct = st.slider(
                "Persentase Area Tengah (%)",
                min_value=45,
                max_value=95,
                value=75,
                step=5,
            )
            crop_ratio = crop_pct / 100.0

        st.divider()
        st.markdown("### 📸 Tips Foto Terbaik")
        st.markdown(
            "- Gunakan **1 objek buah** dominan di tengah frame.\n"
            "- Pastikan pencahayaan **merata & cukup terang**.\n"
            "- Hindari latar belakang yang warna kulitnya mirip buah."
        )

    return crop_ratio


def _bar_color_for_class(raw_label: str, is_top: bool) -> str:
    """Pilih warna progress bar harmonis sesuai jenis buah dan status pemenang."""
    if is_top:
        if raw_label.endswith("unripe"):
            return "linear-gradient(90deg, #2D6A4F, #52B788)"
        if raw_label.endswith("ripe"):
            return "linear-gradient(90deg, #D97706, #F59E0B)"
        return "linear-gradient(90deg, #BE123C, #E11D48)"
    return "linear-gradient(90deg, #C9BFA9, #DED5C2)"


def _render_ready_state() -> None:
    """Tampilan awal di panel kanan sebelum gambar diunggah."""
    st.markdown(
        """
        <div class="orchard-card">
            <div class="section-title">🥝 Siap Menganalisis Buah Anda</div>
            <p class="section-subtitle">
                Unggah foto buah atau ambil langsung dari kamera di panel sebelah kiri.
                Sistem akan mengekstrak 25 fitur citra dan menentukan jenis beserta tingkat kematangannya.
            </p>
            <div class="fruit-guide-grid">
                <div class="fruit-guide-item" style="border-top: 4px solid #C81E3A;">
                    <h4>🍎 Apel</h4>
                    <p>Mendeteksi apel hijau mentah, apel merah/kuning matang, hingga apel terlalu matang dengan bercak gelap.</p>
                </div>
                <div class="fruit-guide-item" style="border-top: 4px solid #EAB308;">
                    <h4>🍌 Pisang</h4>
                    <p>Membedakan kulit hijau berpati, kuning cerah siap konsumsi, serta kulit berbintik cokelat.</p>
                </div>
                <div class="fruit-guide-item" style="border-top: 4px solid #EA580C;">
                    <h4>🥭 Mangga</h4>
                    <p>Mengenali mangga hijau muda, kuning-oranye matang harum, hingga kondisi lewat matang.</p>
                </div>
            </div>
            <div class="stage-legend">
                <span class="ripeness-badge" style="background:#DCFCE7; color:#166534;">🟢 Unripe / Mentah</span>
                <span class="ripeness-badge" style="background:#FEF3C7; color:#B45309;">🟡 Ripe / Matang Optimal</span>
                <span class="ripeness-badge" style="background:#FFE4E6; color:#9F1239;">🔴 Overripe / Terlalu Matang</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_prediction_panel(result) -> None:
    """Tampilkan kartu hasil prediksi utama serta distribusi skor 9 kelas."""
    info = result.display_info
    safe_summary = html.escape(info.summary)
    safe_rec = html.escape(info.recommendation)

    st.markdown(
        f"""
        <div class="result-banner">
            <div class="result-header">
                <div>
                    <span class="ripeness-badge" style="background:{info.badge_bg}; color:{info.badge_color};">
                        {info.ripeness_label}
                    </span>
                    <div class="result-fruit-title">{info.fruit_emoji} {info.fruit_name}</div>
                    <div style="font-size:0.84rem; color:#6B786F;">
                        Label Model: <code>{info.raw_label}</code>
                    </div>
                </div>
                <div class="confidence-pill">
                    <div class="label">Skor Relatif SVM</div>
                    <div class="val">{result.relative_confidence:.1f}%</div>
                </div>
            </div>
            <p style="margin:0.85rem 0 0 0; font-size:0.93rem; line-height:1.55; color:#2C3E32;">
                {safe_summary}
            </p>
            <div class="recommendation-box">
                <strong>💡 Saran Penyimpanan &amp; Konsumsi:</strong><br/>
                {safe_rec}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    bars_html = []
    for idx, row in result.scores_df.iterrows():
        is_top = idx == 0
        pct = float(row["Skor Relatif (%)"])
        svm_val = float(row["Skor SVM"])
        raw_cls = str(row["Kelas"])
        label_txt = f"{row['Buah']} · {row['Tingkat Kematangan']}"
        weight_style = "font-weight:700; color:#1B4332;" if is_top else "font-weight:500; color:#4A5950;"
        fill_bg = _bar_color_for_class(raw_cls, is_top=is_top)
        bars_html.append(
            f'<div class="score-row">'
            f'<div class="score-row-top">'
            f'<span style="{weight_style}">{html.escape(label_txt)}</span>'
            f'<span style="{weight_style}">{pct:.1f}% <span style="color:#859189; font-weight:400;">({svm_val:.2f})</span></span>'
            f'</div>'
            f'<div class="score-track">'
            f'<div class="score-fill" style="width:{min(max(pct, 2.0), 100.0):.1f}%; background:{fill_bg};"></div>'
            f'</div>'
            f'</div>'
        )

    ranking_html = (
        '<div class="orchard-card">'
        '<div class="section-title">📊 Peringkat Skor 9 Kelas</div>'
        '<p class="section-subtitle">'
        'Perbandingan skor relatif (normalisasi softmax dari <em>decision function</em> OvR SVM).'
        '</p>'
        + "".join(bars_html)
        + "</div>"
    )
    st.markdown(ranking_html, unsafe_allow_html=True)


def main() -> None:
    """Entry point utama aplikasi Streamlit."""
    hero_b64 = _load_image_base64(HERO_IMAGE_PATH)
    _inject_custom_css(hero_b64)

    try:
        model, _ = _get_model_bundle()
    except Exception as exc:
        st.error(f"Gagal memuat model dari `{MODELS_DIR}`: {exc}")
        st.stop()

    _render_hero_banner(hero_b64)
    crop_ratio = _render_sidebar(hero_b64)

    col_input, col_result = st.columns([1.0, 1.15], gap="large")
    selected_image: Image.Image | None = None
    source_name = ""

    with col_input:
        st.markdown(
            """
            <div class="orchard-card">
                <div class="section-title">📷 Input Citra Buah</div>
                <p class="section-subtitle">Pilih metode unggah berkas atau kamera langsung.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        tab_upload, tab_cam = st.tabs(["📁 Unggah Gambar", "📸 Kamera"])

        with tab_upload:
            uploaded = st.file_uploader(
                "Pilih foto buah (JPG, JPEG, PNG, WEBP)",
                type=["jpg", "jpeg", "png", "webp"],
                label_visibility="collapsed",
            )
            if uploaded is not None:
                selected_image = Image.open(uploaded)
                source_name = uploaded.name

        with tab_cam:
            captured = st.camera_input("Ambil foto buah menggunakan kamera")
            if captured is not None:
                selected_image = Image.open(captured)
                source_name = "kamera_langsung.jpg"

        if selected_image is not None:
            st.image(
                selected_image,
                caption=f"Pratinjau: {source_name} ({selected_image.width} × {selected_image.height} px)",
                width="stretch",
            )

    with col_result:
        if selected_image is None:
            _render_ready_state()
        else:
            with st.spinner("Mengekstrak fitur warna & tekstur lalu mengklasifikasikan..."):
                result = predict_image(model, selected_image, center_crop_ratio=crop_ratio)

            _render_prediction_panel(result)


if __name__ == "__main__":
    main()
