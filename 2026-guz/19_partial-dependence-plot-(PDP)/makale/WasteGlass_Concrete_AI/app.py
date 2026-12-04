
import os
import io
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.inspection import PartialDependenceDisplay

# =========================================================
# SAYFA AYARLARI
# =========================================================
st.set_page_config(
    page_title="WasteGlass Concrete AI",
    page_icon="🧪",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# =========================================================
# TASARIM
# =========================================================
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    #MainMenu, footer, header,
    [data-testid="stSidebar"],
    [data-testid="collapsedControl"] {
        display: none !important;
    }

    .stApp {
        background: #f4f7fb;
    }

    .block-container {
        max-width: 1500px;
        padding-top: 1.5rem;
        padding-bottom: 3rem;
    }

    .hero {
        background: linear-gradient(115deg, #102a43 0%, #176b68 100%);
        padding: 32px 38px;
        border-radius: 18px;
        color: white;
        margin-bottom: 25px;
        box-shadow: 0 8px 25px rgba(16,42,67,.12);
    }

    .hero h1 {
        color: white;
        font-size: 31px;
        font-weight: 800;
        margin: 0 0 8px 0;
    }

    .hero p {
        color: #d8eeee;
        font-size: 14px;
        margin: 0;
    }

    .section-title {
        color: #16324f;
        font-size: 23px;
        font-weight: 750;
        margin: 15px 0 5px 0;
    }

    .section-subtitle {
        color: #718096;
        font-size: 13px;
        margin-bottom: 22px;
    }

    div[data-testid="stMetric"] {
        background: white;
        border: 1px solid #e5ebf2;
        border-radius: 13px;
        padding: 18px 20px;
        box-shadow: 0 3px 12px rgba(25,45,70,.035);
    }

    div[data-testid="stMetricLabel"] {
        color: #718096;
        font-weight: 600;
    }

    div[data-testid="stMetricValue"] {
        color: #16324f;
        font-weight: 800;
    }

    .info-card {
        background: white;
        border: 1px solid #e5ebf2;
        border-radius: 14px;
        padding: 20px;
        min-height: 120px;
    }

    .info-card h4 {
        color: #176b68;
        font-size: 15px;
        margin: 0 0 9px 0;
    }

    .info-card p {
        color: #64748b;
        font-size: 13px;
        margin: 0;
        line-height: 1.6;
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background: white;
        border: 1px solid #e5ebf2;
        padding: 9px;
        border-radius: 13px;
        margin-bottom: 25px;
    }

    .stTabs [data-baseweb="tab"] {
        flex: 1;
        justify-content: center;
        height: 48px;
        border-radius: 9px;
        color: #526477;
        font-weight: 650;
        background: transparent;
    }

    .stTabs [aria-selected="true"] {
        background: #176b68 !important;
        color: white !important;
    }

    .stButton > button,
    .stDownloadButton > button {
        background: #176b68;
        color: white;
        border: none;
        border-radius: 9px;
        padding: 10px 20px;
        font-weight: 650;
    }

    .stButton > button:hover,
    .stDownloadButton > button:hover {
        background: #125653;
        color: white;
    }

    div[data-testid="stForm"] {
        background: white;
        border: 1px solid #e5ebf2;
        border-radius: 14px;
        padding: 22px;
    }

    .footer {
        text-align: center;
        color: #94a3b8;
        font-size: 12px;
        padding: 30px 0 5px 0;
    }

    hr {
        border-color: #e5ebf2;
    }
</style>
""", unsafe_allow_html=True)

# =========================================================
# DOSYA YOLLARI VE VERİ
# =========================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "concrete_data.csv")
MODEL_PATH = os.path.join(BASE_DIR, "models", "best_model.pkl")
RESULTS_PATH = os.path.join(BASE_DIR, "models", "model_results.csv")

FEATURES = [
    "PC_kg_m3",
    "GP_kg_m3",
    "GS_kg_m3",
    "Density_kg_m3",
    "Sand_kg_m3",
    "Basalt_kg_m3",
    "Water_kg_m3",
    "Curing_Duration_Days"
]

TARGET = "CS_MPa"

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

# =========================================================
# VERİ VE MODEL KONTROLÜ
# =========================================================
if not os.path.exists(DATA_PATH):
    st.error("Veri dosyası bulunamadı: data/concrete_data.csv")
    st.stop()

if not os.path.exists(MODEL_PATH):
    st.error("Model dosyası bulunamadı: models/best_model.pkl")
    st.info("Önce terminalden python train.py komutunu çalıştır.")
    st.stop()

df = load_data()
model = load_model()

missing_columns = [c for c in FEATURES + [TARGET] if c not in df.columns]

if missing_columns:
    st.error(f"Veri setinde eksik sütunlar var: {missing_columns}")
    st.stop()

X = df[FEATURES].copy()
y = df[TARGET].copy()

# Makale çalışmasındaki grup bazlı ayırma yaklaşımı
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_idx, test_idx = next(
    splitter.split(X, y, groups=df["Mix_ID"])
)

X_test = X.iloc[test_idx].copy()
y_test = y.iloc[test_idx].copy()

# Model performansını hesapla
try:
    predictions = model.predict(X_test)
    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)
except Exception as e:
    st.error(f"Model değerlendirme hatası: {e}")
    st.stop()

# =========================================================
# ÜST BANNER
# =========================================================
st.markdown("""
<div class="hero">
    <h1>WasteGlass Concrete AI</h1>
    <p>Atık cam katkılı betonlarda yapay zekâ destekli basınç dayanımı tahmini ve açıklanabilir analiz platformu</p>
</div>
""", unsafe_allow_html=True)

# =========================================================
# YATAY MENÜ
# =========================================================
tabs = st.tabs([
    "Genel Bakış",
    "Dayanım Tahmini",
    "XAI Analizi",
    "Model Performansı",
    "Veri Seti",
    "Raporlar"
])

# =========================================================
# 1. GENEL BAKIŞ
# =========================================================
with tabs[0]:

    st.markdown('<div class="section-title">Proje Genel Bakışı</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-subtitle">Atık cam katkılı beton verilerinin makine öğrenmesi ile incelenmesi</div>',
        unsafe_allow_html=True
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Toplam Gözlem", f"{len(df):,}")
    c2.metric("Karışım Sayısı", f"{df['Mix_ID'].nunique()}")
    c3.metric("Model R²", f"{r2:.4f}")
    c4.metric("RMSE", f"{rmse:.3f} MPa")

    st.write("")

    left, right = st.columns([1.35, 1])

    with left:
        st.markdown("#### Basınç Dayanımı Dağılımı")

        fig, ax = plt.subplots(figsize=(8, 4))
        sns.histplot(
            df[TARGET],
            bins=22,
            kde=True,
            ax=ax,
            color="#23847e"
        )
        ax.set_xlabel("Basınç Dayanımı (MPa)")
        ax.set_ylabel("Gözlem Sayısı")
        ax.set_title("Basınç Dayanımı Frekans Dağılımı")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with right:
        st.markdown("#### Projenin Amacı")

        st.markdown("""
        <div class="info-card">
            <h4>Yapay Zekâ ile Dayanım Tahmini</h4>
            <p>Beton bileşenleri ve kür süresi kullanılarak basınç dayanımının tahmin edilmesi.</p>
            <br>
            <h4>Model Karşılaştırması</h4>
            <p>Farklı makine öğrenmesi algoritmalarının tahmin performanslarının değerlendirilmesi.</p>
            <br>
            <h4>Açıklanabilir Yapay Zekâ</h4>
            <p>SHAP, PDP ve ICE yöntemleriyle model kararlarının ve değişken etkilerinin incelenmesi.</p>
        </div>
        """, unsafe_allow_html=True)

    st.write("")
    st.markdown("#### Veri Setindeki Değişkenler")

    variable_data = pd.DataFrame({
        "Değişken": FEATURES,
        "Açıklama": [
            "Portland çimentosu miktarı",
            "Atık cam tozu miktarı",
            "İri agrega miktarı",
            "Beton yoğunluğu",
            "Kum miktarı",
            "Bazalt miktarı",
            "Su miktarı",
            "Kür süresi"
        ],
        "Birim": ["kg/m³"] * 7 + ["Gün"]
    })

    st.dataframe(variable_data, use_container_width=True, hide_index=True)

# =========================================================
# 2. DAYANIM TAHMİNİ
# =========================================================
with tabs[1]:

    st.markdown('<div class="section-title">Beton Basınç Dayanımı Tahmini</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-subtitle">Karışım bileşenlerini girerek modelden tahmin alın.</div>',
        unsafe_allow_html=True
    )

    st.markdown("#### Karışım Bileşenleri")

    with st.form("prediction_form"):

        col1, col2, col3, col4 = st.columns(4)

        input_values = {}

        columns_for_input = [col1, col2, col3, col4]

        for i, feature in enumerate(FEATURES):
            column = columns_for_input[i % 4]

            minimum = float(df[feature].min())
            maximum = float(df[feature].max())
            median = float(df[feature].median())

            with column:
                input_values[feature] = st.number_input(
                    feature.replace("_", " "),
                    min_value=minimum,
                    max_value=maximum,
                    value=median,
                    step=1.0,
                    format="%.2f"
                )

        submitted = st.form_submit_button(
            "Basınç Dayanımını Tahmin Et",
            use_container_width=True
        )

    if submitted:

        input_df = pd.DataFrame([input_values], columns=FEATURES)

        try:
            result = float(model.predict(input_df)[0])

            st.markdown("---")
            st.markdown("#### Tahmin Sonucu")

            r1, r2, r3 = st.columns(3)

            r1.metric("Tahmini Basınç Dayanımı", f"{result:.2f} MPa")
            r2.metric("Model R²", f"{r2_score(y_test, predictions):.4f}")
            r3.metric("Model RMSE", f"{rmse:.2f} MPa")

            if result < df[TARGET].quantile(0.33):
                st.info("Tahmin edilen değer, veri setindeki alt dayanım aralığındadır.")
            elif result < df[TARGET].quantile(0.66):
                st.success("Tahmin edilen değer, veri setindeki orta dayanım aralığındadır.")
            else:
                st.success("Tahmin edilen değer, veri setindeki üst dayanım aralığındadır.")

            st.caption(
                "Bu sonuç makine öğrenmesi modelinin tahminidir; deneysel test sonucu veya mühendislik uygunluk onayı değildir."
            )

            st.session_state["last_prediction"] = {
                **input_values,
                "Predicted_CS_MPa": result
            }

        except Exception as e:
            st.error(f"Tahmin sırasında hata oluştu: {e}")

    if "last_prediction" in st.session_state:
        st.markdown("#### Son Tahminin Karışım Bilgileri")
        st.dataframe(
            pd.DataFrame([st.session_state["last_prediction"]]),
            use_container_width=True,
            hide_index=True
        )

# =========================================================
# 3. AÇIKLANABİLİR YAPAY ZEKÂ
# =========================================================
with tabs[2]:

    st.markdown('<div class="section-title">Açıklanabilir Yapay Zekâ Analizi</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-subtitle">Modelin tahminlerini hangi değişkenlerin nasıl etkilediğini inceleyin.</div>',
        unsafe_allow_html=True
    )

    xai_tabs = st.tabs([
        "SHAP",
        "PDP",
        "ICE",
        "Değişken Etkileri"
    ])

    # SHAP
    with xai_tabs[0]:

        st.markdown("#### SHAP Değişken Önem Analizi")
        st.write(
            "SHAP, her bir değişkenin model tahminine katkısını ölçerek model kararlarının açıklanmasını sağlar."
        )

        if st.button("SHAP Analizini Oluştur", key="shap_button"):

            try:
                import shap

                with st.spinner("SHAP değerleri hesaplanıyor..."):

                    sample = X_test.copy()
                    if len(sample) > 150:
                        sample = sample.sample(150, random_state=42)

                    explainer = shap.TreeExplainer(model)
                    shap_values = explainer.shap_values(sample)

                    if isinstance(shap_values, list):
                        shap_values = shap_values[0]

                    shap_values = np.asarray(shap_values)

                    importance = np.abs(shap_values).mean(axis=0)

                    shap_df = pd.DataFrame({
                        "Değişken": FEATURES,
                        "Ortalama Mutlak SHAP": importance
                    }).sort_values(
                        "Ortalama Mutlak SHAP",
                        ascending=False
                    )

                    st.markdown("##### Değişken Önem Sıralaması")
                    st.dataframe(
                        shap_df,
                        use_container_width=True,
                        hide_index=True
                    )

                    fig, ax = plt.subplots(figsize=(9, 5))
                    sns.barplot(
                        data=shap_df,
                        x="Ortalama Mutlak SHAP",
                        y="Değişken",
                        ax=ax,
                        color="#23847e"
                    )
                    ax.set_title("SHAP Değişken Önemleri")
                    fig.tight_layout()
                    st.pyplot(fig)
                    plt.close(fig)

                    st.markdown("##### SHAP Özet Grafiği")
                    plt.figure(figsize=(10, 6))
                    shap.summary_plot(
                        shap_values,
                        sample,
                        feature_names=FEATURES,
                        show=False
                    )
                    st.pyplot(plt.gcf(), clear_figure=True)
                    plt.close("all")

                    st.download_button(
                        "SHAP Sonuçlarını CSV İndir",
                        shap_df.to_csv(index=False).encode("utf-8-sig"),
                        file_name="shap_importance.csv",
                        mime="text/csv"
                    )

            except ImportError:
                st.error("SHAP paketi kurulu değil. Terminalde pip install shap komutunu çalıştır.")
            except Exception as e:
                st.error(f"SHAP analizi oluşturulamadı: {e}")

    # PDP
    with xai_tabs[1]:

        st.markdown("#### Partial Dependence Plot (PDP)")
        st.write(
            "PDP, bir değişkenin değerleri değişirken modelin ortalama tahmininin nasıl değiştiğini gösterir."
        )

        selected_pdp = st.selectbox(
            "İncelenecek değişken",
            FEATURES,
            key="pdp_feature"
        )

        if st.button("PDP Grafiğini Oluştur", key="pdp_button"):

            try:
                # ÖNEMLİ: PDP için tüm sayısal değişkenleri float'a dönüştür.
                X_pdp = X_test[FEATURES].astype(np.float64).copy()

                fig, ax = plt.subplots(figsize=(9, 5))

                PartialDependenceDisplay.from_estimator(
                    model,
                    X_pdp,
                    features=[selected_pdp],
                    kind="average",
                    grid_resolution=30,
                    ax=ax
                )

                ax.set_title(f"{selected_pdp} - Partial Dependence")
                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

            except Exception as e:
                st.error(f"PDP analizi oluşturulamadı: {e}")

    # ICE
    with xai_tabs[2]:

        st.markdown("#### Individual Conditional Expectation (ICE)")
        st.write(
            "ICE, aynı değişken değişiminin farklı gözlemler için model tahminlerini nasıl etkilediğini gösterir."
        )

        selected_ice = st.selectbox(
            "ICE değişkeni",
            FEATURES,
            key="ice_feature"
        )

        if st.button("ICE Grafiğini Oluştur", key="ice_button"):

            try:
                X_ice = X_test[FEATURES].astype(np.float64).copy()

                fig, ax = plt.subplots(figsize=(9, 5))

                PartialDependenceDisplay.from_estimator(
                    model,
                    X_ice,
                    features=[selected_ice],
                    kind="individual",
                    subsample=min(40, len(X_ice)),
                    random_state=42,
                    grid_resolution=25,
                    ax=ax
                )

                ax.set_title(f"{selected_ice} - ICE")
                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

            except Exception as e:
                st.error(f"ICE analizi oluşturulamadı: {e}")

    # DEĞİŞKEN ETKİLERİ
    with xai_tabs[3]:

        st.markdown("#### Değişken Dağılımları")

        selected_feature = st.selectbox(
            "Değişken seçin",
            FEATURES,
            key="feature_distribution"
        )

        fig, ax = plt.subplots(figsize=(9, 4))
        sns.scatterplot(
            data=df,
            x=selected_feature,
            y=TARGET,
            ax=ax,
            color="#23847e",
            alpha=0.75
        )
        ax.set_xlabel(selected_feature)
        ax.set_ylabel("Basınç Dayanımı (MPa)")
        ax.set_title(f"{selected_feature} ve Basınç Dayanımı İlişkisi")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

# =========================================================
# 4. MODEL PERFORMANSI
# =========================================================
with tabs[3]:

    st.markdown('<div class="section-title">Makine Öğrenmesi Model Performansı</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-subtitle">Modellerin tahmin performanslarını karşılaştırın.</div>',
        unsafe_allow_html=True
    )

    if os.path.exists(RESULTS_PATH):

        results = pd.read_csv(RESULTS_PATH)

        st.markdown("#### Model Karşılaştırma Tablosu")
        st.dataframe(
            results,
            use_container_width=True,
            hide_index=True
        )

        numeric_cols = results.select_dtypes(include=np.number).columns.tolist()

        metric_options = [
            col for col in numeric_cols
            if col.lower() in ["mae", "rmse", "r2", "r²"]
        ]

        if metric_options:

            selected_metric = st.selectbox(
                "Karşılaştırılacak performans ölçütü",
                metric_options
            )

            name_candidates = [
                col for col in results.columns
                if col.lower() in ["model", "model_name", "algorithm"]
            ]

            if name_candidates:

                name_col = name_candidates[0]

                plot_df = results.sort_values(
                    selected_metric,
                    ascending=(selected_metric.lower() != "r2" and selected_metric.lower() != "r²")
                )

                fig, ax = plt.subplots(figsize=(10, 5))
                sns.barplot(
                    data=plot_df,
                    x=name_col,
                    y=selected_metric,
                    ax=ax,
                    color="#23847e"
                )
                ax.set_title(f"Modellerin {selected_metric} Karşılaştırması")
                ax.tick_params(axis="x", rotation=20)
                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

    else:

        st.warning("Model sonuçları dosyası bulunamadı. Mevcut en iyi modelin performansı gösteriliyor.")

        performance = pd.DataFrame({
            "Ölçüt": ["MAE", "RMSE", "R²"],
            "Değer": [mae, rmse, r2]
        })

        st.dataframe(performance, use_container_width=True, hide_index=True)

    st.markdown("#### Test Verisi: Gerçek ve Tahmin Edilen Değerler")

    comparison = pd.DataFrame({
        "Gerçek Değer (MPa)": y_test.values,
        "Tahmin (MPa)": predictions
    })

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(
        comparison["Gerçek Değer (MPa)"],
        comparison["Tahmin (MPa)"],
        alpha=0.7,
        color="#23847e"
    )

    minimum = min(comparison.min())
    maximum = max(comparison.max())

    ax.plot(
        [minimum, maximum],
        [minimum, maximum],
        linestyle="--",
        color="#d97757"
    )

    ax.set_xlabel("Gerçek Basınç Dayanımı (MPa)")
    ax.set_ylabel("Tahmin Edilen Basınç Dayanımı (MPa)")
    ax.set_title("Gerçek ve Tahmin Edilen Değerler")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.download_button(
        "Tahmin Karşılaştırmasını İndir",
        comparison.to_csv(index=False).encode("utf-8-sig"),
        file_name="prediction_comparison.csv",
        mime="text/csv"
    )

# =========================================================
# 5. VERİ SETİ ANALİZİ
# =========================================================
with tabs[4]:

    st.markdown('<div class="section-title">Veri Seti Analizi</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-subtitle">Veri setinin yapısı, istatistikleri ve değişkenler arasındaki ilişkiler.</div>',
        unsafe_allow_html=True
    )

    d1, d2, d3, d4 = st.columns(4)

    d1.metric("Satır Sayısı", len(df))
    d2.metric("Sütun Sayısı", len(df.columns))
    d3.metric("Eksik Değer", int(df.isnull().sum().sum()))
    d4.metric("Tekil Karışım", df["Mix_ID"].nunique())

    st.markdown("#### Veri Seti Önizlemesi")
    st.dataframe(df.head(20), use_container_width=True, hide_index=True)

    st.markdown("#### Tanımlayıcı İstatistikler")
    st.dataframe(
        df[FEATURES + [TARGET]].describe().T,
        use_container_width=True
    )

    st.markdown("#### Korelasyon Matrisi")

    fig, ax = plt.subplots(figsize=(11, 7))
    correlation = df[FEATURES + [TARGET]].corr()

    sns.heatmap(
        correlation,
        annot=True,
        fmt=".2f",
        cmap="YlGnBu",
        linewidths=0.5,
        ax=ax
    )

    ax.set_title("Değişkenler Arası Korelasyon")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.markdown("#### Değişken Dağılımları")

    selected_hist = st.selectbox(
        "Dağılımı görüntülenecek değişken",
        FEATURES + [TARGET],
        key="hist_feature"
    )

    fig, ax = plt.subplots(figsize=(9, 4))
    sns.histplot(
        df[selected_hist],
        kde=True,
        bins=20,
        ax=ax,
        color="#23847e"
    )
    ax.set_title(f"{selected_hist} Dağılımı")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.download_button(
        "Veri Setini CSV Olarak İndir",
        df.to_csv(index=False).encode("utf-8-sig"),
        file_name="concrete_data.csv",
        mime="text/csv"
    )

# =========================================================
# 6. RAPORLAR
# =========================================================
with tabs[5]:

    st.markdown('<div class="section-title">Raporlama ve Dışa Aktarma</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-subtitle">Analiz sonuçlarını ve veri setini dışa aktarın.</div>',
        unsafe_allow_html=True
    )

    st.markdown("#### Model Performans Özeti")

    report = pd.DataFrame({
        "Performans Ölçütü": ["MAE", "RMSE", "R²"],
        "Sonuç": [mae, rmse, r2]
    })

    st.dataframe(report, use_container_width=True, hide_index=True)

    st.download_button(
        "Performans Raporunu CSV İndir",
        report.to_csv(index=False).encode("utf-8-sig"),
        file_name="model_performance_report.csv",
        mime="text/csv"
    )

    st.markdown("#### Test Tahminleri")

    st.download_button(
        "Gerçek-Tahmin Karşılaştırmasını İndir",
        comparison.to_csv(index=False).encode("utf-8-sig"),
        file_name="test_predictions.csv",
        mime="text/csv"
    )

    st.markdown("#### Proje Bilgisi")

    st.markdown("""
    <div class="info-card">
        <h4>WasteGlass Concrete AI</h4>
        <p>
        Bu uygulama, atık cam katkılı beton karışımlarının basınç dayanımını
        makine öğrenmesi yöntemleriyle tahmin etmek ve model davranışını
        açıklanabilir yapay zekâ teknikleriyle incelemek amacıyla geliştirilmiştir.
        </p>
        <br>
        <p><b>Hedef değişken:</b> CS_MPa</p>
        <p><b>Girdi değişkeni sayısı:</b> 8</p>
        <p><b>Veri seti:</b> 270 gözlem, 30 karışım</p>
        <p><b>Değerlendirme:</b> Grup bazlı eğitim-test ayrımı</p>
    </div>
    """, unsafe_allow_html=True)

# =========================================================
# ALT BİLGİ
# =========================================================
st.markdown("""
<div class="footer">
    WasteGlass Concrete AI | Machine Learning & Explainable AI
    <br>
    Research and Analysis Platform
</div>
""", unsafe_allow_html=True)
