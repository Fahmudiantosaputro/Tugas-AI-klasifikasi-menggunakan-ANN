# ============================================================
#  Teen Mental Health — ANN Classification (TensorFlow/Keras)
#  Streamlit App  |  1 file  |  Dataset: 1200 rows x 13 cols
# ============================================================

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import streamlit as st
import pandas as pd
import numpy as np
import datetime
import warnings
warnings.filterwarnings("ignore")

import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_curve, auc, accuracy_score
)
from imblearn.over_sampling import SMOTE

import tensorflow as tf
from tensorflow import keras

st.set_page_config(
    page_title="ANN — Teen Mental Health",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
  .stApp { background-color: #0e0e1a; }
  h1,h2,h3,h4 { color:#c4b5fd !important; }
  p, li, label { color:#cbd5e1; }
  .metric-card {
    background: linear-gradient(135deg,#1e1e2f,#252545);
    border:1px solid #3a3a5c; border-radius:12px;
    padding:18px; text-align:center; margin:4px;
  }
  .metric-value { font-size:2rem; font-weight:800; color:#a78bfa; }
  .metric-label { font-size:.82rem; color:#94a3b8; margin-top:4px; }
  .info-box {
    background:#1a1a2e; border-left:4px solid #a78bfa;
    border-radius:8px; padding:14px 18px; margin:10px 0; color:#e2e8f0;
  }
  [data-testid="stSidebar"] { background-color:#0d0d1a; }
</style>
""", unsafe_allow_html=True)

PLOT = dict(
    paper_bgcolor="#1a1a2e", plot_bgcolor="#1a1a2e",
    font=dict(color="#e2e8f0", family="Inter,sans-serif"),
    title_font=dict(color="#c4b5fd", size=15),
    legend=dict(bgcolor="rgba(0,0,0,0)"),
    xaxis=dict(gridcolor="#2a2a3e", tickfont=dict(color="#94a3b8")),
    yaxis=dict(gridcolor="#2a2a3e", tickfont=dict(color="#94a3b8")),
    colorway=["#a78bfa","#60a5fa","#34d399","#fbbf24","#f87171"],
)

DATASET_FILE = "Teen_Mental_Health_Dataset.xlsx"

@st.cache_data
def load_and_preprocess():
    df = pd.read_excel(DATASET_FILE)
    def t2h(v):
        if isinstance(v, datetime.time):
            return round(v.hour + v.minute / 60, 2)
        try: return float(v)
        except: return np.nan
    for c in ["daily_social_media_hours","sleep_hours","screen_time_before_sleep",
              "academic_performance","physical_activity"]:
        df[c] = df[c].apply(t2h)
    df_enc = df.copy()
    le = {}
    for col in ["gender","platform_usage","social_interaction_level"]:
        le[col] = LabelEncoder()
        df_enc[col] = le[col].fit_transform(df_enc[col].astype(str))
    FEATURES = [
        "age","gender","daily_social_media_hours","platform_usage",
        "sleep_hours","screen_time_before_sleep","academic_performance",
        "physical_activity","social_interaction_level",
        "stress_level","anxiety_level","addiction_level",
    ]
    X = df_enc[FEATURES].values
    y = df_enc["depression_label"].values
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    sm = SMOTE(random_state=42)
    X_train_r, y_train_r = sm.fit_resample(X_train, y_train)
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train_r)
    X_test_s  = scaler.transform(X_test)
    return df, df_enc, X_train_s, X_test_s, y_train_r, y_test, scaler, le, FEATURES

@st.cache_resource
def train_model(X_train_s, y_train_r):
    tf.random.set_seed(42)
    model = keras.Sequential([
        keras.layers.Dense(128, activation="relu", input_shape=(12,)),
        keras.layers.BatchNormalization(),
        keras.layers.Dropout(0.3),
        keras.layers.Dense(64, activation="relu"),
        keras.layers.BatchNormalization(),
        keras.layers.Dropout(0.3),
        keras.layers.Dense(32, activation="relu"),
        keras.layers.Dropout(0.2),
        keras.layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(
        optimizer=keras.optimizers.Adam(0.001),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    history = model.fit(
        X_train_s, y_train_r,
        epochs=60, batch_size=32,
        validation_split=0.15, verbose=0,
        callbacks=[keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True)],
    )
    return model, history

with st.sidebar:
    st.markdown("## 🧠 ANN Mental Health")
    st.markdown("---")
    page = st.radio("📌 Navigasi", [
        "🏠 Overview Dataset",
        "⚙️ Arsitektur ANN",
        "📈 Training & Evaluasi",
        "🔮 Prediksi Baru",
    ])
    st.markdown("---")
    st.caption("🔬 TensorFlow / Keras  |  SMOTE Oversampling")
    st.caption("📁 Dataset: 1200 rows × 13 cols")

with st.spinner("⏳ Memuat data dan melatih model ANN..."):
    (df, df_enc, X_train_s, X_test_s,
     y_train_r, y_test, scaler, le, FEATURES) = load_and_preprocess()
    model, history = train_model(X_train_s, y_train_r)

y_pred_prob = model.predict(X_test_s, verbose=0).flatten()
y_pred      = (y_pred_prob > 0.5).astype(int)
acc         = accuracy_score(y_test, y_pred)
cm          = confusion_matrix(y_test, y_pred)
report_dict = classification_report(
    y_test, y_pred,
    target_names=["Tidak Depresi","Depresi"],
    output_dict=True
)

LABEL_NAMES = {
    "age":"Usia","gender":"Gender","daily_social_media_hours":"Jam Sosmed/Hari",
    "platform_usage":"Platform","sleep_hours":"Jam Tidur",
    "screen_time_before_sleep":"Screen Sblm Tidur",
    "academic_performance":"Performa Akademik","physical_activity":"Aktivitas Fisik",
    "social_interaction_level":"Interaksi Sosial","stress_level":"Level Stres",
    "anxiety_level":"Level Kecemasan","addiction_level":"Level Kecanduan",
}

# ── PAGE 1: OVERVIEW ─────────────────────────────────────────
if page == "🏠 Overview Dataset":
    st.title("🏠 Overview Dataset — Teen Mental Health")
    st.markdown("Dataset berisi **1.200 data remaja** dengan 12 fitur dan 1 label klasifikasi (`depression_label`).")

    c1,c2,c3,c4 = st.columns(4)
    for col, val, label in [
        (c1, f"{len(df):,}", "Total Data"),
        (c2, "12", "Jumlah Fitur"),
        (c3, f"{df['depression_label'].sum()}", "Label Depresi (1)"),
        (c4, f"{(df['depression_label'].mean()*100):.1f}%", "Rasio Depresi"),
    ]:
        col.markdown(f'<div class="metric-card"><div class="metric-value">{val}</div>'
                     f'<div class="metric-label">{label}</div></div>', unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### 📋 Sample Data (5 baris pertama)")
    st.dataframe(df.head(), use_container_width=True)

    st.markdown("---")
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("#### ⚖️ Distribusi Label (Sebelum & Sesudah SMOTE)")
        dist = pd.concat([
            pd.DataFrame({"Label":["Tidak Depresi","Depresi"],"Jumlah":[1169,31],"Kondisi":"Sebelum SMOTE"}),
            pd.DataFrame({"Label":["Tidak Depresi","Depresi"],"Jumlah":[935,935],"Kondisi":"Sesudah SMOTE"}),
        ])
        fig = px.bar(dist, x="Label", y="Jumlah", color="Kondisi", barmode="group",
                     color_discrete_map={"Sebelum SMOTE":"#f87171","Sesudah SMOTE":"#34d399"},
                     text_auto=True)
        fig.update_layout(**PLOT)
        st.plotly_chart(fig, use_container_width=True)
        st.markdown('<div class="info-box">⚠️ <b>Imbalanced dataset</b>: hanya 2.6% label depresi. '
                    'Teknik <b>SMOTE</b> digunakan untuk menyeimbangkan kelas agar model tidak bias.</div>',
                    unsafe_allow_html=True)

    with col_b:
        st.markdown("#### 📊 Distribusi Fitur Numerik")
        feat_sel = st.selectbox("Pilih fitur:", [
            "daily_social_media_hours","sleep_hours","stress_level",
            "anxiety_level","addiction_level","age"
        ], format_func=lambda x: LABEL_NAMES.get(x,x))
        fig2 = px.histogram(df, x=feat_sel, color=df["depression_label"].astype(str),
                            color_discrete_map={"0":"#60a5fa","1":"#f87171"},
                            barmode="overlay", nbins=20,
                            labels={feat_sel: LABEL_NAMES.get(feat_sel,feat_sel),
                                    "color":"Label Depresi"})
        fig2.update_layout(**PLOT)
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown("---")
    st.markdown("### 🔥 Heatmap Korelasi Fitur Numerik")
    num_cols = ["age","daily_social_media_hours","sleep_hours","screen_time_before_sleep",
                "academic_performance","physical_activity","stress_level",
                "anxiety_level","addiction_level","depression_label"]
    corr = df[num_cols].corr().rename(index=LABEL_NAMES, columns=LABEL_NAMES)
    fig3 = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r",
                     zmin=-1, zmax=1, aspect="auto")
    fig3.update_layout(**PLOT, height=520)
    st.plotly_chart(fig3, use_container_width=True)

# ── PAGE 2: ARSITEKTUR ───────────────────────────────────────
elif page == "⚙️ Arsitektur ANN":
    st.title("⚙️ Arsitektur Jaringan Saraf Tiruan (ANN)")
    st.markdown('<div class="info-box">Model yang digunakan adalah <b>Multilayer Perceptron (MLP)</b> '
                '— terdiri dari <b>3 hidden layer</b> dengan BatchNormalization dan Dropout untuk mencegah overfitting.</div>',
                unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("### 📐 Struktur Layer")
        arch_data = {
            "Layer":["Input","Dense 1","BatchNorm 1","Dropout 1","Dense 2",
                     "BatchNorm 2","Dropout 2","Dense 3","Dropout 3","Output"],
            "Tipe":["—","Dense","BatchNormalization","Dropout","Dense",
                    "BatchNormalization","Dropout","Dense","Dropout","Dense"],
            "Unit/Rate":[12,128,"—","30%",64,"—","30%",32,"20%",1],
            "Aktivasi":["—","ReLU","—","—","ReLU","—","—","ReLU","—","Sigmoid"],
        }
        st.dataframe(pd.DataFrame(arch_data), use_container_width=True, hide_index=True)

    with col2:
        st.markdown("### 🔧 Konfigurasi Training")
        config_data = {
            "Parameter":["Optimizer","Learning Rate","Loss Function","Metric",
                         "Epochs (max)","Batch Size","Validation Split",
                         "Early Stopping","Oversampling"],
            "Nilai":["Adam","0.001","Binary Crossentropy","Accuracy",
                     "60","32","15%","Patience=10","SMOTE"],
        }
        st.dataframe(pd.DataFrame(config_data), use_container_width=True, hide_index=True)

    st.markdown("---")
    st.markdown("### 🧩 Visualisasi Arsitektur ANN")
    layers_info = [
        ("Input Layer",  12, "#60a5fa", "12 Fitur"),
        ("Hidden 1",      8, "#a78bfa", "128 Neuron | ReLU + BN + Drop"),
        ("Hidden 2",      6, "#a78bfa", "64 Neuron | ReLU + BN + Drop"),
        ("Hidden 3",      4, "#a78bfa", "32 Neuron | ReLU + Drop"),
        ("Output Layer",  1, "#34d399", "1 Neuron | Sigmoid"),
    ]
    fig_arch = go.Figure()
    xpos = [1, 2.5, 4, 5.5, 7]
    for i, (name, n, color, label) in enumerate(layers_info):
        dn = min(n, 10)
        ys = np.linspace(-(dn-1)/2, (dn-1)/2, dn)
        for y in ys:
            fig_arch.add_shape(type="circle",
                x0=xpos[i]-.18, y0=y-.15, x1=xpos[i]+.18, y1=y+.15,
                fillcolor=color, line_color=color, opacity=0.85)
        if i < len(layers_info)-1:
            nd = min(layers_info[i+1][1], 10)
            yn = np.linspace(-(nd-1)/2, (nd-1)/2, nd)
            for y1 in ys[:3]:
                for y2 in yn[:3]:
                    fig_arch.add_shape(type="line",
                        x0=xpos[i]+.18, y0=y1, x1=xpos[i+1]-.18, y1=y2,
                        line=dict(color="#3a3a5c", width=0.5))
        fig_arch.add_annotation(x=xpos[i], y=-(dn/2+1.2),
            text=f"<b>{name}</b><br>{label}", showarrow=False,
            font=dict(color="#94a3b8", size=10), align="center")
    fig_arch.update_layout(
        paper_bgcolor="#1a1a2e", plot_bgcolor="#1a1a2e",
        height=460, showlegend=False,
        xaxis=dict(visible=False, range=[0,8]),
        yaxis=dict(visible=False, range=[-9,7]),
        margin=dict(l=20,r=20,t=20,b=100)
    )
    st.plotly_chart(fig_arch, use_container_width=True)

    st.markdown("---")
    st.markdown("### 💡 Penjelasan Komponen")
    cols = st.columns(3)
    for c, title, desc in [
        (cols[0], "🔵 ReLU Activation",
         "Fungsi aktivasi yang mengubah nilai negatif menjadi 0. Cepat, efisien, dan tidak mengalami vanishing gradient — cocok untuk hidden layer."),
        (cols[1], "⚖️ BatchNormalization",
         "Normalisasi output setiap layer secara otomatis, menstabilkan training, dan mempercepat konvergensi model secara signifikan."),
        (cols[2], "🎲 Dropout",
         "Secara acak mematikan sebagian neuron saat training untuk mencegah overfitting, sehingga model lebih general."),
    ]:
        c.markdown(f'<div class="info-box"><b>{title}</b><br><br>{desc}</div>',
                   unsafe_allow_html=True)

# ── PAGE 3: EVALUASI ─────────────────────────────────────────
elif page == "📈 Training & Evaluasi":
    st.title("📈 Hasil Training & Evaluasi Model ANN")

    tn, fp, fn, tp = cm.ravel()
    precision = report_dict["Depresi"]["precision"]
    recall    = report_dict["Depresi"]["recall"]
    f1        = report_dict["Depresi"]["f1-score"]
    fpr_r, tpr_r, _ = roc_curve(y_test, y_pred_prob)
    roc_auc   = auc(fpr_r, tpr_r)

    cols = st.columns(5)
    for c, v, l in [
        (cols[0], f"{acc*100:.2f}%", "Accuracy"),
        (cols[1], f"{precision*100:.2f}%", "Precision (Depresi)"),
        (cols[2], f"{recall*100:.2f}%", "Recall (Depresi)"),
        (cols[3], f"{f1*100:.2f}%", "F1-Score (Depresi)"),
        (cols[4], f"{roc_auc:.4f}", "AUC-ROC"),
    ]:
        c.markdown(f'<div class="metric-card"><div class="metric-value">{v}</div>'
                   f'<div class="metric-label">{l}</div></div>', unsafe_allow_html=True)

    st.markdown("---")
    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown("#### 📉 Kurva Training & Validation")
        ep = list(range(1, len(history.history["loss"])+1))
        fig_loss = make_subplots(rows=1, cols=2, subplot_titles=["Loss","Accuracy"])
        for label, key, color in [("Train","loss","#a78bfa"),("Validation","val_loss","#f87171")]:
            fig_loss.add_trace(go.Scatter(x=ep, y=history.history[key],
                name=label, line=dict(color=color, width=2)), row=1, col=1)
        for label, key, color in [("Train","accuracy","#60a5fa"),("Validation","val_accuracy","#34d399")]:
            fig_loss.add_trace(go.Scatter(x=ep, y=history.history[key],
                name=label, line=dict(color=color, width=2)), row=1, col=2)
        fig_loss.update_layout(paper_bgcolor="#1a1a2e", plot_bgcolor="#1a1a2e",
            font=dict(color="#e2e8f0"), height=320,
            legend=dict(bgcolor="rgba(0,0,0,0)"))
        for i in [1,2]:
            fig_loss.update_xaxes(gridcolor="#2a2a3e", row=1, col=i)
            fig_loss.update_yaxes(gridcolor="#2a2a3e", row=1, col=i)
        st.plotly_chart(fig_loss, use_container_width=True)

    with col_b:
        st.markdown("#### 🧮 Confusion Matrix")
        cm_df = pd.DataFrame(cm,
            index=["Aktual: Tidak Depresi","Aktual: Depresi"],
            columns=["Prediksi: Tidak Depresi","Prediksi: Depresi"])
        fig_cm = px.imshow(cm_df, text_auto=True,
            color_continuous_scale=[[0,"#1a1a2e"],[0.5,"#5b4fcf"],[1,"#a78bfa"]],
            aspect="auto")
        fig_cm.update_layout(**PLOT, height=320)
        fig_cm.update_traces(textfont_size=20)
        st.plotly_chart(fig_cm, use_container_width=True)

    st.markdown("---")
    col_c, col_d = st.columns(2)

    with col_c:
        st.markdown("#### 📐 ROC Curve")
        fig_roc = go.Figure()
        fig_roc.add_trace(go.Scatter(x=fpr_r, y=tpr_r,
            fill="tozeroy", fillcolor="rgba(167,139,250,0.2)",
            line=dict(color="#a78bfa", width=2), name=f"AUC = {roc_auc:.4f}"))
        fig_roc.add_trace(go.Scatter(x=[0,1], y=[0,1],
            line=dict(color="#64748b", dash="dash"), name="Random"))
        fig_roc.update_layout(**PLOT, height=320,
            xaxis_title="False Positive Rate", yaxis_title="True Positive Rate")
        st.plotly_chart(fig_roc, use_container_width=True)

    with col_d:
        st.markdown("#### 📋 Classification Report")
        rep_rows = []
        for label in ["Tidak Depresi","Depresi","macro avg","weighted avg"]:
            row = report_dict.get(label, {})
            rep_rows.append({
                "Kelas": label,
                "Precision": f"{row.get('precision',0):.4f}",
                "Recall":    f"{row.get('recall',0):.4f}",
                "F1-Score":  f"{row.get('f1-score',0):.4f}",
                "Support":   int(row.get("support",0)),
            })
        st.dataframe(pd.DataFrame(rep_rows), use_container_width=True, hide_index=True)
        st.markdown(f'<div class="info-box">📊 <b>Interpretasi:</b><br>'
                    f'Akurasi <b>{acc*100:.2f}%</b>. AUC <b>{roc_auc:.4f}</b> — kemampuan diskriminasi '
                    f'{"sangat baik" if roc_auc > 0.8 else "cukup baik"}. '
                    f'F1-Score depresi <b>{f1:.4f}</b> — dipengaruhi ketidakseimbangan data asli.</div>',
                    unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("#### 🎯 Distribusi Probabilitas Prediksi")
    fig_prob = px.histogram(x=y_pred_prob, color=y_test.astype(str),
        color_discrete_map={"0":"#60a5fa","1":"#f87171"},
        nbins=30, barmode="overlay",
        labels={"x":"Probabilitas Depresi","color":"Label Aktual"},
        title="Distribusi Skor Probabilitas Model")
    fig_prob.add_vline(x=0.5, line_dash="dash", line_color="#fbbf24",
                       annotation_text="Threshold 0.5")
    fig_prob.update_layout(**PLOT)
    st.plotly_chart(fig_prob, use_container_width=True)

# ── PAGE 4: PREDIKSI ─────────────────────────────────────────
elif page == "🔮 Prediksi Baru":
    st.title("🔮 Prediksi Risiko Depresi — Input Manual")
    st.markdown("Masukkan data seorang remaja untuk memprediksi risiko depresi menggunakan model ANN.")

    st.markdown("---")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### 👤 Data Demografis & Kebiasaan")
        inp_age      = st.slider("🎂 Usia", 13, 19, 16)
        inp_gender   = st.selectbox("👫 Gender", ["male","female"])
        inp_platform = st.selectbox("📱 Platform Utama", ["Instagram","TikTok","Both"])
        inp_social   = st.selectbox("🤝 Tingkat Interaksi Sosial", ["low","medium","high"])
        inp_sm       = st.slider("📱 Jam Media Sosial/Hari", 1.0, 8.0, 4.0, 0.25)
        inp_sleep    = st.slider("😴 Jam Tidur/Malam", 4.0, 9.0, 7.0, 0.25)
    with col2:
        st.markdown("#### 🧠 Kondisi Mental & Fisik")
        inp_screen   = st.slider("🌙 Screen Time Sblm Tidur (jam)", 0.0, 4.0, 1.5, 0.25)
        inp_acad     = st.slider("📚 Performa Akademik (jam belajar/hari)", 0.0, 4.0, 2.0, 0.25)
        inp_phys     = st.slider("🏃 Aktivitas Fisik (jam/hari)", 0.0, 2.5, 1.0, 0.1)
        inp_stress   = st.slider("😤 Level Stres (1–10)", 1, 10, 5)
        inp_anxiety  = st.slider("😰 Level Kecemasan (1–10)", 1, 10, 5)
        inp_addict   = st.slider("🎮 Level Kecanduan (1–10)", 1, 10, 5)

    st.markdown("---")
    if st.button("🚀 Prediksi Sekarang", type="primary", use_container_width=True):
        enc_gender   = le["gender"].transform([inp_gender])[0]
        enc_platform = le["platform_usage"].transform([inp_platform])[0]
        enc_social   = le["social_interaction_level"].transform([inp_social])[0]
        raw   = np.array([[inp_age, enc_gender, inp_sm, enc_platform,
                           inp_sleep, inp_screen, inp_acad, inp_phys,
                           enc_social, inp_stress, inp_anxiety, inp_addict]])
        raw_s = scaler.transform(raw)
        prob  = float(model.predict(raw_s, verbose=0)[0][0])
        pred  = int(prob > 0.5)

        st.markdown("---")
        st.markdown("### 📊 Hasil Prediksi")
        col_r1, col_r2 = st.columns(2)
        with col_r1:
            if pred == 1:
                st.error(f"⚠️ **BERISIKO DEPRESI**  |  Probabilitas: **{prob*100:.1f}%**")
            else:
                st.success(f"✅ **TIDAK BERISIKO DEPRESI**  |  Prob. depresi: **{prob*100:.1f}%**")
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number", value=prob*100,
                title={"text":"Risiko Depresi (%)","font":{"color":"#c4b5fd","size":14}},
                number={"suffix":"%","font":{"color":"#e2e8f0","size":28}},
                gauge={"axis":{"range":[0,100],"tickcolor":"#64748b"},
                       "bar":{"color":"#a78bfa"},
                       "steps":[{"range":[0,30],"color":"#1a3a2a"},
                                 {"range":[30,60],"color":"#3a3010"},
                                 {"range":[60,100],"color":"#3a1010"}],
                       "threshold":{"line":{"color":"#f87171","width":3},"value":50}}
            ))
            fig_gauge.update_layout(paper_bgcolor="#1a1a2e",
                font=dict(color="#e2e8f0"), height=280)
            st.plotly_chart(fig_gauge, use_container_width=True)

        with col_r2:
            st.markdown("#### 📌 Ringkasan Input")
            summary = {
                "Usia":inp_age,"Gender":inp_gender,"Platform":inp_platform,
                "Jam Sosmed":f"{inp_sm} jam","Jam Tidur":f"{inp_sleep} jam",
                "Screen Sblm Tidur":f"{inp_screen} jam","Interaksi Sosial":inp_social,
                "Stres":f"{inp_stress}/10","Kecemasan":f"{inp_anxiety}/10",
                "Kecanduan":f"{inp_addict}/10",
            }
            st.dataframe(pd.DataFrame(summary.items(), columns=["Parameter","Nilai"]),
                         use_container_width=True, hide_index=True)

        st.markdown("---")
        st.markdown("#### 🔍 Analisis Faktor Risiko")
        risks = []
        if inp_sm    >= 6:   risks.append(("📱 Penggunaan media sosial tinggi", f"{inp_sm} jam/hari ≥ 6 jam"))
        if inp_sleep <= 5.5: risks.append(("😴 Jam tidur kurang", f"{inp_sleep} jam ≤ 5.5 jam"))
        if inp_stress  >= 7: risks.append(("😤 Level stres tinggi", f"{inp_stress}/10"))
        if inp_anxiety >= 7: risks.append(("😰 Level kecemasan tinggi", f"{inp_anxiety}/10"))
        if inp_addict  >= 7: risks.append(("🎮 Level kecanduan tinggi", f"{inp_addict}/10"))
        if inp_screen  >= 2: risks.append(("🌙 Screen time sblm tidur berlebih", f"{inp_screen} jam"))
        if inp_phys  <= 0.5: risks.append(("🏃 Aktivitas fisik sangat rendah", f"{inp_phys} jam/hari"))

        if risks:
            for r_title, r_desc in risks:
                st.markdown(f'<div class="info-box" style="border-left-color:#f87171">'
                            f'<b>{r_title}</b><br>{r_desc}</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="info-box" style="border-left-color:#34d399">'
                        '✅ <b>Tidak ada faktor risiko kritis.</b> Kebiasaan digital dan kondisi mental '
                        'remaja ini berada dalam rentang normal.</div>', unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### 📂 Prediksi Batch (Upload File)")
    uploaded = st.file_uploader("Upload file Excel/CSV dengan kolom yang sama", type=["xlsx","csv"])
    if uploaded:
        try:
            df_up = pd.read_excel(uploaded) if uploaded.name.endswith("xlsx") else pd.read_csv(uploaded)
            def t2h(v):
                if isinstance(v, datetime.time): return round(v.hour + v.minute/60, 2)
                try: return float(v)
                except: return np.nan
            for c in ["daily_social_media_hours","sleep_hours","screen_time_before_sleep",
                      "academic_performance","physical_activity"]:
                if c in df_up.columns: df_up[c] = df_up[c].apply(t2h)
            for col in ["gender","platform_usage","social_interaction_level"]:
                if col in df_up.columns:
                    df_up[col] = le[col].transform(df_up[col].astype(str))
            X_up   = df_up[FEATURES].values
            X_up_s = scaler.transform(X_up)
            probs_up = model.predict(X_up_s, verbose=0).flatten()
            df_up["Probabilitas_Depresi_%"] = np.round(probs_up * 100, 2)
            df_up["Prediksi"] = (probs_up > 0.5).astype(int).map({0:"Tidak Depresi",1:"Depresi"})
            st.success(f"✅ Berhasil memprediksi {len(df_up)} data!")
            st.dataframe(df_up[["Probabilitas_Depresi_%","Prediksi"]].head(20),
                         use_container_width=True)
        except Exception as e:
            st.error(f"❌ Error: {e}")
