import streamlit as st
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier, plot_importance
from sklearn.metrics import (accuracy_score, confusion_matrix, classification_report,
                            roc_auc_score, precision_score, recall_score, f1_score,
                            roc_curve, auc)
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Konfigurasi halaman
st.set_page_config(
    page_title="Customer Purchase Prediction",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main {
        padding: 0rem 1rem;
    }
    .stAlert {
        margin-top: 1rem;
    }
    h1 {
        color: #1f77b4;
        padding-bottom: 1rem;
    }
    h2 {
        color: #2c3e50;
        padding-top: 1rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    </style>
""", unsafe_allow_html=True)

# Inisialisasi session state
if 'df' not in st.session_state:
    st.session_state.df = None
if 'model_trained' not in st.session_state:
    st.session_state.model_trained = False
if 'xgb_model' not in st.session_state:
    st.session_state.xgb_model = None
if 'X_train_res' not in st.session_state:
    st.session_state.X_train_res = None
if 'y_train_res' not in st.session_state:
    st.session_state.y_train_res = None
if 'X_test' not in st.session_state:
    st.session_state.X_test = None
if 'y_test' not in st.session_state:
    st.session_state.y_test = None
if 'metrics' not in st.session_state:
    st.session_state.metrics = {}

# Sidebar
st.sidebar.title("🛒 Navigation")
page = st.sidebar.radio(
    "Pilih Halaman:",
    ["🏠 Home", "📊 Data Upload & EDA", "🤖 Model Training", "📈 Model Evaluation", "🔮 Prediction"]
)

st.sidebar.markdown("---")
st.sidebar.markdown("""
### 📌 Tentang Aplikasi
Aplikasi ini menggunakan **XGBoost** untuk memprediksi perilaku pembelian pelanggan.

**Fitur:**
- Upload & Analisis Data
- Training Model XGBoost
- Hyperparameter Tuning
- Evaluasi Model
- Prediksi Real-time
""")

# ============================================================================
# HALAMAN 1: HOME
# ============================================================================
if page == "🏠 Home":
    st.title("🛒 Sistem Prediksi Perilaku Pembelian Pelanggan")
    st.markdown("### Menggunakan Algoritma XGBoost (Extreme Gradient Boosting)")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.info("📊 **Analisis Data**\nEksplorasi dan visualisasi data pelanggan")
    
    with col2:
        st.success("🤖 **Machine Learning**\nModel XGBoost dengan akurasi tinggi")
    
    with col3:
        st.warning("🔮 **Prediksi**\nPrediksi perilaku pembelian real-time")
    
    st.markdown("---")
    
    st.markdown("""
    ## 🎯 Tujuan Aplikasi
    
    Aplikasi ini dirancang untuk membantu bisnis dalam:
    - 📈 Memahami pola perilaku pembelian pelanggan
    - 🎯 Mengidentifikasi pelanggan potensial
    - 💡 Membuat keputusan marketing yang data-driven
    - 🚀 Meningkatkan conversion rate
    
    ## 🔧 Teknologi yang Digunakan
    
    - **XGBoost**: Algoritma gradient boosting yang powerful
    - **SMOTE**: Handling imbalanced data
    - **Streamlit**: Framework web app interaktif
    - **Scikit-learn**: Library machine learning
    
    ## 📝 Cara Menggunakan
    
    1. **Upload Data**: Upload file CSV dataset pelanggan
    2. **Eksplorasi**: Analisis distribusi dan korelasi data
    3. **Training**: Latih model dengan hyperparameter tuning
    4. **Evaluasi**: Lihat performa model (accuracy, precision, recall)
    5. **Prediksi**: Input data pelanggan baru untuk prediksi
    
    ---
    
    ### 🚀 Mulai dengan navigasi sidebar di sebelah kiri!
    """)

# ============================================================================
# HALAMAN 2: DATA UPLOAD & EDA
# ============================================================================
elif page == "📊 Data Upload & EDA":
    st.title("📊 Data Upload & Exploratory Data Analysis")
    
    # Upload file
    uploaded_file = st.file_uploader("Upload Dataset CSV", type=['csv'])
    
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        st.session_state.df = df
        
        st.success(f"✅ Dataset berhasil dimuat! Dimensi: {df.shape[0]} baris × {df.shape[1]} kolom")
        
        # Tabs untuk berbagai analisis
        tab1, tab2, tab3, tab4 = st.tabs(["📋 Overview", "📊 Distribusi", "🔗 Korelasi", "📈 Kategorikal"])
        
        with tab1:
            st.subheader("Preview Data")
            st.dataframe(df.head(10), use_container_width=True)
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("Informasi Dataset")
                buffer = df.info()
                st.text(f"Shape: {df.shape}")
                st.text(f"Columns: {df.columns.tolist()}")
                
                st.subheader("Missing Values")
                missing = df.isnull().sum()
                if missing.sum() > 0:
                    st.warning("⚠️ Ada missing values!")
                    st.dataframe(missing[missing > 0])
                else:
                    st.success("✅ Tidak ada missing values!")
            
            with col2:
                st.subheader("Statistik Deskriptif")
                st.dataframe(df.describe(), use_container_width=True)
        
        with tab2:
            st.subheader("Distribusi Target Variable (Purchase Status)")
            
            target_counts = df['PurchaseStatus'].value_counts()
            
            col1, col2 = st.columns(2)
            
            with col1:
                # Plotly bar chart
                fig = go.Figure(data=[
                    go.Bar(
                        x=['No Purchase', 'Purchase'],
                        y=target_counts.values,
                        text=target_counts.values,
                        textposition='auto',
                        marker_color=['#ff9999', '#66b3ff']
                    )
                ])
                fig.update_layout(
                    title="Distribusi Purchase Status",
                    xaxis_title="Status",
                    yaxis_title="Jumlah",
                    height=400
                )
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                # Pie chart
                fig = go.Figure(data=[go.Pie(
                    labels=['No Purchase', 'Purchase'],
                    values=target_counts.values,
                    hole=.3,
                    marker_colors=['#ff9999', '#66b3ff']
                )])
                fig.update_layout(
                    title="Proporsi Purchase Status",
                    height=400
                )
                st.plotly_chart(fig, use_container_width=True)
            
            # Imbalance ratio
            imbalance_ratio = target_counts[0] / target_counts[1]
            st.metric("Imbalance Ratio", f"{imbalance_ratio:.2f}:1")
            if imbalance_ratio > 1.5:
                st.warning("⚠️ Dataset tidak seimbang! Akan ditangani dengan SMOTE.")
            else:
                st.success("✅ Dataset relatif seimbang.")
            
            st.subheader("Distribusi Fitur Numerik")
            
            numerical_cols = ['Age', 'AnnualIncome', 'NumberOfPurchases', 
                            'TimeSpentOnWebsite', 'DiscountsAvailed']
            
            selected_col = st.selectbox("Pilih Fitur:", numerical_cols)
            
            fig = px.histogram(df, x=selected_col, color='PurchaseStatus',
                             marginal="box", hover_data=df.columns,
                             color_discrete_map={0: '#ff9999', 1: '#66b3ff'},
                             labels={0: 'No Purchase', 1: 'Purchase'})
            fig.update_layout(height=500)
            st.plotly_chart(fig, use_container_width=True)
        
        with tab3:
            st.subheader("Correlation Heatmap")
            
            corr = df.corr()
            
            # Plotly heatmap
            fig = go.Figure(data=go.Heatmap(
                z=corr.values,
                x=corr.columns,
                y=corr.columns,
                colorscale='RdBu',
                zmid=0,
                text=corr.values,
                texttemplate='%{text:.2f}',
                textfont={"size": 10},
                colorbar=dict(title="Correlation")
            ))
            fig.update_layout(
                title="Correlation Matrix",
                height=600,
                width=800
            )
            st.plotly_chart(fig, use_container_width=True)
            
            st.subheader("Korelasi dengan Target")
            target_corr = df.corr()['PurchaseStatus'].sort_values(ascending=False)
            
            fig = go.Figure(go.Bar(
                x=target_corr.values,
                y=target_corr.index,
                orientation='h',
                marker_color=target_corr.values,
                marker_colorscale='RdBu',
                text=target_corr.values,
                texttemplate='%{text:.3f}',
                textposition='auto'
            ))
            fig.update_layout(
                title="Feature Correlation with Purchase Status",
                xaxis_title="Correlation",
                height=500
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with tab4:
            st.subheader("Analisis Fitur Kategorikal")
            
            col1, col2 = st.columns(2)
            
            with col1:
                # Gender
                gender_data = df.groupby(['Gender', 'PurchaseStatus']).size().reset_index(name='count')
                fig = px.bar(gender_data, x='Gender', y='count', color='PurchaseStatus',
                           barmode='group', 
                           labels={'Gender': 'Gender (0=Male, 1=Female)'},
                           color_discrete_map={0: '#ff9999', 1: '#66b3ff'})
                fig.update_layout(title="Purchase Status by Gender", height=400)
                st.plotly_chart(fig, use_container_width=True)
                
                # Loyalty Program
                loyalty_data = df.groupby(['LoyaltyProgram', 'PurchaseStatus']).size().reset_index(name='count')
                fig = px.bar(loyalty_data, x='LoyaltyProgram', y='count', color='PurchaseStatus',
                           barmode='group',
                           labels={'LoyaltyProgram': 'Loyalty Program (0=No, 1=Yes)'},
                           color_discrete_map={0: '#ff9999', 1: '#66b3ff'})
                fig.update_layout(title="Purchase Status by Loyalty Program", height=400)
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                # Product Category
                category_data = df.groupby(['ProductCategory', 'PurchaseStatus']).size().reset_index(name='count')
                fig = px.bar(category_data, x='ProductCategory', y='count', color='PurchaseStatus',
                           barmode='group',
                           color_discrete_map={0: '#ff9999', 1: '#66b3ff'})
                fig.update_layout(title="Purchase Status by Product Category", height=400)
                st.plotly_chart(fig, use_container_width=True)
    
    else:
        st.info("👆 Silakan upload file CSV untuk memulai analisis")
        st.markdown("""
        ### 📝 Format Dataset yang Dibutuhkan:
        
        Dataset harus memiliki kolom-kolom berikut:
        - `Age`: Usia pelanggan
        - `Gender`: Jenis kelamin (0=Male, 1=Female)
        - `AnnualIncome`: Pendapatan tahunan
        - `NumberOfPurchases`: Jumlah pembelian sebelumnya
        - `ProductCategory`: Kategori produk (0-4)
        - `TimeSpentOnWebsite`: Waktu di website (menit)
        - `LoyaltyProgram`: Program loyalitas (0=No, 1=Yes)
        - `DiscountsAvailed`: Jumlah diskon yang digunakan
        - `PurchaseStatus`: Target (0=No Purchase, 1=Purchase)
        """)

# ============================================================================
# HALAMAN 3: MODEL TRAINING
# ============================================================================
elif page == "🤖 Model Training":
    st.title("🤖 Model Training - XGBoost")
    
    if st.session_state.df is None:
        st.warning("⚠️ Silakan upload dataset terlebih dahulu di halaman Data Upload!")
    else:
        df = st.session_state.df
        
        st.info("📌 Proses training akan menggunakan SMOTE untuk handling imbalanced data")
        
        # Hyperparameter settings
        st.subheader("⚙️ Hyperparameter Settings")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            learning_rate = st.select_slider("Learning Rate", 
                                            options=[0.01, 0.05, 0.1, 0.2],
                                            value=0.1)
        
        with col2:
            max_depth = st.select_slider("Max Depth",
                                        options=[3, 5, 7, 9],
                                        value=5)
        
        with col3:
            n_estimators = st.select_slider("N Estimators",
                                           options=[50, 100, 200, 300],
                                           value=100)
        
        use_grid_search = st.checkbox("🔍 Gunakan Grid Search untuk Hyperparameter Tuning", value=False)
        
        if st.button("🚀 Train Model", type="primary"):
            with st.spinner("Training model... Mohon tunggu..."):
                
                # Preprocessing
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                status_text.text("📊 Memproses data...")
                progress_bar.progress(20)
                
                X = df.drop('PurchaseStatus', axis=1)
                y = df['PurchaseStatus']
                
                # Train-test split
                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, test_size=0.2, random_state=42, stratify=y
                )
                
                status_text.text("⚖️ Handling imbalanced data dengan SMOTE...")
                progress_bar.progress(40)
                
                # SMOTE
                sm = SMOTE(random_state=42)
                X_train_res, y_train_res = sm.fit_resample(X_train, y_train)
                
                # Save to session state
                st.session_state.X_train_res = X_train_res
                st.session_state.y_train_res = y_train_res
                st.session_state.X_test = X_test
                st.session_state.y_test = y_test
                
                if use_grid_search:
                    status_text.text("🔍 Melakukan Grid Search...")
                    progress_bar.progress(60)
                    
                    param_grid = {
                        'learning_rate': [0.01, 0.05, 0.1],
                        'max_depth': [3, 5, 7],
                        'n_estimators': [100, 200]
                    }
                    
                    grid_search = GridSearchCV(
                        estimator=XGBClassifier(objective='binary:logistic', 
                                              random_state=42, 
                                              eval_metric='logloss',
                                              use_label_encoder=False),
                        param_grid=param_grid,
                        scoring='accuracy',
                        cv=5,
                        n_jobs=-1
                    )
                    
                    grid_search.fit(X_train_res, y_train_res)
                    xgb_model = grid_search.best_estimator_
                    
                    st.success(f"✅ Best Parameters: {grid_search.best_params_}")
                    st.success(f"✅ Best CV Accuracy: {grid_search.best_score_*100:.2f}%")
                else:
                    status_text.text("🤖 Training XGBoost model...")
                    progress_bar.progress(60)
                    
                    xgb_model = XGBClassifier(
                        learning_rate=learning_rate,
                        max_depth=max_depth,
                        n_estimators=n_estimators,
                        objective='binary:logistic',
                        random_state=42,
                        eval_metric='logloss',
                        use_label_encoder=False
                    )
                    
                    xgb_model.fit(X_train_res, y_train_res)
                
                status_text.text("📊 Evaluating model...")
                progress_bar.progress(80)
                
                # Predictions
                y_pred = xgb_model.predict(X_test)
                y_prob = xgb_model.predict_proba(X_test)[:,1]
                
                # Metrics
                accuracy = accuracy_score(y_test, y_pred)
                precision = precision_score(y_test, y_pred)
                recall = recall_score(y_test, y_pred)
                f1 = f1_score(y_test, y_pred)
                roc_auc = roc_auc_score(y_test, y_prob)
                
                # Save to session state
                st.session_state.xgb_model = xgb_model
                st.session_state.model_trained = True
                st.session_state.metrics = {
                    'accuracy': accuracy,
                    'precision': precision,
                    'recall': recall,
                    'f1': f1,
                    'roc_auc': roc_auc,
                    'y_pred': y_pred,
                    'y_prob': y_prob
                }
                
                progress_bar.progress(100)
                status_text.text("✅ Training selesai!")
                
                st.success("🎉 Model berhasil dilatih!")
                
                # Display metrics
                st.subheader("📊 Performance Metrics")
                
                col1, col2, col3, col4, col5 = st.columns(5)
                
                col1.metric("Accuracy", f"{accuracy*100:.2f}%")
                col2.metric("Precision", f"{precision*100:.2f}%")
                col3.metric("Recall", f"{recall*100:.2f}%")
                col4.metric("F1-Score", f"{f1*100:.2f}%")
                col5.metric("ROC-AUC", f"{roc_auc:.4f}")
                
                # Cross-validation
                st.subheader("🔄 Cross-Validation (5-Fold)")
                cv_scores = cross_val_score(xgb_model, X_train_res, y_train_res, 
                                          cv=5, scoring='accuracy')
                st.write(f"Mean CV Accuracy: **{cv_scores.mean()*100:.2f}%** ± {cv_scores.std()*100:.2f}%")
        
        if st.session_state.model_trained:
            st.info("✅ Model sudah dilatih! Lihat hasil evaluasi di halaman Model Evaluation.")

# ============================================================================
# HALAMAN 4: MODEL EVALUATION
# ============================================================================
elif page == "📈 Model Evaluation":
    st.title("📈 Model Evaluation")
    
    if not st.session_state.model_trained:
        st.warning("⚠️ Model belum dilatih! Silakan train model terlebih dahulu.")
    else:
        metrics = st.session_state.metrics
        xgb_model = st.session_state.xgb_model
        X_test = st.session_state.X_test
        y_test = st.session_state.y_test
        y_pred = metrics['y_pred']
        y_prob = metrics['y_prob']
        
        # Metrics overview
        st.subheader("📊 Performance Metrics")
        
        col1, col2, col3, col4, col5 = st.columns(5)
        
        col1.metric("Accuracy", f"{metrics['accuracy']*100:.2f}%", 
                   delta=f"{(metrics['accuracy']-0.5)*100:.1f}%")
        col2.metric("Precision", f"{metrics['precision']*100:.2f}%")
        col3.metric("Recall", f"{metrics['recall']*100:.2f}%")
        col4.metric("F1-Score", f"{metrics['f1']*100:.2f}%")
        col5.metric("ROC-AUC", f"{metrics['roc_auc']:.4f}")
        
        st.markdown("---")
        
        # Tabs untuk berbagai evaluasi
        tab1, tab2, tab3, tab4 = st.tabs(["🎯 Classification Report", "📊 Confusion Matrix", 
                                          "📈 ROC Curve", "🔍 Feature Importance"])
        
        with tab1:
            st.subheader("Classification Report")
            
            report = classification_report(y_test, y_pred, 
                                         target_names=['No Purchase', 'Purchase'],
                                         output_dict=True)
            
            report_df = pd.DataFrame(report).transpose()
            st.dataframe(report_df.style.background_gradient(cmap='Blues'), 
                        use_container_width=True)
        
        with tab2:
            st.subheader("Confusion Matrix")
            
            cm = confusion_matrix(y_test, y_pred)
            
            fig = go.Figure(data=go.Heatmap(
                z=cm,
                x=['Predicted No', 'Predicted Yes'],
                y=['Actual No', 'Actual Yes'],
                text=cm,
                texttemplate='%{text}',
                textfont={"size": 20},
                colorscale='Blues',
                showscale=True
            ))
            fig.update_layout(
                title="Confusion Matrix",
                height=500,
                xaxis_title="Predicted",
                yaxis_title="Actual"
            )
            st.plotly_chart(fig, use_container_width=True)
            
            col1, col2 = st.columns(2)
            with col1:
                st.metric("True Negatives", cm[0,0])
                st.metric("False Positives", cm[0,1])
            with col2:
                st.metric("False Negatives", cm[1,0])
                st.metric("True Positives", cm[1,1])
        
        with tab3:
            st.subheader("ROC Curve")
            
            fpr, tpr, thresholds = roc_curve(y_test, y_prob)
            roc_auc_value = auc(fpr, tpr)
            
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=fpr, y=tpr,
                mode='lines',
                name=f'XGBoost (AUC = {roc_auc_value:.3f})',
                line=dict(color='#1f77b4', width=3)
            ))
            fig.add_trace(go.Scatter(
                x=[0, 1], y=[0, 1],
                mode='lines',
                name='Random Guess',
                line=dict(color='red', width=2, dash='dash')
            ))
            fig.update_layout(
                title=f'ROC Curve (AUC = {roc_auc_value:.3f})',
                xaxis_title='False Positive Rate',
                yaxis_title='True Positive Rate',
                height=500,
                hovermode='closest'
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with tab4:
            st.subheader("Feature Importance")
            
            feature_importance = pd.DataFrame({
                'Feature': X_test.columns,
                'Importance': xgb_model.feature_importances_
            }).sort_values('Importance', ascending=False)
            
            st.dataframe(feature_importance, use_container_width=True)
            
            fig = go.Figure(go.Bar(
                x=feature_importance['Importance'],
                y=feature_importance['Feature'],
                orientation='h',
                marker_color='steelblue',
                text=feature_importance['Importance'],
                texttemplate='%{text:.4f}',
                textposition='auto'
            ))
            fig.update_layout(
                title="Feature Importance",
                xaxis_title="Importance Score",
                yaxis_title="Features",
                height=500
            )
            st.plotly_chart(fig, use_container_width=True)

# ============================================================================
# HALAMAN 5: PREDICTION
# ============================================================================
elif page == "🔮 Prediction":
    st.title("🔮 Prediksi Perilaku Pembelian")
    
    if not st.session_state.model_trained:
        st.warning("⚠️ Model belum dilatih! Silakan train model terlebih dahulu.")
    else:
        st.info("📝 Masukkan data pelanggan untuk mendapatkan prediksi")
        
        col1, col2 = st.columns(2)
        
        with col1:
            age = st.number_input("Usia", min_value=18, max_value=100, value=35)
            gender = st.selectbox("Gender", options=[0, 1], 
                                format_func=lambda x: "Male" if x == 0 else "Female")
            annual_income = st.number_input("Pendapatan Tahunan ($)", 
                                          min_value=10000, max_value=200000, 
                                          value=75000, step=5000)
            num_purchases = st.number_input("Jumlah Pembelian Sebelumnya", 
                                          min_value=0, max_value=100, value=25)
        
        with col2:
            product_category = st.selectbox("Kategori Produk", 
                                          options=[0, 1, 2, 3, 4],
                                          format_func=lambda x: ['Electronics', 'Clothing', 
                                                                'Home', 'Beauty', 'Sports'][x])
            time_spent = st.number_input("Waktu di Website (menit)", 
                                       min_value=0, max_value=120, value=45)
            loyalty_program = st.selectbox("Program Loyalitas", options=[0, 1],
                                         format_func=lambda x: "No" if x == 0 else "Yes")
            discounts = st.number_input("Jumlah Diskon Digunakan", 
                                      min_value=0, max_value=20, value=5)
        
        if st.button("🎯 Predict", type="primary"):
            # Create dataframe
            new_customer = pd.DataFrame({
                'Age': [age],
                'Gender': [gender],
                'AnnualIncome': [annual_income],
                'NumberOfPurchases': [num_purchases],
                'ProductCategory': [product_category],
                'TimeSpentOnWebsite': [time_spent],
                'LoyaltyProgram': [loyalty_program],
                'DiscountsAvailed': [discounts]
            })
            
            # Prediction
            xgb_model = st.session_state.xgb_model
            prediction = xgb_model.predict(new_customer)[0]
            probability = xgb_model.predict_proba(new_customer)[0]
            
            st.markdown("---")
            st.subheader("🎯 Hasil Prediksi")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                if prediction == 1:
                    st.success("### ✅ AKAN MEMBELI")
                else:
                    st.error("### ❌ TIDAK MEMBELI")
            
            with col2:
                st.metric("Probability No Purchase", f"{probability[0]*100:.2f}%")
            
            with col3:
                st.metric("Probability Purchase", f"{probability[1]*100:.2f}%")
            
            # Probability gauge
            fig = go.Figure(go.Indicator(
                mode="gauge+number+delta",
                value=probability[1] * 100,
                domain={'x': [0, 1], 'y': [0, 1]},
                title={'text': "Purchase Probability"},
                delta={'reference': 50},
                gauge={
                    'axis': {'range': [None, 100]},
                    'bar': {'color': "darkblue"},
                    'steps': [
                        {'range': [0, 30], 'color': "lightgray"},
                        {'range': [30, 70], 'color': "gray"},
                        {'range': [70, 100], 'color': "darkgray"}
                    ],
                    'threshold': {
                        'line': {'color': "red", 'width': 4},
                        'thickness': 0.75,
                        'value': 50
                    }
                }
            ))
            fig.update_layout(height=300)
            st.plotly_chart(fig, use_container_width=True)
            
            # Rekomendasi
            st.subheader("💡 Rekomendasi")
            if prediction == 1:
                st.success("""
                **Pelanggan ini memiliki potensi tinggi untuk membeli!**
                
                Rekomendasi tindakan:
                - 🎯 Prioritaskan follow-up dengan pelanggan ini
                - 📧 Kirim penawaran khusus atau promo
                - 🎁 Tawarkan bundling produk
                - ⭐ Pastikan pengalaman checkout yang smooth
                """)
            else:
                st.warning("""
                **Pelanggan ini kemungkinan tidak akan membeli.**
                
                Rekomendasi tindakan:
                - 💰 Tawarkan diskon khusus untuk mendorong pembelian
                - 📱 Kirim reminder atau notifikasi produk
                - 🎁 Berikan insentif untuk pembelian pertama
                - 📊 Analisis lebih lanjut kebutuhan pelanggan
                """)

st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666;'>
    <p>Dibuat dengan ❤️ menggunakan Streamlit & XGBoost</p>
    <p>© 2024 Customer Purchase Prediction System</p>
</div>
""", unsafe_allow_html=True)