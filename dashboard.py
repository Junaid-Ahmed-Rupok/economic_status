import streamlit as st
import joblib
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

# Dashboard title
st.title("📊 Economic Development Dashboard")
st.write("Analysis and insights from economic development data")

# Load data
@st.cache_data
def load_data():
    try:
        model = joblib.load('model.pkl')
        features = joblib.load('best_features.pkl')
        model_info = joblib.load('model_info.pkl')
        df = joblib.load('cleaned_df.pkl')
        return model, features, model_info, df
    except:
        st.error("Could not load data files")
        return None, None, None, None

model, features, model_info, df = load_data()

if df is not None:
    # Key Metrics Row
    st.header("📈 Key Metrics")
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        total_countries = len(df)
        st.metric("Total Countries", total_countries)
    
    with col2:
        if 'Status' in df.columns:
            developed = (df['Status'] == 1).sum()
            st.metric("Developed Countries", developed)
    
    with col3:
        if 'Status' in df.columns:
            developing = (df['Status'] == 0).sum()
            st.metric("Developing Countries", developing)
    
    with col4:
        if model_info:
            accuracy = model_info.get('cv_score', 0)
            st.metric("Model Accuracy", f"{accuracy:.1%}")
    
    # Charts Row
    st.header("📊 Data Analysis")
    
    if 'Status' in df.columns:
        col1, col2 = st.columns(2)
        
        with col1:
            # Country distribution pie chart
            status_counts = df['Status'].value_counts()
            labels = ['Developing', 'Developed']
            values = [status_counts.get(0, 0), status_counts.get(1, 0)]
            
            fig = px.pie(values=values, names=labels, title="Country Development Status")
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Feature importance chart (if available)
            if model and hasattr(model, 'feature_importances_'):
                importance_df = pd.DataFrame({
                    'Feature': [f.replace('_', ' ').title() for f in features[:8]],
                    'Importance': model.feature_importances_[:8]
                })
                fig = px.bar(importance_df, x='Importance', y='Feature', 
                           orientation='h', title="Top Feature Importance")
                st.plotly_chart(fig, use_container_width=True)
    
    # Data distribution charts
    st.header("📈 Feature Distributions")
    
    if len(features) > 0:
        # Select a feature to analyze
        selected_feature = st.selectbox("Select feature to analyze:", 
                                      [f for f in features if f in df.columns])
        
        if selected_feature and 'Status' in df.columns:
            col1, col2 = st.columns(2)
            
            with col1:
                # Histogram by development status
                fig = px.histogram(df, x=selected_feature, 
                                 color=df['Status'].map({0: 'Developing', 1: 'Developed'}),
                                 title=f"Distribution of {selected_feature.replace('_', ' ').title()}")
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                # Box plot comparison
                df_plot = df.copy()
                df_plot['Development Status'] = df_plot['Status'].map({0: 'Developing', 1: 'Developed'})
                fig = px.box(df_plot, x='Development Status', y=selected_feature,
                           title=f"{selected_feature.replace('_', ' ').title()} by Development Status")
                st.plotly_chart(fig, use_container_width=True)
    
    # Summary statistics table
    st.header("📋 Summary Statistics")
    if len(features) > 0:
        summary_features = [f for f in features[:6] if f in df.columns]
        if summary_features:
            summary_stats = df[summary_features].describe().round(2)
            st.dataframe(summary_stats, use_container_width=True)
    
    # Sample data table
    st.header("📄 Sample Data")
    display_cols = ['Status'] + [f for f in features[:5] if f in df.columns]
    available_cols = [col for col in display_cols if col in df.columns]
    if available_cols:
        sample_df = df[available_cols].head(10)
        if 'Status' in sample_df.columns:
            sample_df['Status'] = sample_df['Status'].map({0: 'Developing', 1: 'Developed'})
        st.dataframe(sample_df, use_container_width=True)

else:
    st.warning("No data available to display dashboard. Please ensure cleaned_df.pkl is in the project folder.")
    
    # Show basic info if model files exist
    if model and features:
        st.header("📊 Model Information")
        st.write(f"**Model Type:** {type(model).__name__}")
        st.write(f"**Number of Features:** {len(features)}")
        
        st.header("🎯 Features Used")
        for i, feature in enumerate(features, 1):
            st.write(f"{i}. {feature.replace('_', ' ').title()}")