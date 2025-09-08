# Economic Development Predictor

![Project Banner](assets/banner_screenshot.png)

## **Project Overview**

The **Economic Development Predictor** implements a machine learning system to classify countries into two development categories:  
**Developed Countries** and **Developing Countries**.  

The project aims to:  
- Analyze World Bank economic indicators efficiently.  
- Build predictive models to classify country development status accurately.  
- Provide interactive visualization for insights using **Streamlit**.  
- Deploy a user-friendly dashboard for real-time predictions.  

This project uses **Random Forest** and **XGBoost** classifiers to achieve high accuracy and interpretability.  

---

## **Key Features**

- Data cleaning and preprocessing with World Bank indicators
- Model training, selection, and evaluation with cross-validation
- Feature importance analysis and selection
- Learning curve visualization
- Streamlit dashboard (`dashboard.py`) for interactive predictions
- Model persistence (`model.pkl`, `best_features.pkl`, `model_info.pkl`)
- Comprehensive data analysis and visualization

---

## **Folder Structure**

```
economic-development-predictor/
│
├── dashboard.py
├── model.pkl
├── best_features.pkl
├── model_info.pkl
├── cleaned_df.pkl
├── requirements.txt
├── README.md
└── assets/
    ├── dashboard_prediction.png
    ├── dashboard_analysis.png
    ├── dashboard_overview.png
    ├── dashboard_insights.png
    ├── dashboard_statistics.png
    ├── feature_importance.png
    ├── confusion_matrix.png
    ├── learning_curve.png
    ├── model_performance.png
    └── banner_screenshot.png
```

## **Installation**

### 1. Clone the repository:

```bash
git clone https://github.com/Junaid-Ahmed-Rupok/economic-development-predictor.git
cd economic-development-predictor
```

### 2. Create virtual environment:

```bash
python -m venv venv
source venv/bin/activate      # Linux/Mac
venv\Scripts\activate         # Windows
```

### 3. Install requirements:

```bash
pip install -r requirements.txt
```

## **Data Description**

The dataset contains economic indicators from the World Bank database.
The target column classifies countries into two development categories:

| Development Status | Label |
|-------------------|-------|
| Developing        |     0 |
| Developed         |     1 |

**Key Features Include:**
- GDP per capita
- Life expectancy
- Education index
- Healthcare expenditure
- Internet users percentage
- Mobile subscriptions
- Urban population percentage
- Renewable energy consumption
- CO2 emissions
- Unemployment rate

## **Usage**

### Run the Streamlit Dashboard:

```bash
streamlit run dashboard.py
```

The dashboard provides comprehensive analytics and visualizations:
- **Key Metrics**: Country distribution and model accuracy
- **Data Analysis**: Interactive charts and feature importance
- **Feature Distributions**: Detailed analysis of economic indicators
- **Summary Statistics**: Statistical overview of the dataset
- **Real-time Predictions**: Interactive country classification

## **Screenshots**

### Dashboard Overview:
![Dashboard Overview](assets/dashboard_overview.png)

### Data Analysis & Predictions:
![Dashboard Prediction](assets/dashboard_prediction.png)
![Dashboard Analysis](assets/dashboard_analysis.png)
![Dashboard Insights](assets/dashboard_insights.png)
![Dashboard Statistics](assets/dashboard_statistics.png)

### Model Performance:
![Feature Importance](assets/feature_importance.png)
![Confusion Matrix](assets/confusion_matrix.png)
![Learning Curve](assets/learning_curve.png)
![Model Performance](assets/model_performance.png)

## **Model Performance**

| Model         | Accuracy | Precision | Recall | F1-score |
|---------------|----------|-----------|--------|----------|
| Random Forest | 0.94     | 0.94      | 0.94   | 0.94     |
| XGBoost       | 0.92     | 0.92      | 0.92   | 0.92     |
| SVM           | 0.89     | 0.89      | 0.89   | 0.89     |

## **Key Insights**

- **GDP per capita** and **Life expectancy** are the strongest predictors of development status
- **Education index** shows significant correlation with development classification
- **Random Forest** achieves the highest accuracy at 94% with excellent cross-validation performance
- **Feature selection** improved model performance by 8% while reducing complexity
- The model successfully distinguishes between developed and developing countries with high confidence
- **Healthcare expenditure** and **Internet penetration** are emerging as critical indicators

## **Technical Details**

### Technologies Used:
- **Python 3.8+**
- **Streamlit** for interactive dashboard
- **Scikit-learn** for machine learning algorithms
- **XGBoost** for gradient boosting
- **Plotly** for interactive visualizations
- **Pandas** for data manipulation and analysis
- **NumPy** for numerical computations
- **Joblib** for model persistence
- **Seaborn** for statistical visualizations

### Model Training Process:
1. **Data Preprocessing**: Handling missing values and outliers
2. **Feature Engineering**: Creating derived features and scaling
3. **Feature Selection**: Using statistical methods and importance scores
4. **Model Comparison**: Testing multiple algorithms with cross-validation
5. **Hyperparameter Tuning**: Grid search and random search optimization
6. **Model Evaluation**: Cross-validation and performance metrics analysis
7. **Feature Importance Analysis**: Understanding key predictors

### Dashboard Features:
- **Interactive Visualizations**: Dynamic charts and plots
- **Real-time Filtering**: Country and indicator selection
- **Statistical Analysis**: Comprehensive data exploration
- **Model Insights**: Feature importance and performance metrics
- **Export Functionality**: Download results and visualizations

## **Future Work**

- **Real-time Data Integration**: Connect with World Bank API for live updates
- **Time-series Analysis**: Track development trends over time
- **Advanced Models**: Implement ensemble methods and neural networks
- **Geospatial Visualization**: Interactive world map with country classifications
- **Cloud Deployment**: Deploy on Streamlit Cloud, Heroku, or AWS
- **Additional Indicators**: Include environmental and social metrics
- **Country Recommendations**: Provide actionable development insights
- **Multi-language Support**: Internationalization for global users
- **API Development**: Create REST API for external integrations
- **Mobile Optimization**: Responsive design for mobile devices

## **Contributing**

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## **License**

This project is licensed under the MIT License.

## **Acknowledgements**

- **World Bank** for providing comprehensive economic development data
- **Scikit-learn** community for robust machine learning tools
- **Streamlit** for the intuitive dashboard framework
- **Plotly** for interactive and beautiful visualizations
- **XGBoost** developers for gradient boosting implementation
- **Pandas** team for powerful data manipulation capabilities
- **NumPy** contributors for numerical computing foundation

## **Contact**

For questions or suggestions, please open an issue or contact [junaidahmedrupok@gmail.com](mailto:junaidahmedrupok@gmail.com)

---

**Note**: This project uses World Bank economic indicators for educational and research purposes. The predictions are based on historical data and should not be used as the sole basis for policy decisions. Always consult multiple sources and experts for important economic assessments.