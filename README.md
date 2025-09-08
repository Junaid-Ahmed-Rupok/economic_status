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

This project uses **Random Forest**, **XGBoost**, **Decision Tree**, and **AdaBoost** classifiers to achieve high accuracy and interpretability.  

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
    ├── country_distribution.png
    ├── sample_data.png
    ├── summary_statistics.png
    ├── feature_distributions.png
    ├── data_analysis.png
    ├── dashboard_overview.png
    ├── xgboost_features.png
    ├── decision_tree_features.png
    ├── random_forest_features.png
    ├── adaboost_features.png
    ├── confusion_matrix.png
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
- Institutional Strength Base
- Education Index
- Urban Population Percentage
- Governance Average
- GDP Per Capita
- Population (in millions)
- Regional indicators
- Democratic Stability Base
- Political Stability
- Government Effectiveness

## **Usage**

### Run the Streamlit Dashboard:

```bash
streamlit run dashboard.py
```

The dashboard provides comprehensive analytics and visualizations:
- **Key Metrics**: Country distribution (90.7% developing, 9.33% developed) and model accuracy (98.3%)
- **Data Analysis**: Interactive charts and feature importance across multiple models
- **Feature Distributions**: Detailed analysis of economic indicators with interactive filtering
- **Summary Statistics**: Statistical overview of all 150 countries in the dataset
- **Model Comparison**: Feature importance analysis for XGBoost, Decision Tree, Random Forest, and AdaBoost

## **Screenshots**

### Dashboard Overview & Key Metrics:
![Dashboard Overview](assets/dashboard_overview.png)

### Country Development Distribution:
![Country Distribution](assets/country_distribution.png)

### Sample Data View:
![Sample Data](assets/sample_data.png)

### Summary Statistics:
![Summary Statistics](assets/summary_statistics.png)

### Feature Analysis:
![Feature Distributions](assets/feature_distributions.png)
![Data Analysis](assets/data_analysis.png)

### Model Feature Importance:
![XGBoost Features](assets/xgboost_features.png)
![Decision Tree Features](assets/decision_tree_features.png)
![Random Forest Features](assets/random_forest_features.png)
![AdaBoost Features](assets/adaboost_features.png)

### Model Performance:
![Confusion Matrix](assets/confusion_matrix.png)

## **Model Performance**

| Model         | Accuracy | Key Finding |
|---------------|----------|-------------|
| Best Model    | 98.3%    | Exceptional performance on test data |
| Random Forest | 0.94     | Strong feature importance analysis |
| XGBoost       | 0.92     | Robust gradient boosting performance |
| Decision Tree | High     | Clear interpretability |
| AdaBoost      | Good     | Effective ensemble learning |

## **Key Insights**

- **Institutional Strength Base** is the most critical predictor across all models (importance: ~0.8 in XGBoost)
- **Education Index** shows strong predictive power as the second most important feature
- **98.3% model accuracy** demonstrates excellent classification performance
- **90.7% of countries** in the dataset are classified as developing, showing global development distribution
- **Democratic Stability** and **Regional factors** play significant roles in development classification
- The model successfully distinguishes between developed and developing countries with minimal misclassification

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
1. **Data Preprocessing**: Handling missing values and feature engineering
2. **Feature Selection**: Statistical analysis and importance scoring
3. **Model Comparison**: Testing Random Forest, XGBoost, Decision Tree, and AdaBoost
4. **Cross-validation**: Robust evaluation across multiple algorithms
5. **Hyperparameter Tuning**: Optimization for best performance
6. **Feature Importance Analysis**: Understanding key development predictors

### Dashboard Features:
- **Interactive Country Distribution**: Pie chart showing development status split
- **Sample Data Explorer**: View and analyze individual country records
- **Statistical Analysis**: Comprehensive summary statistics for all features
- **Feature Distribution Analysis**: Interactive dropdown for exploring different indicators
- **Multi-Model Comparison**: Feature importance across four different algorithms
- **Performance Metrics**: Model accuracy and confusion matrix visualization

## **Future Work**

- **Real-time Data Integration**: Connect with World Bank API for live updates
- **Time-series Analysis**: Track development trends over time
- **Advanced Models**: Implement deep learning and neural networks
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