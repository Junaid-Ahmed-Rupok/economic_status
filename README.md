# Economic Development Predictor

![Project Banner](assets/banner_screenshot.png)

## **Project Overview**

The **Economic Development Predictor** implements a machine learning system to classify countries into two development categories:  
**Developed Countries** and **Developing Countries**.  

The project aims to:  
- Analyze World Bank economic indicators efficiently  
- Build predictive models to classify country development status accurately  
- Provide interactive visualization for insights using **Streamlit**  
- Deploy a user-friendly dashboard for real-time predictions  

This project uses **Random Forest**, **XGBoost**, **Decision Tree**, and **AdaBoost** classifiers to achieve high accuracy and interpretability.  

---

## **🚀 Key Features**

- ✅ Data cleaning and preprocessing with World Bank indicators
- 🤖 Model training, selection, and evaluation with cross-validation
- 📊 Feature importance analysis and selection
- 📈 Learning curve visualization
- 🌐 Streamlit dashboard (`dashboard.py`) for interactive predictions
- 💾 Model persistence (`model.pkl`, `best_features.pkl`, `model_info.pkl`)
- 📋 Comprehensive data analysis and visualization

---

## **📁 Folder Structure**

```
economic-development-predictor/
│
├── dashboard.py                    # Streamlit dashboard application
├── model.pkl                       # Trained ML model
├── best_features.pkl              # Selected features
├── model_info.pkl                 # Model metadata
├── cleaned_df.pkl                 # Preprocessed dataset
├── requirements.txt               # Python dependencies
├── README.md                      # Project documentation
└── assets/                        # Image assets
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

## **⚙️ Installation**

### 1. Clone the repository:

```bash
git clone https://github.com/Junaid-Ahmed-Rupok/economic-development-predictor.git
cd economic-development-predictor
```

### 2. Create virtual environment:

```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
source venv/bin/activate      # Linux/Mac
venv\Scripts\activate         # Windows
```

### 3. Install dependencies:

```bash
pip install -r requirements.txt
```

## **📊 Data Description**

The dataset contains economic indicators from the World Bank database.
The target column classifies countries into two development categories:

| Development Status | Label | Description |
|-------------------|-------|-------------|
| Developing        |   0   | Countries with lower economic development |
| Developed         |   1   | Countries with higher economic development |

### **Key Economic Indicators:**
- 🏛️ **Institutional Strength Base** - Government and institutional quality
- 🎓 **Education Index** - Educational development and literacy
- 🏙️ **Urban Population Percentage** - Urbanization level
- ⚖️ **Governance Average** - Overall governance quality
- 💰 **GDP Per Capita** - Economic output per person
- 👥 **Population (millions)** - Total population size
- 🌍 **Regional Indicators** - Geographic and regional factors
- 🗳️ **Democratic Stability Base** - Political system stability
- 🔒 **Political Stability** - Government stability measures
- 🏢 **Government Effectiveness** - Administrative capability

## **🖥️ Usage**

### Run the Streamlit Dashboard:

```bash
streamlit run dashboard.py
```

The dashboard will open in your browser at `http://localhost:8501`

### **Dashboard Features:**
- **📈 Key Metrics**: Country distribution and model accuracy
- **🔍 Data Analysis**: Interactive charts and visualizations
- **📊 Feature Distributions**: Economic indicator analysis
- **📋 Summary Statistics**: Statistical overview of 150 countries
- **🤖 Model Comparison**: Feature importance across algorithms

---

## **📸 Project Screenshots**

### Dashboard Overview & Key Metrics:
![Dashboard Overview](assets/dashboard_1.png)
*Interactive dashboard showing key metrics and model performance*

### Country Development Distribution:
![Country Distribution](assets/dashboard_1.png)
*Distribution of developed vs developing countries (90.7% developing, 9.33% developed)*

### Sample Data View:
![Sample Data](assets/dashboard_5.png)
*Preview of economic indicators for different countries*

### Statistical Analysis:
![Summary Statistics](assets/dashboard_4.png)
*Comprehensive statistical overview of all economic features*

### Feature Analysis & Distributions:
![Feature Distributions](assets/dashboard_3.png)
*Interactive analysis of economic indicator distributions*

![Data Analysis](assets/dashboard_2.png)
*Detailed feature analysis and correlations*

### Model Feature Importance Comparison:

<table>
<tr>
<td width="50%">

**XGBoost Model**
![XGBoost Features](assets/xgboost_feature_importance.png)

</td>
<td width="50%">

**Decision Tree Model**
![Decision Tree Features](assets/decision_tree_feature_importance.png)

</td>
</tr>
<tr>
<td width="50%">

**Random Forest Model**
![Random Forest Features](assets/random_forest_feature_importance.png)

</td>
<td width="50%">

**AdaBoost Model**
![AdaBoost Features](assets/adaboost_feature_importance.png)

</td>
</tr>
</table>

### Model Performance:
![Confusion Matrix](assets/confusion_matrix.png)
*Model classification accuracy and confusion matrix visualization*

---

## **🎯 Model Performance**

| Model | Accuracy | Key Strengths |
|-------|----------|---------------|
| **Best Model** | **98.3%** | Exceptional performance on test data |
| Random Forest | 94.0% | Strong feature importance analysis |
| XGBoost | 92.0% | Robust gradient boosting performance |
| Decision Tree | High | Clear interpretability |
| AdaBoost | Good | Effective ensemble learning |

### **📊 Key Performance Metrics:**
- **Overall Accuracy**: 98.3%
- **Dataset Size**: 150 countries
- **Feature Count**: 10+ economic indicators
- **Cross-validation**: Robust validation across multiple folds

---

## **💡 Key Insights**

- 🏛️ **Institutional Strength Base** is the most critical predictor (importance: ~0.8 in XGBoost)
- 🎓 **Education Index** shows strong predictive power as second most important feature  
- 📈 **98.3% model accuracy** demonstrates excellent classification performance
- 🌍 **90.7% of countries** are classified as developing, reflecting global development distribution
- 🗳️ **Democratic Stability** and **Regional factors** play significant roles
- ✅ Model successfully distinguishes between developed and developing countries with minimal misclassification

---

## **🛠️ Technical Stack**

### **Core Technologies:**
- ![Python](https://img.shields.io/badge/Python-3.8+-blue) **Python 3.8+**
- ![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-red) **Streamlit** - Interactive web dashboard
- ![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-orange) **Scikit-learn** - Machine learning algorithms
- ![XGBoost](https://img.shields.io/badge/XGBoost-Boosting-green) **XGBoost** - Gradient boosting framework

### **Data & Visualization:**
- **Plotly** - Interactive visualizations
- **Pandas** - Data manipulation and analysis  
- **NumPy** - Numerical computations
- **Seaborn** - Statistical visualizations
- **Joblib** - Model persistence

### **Development Workflow:**
1. **Data Preprocessing** → Handle missing values and feature engineering
2. **Feature Selection** → Statistical analysis and importance scoring  
3. **Model Training** → Compare Random Forest, XGBoost, Decision Tree, AdaBoost
4. **Cross-validation** → Robust evaluation across algorithms
5. **Hyperparameter Tuning** → Optimize for best performance
6. **Feature Analysis** → Understand key development predictors

---

## **🔧 Troubleshooting Images**

If images are not displaying properly, check:

1. **File Paths**: Ensure all images exist in the `assets/` folder
2. **File Names**: Verify exact spelling and case sensitivity
3. **File Formats**: Confirm images are in PNG format
4. **Repository Structure**: Make sure folder structure matches the README

### **Quick Image Check:**
```bash
# Check if assets folder exists
ls -la assets/

# Verify all image files
ls -la assets/*.png
```

### **Alternative Image Hosting:**
If GitHub isn't displaying images, consider:
- Using absolute URLs to raw GitHub files
- Hosting images on platforms like Imgur or GitHub Pages
- Converting to different formats (JPG, WebP)

---

## **🚀 Future Enhancements**

### **Short-term Goals:**
- 🌐 **Real-time Data Integration** - Connect with World Bank API
- 📈 **Time-series Analysis** - Track development trends over time  
- 🗺️ **Geospatial Visualization** - Interactive world map
- ☁️ **Cloud Deployment** - Deploy on Streamlit Cloud/Heroku/AWS

### **Long-term Vision:**
- 🧠 **Deep Learning Models** - Neural networks for complex patterns
- 🌱 **Environmental Metrics** - Include sustainability indicators
- 💡 **Policy Recommendations** - Actionable development insights
- 🌍 **Multi-language Support** - International accessibility
- 📱 **Mobile Optimization** - Responsive design for all devices
- 🔌 **REST API Development** - External integration capabilities

---

## **🤝 Contributing**

We welcome contributions! Here's how to get started:

1. **Fork** the repository
2. **Create** your feature branch (`git checkout -b feature/AmazingFeature`)
3. **Commit** your changes (`git commit -m 'Add some AmazingFeature'`)
4. **Push** to the branch (`git push origin feature/AmazingFeature`)
5. **Open** a Pull Request

### **Contribution Guidelines:**
- Follow PEP 8 coding standards
- Add tests for new features
- Update documentation as needed
- Ensure all tests pass before submitting

---

## **📄 License**

This project is licensed under the **MIT License** - see the [LICENSE](LICENSE) file for details.

---

## **🙏 Acknowledgements**

- **🏦 World Bank** - Comprehensive economic development data
- **🔬 Scikit-learn** - Robust machine learning framework  
- **🎨 Streamlit** - Intuitive dashboard development
- **📊 Plotly** - Beautiful interactive visualizations
- **⚡ XGBoost** - High-performance gradient boosting
- **🐼 Pandas** - Powerful data manipulation tools
- **🔢 NumPy** - Numerical computing foundation

---

## **📞 Contact**

For questions, suggestions, or collaborations:

- 📧 **Email**: [junaidahmedrupok@gmail.com](mailto:junaidahmedrupok@gmail.com)
- 🐙 **GitHub**: [@Junaid-Ahmed-Rupok](https://github.com/Junaid-Ahmed-Rupok)
- 💼 **LinkedIn**: Connect for professional discussions
- 🐛 **Issues**: Open an issue for bug reports or feature requests

---

## **⚠️ Disclaimer**

This project uses World Bank economic indicators for **educational and research purposes**. The predictions are based on historical data and should **not be used as the sole basis for policy decisions**. Always consult multiple sources and domain experts for important economic assessments.

---

<div align="center">

**⭐ Star this repository if you found it helpful!**

Made with ❤️ by [Junaid Ahmed Rupok](https://github.com/Junaid-Ahmed-Rupok)

</div>