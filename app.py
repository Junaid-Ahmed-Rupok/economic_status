import joblib
import pandas as pd
import numpy as np
from flask import Flask, request, render_template

# Load the trained model and get the features it uses
model = joblib.load('model.pkl')
best_features = joblib.load('best_features.pkl')
model_info = joblib.load('model_info.pkl')

print(f"Model loaded: {model_info['model_name']}")
print(f"Features used: {len(best_features)}")
print(f"Top features: {best_features[:5]}")

# Feature descriptions based on typical World Bank indicators
feature_descriptions = {
    # Institutional & Governance
    'Institutional_Strength_Base': 'Institutional Strength Index (0-100)',
    'Government_Effectiveness': 'Government Effectiveness Score (0-100)',
    'Rule_of_Law': 'Rule of Law Index (0-100)',
    'Regulatory_Quality': 'Regulatory Quality Score (0-100)',
    'Control_of_Corruption': 'Control of Corruption Index (0-100)',
    'Political_Stability': 'Political Stability Score (-2.5 to 2.5)',
    'Voice_and_Accountability': 'Voice & Accountability Score (-2.5 to 2.5)',
    
    # Economic Indicators
    'GDP_per_capita': 'GDP per Capita (USD)',
    'GDP_growth_rate': 'GDP Growth Rate (%)',
    'GNI_per_capita': 'GNI per Capita (USD)',
    'Inflation_rate': 'Inflation Rate (%)',
    'Unemployment_rate': 'Unemployment Rate (%)',
    'FDI_inflow': 'Foreign Direct Investment (% of GDP)',
    'Trade_openness': 'Trade Openness (% of GDP)',
    'Exports_of_goods_services': 'Exports of Goods & Services (% of GDP)',
    'Manufacturing_value_added': 'Manufacturing Value Added (% of GDP)',
    'Agriculture_value_added': 'Agriculture Value Added (% of GDP)',
    'Services_value_added': 'Services Value Added (% of GDP)',
    
    # Social Development
    'Education_Index': 'Education Index (0-1)',
    'Human_Development_Index': 'Human Development Index (0-1)',
    'Life_expectancy': 'Life Expectancy (years)',
    'Literacy_rate': 'Adult Literacy Rate (%)',
    'School_enrollment_primary': 'Primary School Enrollment (%)',
    'School_enrollment_secondary': 'Secondary School Enrollment (%)',
    'School_enrollment_tertiary': 'Tertiary School Enrollment (%)',
    'Healthcare_access': 'Healthcare Access Index (0-100)',
    'Infant_mortality_rate': 'Infant Mortality Rate (per 1000 births)',
    
    # Demographics & Infrastructure
    'Urban_Population_Pct': 'Urban Population (%)',
    'Population_density': 'Population Density (people per sq km)',
    'Access_to_electricity': 'Access to Electricity (%)',
    'Internet_users': 'Internet Users (% of population)',
    'Mobile_subscriptions': 'Mobile Subscriptions (per 100 people)',
    
    # Environmental
    'CO2_emissions': 'CO2 Emissions (metric tons per capita)',
    'Renewable_energy': 'Renewable Energy Consumption (%)',
    
    # Geographic/Administrative
    'Country': 'Country Name',
    'Region': 'Geographic Region',
    'Income_group': 'World Bank Income Group'
}

# Typical default values for World Bank indicators (global averages/medians)
feature_defaults = {
    # Institutional (typically lower for developing countries)
    'Institutional_Strength_Base': 45.0,
    'Government_Effectiveness': 40.0,
    'Rule_of_Law': 35.0,
    'Regulatory_Quality': 40.0,
    'Control_of_Corruption': 35.0,
    'Political_Stability': -0.2,
    'Voice_and_Accountability': -0.1,
    
    # Economic (typical developing country values)
    'GDP_per_capita': 5000.0,
    'GDP_growth_rate': 4.5,
    'GNI_per_capita': 4800.0,
    'Inflation_rate': 5.0,
    'Unemployment_rate': 8.0,
    'FDI_inflow': 2.5,
    'Trade_openness': 65.0,
    'Exports_of_goods_services': 25.0,
    'Manufacturing_value_added': 15.0,
    'Agriculture_value_added': 20.0,
    'Services_value_added': 55.0,
    
    # Social Development
    'Education_Index': 0.55,
    'Human_Development_Index': 0.65,
    'Life_expectancy': 70.0,
    'Literacy_rate': 75.0,
    'School_enrollment_primary': 85.0,
    'School_enrollment_secondary': 65.0,
    'School_enrollment_tertiary': 25.0,
    'Healthcare_access': 60.0,
    'Infant_mortality_rate': 35.0,
    
    # Demographics & Infrastructure
    'Urban_Population_Pct': 55.0,
    'Population_density': 100.0,
    'Access_to_electricity': 80.0,
    'Internet_users': 45.0,
    'Mobile_subscriptions': 85.0,
    
    # Environmental
    'CO2_emissions': 3.5,
    'Renewable_energy': 15.0
}

app = Flask(__name__)

@app.route('/')
def home():
    return render_template('index.html',
                           features=best_features,
                           descriptions=feature_descriptions,
                           model_info=model_info)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.form.to_dict()
        
        # Create DataFrame with the exact features the model expects
        df = pd.DataFrame(columns=best_features)
        
        # Fill in values from form with defaults for missing values
        for feature in best_features:
            if feature in data and data[feature] != '':
                try:
                    df[feature] = [float(data[feature])]
                except ValueError:
                    # Handle non-numeric inputs (like country names)
                    df[feature] = [data[feature]]
            else:
                # Use reasonable default values
                default_value = feature_defaults.get(feature, 0.0)
                df[feature] = [default_value]
        
        # Ensure correct column order
        df = df[best_features]
        
        # Handle any remaining categorical features (if they exist)
        # Convert non-numeric columns to numeric if needed
        for col in df.columns:
            if df[col].dtype == 'object':
                # For categorical features, use simple label encoding
                # In production, you'd want to use the same encoder from training
                try:
                    df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)
                except:
                    df[col] = 0
        
        # Make prediction
        prediction = model.predict(df)[0]
        
        # Get prediction probabilities if available
        if hasattr(model, 'predict_proba'):
            prediction_proba = model.predict_proba(df)[0]
            confidence = max(prediction_proba) * 100
        else:
            confidence = 85.0  # Default confidence for models without predict_proba
        
        # Convert prediction to readable format
        result = 'Developed' if prediction == 1 else 'Developing'
        
        # Create explanation based on top contributing features
        explanation = generate_explanation(df, best_features[:3])
        
        return render_template('index.html',
                               features=best_features,
                               descriptions=feature_descriptions,
                               model_info=model_info,
                               prediction=result,
                               confidence=f"{confidence:.1f}%",
                               explanation=explanation,
                               input_data=data)
        
    except Exception as e:
        return render_template('index.html',
                               features=best_features,
                               descriptions=feature_descriptions,
                               model_info=model_info,
                               error_message=f"Prediction error: {str(e)}")

def generate_explanation(df, top_features):
    """Generate explanation based on key feature values"""
    explanations = []
    
    for feature in top_features:
        value = df[feature].iloc[0]
        desc = feature_descriptions.get(feature, feature)
        
        # Add context based on typical thresholds for development indicators
        if 'GDP_per_capita' in feature and value > 12000:
            explanations.append(f"High {desc} indicates strong economic development")
        elif 'Education_Index' in feature and value > 0.7:
            explanations.append(f"Strong {desc} suggests good human capital")
        elif 'Institutional_Strength' in feature and value > 60:
            explanations.append(f"High {desc} indicates strong governance")
        elif 'Urban_Population' in feature and value > 70:
            explanations.append(f"High {desc} suggests advanced urbanization")
        else:
            explanations.append(f"{desc}: {value}")
    
    return explanations

if __name__ == "__main__":
    print("Starting Economic Development Status Prediction Server...")
    print(f"Using {model_info['model_name']} with {len(best_features)} features")
    app.run(debug=True, host='0.0.0.0', port=5000)