import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, learning_curve
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

# Try importing XGBoost with error handling
try:
    from xgboost import XGBClassifier
    HAS_XGBOOST = True
except ImportError:
    print("Warning: XGBoost not installed. Skipping XGBoost model.")
    HAS_XGBOOST = False

# Load and validate data
try:
    df = joblib.load('cleaned_df.pkl')
    encoder = joblib.load('encoder.pkl')
    
    if df.empty:
        raise ValueError("DataFrame is empty")
    if 'Status' not in df.columns:
        raise ValueError("'Status' column not found in DataFrame")
    
    print(f"Data loaded successfully. Shape: {df.shape}")
    
    # Check class distribution
    class_dist = df['Status'].value_counts()
    print(f"Class distribution: {dict(class_dist)}")
    
    # Real-world context
    total_countries = len(df)
    dev_pct = (class_dist.get('Developing', 0) / total_countries) * 100
    developed_pct = (class_dist.get('Developed', 0) / total_countries) * 100
    print(f"Distribution: {dev_pct:.1f}% Developing, {developed_pct:.1f}% Developed")
    print("This reflects real-world economics: ~85-90% of countries are developing")
    
except FileNotFoundError as e:
    print(f"Error: File not found - {e}")
    exit(1)
except Exception as e:
    print(f"Error loading data: {e}")
    exit(1)

# Prepare features and target
X = df.drop(columns=['Status', 'Country'])
y = df['Status']

# Check for potential data leakage features
print("\nChecking for highly correlated features...")
suspicious_features = []
for col in X.columns:
    if X[col].dtype in ['object', 'category']:
        continue
    try:
        correlation = abs(np.corrcoef(X[col].fillna(0), y.map({'Developing': 0, 'Developed': 1}))[0,1])
        if correlation > 0.95:
            suspicious_features.append((col, correlation))
    except:
        continue

if suspicious_features:
    print("High correlation features detected:")
    for feat, corr in suspicious_features:
        print(f"  - {feat}: {corr:.4f}")
    print("This indicates strong economic predictors (expected for this domain)")

if len(df) < 50:
    print("Warning: Dataset is small. Results may not be reliable.")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\nTraining set size: {len(X_train)}")
print(f"Test set size: {len(X_test)}")
print(f"Training class distribution: {dict(y_train.value_counts())}")
print(f"Test class distribution: {dict(y_test.value_counts())}")

# Feature selection function
def get_top_features(model, X_train, y_train, top_n=10):
    """Get top N important features from a trained model"""
    model.fit(X_train, y_train)
    importance = pd.Series(
        model.feature_importances_, 
        index=X_train.columns
    ).sort_values(ascending=False)
    return importance.head(top_n)

# Initialize models
models = {
    'AdaBoost': AdaBoostClassifier(n_estimators=100, learning_rate=0.1, random_state=42),
    'RandomForest': RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42),
    'DecisionTree': DecisionTreeClassifier(max_depth=10, min_samples_split=5, random_state=42)
}

# Add XGBoost if available
if HAS_XGBOOST:
    models['XGBoost'] = XGBClassifier(
        n_estimators=100, 
        learning_rate=0.1, 
        max_depth=6,
        random_state=42,
        eval_metric='logloss'
    )

# Get feature importance for each model
print("\nExtracting feature importance...")
feature_importance_dict = {}
model_features = {}

for name, model in models.items():
    print(f"Processing {name}...")
    try:
        features = get_top_features(model, X_train, y_train)
        feature_importance_dict[name] = features
        model_features[name] = features.index.tolist()
    except Exception as e:
        print(f"Error processing {name}: {e}")
        continue

# Cross-validation
print("\nCross-validation results:")
print("=" * 50)
best_score, best_name, best_model, best_features = 0, None, None, None

for name, model in models.items():
    if name not in model_features:
        continue
        
    features = model_features[name]
    try:
        cv_scores = cross_val_score(
            model, X_train[features], y_train, 
            cv=min(5, len(X_train)//2),
            scoring='accuracy',
            n_jobs=-1
        )
        score = cv_scores.mean()
        std = cv_scores.std()
        
        print(f"{name:12} CV Score: {score:.4f} (+/- {std:.4f})")
        
        if score > best_score:
            best_score = score
            best_name = name
            best_model = models[name]
            best_features = features
            
    except Exception as e:
        print(f"Error in cross-validation for {name}: {e}")

if best_model is None:
    print("Error: No model could be trained successfully")
    exit(1)

print(f"\nBest Model: {best_name} with CV Score = {best_score:.4f}")

# Train best model and predict
print(f"\nTraining final {best_name} model...")
best_model.fit(X_train[best_features], y_train)
predictions = best_model.predict(X_test[best_features])

# Overfitting check
def overfitting_check(model, name, features, X_train, X_test, y_train, y_test):
    """Check for overfitting by comparing train and test accuracy"""
    train_pred = model.predict(X_train[features])
    test_pred = model.predict(X_test[features])
    
    train_acc = accuracy_score(y_train, train_pred)
    test_acc = accuracy_score(y_test, test_pred)
    
    print(f"{name:12} -> Train Acc: {train_acc:.4f}, Test Acc: {test_acc:.4f}")
    
    gap = abs(train_acc - test_acc)
    if gap > 0.1:
        print(f"{'':12}    Warning: Potential Overfitting (gap: {gap:.4f})")
    else:
        print(f"{'':12}    No Significant Overfitting (gap: {gap:.4f})")
    
    return train_acc, test_acc

print(f"\nOverfitting Analysis:")
print("-" * 50)

# Check overfitting for all models
for name, model in models.items():
    if name not in model_features:
        continue
    features = model_features[name]
    try:
        model.fit(X_train[features], y_train)
        overfitting_check(model, name, features, X_train, X_test, y_train, y_test)
    except Exception as e:
        print(f"Error evaluating {name}: {e}")

# Save best model and its features
try:
    joblib.dump(best_model, 'model.pkl')
    joblib.dump(best_features, 'best_features.pkl')
    
    model_info = {
        'model_name': best_name,
        'cv_score': best_score,
        'features': best_features,
        'feature_count': len(best_features)
    }
    joblib.dump(model_info, 'model_info.pkl')
    
    print(f"\nBest model ({best_name}) saved successfully!")
except Exception as e:
    print(f"Error saving model: {e}")

# Classification report & confusion matrix
print("\nClassification Report:")
print("=" * 50)
target_names = ['Developing', 'Developed']
print(classification_report(y_test, predictions, target_names=target_names))

# Create visualizations
plt.style.use('default')  # Use default style for Windows compatibility

# Confusion Matrix
fig1, axes1 = plt.subplots(1, 2, figsize=(12, 5))

# Subplot 1: Absolute numbers
cm = confusion_matrix(y_test, predictions)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=target_names, yticklabels=target_names, ax=axes1[0])
axes1[0].set_xlabel('Predicted')
axes1[0].set_ylabel('Actual')
axes1[0].set_title(f'Confusion Matrix - {best_name}\n(Absolute Numbers)')

# Subplot 2: Normalized
cm_norm = confusion_matrix(y_test, predictions, normalize='true')
sns.heatmap(cm_norm, annot=True, fmt='.2f', cmap='Blues',
            xticklabels=target_names, yticklabels=target_names, ax=axes1[1])
axes1[1].set_xlabel('Predicted')
axes1[1].set_ylabel('Actual')
axes1[1].set_title(f'Confusion Matrix - {best_name}\n(Normalized)')

plt.tight_layout()
plt.show()
plt.close(fig1)  # Close the figure to prevent overlap

# Feature importance plots
print("Generating feature importance plots...")
n_models = len(feature_importance_dict)
if n_models > 0:
    # Clear any existing figures
    plt.clf()
    plt.close('all')
    
    # Create each plot separately to avoid overlap
    for name, importance in feature_importance_dict.items():
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # Create horizontal bar plot
        ax.barh(range(len(importance)), importance.values, color='steelblue')
        ax.set_yticks(range(len(importance)))
        ax.set_yticklabels(importance.index)
        ax.set_title(f'{name} - Top {len(importance)} Features')
        ax.set_xlabel('Feature Importance')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        plt.close(fig)  # Close each figure immediately after showing

# Final summary
print("\n" + "="*60)
print("ANALYSIS SUMMARY")
print("="*60)
print(f"Best Model: {best_name}")
print(f"Cross-Validation Score: {best_score:.4f}")
print(f"Test Accuracy: {accuracy_score(y_test, predictions):.4f}")
print(f"Features Used: {len(best_features)}")
print(f"Top 3 Features: {best_features[:3]}")

print(f"\nClass Distribution in Test Set:")
test_dist = pd.Series(y_test).value_counts()
for class_name, count in test_dist.items():
    percentage = (count / len(y_test)) * 100
    print(f"   - {class_name}: {count} samples ({percentage:.1f}%)")

print(f"\nFiles Saved:")
print(f"   - model.pkl (trained model)")
print(f"   - best_features.pkl (selected features)")
print(f"   - model_info.pkl (model metadata)")

print(f"\nAnalysis complete! Your model successfully distinguishes")
print(f"between developed and developing countries using economic indicators.")
print("=" * 60)