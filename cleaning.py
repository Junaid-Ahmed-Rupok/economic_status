import joblib
import pandas as pd
import numpy as np
from sklearn.preprocessing import OrdinalEncoder

def preprocessing(read_csv):
    # 1️⃣ Read CSV
    df = pd.read_csv(read_csv)
    
    # 2️⃣ Drop unexpected column
    if 'Unknown: 0' in df.columns:
        df = df.drop(columns=['Unknown: 0'])
    
    # 3️⃣ Drop columns with >60% missing values
    cols_to_drop = [col for col in df.columns if df[col].isna().sum() > 0.6 * df.shape[0]]
    df = df.drop(columns=cols_to_drop)
    
    # 4️⃣ Fill missing values
    if df.isna().sum().sum() > 0:
        df = df.apply(
            lambda col: col.fillna(col.mean()) if np.issubdtype(col.dtype, np.number)
            else col.fillna(col.mode()[0])
        )
    
    # 5️⃣ Drop duplicate rows
    if df.duplicated().sum() > 0:
        df = df.drop_duplicates()
    
    # 6️⃣ Encode label column
    if 'Status' in df.columns:
        status_map = {'Developing': 0, 'Developed': 1}
        df['Status'] = df['Status'].map(status_map)
    
    # 7️⃣ Encode categorical features (OrdinalEncoder)
    encoder = OrdinalEncoder()
    cat_cols = df.select_dtypes(include=['object']).columns.tolist()
    if cat_cols:
        df[cat_cols] = encoder.fit_transform(df[cat_cols])
        joblib.dump(encoder, 'encoder.pkl')  # save encoder for later use
    
    # 8️⃣ Return cleaned DataFrame
    return df

# Example usage
cleaned_df = preprocessing(
    r"C:\Users\JUNAID AHMED\Downloads\datasets\important datasets\governance_dataset_with_development_status.csv"
)
joblib.dump(cleaned_df, 'cleaned_df.pkl')
