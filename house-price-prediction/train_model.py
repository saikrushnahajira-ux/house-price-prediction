import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import joblib

def load_or_create_data(filename='housing.csv'):
    """
    Loads dataset from CSV file. If missing, creates a realistic fallback 
    housing dataset with numerical and categorical features.
    """
    if not os.path.exists(filename):
        print(f"'{filename}' not found. Generating fallback synthetic dataset...")
        np.random.seed(42)
        n_samples = 600

        sqft = np.random.randint(800, 4800, size=n_samples)
        bedrooms = np.random.randint(1, 6, size=n_samples)
        bathrooms = np.random.randint(1, 5, size=n_samples)
        age = np.random.randint(0, 45, size=n_samples)
        neighborhoods = np.random.choice(['CityCenter', 'Suburbs', 'Rural'], size=n_samples, p=[0.35, 0.45, 0.20])

        # Realistic baseline house price formula with neighborhood modifiers
        base_price = (
            sqft * 175 +
            bedrooms * 14000 +
            bathrooms * 21000 -
            age * 1150 +
            np.where(neighborhoods == 'CityCenter', 85000, np.where(neighborhoods == 'Suburbs', 35000, 0)) +
            np.random.normal(0, 22000, size=n_samples)
        )
        
        # Ensure minimum realistic price floor
        price = np.maximum(base_price, 65000)

        df = pd.DataFrame({
            'SqFt': sqft,
            'Bedrooms': bedrooms,
            'Bathrooms': bathrooms,
            'AgeYears': age,
            'Neighborhood': neighborhoods,
            'Price': price
        })

        # Inject a few missing values to demonstrate imputer capability
        mask = np.random.rand(*df[['SqFt', 'Bedrooms', 'Bathrooms', 'AgeYears']].shape) < 0.02
        df[['SqFt', 'Bedrooms', 'Bathrooms', 'AgeYears']] = df[['SqFt', 'Bedrooms', 'Bathrooms', 'AgeYears']].mask(mask)

        df.to_csv(filename, index=False)
        print(f"Fallback dataset generated and saved as '{filename}'.")
    else:
        print(f"Loading dataset from '{filename}'...")
        df = pd.read_csv(filename)

        # Handle column conversions and mapping for Kaggle dataset
        if 'yr_built' in df.columns:
            df['AgeYears'] = 2026 - df['yr_built']

        df = df.rename(columns={
            'sqft_living': 'SqFt',
            'bedrooms': 'Bedrooms',
            'bathrooms': 'Bathrooms',
            'city': 'Neighborhood',
            'price': 'Price'
        })

    return df

def train_and_evaluate():
    """
    Trains the Scikit-Learn preprocessing and regression pipeline,
    evaluates performance metrics, and exports 'model.pkl'.
    """
    # 1. Load Data
    df = load_or_create_data('housing.csv')

    # 2. Separate Features (X) and Target (y), and Split Train/Test
    X = df[['SqFt', 'Bedrooms', 'Bathrooms', 'AgeYears', 'Neighborhood']]
    y = df['Price']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 3. Define Preprocessing Pipelines
    num_cols = ['SqFt', 'Bedrooms', 'Bathrooms', 'AgeYears']
    cat_cols = ['Neighborhood']

    num_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    cat_pipeline = Pipeline([
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])

    preprocessor = ColumnTransformer(transformers=[
        ('num', num_pipeline, num_cols),
        ('cat', cat_pipeline, cat_cols)
    ])

    # 4. Combine Preprocessing & LinearRegression into a Single Scikit-Learn Pipeline
    model_pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('regressor', LinearRegression())
    ])

    # 5. Fit Pipeline, Evaluate & Save Model
    print("Fitting machine learning pipeline...")
    model_pipeline.fit(X_train, y_train)

    y_pred = model_pipeline.predict(X_test)

    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))

    print("\n==========================================")
    print("      MODEL EVALUATION METRICS           ")
    print("==========================================")
    print(f"R² Score : {r2:.4f}")
    print(f"MAE      : ${mae:,.2f}")
    print(f"RMSE     : ${rmse:,.2f}")
    print("==========================================\n")

    model_filename = 'model.pkl'
    joblib.dump(model_pipeline, model_filename)
    print(f"Model saved successfully to '{model_filename}'.")

if __name__ == '__main__':
    train_and_evaluate()
    