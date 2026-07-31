# 🏠 House Price Prediction Web Application

A full-stack machine learning web application built with Python, Scikit-Learn, Pandas, Flask, Bootstrap 5, and Gunicorn, engineered for seamless deployment on Render.

---

## 📌 Features

- **End-to-End ML Pipeline**: Implements Scikit-Learn `ColumnTransformer` and `Pipeline` with median imputation, feature scaling (`StandardScaler`), one-hot encoding (`OneHotEncoder`), and `LinearRegression`.
- **Automatic Model Training**: Creates a fallback dataset (`housing.csv`) if missing and exports the trained pipeline to `model.pkl`.
- **Responsive Flask Web UI**: Bootstrap 5 front-end card layout with input persistence and USD currency formatting.
- **Production-Ready**: Pre-configured with `Procfile` for Render deployment using `gunicorn`.

---

## 📁 Project File Structure

```text
├── train_model.py      # ML pipeline training, evaluation & model serialization
├── app.py              # Flask server handling requests & model inference
├── templates/
│   └── index.html      # Bootstrap 5 responsive UI form & results display
├── housing.csv         # Dataset / generated fallback data
├── model.pkl           # Trained Scikit-Learn pipeline (generated after training)
├── requirements.txt    # Python dependency specifications
├── Procfile            # Deployment start command for Render (gunicorn app:app)
└── README.md           # Documentation & deployment guide