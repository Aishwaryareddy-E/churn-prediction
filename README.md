# Customer Churn Prediction & Analytics Dashboard

A beginner-friendly machine learning internship project built with Python, Pandas, Scikit-learn and Streamlit.

## Project features
- Loads and cleans the supplied Telco customer churn CSV.
- Handles missing values, converts `TotalCharges` to numeric, scales numeric columns and one-hot encodes categorical columns.
- Trains and compares **Logistic Regression**, **Decision Tree**, and **Random Forest** classifiers.
- Selects the best model using F1 score on a stratified test set.
- Interactive Streamlit dashboard with churn KPIs, contract analysis, tenure and monthly-charge charts.
- Prediction form to estimate churn probability for a customer.
- Download filtered customer records as CSV.

## Folder structure
```text
Customer_Churn_Prediction_Project/
├── app.py
├── train_model.py
├── requirements.txt
├── README.md
├── .gitignore
├── data/
│   └── customer_churn.csv
├── models/                 # generated after training
└── reports/                # generated model comparison CSV
```

## 1. Open in VS Code
Extract the ZIP file, open the `Customer_Churn_Prediction_Project` folder in VS Code, then open Terminal > New Terminal.

## 2. Create and activate a virtual environment (Windows)
```powershell
py -m venv .venv
.venv\\Scripts\\activate
```
If PowerShell blocks activation, use Command Prompt terminal:
```cmd
.venv\\Scripts\\activate.bat
```

## 3. Install libraries
```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 4. Train the models
```bash
python train_model.py
```
This creates:
- `models/best_churn_model.joblib`
- `models/all_churn_models.joblib`
- `models/metadata.json`
- `reports/model_comparison.csv`

## 5. Run the dashboard
```bash
streamlit run app.py
```
Streamlit will show a local URL, usually `http://localhost:8501`.

The dashboard also trains the models automatically if the model files are not present.

## 6. Deploy to GitHub and Streamlit Community Cloud
1. Create a new GitHub repository.
2. Upload the project files, including `data/customer_churn.csv`, `app.py`, `train_model.py`, `requirements.txt`, and `README.md`.
3. Do not upload `.venv/` or Python cache files.
4. In Streamlit Community Cloud, select the repository and set the main file path to `app.py`.
5. Deploy.

## Models and evaluation
The script reports Accuracy, Precision, Recall, F1 Score and ROC AUC. The dataset is split into 80% training and 20% testing with stratification. Model selection uses F1 Score, which is useful when churn and non-churn classes are imbalanced.

## Important dataset note
The supplied Telco dataset contains customer-level billing information and the churn label. It does not contain transaction dates, product sales records or a monthly transaction table. Therefore, this project shows customer billing and churn patterns, but does not claim to calculate actual monthly sales trends. A separate dated transaction dataset would be needed for that extension.

## Limitations
- The model is a learning/demo tool, not a guarantee that a customer will leave.
- Model performance depends on the supplied dataset and may change on new business data.
- Prediction probabilities are estimates and should be used alongside human review.
