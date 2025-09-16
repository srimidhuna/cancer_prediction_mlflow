# Cancer Classification using Machine Learning 🧬

## 📌 Overview
This project applies machine learning to classify cancer cases based on patient data.  
The work includes:
- Data preprocessing
- Balancing the dataset using **SMOTE**
- Training multiple models:
  - Random Forest
  - Decision Tree
  - Logistic Regression
- Evaluating the models using multiple metrics
- Tracking experiments and saving models with **MLflow**
- Checking feature distributions with **bell curve plots**

---

## ⚙️ Steps Performed

### 1. Data Preprocessing
- Loaded dataset `Cancer_Data_Top.csv`
- Encoded target column (`diagnosis`) with **LabelEncoder**
- Handled missing values using **SimpleImputer (mean strategy)**
- Scaled features using **StandardScaler**

### 2. Handling Class Imbalance
- Used **SMOTE (Synthetic Minority Oversampling Technique)** to balance classes

### 3. Model Training
Trained three models with **GridSearchCV** hyperparameter tuning:
- **RandomForestClassifier**
- **DecisionTreeClassifier**
- **LogisticRegression**

### 4. Model Evaluation
- Evaluation metrics:
  - Accuracy
  - Precision
  - Recall
  - F1-score
  - ROC-AUC
- Selected the **best model** based on **ROC-AUC score**
- Displayed **classification report** and **confusion matrix**

### 5. Experiment Tracking with MLflow
- Logged:
  - Model type
  - Best hyperparameters
  - Evaluation metrics
- Saved and registered best model as **CancerClassifier**

### 6. Distribution Plots (Bell Curves)
- Plotted **histograms with KDE (bell curves)** to check feature distributions
- Helped visualize if features follow normal distribution

---

## ▶️ How to Run

### Install dependencies
```bash
pip install -r requirements.txt
Run the script
bash
Copy code
python model.py
(or run the code.ipynb notebook for interactive execution)

📊 Outputs
Best model name and hyperparameters

Evaluation metrics (printed in console + logged in MLflow)

Classification report + confusion matrix

Bell curve distribution plots for numeric features

