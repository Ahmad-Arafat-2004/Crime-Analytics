# Crime Analysis Data Mining Project

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Processing-green)
![Scikit--learn](https://img.shields.io/badge/Scikit--learn-Machine%20Learning-orange)
![Tableau](https://img.shields.io/badge/Tableau-Dashboard-lightblue)
![Status](https://img.shields.io/badge/Status-Completed-success)

## 📌 Project Overview

This project analyzes crime incidents reported in **Los Angeles** using a large-scale governmental crime dataset covering the period from **2010 to the present**. The goal is to apply data mining techniques to discover meaningful crime patterns, understand temporal and spatial trends, and build predictive models that support crime analysis and decision-making.

The project includes:

- Data collection and dataset concatenation
- Data cleaning and preprocessing
- Missing-value handling
- Feature engineering and transformation
- Exploratory Data Analysis (EDA)
- Interactive Tableau dashboard
- K-Means clustering for crime hotspot detection
- Supervised machine learning for crime severity classification

---

## 🎯 Objectives

The main objectives of this project are:

1. Analyze a large-scale crime dataset and understand its structure.
2. Identify crime trends over time.
3. Examine the spatial distribution of crimes across Los Angeles.
4. Detect crime hotspots using clustering techniques.
5. Study relationships between crime type, location, victim attributes, and time.
6. Build a classification model to predict crime severity categories.
7. Present findings using visualizations and an interactive dashboard.

---

## 🗂️ Dataset Description

The dataset contains crime incidents reported in Los Angeles from **2010 to the present**. Each record represents a reported crime incident with temporal, spatial, demographic, and crime-related attributes.

### Main Dataset Files

| File | Description |
|---|---|
| `Data1_2010to2019.csv` | Crime records from 2010 to 2019 |
| `Data2_2020tonow.csv` | Crime records from 2020 to the present |
| `All_Data.csv` | Merged dataset after concatenation |
| `LAPD_Crimes_2010_2025_clean.csv` | Final cleaned and transformed dataset |

### Important Columns

| Column | Meaning |
|---|---|
| `DR_NO` | Unique crime incident identifier |
| `Date Rptd` | Date the incident was reported |
| `DATE OCC` | Date the incident occurred |
| `TIME OCC` | Time the crime occurred |
| `AREA` | Police area code |
| `AREA NAME` | Police area name |
| `Crm Cd` | Crime code |
| `Crm Cd Desc` | Crime type description |
| `Vict Age` | Victim age |
| `Vict Sex` | Victim gender |
| `Vict Descent` | Victim descent category |
| `Premis Desc` | Crime location/premises description |
| `Weapon Desc` | Weapon description, if available |
| `Status Desc` | Case status |
| `LAT` | Latitude |
| `LON` | Longitude |

---

## 🧹 Data Preparation

### 1. Dataset Concatenation

The original data was provided in two CSV files covering different time periods. The two files were merged using row-wise concatenation to create a unified dataset.

```python
File1 = pd.read_csv("Data1_2010to2019.csv")
File2 = pd.read_csv("Data2_2020tonow.csv")

File1.columns = File1.columns.str.strip()
File2.columns = File2.columns.str.strip()

Data = pd.concat([File1, File2], ignore_index=True)
Data.to_csv("All_Data.csv", index=False)
```

### 2. Duplicate Removal

Duplicate records were detected and removed to improve data integrity.

```python
print(Data.duplicated().sum())
Data = Data.drop_duplicates()
```

### 3. Missing Value Handling

Missing categorical and text-based values were replaced with `UNKNOWN`. Location-related and code-based fields were filled using suitable values to preserve the dataset size.

```python
Data["Mocodes"] = Data["Mocodes"].fillna("UNKNOWN")
Data["Vict Sex"] = Data["Vict Sex"].fillna("UNKNOWN")
Data["Vict Descent"] = Data["Vict Descent"].fillna("UNKNOWN")
Data["Weapon Desc"] = Data["Weapon Desc"].fillna("UNKNOWN")
```

### 4. Format Cleaning

Date, time, numeric, and text fields were standardized to ensure consistency before analysis.

```python
Data["Date Rptd"] = pd.to_datetime(Data["Date Rptd"], errors="coerce")
Data["DATE OCC"] = pd.to_datetime(Data["DATE OCC"], errors="coerce")
Data["Vict Age"] = pd.to_numeric(Data["Vict Age"], errors="coerce")
Data["LAT"] = pd.to_numeric(Data["LAT"], errors="coerce")
Data["LON"] = pd.to_numeric(Data["LON"], errors="coerce")
```

---

## 🔄 Feature Engineering

New features were created from date, time, and demographic attributes to improve analysis and modeling.

### Engineered Features

| Feature | Description |
|---|---|
| `Year` | Year extracted from occurrence date |
| `Month` | Month extracted from occurrence date |
| `DayOfWeek` | Day name extracted from occurrence date |
| `Time_Slot` | Morning, Afternoon, Evening, or Night |
| `Age_Group` | Child/Teen, Young Adult, Adult, Middle Age, Senior |

Example:

```python
Data["Year"] = Data["DATE OCC"].dt.year
Data["Month"] = Data["DATE OCC"].dt.month
Data["DayOfWeek"] = Data["DATE OCC"].dt.day_name()
```

---

## 📊 Exploratory Data Analysis

The EDA stage explored crime behavior using visualizations and a Tableau dashboard.

### Dashboard Includes

- Victim age distribution
- Victim gender distribution
- Crimes by hour of day
- Geographic distribution of crimes
- Distribution of crimes by main category
- Number of crimes per year

The dashboard helped identify temporal, spatial, demographic, and crime-category patterns.

---

## 📍 Crime Hotspot Detection

K-Means clustering was applied using latitude and longitude to identify geographic crime hotspots in Los Angeles.

### Method

```python
from sklearn.cluster import KMeans

geo_data = geo_clean[["LAT", "LON"]]

kmeans = KMeans(
    n_clusters=10,
    init="k-means++",
    random_state=42,
    n_init=10
)

geo_clean["Crime_Cluster"] = kmeans.fit_predict(geo_data)
```

### Result

The clustering model grouped crime incidents into geographic clusters, helping detect high-crime concentration areas.

---

## 🤖 Machine Learning Model

A supervised classification model was implemented to predict crime severity categories using the `Part 1-2` field as the target variable.

### Final Model

The final model used:

```python
HistGradientBoostingClassifier
```

### Selected Features

| Feature |
|---|
| `Area_Time_n` |
| `Mocode_Count` |
| `Vict Age` |
| `Vict Sex_n` |
| `Vict Descent_n` |
| `LAT` |
| `LON` |
| `Premis Cd` |
| `Weapon_Used_n` |

### Model Code

```python
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix

final_features = [
    "Area_Time_n",
    "Mocode_Count",
    "Vict Age",
    "Vict Sex_n",
    "Vict Descent_n",
    "LAT",
    "LON",
    "Premis Cd",
    "Weapon_Used_n"
]

X = Data[final_features]
y = Data["Part 1-2"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

final_model = HistGradientBoostingClassifier(
    max_iter=500,
    learning_rate=0.08,
    max_depth=25,
    l2_regularization=2.0,
    random_state=42
)

final_model.fit(X_train, y_train)
y_pred = final_model.predict(X_test)

print("Final Accuracy:", round(accuracy_score(y_test, y_pred) * 100, 2), "%")
```

---

## ✅ Model Evaluation

The model was evaluated using a confusion matrix. The results show that the model correctly classified most crime incidents and achieved balanced performance across the two severity classes.

### Confusion Matrix

| Actual / Predicted | Class 0 | Class 1 |
|---|---:|---:|
| Class 0 | 286,916 | 62,972 |
| Class 1 | 57,880 | 207,836 |

---

## 📁 Repository Structure

```text
crime-analysis-data-mining/
│
├── .ipynb_checkpoints/
├── Tableau/
│
├── A&A EDA.html
├── All_Data.csv
├── Data Mining Project.ipynb
├── Data1_2010to2019.csv
├── Data2_2020tonow.csv
├── LAPD_Crimes_2010_2025_clean.csv
├── Final.pdf
│
├── Concatenation-of-the-Dataset.png
├── Duplicates.png
├── Filling-Missing-Values-.png
├── Format-Cleaning-.png
├── Data-Transformation-.png
├── Crime Analytics Dashboard.png
├── K-Means-Clustering-for-Crime-Hotspot-Detection.png
├── Baseline-Classification-Model-using-Ran....png
├── HistGradientBoostingClassifier.png
│
└── README.md
```

---

## 🛠️ Technologies Used

| Tool / Library | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Data manipulation and cleaning |
| NumPy | Numerical operations |
| Matplotlib | Data visualization |
| Scikit-learn | Machine learning and clustering |
| K-Means | Crime hotspot clustering |
| HistGradientBoostingClassifier | Crime severity classification |
| Tableau | Interactive dashboard |
| Jupyter Notebook | Development environment |
| YData Profiling | Automated EDA report |

---

## 🚀 How to Run the Project

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR-USERNAME/crime-analysis-data-mining.git
cd crime-analysis-data-mining
```

### 2. Install Required Libraries

```bash
pip install pandas numpy matplotlib scikit-learn ydata-profiling
```

### 3. Open the Notebook

```bash
jupyter notebook "Data Mining Project.ipynb"
```

### 4. Run the Notebook

Run the notebook cells step by step:

1. Load the CSV datasets.
2. Merge the datasets.
3. Clean duplicates and missing values.
4. Transform and engineer features.
5. Generate EDA visualizations.
6. Apply K-Means clustering.
7. Train and evaluate the classification model.

### 5. Open the EDA Report

Open the generated HTML profiling report:

```text
A&A EDA.html
```

### 6. Open the Tableau Dashboard

Open the files inside the `Tableau/` folder using Tableau Desktop or Tableau Public.

---

## 📈 Key Findings

- Crime data contains clear temporal, spatial, and demographic patterns.
- Crime incidents are not evenly distributed across Los Angeles.
- K-Means clustering successfully identified geographic crime hotspots.
- Tableau visualizations helped reveal crime trends by year, hour, area, category, age group, and gender.
- The HistGradientBoostingClassifier achieved strong and balanced performance for crime severity classification.

---

## 📄 Project Report

The full project documentation is available in:

```text
Final.pdf
```

The report includes the project abstract, introduction, problem statement, objectives, dataset description, data preparation, EDA dashboard, model implementation, clustering results, confusion matrix, and conclusion.

---

## 👥 Team Members

| Name | Student ID |
|---|---|
| Ahmad Abed El-Thahir Arafat | 202220358 |
| Ibraheem Ahmad Saleem | 202010799 |

---

## 👨‍🏫 Supervisor

**Dr. Ala' Addin Mohammed Al Shidaifat**

---

## 🏫 Department

Factory of Information Technology  
Department of Computer Science / Artificial Intelligence

---

## 📌 Notes for GitHub Publishing

Large CSV files may exceed GitHub upload limits. If this happens, use one of the following solutions:

1. Compress large CSV files into `.zip` files.
2. Upload datasets using Git Large File Storage (Git LFS).
3. Keep only a small sample dataset in the repository.
4. Add full dataset download links in this README.

Recommended `.gitignore` entries:

```gitignore
.ipynb_checkpoints/
__pycache__/
*.pyc
.DS_Store
```

---

## 📜 License

This project is created for academic data mining and educational purposes.
