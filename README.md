# 🏎️ ApexPredict – F1 Race Outcome Prediction System

<p align="center">
  <strong>Predicting Formula 1 race outcomes using Machine Learning and Historical Racing Data.</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.x-blue?logo=python" alt="Python">
  <img src="https://img.shields.io/badge/Machine%20Learning-XGBoost-orange" alt="Machine Learning">
  <img src="https://img.shields.io/badge/Framework-Streamlit-FF4B4B?logo=streamlit" alt="Streamlit">
  <img src="https://img.shields.io/badge/Status-Active-success" alt="Status">
  <img src="https://img.shields.io/badge/Domain-Formula%201-E10600" alt="Formula 1">
</p>

---

## 📌 Overview

**ApexPredict** is a Machine Learning-powered Formula 1 race outcome prediction system designed to estimate the finishing positions of drivers before a race, using historical racing performance and pre-race information.

The project uses historical Formula 1 data to identify patterns in driver performance, constructor strength, qualifying results, grid positions and circuit-specific performance.

A tuned **XGBoost model** is used as the selected prediction model to generate an estimated finishing order for every driver participating in a selected historical race.

The application provides an interactive Streamlit dashboard where users can select a season and Grand Prix, generate predictions, explore the predicted leaderboard and download the results.

> **Project Goal:** Apply Machine Learning to Formula 1 analytics by transforming historical racing data into meaningful race outcome predictions.

## 🚀 Live Demo

- **Live Application:** Coming Soon
- **GitHub Repository:** https://github.com/MindfulTechie-06/F1-Race-Predictor

## ✨ Key Features

- **Historical Race Prediction:** Generate predicted finishing positions for selected historical Formula 1 races.
- **Machine Learning Model:** Uses a tuned XGBoost regression model.
- **30 Engineered Features:** Combines driver, constructor, qualifying, grid and circuit-related information.
- **Driver Performance Analysis:** Considers previous race results and rolling performance statistics.
- **Constructor Performance Analysis:** Uses historical constructor performance and reliability indicators.
- **Interactive Dashboard:** Built using Streamlit with a Formula 1-inspired interface.
- **Predicted Race Leaderboard:** Displays the estimated finishing order of participating drivers.
- **Model Score:** Displays the model's predicted position score for each driver.
- **CSV Export:** Allows users to download generated prediction results.
- **Historical Simulation:** Uses historical race information to demonstrate the prediction pipeline.

## 🖥️ Application Preview

<!-- Add your Streamlit dashboard screenshot here -->

<p align="center">
  <img src="assets/dashboard.png" alt="ApexPredict Dashboard" width="90%">
</p>

*Interactive ApexPredict dashboard showing the race selection interface and predicted leaderboard.*

## 🧠 Machine Learning Approach

ApexPredict follows a structured Machine Learning pipeline.

### 1. Data Collection

Historical Formula 1 data is used to build the prediction dataset.

The project includes information related to:

- Race results
- Drivers
- Constructors
- Circuits
- Qualifying positions
- Grid positions
- Historical driver performance
- Historical constructor performance

The processed master dataset contains approximately **26,759 records**.

### 2. Data Preprocessing

The collected data is processed to ensure consistency and usability.

Preprocessing activities include:

- Handling missing values.
- Cleaning and transforming relevant columns.
- Merging information from different datasets.
- Preparing historical driver and constructor statistics.
- Organising race-level information.
- Checking duplicate driver-race records.

### 3. Feature Engineering

A total of **30 features** are used by the selected prediction model.

| Category | Features |
|---|---|
| Race information | Year, round, circuit ID |
| Driver information | Driver ID, previous finish, previous points |
| Constructor information | Constructor ID, previous performance and points |
| Qualifying | Qualifying position, qualifying availability |
| Grid information | Grid position, teammate grid gap |
| Driver performance | Average finish, points, grid position and DNF rates over previous 3 and 5 races |
| Constructor performance | Average finish, points, grid position and DNF rates over previous 3 and 5 races |
| Circuit performance | Driver's previous finishing position at the circuit |

**Important:** Rolling historical performance features use previous race information rather than the current race outcome. This helps prevent target leakage.

### 4. Dataset Splitting

The data is divided chronologically by season instead of using a random split.

| Dataset | Seasons | Records |
|---|---|---:|
| Training | 1950–2018 | 24,200 |
| Validation | 2019–2021 | 1,200 |
| Testing | 2022–2024 | 1,359 |

This approach helps evaluate the model on later seasons that were not used for training.

### 5. Model Training

The project experiments with multiple Machine Learning models, including:

- Random Forest Regressor
- XGBoost Regressor

Hyperparameter optimisation is performed using `RandomizedSearchCV` with race-grouped chronological cross-validation.

The selected model is:

**XGBoost (Tuned)**

The model predicts a numerical finishing-position score for each driver. Drivers are then sorted by their predicted scores to generate the final leaderboard.

## 📊 Model Evaluation

The selected model is evaluated against a baseline that uses starting grid position as the predicted finishing order.

### Test Dataset Performance

| Metric | Grid Baseline | Tuned XGBoost |
|---|---:|---:|
| MAE | 3.4496 | **3.3924** |
| RMSE | 4.9783 | **4.2998** |
| R² Score | 0.2561 | **0.4451** |

### Race-Level Evaluation

| Metric | Tuned XGBoost |
|---|---:|
| Race-level MAE | 3.2701 |
| Exact Position Accuracy | 13.61% |
| Within 3 Positions | 66.74% |
| Winner Prediction Accuracy | 50.00% |
| Podium Overlap | 65.20% |
| Races Evaluated | 68 |

**Metric interpretation:**

- **MAE:** Average absolute difference between actual and predicted finishing positions.
- **RMSE:** Measures prediction error while penalising larger errors more heavily.
- **R² Score:** Indicates how much variation in finishing positions is explained by the model.
- **Exact Position Accuracy:** Percentage of predictions matching the exact finishing position.
- **Within 3 Positions:** Percentage of predictions within three positions of the actual result.
- **Winner Prediction Accuracy:** Percentage of races where the predicted winner matches the actual winner.
- **Podium Overlap:** Measures how many of the predicted top-three drivers also appear in the actual top three.

*These are results from the project's recorded test evaluation. They are not a guarantee of future prediction performance.*

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Pandas | Data manipulation |
| NumPy | Numerical computation |
| Scikit-learn | Machine Learning pipeline and evaluation |
| XGBoost | Final prediction model |
| Joblib | Model serialisation and loading |
| Matplotlib | Data visualisation |
| Seaborn | Statistical visualisation |
| Plotly | Interactive charts |
| Streamlit | Interactive web application |
| Jupyter Notebook | Data exploration and model development |
| Git & GitHub | Version control |
| Git LFS | Storage of large trained model files |
| Streamlit Community Cloud | Application deployment |

## 📂 Project Structure

```text
F1-Race-Predictor/
│
├── app.py
│
├── assets/
│   └── dashboard.png
│
├── dataset/
│   └── [Raw Formula 1 datasets]
│
├── processed/
│   ├── f1_master_results.csv
│   │
│   └── feature_engineered/
│       ├── f1_model_dataset.csv
│       ├── train_dataset.csv
│       ├── validation_dataset.csv
│       ├── test_dataset.csv
│       └── feature_list.csv
│
├── models/
│   ├── best_model.joblib
│   ├── random_forest_model.joblib
│   ├── xgboost_model.joblib
│   └── model_metadata.json
│
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_data_preprocessing.ipynb
│   ├── 03_feature_engineering.ipynb
│   └── 04_model_training.ipynb
│
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   └── predict.py
│
├── test_data_loader.py
├── test_prediction.py
├── requirements.txt
├── .gitignore
├── .gitattributes
└── README.md
```

## ⚙️ Installation and Setup

Follow these steps to run ApexPredict locally.

### Prerequisites

- Python 3.x
- Git
- Git LFS
- Visual Studio Code or another Python IDE

### Step 1: Clone the Repository

```bash
git clone https://github.com/MindfulTechie-06/F1-Race-Predictor.git
cd F1-Race-Predictor
```

### Step 2: Install Git LFS

```bash
git lfs install
git lfs pull
```

This downloads the actual trained model files tracked through Git LFS.

### Step 3: Create a Virtual Environment

**Windows:**

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**Linux/macOS:**

```bash
python3 -m venv venv
source venv/bin/activate
```

### Step 4: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 5: Run the Application

```bash
python -m streamlit run app.py
```

The application should open in your browser at:

```text
http://localhost:8501
```

## 🧪 Testing

ApexPredict includes tests for validating the data-loading and prediction pipeline.

### Test the Prediction Engine

```bash
python test_prediction.py
```

This test checks:

- Trained model loading.
- Model metadata.
- Availability of all 30 features.
- Target leakage prevention.
- Prediction generation.
- Unique driver records.
- Sequential predicted finishing positions.
- Valid numerical prediction scores.

### Test the Data Loader

```bash
python test_data_loader.py
```

This test checks:

- Available seasons.
- Race information.
- Historical race data loading.
- Driver information.
- Integration with the prediction engine.

Both tests have successfully passed in the local development environment.

## ☁️ Deployment

ApexPredict is designed to be deployed using **Streamlit Community Cloud**.

### Deployment Steps

1. Push the project to GitHub.
2. Ensure the trained model files are available through Git LFS.
3. Ensure `requirements.txt` is present in the repository root.
4. Visit [Streamlit Community Cloud](https://share.streamlit.io/).
5. Sign in using GitHub.
6. Create a new application.
7. Select the ApexPredict repository.
8. Select the `main` branch.
9. Set the main file path to `app.py`.
10. Click Deploy.

Streamlit Community Cloud will install the dependencies and launch the application.

### Updating the Deployed Application

Changes pushed to the connected GitHub branch are automatically detected by Streamlit Community Cloud.

```bash
git add .
git commit -m "Update ApexPredict application"
git push origin main
```

The deployed application will automatically rebuild and update.

## 🔍 How the Prediction System Works

The application follows this workflow:

```text
        Historical F1 Data
                |
                v
        Data Preprocessing
                |
                v
        Feature Engineering
                |
                v
        Trained XGBoost Model
                |
                v
        Select Historical Race
                |
                v
        Load Driver Features
                |
                v
        Generate Predictions
                |
                v
        Rank Drivers by Score
                |
                v
        Predicted Race Leaderboard
                |
                v
          CSV Export
```

## ⚠️ Current Limitations

- The current application focuses on historical race simulations.
- Predictions depend on the quality and availability of historical features.
- Unexpected incidents, weather changes, safety cars and race-day strategy can influence actual race outcomes.
- The model produces estimated finishing positions, not guaranteed results.
- The prediction score is a regression output, not a probability or confidence percentage.
- Historical participant information is used to identify the drivers in a selected race.

## 🔮 Future Improvements

Planned enhancements include:

- Driver-wise performance visualisation.
- Constructor performance comparisons.
- Predicted versus actual finishing position analysis.
- SHAP-based model explainability.
- More advanced prediction evaluation.
- Interactive race analytics and comparison charts.
- Downloadable race reports.
- Expanded data coverage and additional pre-race features.
- More comprehensive model experimentation.

## 👨‍💻 Author

**Himanish Chatterjee**

B.Tech – Computer Science and Engineering (AI & ML)

Techno India University

- GitHub: [@MindfulTechie-06](https://github.com/MindfulTechie-06)
- Portfolio: [himanishchatterjee06.vercel.app](https://himanishchatterjee06.vercel.app/)
- LinkedIn: [Add your LinkedIn profile URL]

## 🤝 Contributions

Contributions, suggestions and feedback are welcome.

If you find an issue or have an idea for improving ApexPredict:

1. Fork the repository.
2. Create a new branch.
3. Make your changes.
4. Submit a pull request.

## 📄 License

This project is currently available for educational and research purposes. Add a `LICENSE` file to the repository if you wish to specify formal reuse and distribution permissions.

---

<p align="center">
  <strong>🏁 ApexPredict – Turning Historical Racing Data into Predictive Insights.</strong>
</p>

<p align="center">
  Built with Python, Machine Learning and a passion for Formula 1.
</p>
