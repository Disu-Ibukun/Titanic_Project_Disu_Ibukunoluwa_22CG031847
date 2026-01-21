# 🚢 Titanic Survival Prediction System

**Author:** [Your Name]  
**Matric Number:** [Your Matric Number]  
**Algorithm:** Random Forest Classifier  
**Features Used:** Pclass, Sex, Age, Fare, Embarked

## 📋 Project Overview

This project implements a machine learning system to predict passenger survival on the Titanic disaster using historical data. The system includes:

- ML model trained on Titanic dataset
- Web-based GUI for predictions
- Deployment-ready application

## 🗂️ Project Structure

```
Titanic_Project_YourName_MatricNo/
│
├── app.py                              # Flask web application
├── requirements.txt                    # Python dependencies
├── Titanic_hosted_webGUI_link.txt     # Deployment information
├── README.md                          # This file
│
├── model/
│   ├── model_building.ipynb           # Jupyter notebook for model training
│   ├── titanic_survival_model.pkl     # Trained Random Forest model
│   ├── label_encoder_sex.pkl          # Encoder for Sex feature
│   └── label_encoder_embarked.pkl     # Encoder for Embarked feature
│
└── templates/
    └── index.html                     # Web interface
```

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Download Titanic Dataset

Download `train.csv` from [Kaggle Titanic Competition](https://www.kaggle.com/c/titanic/data) and place it in the project root.

### 3. Train the Model

Run the Jupyter notebook or Python script:

```bash
jupyter notebook model/model_building.ipynb
```

This will create:

- `titanic_survival_model.pkl`
- `label_encoder_sex.pkl`
- `label_encoder_embarked.pkl`

Move these files to the `model/` directory.

### 4. Run the Web Application

```bash
python app.py
```

Visit `http://localhost:5000` in your browser.

## 📊 Model Details

### Selected Features (5)

1. **Pclass** - Passenger class (1st, 2nd, 3rd)
2. **Sex** - Gender (male, female)
3. **Age** - Age in years
4. **Fare** - Ticket fare in pounds
5. **Embarked** - Port of embarkation (C=Cherbourg, Q=Queenstown, S=Southampton)

### Algorithm

**Random Forest Classifier** with the following hyperparameters:

- `n_estimators=100`
- `max_depth=10`
- `min_samples_split=5`
- `min_samples_leaf=2`
- `random_state=42`

### Model Performance

- Training Accuracy: ~85%
- Testing Accuracy: ~80%

(Run the notebook to see detailed classification report)

## 🌐 Deployment

### Option 1: Render.com

1. Push code to GitHub
2. Sign up on [Render.com](https://render.com)
3. Create new Web Service
4. Connect your GitHub repository
5. Set build command: `pip install -r requirements.txt`
6. Set start command: `gunicorn app:app`
7. Deploy!

### Option 2: Other Platforms

- **Streamlit Cloud**: If using Streamlit version
- **PythonAnywhere**: For Flask applications
- **Vercel**: With Python runtime

## 🧪 Testing the Application

### Web Interface

1. Select passenger class
2. Choose gender
3. Enter age
4. Enter fare amount
5. Select port of embarkation
6. Click "Predict Survival"

### Expected Results

- **High survival probability**: Young females in 1st/2nd class
- **Low survival probability**: Adult males in 3rd class

## 📦 Files Description

| File                         | Description                                            |
| ---------------------------- | ------------------------------------------------------ |
| `app.py`                     | Flask web server with prediction endpoint              |
| `model_building.ipynb`       | Complete ML pipeline from data loading to model saving |
| `index.html`                 | Responsive web interface for predictions               |
| `requirements.txt`           | All Python package dependencies                        |
| `titanic_survival_model.pkl` | Serialized trained model                               |
| `label_encoder_*.pkl`        | Encoders for categorical features                      |

## 🔧 Troubleshooting

### Model files not found

Ensure the `model/` directory contains:

- `titanic_survival_model.pkl`
- `label_encoder_sex.pkl`
- `label_encoder_embarked.pkl`

### Port already in use

Change the port in `app.py`:

```python
app.run(host='0.0.0.0', port=8080, debug=True)
```

### Import errors

Reinstall dependencies:

```bash
pip install -r requirements.txt --upgrade
```

## 📝 Notes

- This is an educational project for machine learning demonstration
- Model trained on historical Titanic dataset from Kaggle
- Predictions are based on statistical patterns, not individual circumstances
- For production use, consider cross-validation and hyperparameter tuning

## 📄 License

This project is for educational purposes as part of academic coursework.

## 👤 Contact

**Name:** [Your Name]  
**Matric No:** [Your Matric Number]  
**Email:** [Your Email]

---

**Submission Date:** February 5, 2026  
**Platform:** Scorac.com
