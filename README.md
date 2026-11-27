# Student Performance Predictor

A beginner-friendly Machine Learning + Streamlit project that predicts an illustrative performance category from study habits.

## Features
- Interactive web interface
- Random Forest classification model
- Inputs: study hours, attendance, sleep, assignment completion and previous score
- Reproducible synthetic demo dataset (no personal student data)
- Displays predicted category and model confidence

## Run locally
1. Install Python 3.9 or later.
2. Download or clone this repository.
3. Open a terminal in the project folder.
4. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
5. Start the app:
   ```bash
   streamlit run app.py
   ```

## Project structure
```text
student_performance_predictor/
├── app.py
├── model.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Machine Learning workflow
1. Generate illustrative sample data.
2. Separate input features and target category.
3. Split data into training and testing sets.
4. Train a Random Forest classifier.
5. Evaluate accuracy on held-out demo data.
6. Use the trained model to predict a new input.

## Important note
The dataset is synthetic and the labels are generated using a simple illustrative formula. This project is for learning and portfolio demonstration only. It must not be used for real academic decisions.
