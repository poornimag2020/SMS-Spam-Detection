# 📩 Spam Message Detection Using Machine Learning

## 📌 Project Overview

This project focuses on detecting whether a text message is **Spam or Ham (Not Spam)** using Machine Learning algorithms in Python.

Natural Language Processing (NLP) techniques are used to clean and preprocess text messages. TF-IDF Vectorization converts text into numerical features, which are then used to train and evaluate different machine learning classification models.

## 🎯 Objectives

- Identify spam and legitimate messages.
- Perform text preprocessing using NLP techniques.
- Convert text data into numerical features using TF-IDF.
- Train and compare multiple Machine Learning algorithms.
- Evaluate model performance using accuracy scores.
- Predict whether a new message is spam or ham.

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- NLTK
- Scikit-learn
- Jupyter Notebook

## 📂 Dataset

The project uses a CSV dataset named `spam.csv` containing text messages and their corresponding labels.

**Dataset columns:**
- `id` – Message ID
- `output` – Message category (Spam or Ham)
- `message` – Actual text message

## ⚙️ Project Workflow

### 1. Data Loading
- Imported the dataset using Pandas.
- Checked dataset shape, columns, and data types.
- Identified and removed unnecessary columns.

### 2. Data Cleaning
- Removed unwanted rows and header information.
- Checked for missing values.
- Converted target labels into numerical values.

### 3. Text Preprocessing (NLP)
- Tokenization using TweetTokenizer.
- Removal of special characters.
- Case conversion to lowercase.
- Stemming using SnowballStemmer.
- Stopword removal using NLTK.

### 4. Feature Extraction
Used **TF-IDF Vectorization** to convert text messages into numerical features for machine learning models.

### 5. Model Training

Implemented the following Machine Learning algorithms:

- K-Nearest Neighbors (KNN)
- Naive Bayes
- Support Vector Machine (SVM)
- Decision Tree
- Random Forest

### 6. Model Evaluation

Evaluated the models using the Accuracy Score and compared their performance.

## 📊 Model Accuracy Comparison

| Machine Learning Algorithm | Accuracy |
|---|---:|
| KNN | 89.23% |
| Naive Bayes | 96.53% |
| SVM | 97.43% |
| Decision Tree | 96.35% |
| Random Forest | **98.56%** |

**Best Performing Model:** Random Forest achieved the highest accuracy of 98.56% in the notebook's evaluation.

## 🔍 Spam Message Prediction

The project also includes testing a new message using the trained SVM model to predict its category.

Example message:

"Congratulations! You have won a free prize. Call now to claim your reward!"

The model generates a prediction for the given message.

## 🚀 How to Run This Project

1. Clone this repository:

   ```bash
   git clone https://github.com/your-username/spam-message-detection.git
   ```

2. Navigate to the project folder:

   ```bash
   cd spam-message-detection
   ```

3. Install the required libraries:

   ```bash
   pip install numpy pandas matplotlib seaborn nltk scikit-learn
   ```

4. Make sure `spam.csv` is available in the project folder.

5. Open Jupyter Notebook:

   ```bash
   jupyter notebook
   ```

6. Open `spam.ipynb` and run all cells.

## 💡 Key Learnings

- Understanding Natural Language Processing.
- Text cleaning and preprocessing techniques.
- Feature extraction using TF-IDF.
- Implementing classification algorithms.
- Comparing machine learning model accuracy.
- Making predictions using trained models.

## 👩‍💻 Author

**Poornima G**

GitHub: https://github.com/poornimag2020

LinkedIn: https://www.linkedin.com/in/poornima-g-/

---

⭐ If you find this project useful, feel free to explore the repository!
