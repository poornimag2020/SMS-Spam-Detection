# SMS SPAM DETECTION USING MACHINE LEARNING

## 📌 Project Overview

SMS Spam Detection is a Machine Learning classification project developed using Python. The main objective of this project is to identify whether a text message is **Spam** or **Ham (Not Spam)**.

The project uses Natural Language Processing (NLP) techniques to clean and preprocess SMS messages. The processed text is converted into numerical features using **TF-IDF Vectorization**. Different Machine Learning algorithms are then trained and evaluated to compare their performance.

The project implements five classification algorithms:

1. K-Nearest Neighbors (KNN)
2. Naive Bayes
3. Support Vector Machine (SVM)
4. Decision Tree
5. Random Forest

The accuracy of each algorithm is compared to identify the best-performing model.

---

## 🎯 Project Objectives

- To analyze SMS messages and identify spam and legitimate messages.
- To perform text preprocessing using NLP techniques.
- To remove unnecessary characters and stopwords.
- To apply tokenization and stemming.
- To convert text data into numerical features using TF-IDF.
- To train multiple Machine Learning classification algorithms.
- To evaluate and compare model accuracy.
- To predict whether a new SMS message is spam or ham.

---

## 🛠️ Technologies and Libraries Used

| Technology / Library | Purpose |
|---|---|
| Python | Programming language |
| NumPy | Numerical operations |
| Pandas | Data loading and manipulation |
| Matplotlib | Data visualization |
| Seaborn | Data visualization library imported in the notebook |
| NLTK | Natural Language Processing |
| Regular Expressions (re) | Text cleaning |
| Scikit-learn | Machine Learning algorithms |
| TF-IDF Vectorizer | Text feature extraction |
| Jupyter Notebook | Project development environment |

---

## 📂 Dataset Information

The project uses an SMS Spam Collection dataset stored in a CSV file named `spam.csv`.

The original dataset contains **5,573 rows and 3 columns**, including an extra header-like row that is removed during data cleaning.

After removing the unwanted row, the cleaned dataset contains **5,572 SMS messages**.

### Dataset Columns

| Column Name | Description |
|---|---|
| id | Unique message identifier; removed during preprocessing |
| output | Target column containing spam or ham labels |
| message | Actual SMS message text |

### Target Variable

The target column is `output`.

| Original Label | Encoded Value | Meaning |
|---|---:|---|
| spam | 0 | Spam message |
| ham | 1 | Genuine message / Not Spam |

---

## 📊 Project Workflow

The project follows these major steps:

1. Import required libraries.
2. Load the SMS dataset.
3. Explore the dataset using Pandas.
4. Rename the dataset columns.
5. Check data types and missing values.
6. Remove the unnecessary ID column.
7. Remove unwanted header rows.
8. Reset the dataset index.
9. Analyze spam and ham message counts.
10. Convert target labels into numerical values.
11. Extract the message column.
12. Perform text preprocessing.
13. Apply tokenization.
14. Remove special characters.
15. Apply stemming.
16. Remove stopwords.
17. Convert text into numerical features using TF-IDF.
18. Separate input and target variables.
19. Split the dataset into training and testing sets.
20. Train five Machine Learning algorithms.
21. Predict the test data.
22. Calculate accuracy scores.
23. Compare the model performances.
24. Test a new SMS message.

---

# 💻 IMPLEMENTATION AND PYTHON CODE

## 1. Import Required Libraries

First, import the libraries required for data analysis, visualization, text preprocessing, and Machine Learning.

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import nltk
import re
```

**Explanation:**

- `numpy` is used for numerical operations.
- `pandas` is used to load and manipulate the dataset.
- `matplotlib` is used to create graphs.
- `seaborn` is imported for data visualization.
- `nltk` is used for Natural Language Processing.
- `re` is used for text pattern matching and cleaning.

## 2. Load the Dataset

```python
df = pd.read_csv(
    "spam.csv",
    header=None,
    encoding="ISO-8859-1"
)

df
```

**Explanation:**

- `pd.read_csv()` loads the CSV dataset.
- `header=None` indicates that the file is initially read without treating its first row as column headings.
- `encoding="ISO-8859-1"` helps read the dataset's text encoding.

**Output:**

```text
       0          1                     2
0    NaN    spamORham               Message
1    0.0       ham       Go until jurong point...
2    1.0       ham       Ok lar... Joking wif u...
3    2.0      spam       Free entry in a weekly...
...
5572 5571.0    ham       Rofl. Its true to its name
```

## 3. Check Dataset Shape

```python
df.shape
```

**Output:**

```text
(5573, 3)
```

This indicates that the original dataset contains 5,573 rows and 3 columns.

## 4. Display First Five Records

```python
df.head()
```

This displays the first five rows of the dataset.

## 5. Display Last Five Records

```python
df.tail()
```

This displays the last five rows of the dataset.

## 6. Rename Dataset Columns

```python
df.columns = ["id", "output", "message"]

df
```

**Explanation:**

The original column names are replaced with meaningful names.

- `id` – Message identifier.
- `output` – Spam or ham category.
- `message` – SMS message content.

## 7. Check Column Names

```python
df.columns
```

**Output:**

```text
Index(['id', 'output', 'message'], dtype='str')
```

## 8. Check Data Types

```python
df.dtypes
```

**Output:**

```text
id         float64
output         str
message        str
```

## 9. Convert Columns into Object Data Type

```python
df["output"] = df["output"].astype("object")

df["message"] = df["message"].astype("object")
```

**Explanation:**

The target and message columns are converted into the object data type.

## 10. Check Missing Values

```python
df.isnull().sum()
```

**Output:**

```text
id         1
output     0
message    0
```

There is one missing value in the ID column.

## 11. Remove Unnecessary ID Column

```python
df.drop(["id"], axis=1, inplace=True)

df.columns
```

**Output:**

```text
Index(['output', 'message'], dtype='str')
```

The ID column is removed because it is not required for message classification.

## 12. Check Spam and Ham Counts

```python
df1 = df["output"].value_counts()

df1
```

**Output:**

```text
output
ham          4825
spam          747
spamORham       1
```

This shows the distribution of spam and ham messages before removing the extra header-like row.

## 13. Visualize Spam and Ham Counts

```python
plt.bar(
    df1.index,
    df1.values,
    color="purple"
)

plt.xlabel("Message Category")
plt.ylabel("Number of Messages")
plt.title("Spam and Ham Message Distribution")

plt.show()
```

**Explanation:**

A bar chart is used to visualize the number of messages in each category.

## 14. Remove Unwanted Header Row

```python
df.drop(
    df.index[df["output"] == "spamORham"],
    axis=0,
    inplace=True
)

df
```

The extra row containing `spamORham` is removed.

## 15. Remove Unwanted Message Header

```python
df.drop(
    df.index[df["message"] == "Message"],
    axis=0,
    inplace=True
)

df
```

This removes the unwanted row containing the column heading `Message`.

## 16. Reset Dataset Index

```python
df.reset_index(drop=True, inplace=True)

df
```

The index is reset after removing the unwanted rows.

## 17. Check Missing Values Again

```python
df.isnull().sum()
```

**Output:**

```text
output     0
message    0
```

There are no missing values in the cleaned dataset.

## 18. Convert Target Labels into Numerical Values

```python
df["output"] = df["output"].map({
    "spam": 0,
    "ham": 1
})

df
```

**Explanation:**

Machine Learning algorithms work with numerical target labels.

- Spam is converted into `0`.
- Ham is converted into `1`.

## 19. Extract SMS Messages

```python
tweets = df.message

tweets
```

The message column is extracted for Natural Language Processing.

---

# 📝 NATURAL LANGUAGE PROCESSING (NLP)

## 20. Download NLTK Stopwords

```python
nltk.download("stopwords")
```

Stopwords are common words that may not contribute much to the classification task.

Examples include:

- is
- the
- a
- an
- are
- was

## 21. Download NLTK Tokenizer Data

```python
nltk.download("punkt_tab")
```

This downloads the tokenizer resource used by NLTK.

## 22. Tokenization

```python
from nltk.tokenize import TweetTokenizer

data = TweetTokenizer()

tweets = tweets.apply(
    lambda x: data.tokenize(x)
).apply(
    lambda x: " ".join(x)
)

tweets
```

**Explanation:**

Tokenization divides a sentence into smaller units called tokens.

**Example:**

Before tokenization:

```text
Free entry in a weekly competition
```

After tokenization:

```text
['Free', 'entry', 'in', 'a', 'weekly', 'competition']
```

## 23. Remove Special Characters

```python
tweets = tweets.replace(
    "[^a-zA-Z0-9]",
    " ",
    regex=True
)

tweets
```

**Explanation:**

This removes special characters and punctuation from the messages while retaining letters and numbers.

## 24. Apply Stemming

```python
from nltk.stem import SnowballStemmer

stemer = SnowballStemmer("english")

tweets = tweets.apply(
    lambda x: [
        stemer.stem(i.lower())
        for i in data.tokenize(x)
    ]
).apply(
    lambda x: " ".join(x)
)

tweets
```

**Explanation:**

Stemming reduces words to their root or stem form.

Examples:

| Original Word | Stemmed Word |
|---|---|
| Playing | play |
| Running | run |
| Studies | studi |
| Congratulations | congratul |

Stemming helps reduce different forms of words to a common representation.

## 25. Remove Stopwords

```python
from nltk.corpus import stopwords

words = stopwords.words("english")

tweets = tweets.apply(
    lambda x: [
        i for i in data.tokenize(x)
        if i not in words
    ]
).apply(
    lambda x: " ".join(x)
)

tweets
```

**Explanation:**

This step removes common English stopwords from the processed messages.

The objective is to focus on words that may help distinguish spam messages from genuine messages.

---

# 🔢 FEATURE EXTRACTION USING TF-IDF

## 26. Import TF-IDF Vectorizer

```python
from sklearn.feature_extraction.text import TfidfVectorizer

vec = TfidfVectorizer()

data = vec.fit_transform(tweets)

data
```

**Explanation:**

TF-IDF stands for **Term Frequency–Inverse Document Frequency**.

It converts text messages into numerical feature values so that Machine Learning algorithms can process them.

**Notebook Output:**

```text
<Compressed Sparse Row sparse matrix
of dtype 'float64'
with 46997 stored elements
and shape (5572, 7088)>
```

This means:

- 5,572 messages are represented.
- 7,088 text features are generated.
- The matrix is stored in sparse format.

## 27. Separate Input and Target Variables

```python
y = df["output"].values

x = data
```

**Explanation:**

- `x` contains the TF-IDF numerical features.
- `y` contains the target labels.

## 28. Split Dataset into Training and Testing Data

```python
from sklearn.model_selection import train_test_split

x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.30,
    random_state=42
)
```

**Explanation:**

The dataset is divided into training and testing data.

| Dataset | Percentage | Number of Records |
|---|---:|---:|
| Training Data | 70% | 3,900 |
| Testing Data | 30% | 1,672 |
| Total | 100% | 5,572 |

- `test_size=0.30` assigns 30% of the records to testing.
- `random_state=42` makes the split reproducible.

---

# 🤖 MACHINE LEARNING MODEL IMPLEMENTATION

Five Machine Learning algorithms are trained and evaluated using the same training and testing data.

## 29. K-Nearest Neighbors (KNN)

```python
from sklearn.neighbors import KNeighborsClassifier

knn = KNeighborsClassifier(n_neighbors=7)

knn.fit(x_train, y_train)

y_pred1 = knn.predict(x_test)

y_pred1
```

**Explanation:**

KNN is a supervised Machine Learning classification algorithm. It classifies a new data point based on the nearest neighboring data points.

`n_neighbors=7` means that the model considers seven nearest neighbors.

### Calculate KNN Accuracy

```python
from sklearn.metrics import accuracy_score

score1 = accuracy_score(y_test, y_pred1)

score1
```

**Output:**

```text
0.8923444976
```

**KNN Accuracy: 89.23%**

## 30. Naive Bayes Algorithm

```python
from sklearn.naive_bayes import MultinomialNB

model2 = MultinomialNB()

model2.fit(x_train, y_train)

y_pred2 = model2.predict(x_test)

y_pred2
```

**Explanation:**

Multinomial Naive Bayes is a classification algorithm commonly used for text classification problems.

It uses probability to predict whether a message belongs to the spam or ham category.

### Calculate Naive Bayes Accuracy

```python
score2 = accuracy_score(y_test, y_pred2)

score2
```

**Output:**

```text
0.9653110048
```

**Naive Bayes Accuracy: 96.53%**

## 31. Support Vector Machine (SVM)

```python
from sklearn.svm import SVC

sm = SVC()

sm.fit(x_train, y_train)

y_pred3 = sm.predict(x_test)

y_pred3
```

**Explanation:**

Support Vector Machine is a supervised learning algorithm used for classification.

It attempts to identify a decision boundary that separates different classes.

### Calculate SVM Accuracy

```python
score3 = accuracy_score(y_test, y_pred3)

score3
```

**Output:**

```text
0.9742822967
```

**SVM Accuracy: 97.43%**

## 32. Decision Tree Algorithm

```python
from sklearn.tree import DecisionTreeClassifier

data = DecisionTreeClassifier(
    criterion="entropy"
)

data.fit(x_train, y_train)

y_pred4 = data.predict(x_test)

y_pred4
```

**Explanation:**

Decision Tree is a supervised Machine Learning algorithm that makes predictions using a tree-like structure.

It uses decision rules to classify messages into different categories.

### Calculate Decision Tree Accuracy

```python
score4 = accuracy_score(y_test, y_pred4)

score4
```

**Output:**

```text
0.9635167464
```

**Decision Tree Accuracy: 96.35%**

## 33. Random Forest Algorithm

```python
from sklearn.ensemble import RandomForestClassifier

rc = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    class_weight="balanced"
)

rc.fit(x_train, y_train)

y_pred5 = rc.predict(x_test)

y_pred5
```

**Explanation:**

Random Forest is an ensemble learning algorithm that combines multiple decision trees to make a prediction.

- `n_estimators=100` creates 100 decision trees.
- `random_state=42` makes the model reproducible.
- `class_weight="balanced"` adjusts class weights based on class frequencies.

### Calculate Random Forest Accuracy

```python
score5 = accuracy_score(y_test, y_pred5)

score5
```

**Output:**

```text
0.9856459330
```

**Random Forest Accuracy: 98.56%**

---

# 📈 MODEL ACCURACY COMPARISON

## 34. Create Model Comparison DataFrame

```python
df1 = pd.DataFrame({
    "Model Name": [
        "KNeighbours",
        "Naive Bayes",
        "SVM",
        "Decision Tree",
        "Random Forest"
    ],
    "score": [
        score1,
        score2,
        score3,
        score4,
        score5
    ]
})

df1
```

**Output:**

| Model Name | Accuracy Score |
|---|---:|
| KNeighbours | 0.892344 |
| Naive Bayes | 0.965311 |
| SVM | 0.974282 |
| Decision Tree | 0.963517 |
| Random Forest | 0.985646 |

## 35. Visualize Model Accuracy

```python
plt.figure(figsize=(10, 5))

plt.bar(
    df1["Model Name"],
    df1["score"],
    color="purple"
)

plt.xlabel("Machine Learning Algorithms")
plt.ylabel("Accuracy Score")
plt.title("Comparison of Machine Learning Models")

plt.xticks(rotation=20)

plt.show()
```

**Explanation:**

The bar chart compares the accuracy scores of all five Machine Learning algorithms.

The model with the highest recorded accuracy is Random Forest.

---

# 📩 TESTING A NEW SMS MESSAGE

## 36. Predict a New Message

```python
message = [
    "Congratulations! You have won a free prize. Call now to claim your reward!"
]

mes = vec.transform(message)

pred = sm.predict(mes)

print("Message:", message[0])

print("Prediction:", pred[0])

if pred[0] == 0:
    print("Spam Message")
else:
    print("Ham Message")
```

**Explanation:**

- A new SMS message is provided as input.
- `vec.transform()` converts the message into TF-IDF features using the previously fitted vectorizer.
- `sm.predict()` predicts the message category using the trained SVM model.
- The predicted value is converted into its corresponding category.

**Sample Output:**

```text
Message: Congratulations! You have won a free prize.
Call now to claim your reward!

Prediction: 0

Spam Message
```

**Note:** The notebook's original final `if` condition had the spam and ham labels reversed. The condition above follows the actual mapping used in the project: `0 = Spam` and `1 = Ham`.

---

# 📊 FINAL MODEL ACCURACY RESULTS

The following accuracy scores were recorded in the uploaded notebook.

| No. | Algorithm | Accuracy | Performance |
|---:|---|---:|---|
| 1 | K-Nearest Neighbors | 89.23% | 89.23% |
| 2 | Naive Bayes | 96.53% | 96.53% |
| 3 | Support Vector Machine | 97.43% | 97.43% |
| 4 | Decision Tree | 96.35% | 96.35% |
| 5 | Random Forest | **98.56%** | **98.56%** |

## 🏆 Best Performing Algorithm

**Random Forest achieved the highest recorded accuracy of 98.56%** among the five algorithms tested in this notebook.

This result is based on the notebook's train-test split and preprocessing workflow. It is an accuracy comparison, not a complete evaluation of precision, recall, or false-positive performance.

---

# 📁 PROJECT STRUCTURE

```text
SMS-Spam-Detection/
│
├── spam.csv
│
├── spam.ipynb
│
└── README.md
```

### File Description

| File | Description |
|---|---|
| `spam.csv` | SMS dataset used for training and testing |
| `spam.ipynb` | Jupyter Notebook containing the complete implementation |
| `README.md` | Project documentation |

---

# ⚙️ HOW TO RUN THIS PROJECT

### Step 1: Clone the Repository

```bash
git clone https://github.com/poornimag2020/SMS-Spam-Detection.git
```

### Step 2: Open the Project Folder

```bash
cd SMS-Spam-Detection
```

### Step 3: Install Required Libraries

```bash
pip install numpy pandas matplotlib seaborn nltk scikit-learn
```

### Step 4: Open Jupyter Notebook

```bash
jupyter notebook
```

### Step 5: Open the Notebook

Open `spam.ipynb` and run the cells in sequence.

### Step 6: Keep the Dataset in the Project Folder

Make sure `spam.csv` is available in the same folder as the notebook, or update the dataset path in the code.

---

# 📚 CONCEPTS LEARNED

Through this project, the following concepts were applied:

- Python programming
- Data loading and data manipulation
- Data cleaning
- Missing value checking
- Data type conversion
- Data visualization
- Natural Language Processing
- Tokenization
- Text normalization
- Stemming
- Stopword removal
- TF-IDF feature extraction
- Train-test splitting
- Supervised Machine Learning
- Classification algorithms
- Model prediction
- Accuracy evaluation
- Model comparison

---

# 🔮 FUTURE IMPROVEMENTS

The project can be improved further by:

- Applying cross-validation.
- Evaluating precision, recall, and F1-score.
- Generating a confusion matrix.
- Testing additional classification algorithms.
- Improving text preprocessing.
- Using a scikit-learn Pipeline to fit TF-IDF only on training data and avoid data leakage.
- Developing a simple web application using Streamlit.
- Allowing users to enter messages and receive real-time predictions.

---

# 📝 CONCLUSION

The SMS Spam Detection project demonstrates how Natural Language Processing and Machine Learning can be combined to classify SMS messages.

The dataset was cleaned and preprocessed using tokenization, stemming, and stopword removal. TF-IDF was used to transform text messages into numerical features. Five classification algorithms were trained and compared.

Among the tested models, **Random Forest achieved the highest recorded accuracy of 98.56%**.

This project provided practical experience in text preprocessing, feature extraction, classification, and model evaluation using Python.

---

## 👩‍💻 AUTHOR

**Poornima G**

- GitHub: [github.com/poornimag2020](https://github.com/poornimag2020)
- LinkedIn: [linkedin.com/in/poornima-g](https://www.linkedin.com/in/poornima-g-/)

---

## 🔖 TECHNICAL SKILLS

`Python` `Pandas` `NumPy` `Matplotlib` `NLTK` `NLP` `TF-IDF` `Scikit-learn` `Machine Learning` `Classification` `Data Preprocessing` `Data Visualization`

---

**⭐ If you find this project useful, feel free to explore the repository and share your feedback!**
