# Lab 01 — Sentiment Analysis Using Traditional Machine Learning


## 1. Objective

To practise basic NLP by building a sentiment classifier: preprocess text, represent it with Bag-of-Words, train a classical ML model and evaluate it, including on custom test sentences.

**Dataset:** UCI *Sentiment Labelled Sentences* (3,000 Amazon, IMDb and Yelp reviews, labelled positive or negative).
**Tools:** Python, pandas, NumPy, scikit-learn, matplotlib, seaborn.

## 2. Tasks and Implementation

I implemented the entire workflow in a step-by-step Jupyter notebook:
**Notebook Path:** [`notebook/Lab01_Sentiment_Analysis_ML.ipynb`](notebook/Lab01_Sentiment_Analysis_ML.ipynb)

### Task 1: Dataset Acquisition & Loading
- Downloaded and extracted the UCI dataset (`sentiment.zip`) automatically using `urllib` and `zipfile`.
- Loaded review files from all three sources: `amazon_cells_labelled.txt`, `imdb_labelled.txt`, and `yelp_labelled.txt`.
- Combined them into one unified DataFrame with 3,000 sentences (1,000 from each domain: exactly 500 positive and 500 negative).
- Converted binary labels (`1` and `0`) into explicit string labels `"Positive"` and `"Negative"`.
- Checked data quality: verified there were **0 missing values** and identified **17 duplicate sentences**. Previewed the data cleanly using `display(df.head())`.

### Task 2: Basic Text Preprocessing
- Wrote a dedicated cleaning function `clean_text(t)`:
  1. Converted all text to lowercase.
  2. Removed punctuation, numbers, and special characters using regex (`[^a-z\s] -> " "`).
  3. Stripped out extra whitespace.
- Stored cleaned text in a new `clean_text` column while keeping the original text for sentence length calculations.

### Task 3: Exploratory Data Analysis (EDA)
- **Class Balance:** Plotted a bar chart showing the exact 50:50 distribution (1,500 Positive vs. 1,500 Negative).
- **Source Breakdown:** Plotted the review count per source, confirming each platform has an even 500 positive and 500 negative split.
- **Top Words & Differences:** Found the 10 most frequent words in positive and negative reviews (excluding stop words). Extracted words unique to positive reviews (`pos_only`) and negative reviews (`neg_only`).
- **Review Length:** Plotted sentence word counts with a histogram and KDE curves per sentiment class, and generated summary statistics using `df.groupby("label")["word_count"].describe()`.

### Task 4: Train-Test Split
- Split the dataset into 80% training (2,400 sentences) and 20% test (600 sentences) using `train_test_split`.
- Used stratified sampling (`stratify=df['label']`, `random_state=42`) to guarantee the test set had exactly 300 Positive and 300 Negative samples.

### Task 5: Bag-of-Words Representation
- Fitted `CountVectorizer()` strictly on `X_train` to avoid data leakage, then transformed `X_test`.
- The vocabulary contained 4,629 unique terms with a matrix sparsity over 99%.
- Inspected a sample sentence to see how text translates into sparse non-zero count vectors.

### Task 6: Model Training
- Trained two classical linear classifiers on the Bag-of-Words features:
  - **Logistic Regression** (`max_iter=1000`)
  - **Linear SVM (`LinearSVC`)**

### Task 7: Model Evaluation & Error Diagnostics
- Evaluated both models using Accuracy, Precision, Recall, and F1-score with `pos_label="Positive"`.
- Plotted side-by-side Confusion Matrix heatmaps right under the results table.
- Printed a detailed `classification_report` for the best performing model.
- **Error Analysis:** Filtered misclassified test sentences into an `errors` DataFrame (`errors.sample(8)`) to examine why the model made wrong predictions.
- Inspected model coefficients (`coef_[0]`) to find the top 10 most influential positive and negative words.

### Extra: BoW vs. TF-IDF Benchmark & Comparison Graph
- Transformed text using `TfidfVectorizer()` and trained TF-IDF versions of both models.
- Compiled a complete 4-model performance table and plotted a grouped bar chart with values labeled on top of each bar.

### Task 8: Testing with New Sentences
- Tested the model on custom sentences with different sentiment patterns (straightforward positive/negative, subtle phrasing, and sarcasm).
- Calculated prediction confidence scores using `lr_model.predict_proba()` to see how sure the model was on each sentence.

### Task 9: Beyond Basic Bag-of-Words: Testing N-Grams & TF-IDF
- Systematically compared 4 feature representations (`BOW unigrams`, `BOW uni+bigrams`, `TF-IDF unigrams`, `TF-IDF uni+bigrams`) with Logistic Regression to see if bigrams and TF-IDF re-weighting improve results.

### Task 10: Observations & Discussion
- Added a detailed written reflection in the notebook analyzing model differences, feature representation impacts, error patterns, and the architectural reasons why Bag-of-Words falls short compared to modern Transformers.

---

## 3. Results and Evidence

All visual outputs and screenshot evidence from my notebook execution are organized in the screenshots directory:
**Screenshots Directory:** [`screenshots/`](screenshots/)

### 3.1 Quantitative Performance Benchmark ($N = 600$ Test Set)

| Model | Representation | Accuracy | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression (TF-IDF)** | **TF-IDF (unigrams)** | **0.8333** | **0.8106** | **0.8700** | **0.8392** |
| **Linear SVM (TF-IDF)** | **TF-IDF (unigrams)** | 0.8233 | 0.8012 | 0.8600 | 0.8296 |
| **Logistic Regression** | **BoW (unigrams)** | 0.8217 | 0.8044 | 0.8500 | 0.8266 |
| **Linear SVM** | **BoW (unigrams)** | 0.8100 | 0.7835 | 0.8567 | 0.8185 |

### 3.2 Feature Representation Benchmark (Logistic Regression)

| Feature Representation | N-Gram Range | Accuracy | F1-Score | Finding & Practical Takeaway |
| :--- | :---: | :---: | :---: | :--- |
| **BOW (unigrams)** | $(1, 1)$ | 0.8217 | 0.8266 | Baseline unigram model using raw counts |
| **BOW (uni+bigrams)** | $(1, 2)$ | 0.8317 | 0.8358 | **+1.00% Accuracy gain** by picking up 2-word phrases like `"not good"` |
| **TF-IDF (unigrams)** | $(1, 1)$ | **0.8333** | **0.8392** | **Best overall result**; down-weights common non-informative words |
| **TF-IDF (uni+bigrams)** | $(1, 2)$ | 0.8267 | 0.8323 | Slight drop due to increased feature sparsity in short reviews |

### 3.3 Confusion Matrix Diagnostics (BoW Models)

- **Logistic Regression (BoW):**
  - **True Negatives (TN):** 238 | **False Positives (FP):** 62
  - **False Negatives (FN):** 45 | **True Positives (TP):** 255
  - **Overall Accuracy:** $\frac{238 + 255}{600} = 82.17\%$
- **Linear SVM (BoW):**
  - **True Negatives (TN):** 229 | **False Positives (FP):** 71
  - **False Negatives (FN):** 43 | **True Positives (TP):** 257
  - **Overall Accuracy:** $\frac{229 + 257}{600} = 81.00\%$

### 3.4 Visual Evidence & Task Screenshots

| Task / Step | What It Shows | Screenshot File |
| :--- | :--- | :---: |
| **Task 1: Dataset Ingestion** | Loaded 3,000 rows across Amazon, IMDb, and Yelp with preview table | [01_Dataset_Loading.png](screenshots/01_Dataset_Loading.png) |
| **Task 2: Text Preprocessing** | Sample sentences before and after cleaning and normalization | [02_Text_Preprocessing.png](screenshots/02_Text_Preprocessing.png) |
| **Task 3: Sentiment Distribution** | Bar chart showing the 1,500 Positive vs. 1,500 Negative class balance | [03_Sentiment_Distribution.png](screenshots/03_Sentiment_Distribution.png) |
| **Task 3: Top 10 Words** | Top positive words (`great`, `good`) vs. negative words (`bad`) | [04_Top10_Positive_and_Negative_Words.png](screenshots/04_Top10_Positive_and_Negative_Words.png) |
| **Task 3: Sentiments by Source** | Balanced 500 review distribution across Amazon, IMDb, and Yelp | [05_Sentiment_Distribution_by_Source.png](screenshots/05_Sentiment_Distribution_by_Source.png) |
| **Task 3: Word Count Distribution** | Sentence length histogram and KDE curves comparing sentiments | [06_Word_Count_Distribution_by_%20Sentiment.png](screenshots/06_Word_Count_Distribution_by_%20Sentiment.png) |
| **Task 5: BoW Vectorization** | CountVectorizer vocabulary extraction (4,629 terms) and sparse shape | [07_BOW_Representation.png](screenshots/07_BOW_Representation.png) |
| **Task 6 & 7: Model Evaluation** | Evaluation benchmark table comparing Logistic Regression and Linear SVM | [08_Model_Training_and_Evaluation.png](screenshots/08_Model_Training_and_Evaluation.png) |
| **Task 7: Confusion Matrices** | 1x2 Heatmap grid comparing Logistic Regression and Linear SVM | [09_Confusion_Matrix.png](screenshots/09_Confusion_Matrix.png) |
| **Task 7: Classification Report** | Full classification report for Logistic Regression (F1: 0.8266) | [10_BOW_Logistic_Regression.png](screenshots/10_BOW_Logistic_Regression.png) |
| **Extra: Performance Benchmark** | Complete 4-model comparison table and grouped bar chart (BoW vs. TF-IDF) | [11_Evaluating_model_performance.png](screenshots/11_Evaluating_model_performance.png) |
| **Task 8: Unseen Predictions** | Model predictions and probability confidence scores on custom sentences | [12_New_Sentence_Predictions.png](screenshots/12_New_Sentence_Predictions.png) |
| **Task 9: N-Grams & TF-IDF** | Performance comparison across unigrams, bigrams, and TF-IDF variations | [13_Testing_N-Grams_and_TF-IDF.png](screenshots/13_Testing_N-Grams_and_TF-IDF.png) |

### 3.5 Inference on Unseen Test Sentences & Confidence Scores

```text
Input Sentence : "I absolutely love this phone, the battery is great!"
Prediction     : Positive  (P(Positive) = 0.99)  <-- Correct, strong positive words

Input Sentence : "Terrible service, I am very disappointed."
Prediction     : Negative  (P(Positive) = 0.08)  <-- Correct, strong negative words

Input Sentence : "The food was not good at all."
Prediction     : Negative  (P(Positive) = 0.15)  <-- Correctly handled

Input Sentence : "It was okay, nothing special."
Prediction     : Negative  (P(Positive) = 0.35)  <-- Correct, slight negative bias

Input Sentence : "Not bad, actually quite nice."
Prediction     : Negative  (P(Positive) = 0.15)  <-- MISCLASSIFIED (Negation error)

Input Sentence : "Oh great, another delay. Just perfect."
Prediction     : Positive  (P(Positive) = 0.97)  <-- MISCLASSIFIED (Sarcasm failure: 97% confident it's positive)
```

---

### 4. Observations

Model and feature comparisons: The differences between configurations are small. Logistic Regression outperformed the SVM by about 1 point of accuracy (7 sentences out of 600); TF-IDF outperformed raw counts by a similar margin; and bigrams improved BoW but reduced TF-IDF accuracy. With a single train/test split of 600 sentences, these gaps are within what random variation could produce, so no configuration can be called clearly superior. TF-IDF with unigrams scored highest (F1 0.8392), but cross-validation would be needed to confirm this.

Vocabulary: "great" and "good" dominate the positive reviews, and "bad" dominates the negative ones. Domain words such as "movie", "film", "phone" and "food" appear in both lists, which is why the words unique to each list were also extracted (positive: best, excellent, great, love, nice; negative: bad, don, time, work, worst). The appearance of "don" points to a weakness in the cleaning step: removing punctuation before handling contractions turns "don't" into "don" and "t", and "I'm" into "i m" (visible in the preprocessing screenshot). Contractions should be expanded before punctuation is removed.

Review length: Positive and negative reviews have almost identical length distributions (mean of about 12 words), so length is not a useful feature for this task.

Error analysis: The model misclassified 107 of 600 test sentences (17.8%). Some errors involve sentences with no strong sentiment word ("Eclectic selection." labelled positive, predicted negative). Others contain mixed signals ("Soggy and not good." labelled negative, predicted positive), where the strongly positive weight of "good" probably outweighed the other terms. This explanation was not verified in detail.

Custom sentences: Clear sentiment was classified correctly with high confidence. "Not bad, actually quite nice." was predicted negative because BoW treats "not" and "bad" as independent negative features and cannot represent that together they express a positive meaning. The sarcastic sentence was predicted positive with probability 0.97, since "great" and "perfect" carry strong positive weights and the model has no representation of tone.

Limitations: The 17 duplicate sentences were not removed, so some may appear in both training and test sets, which could slightly inflate the scores. The dataset also contains only clearly positive or negative sentences, so a sentence such as "It was okay, nothing special." has no appropriate class in a binary model.

### 5. Learning Outcomes
Built an end-to-end text classification workflow in scikit-learn: loading, cleaning, splitting, vectorising, training and evaluating.
Understood why vectorisers must be fitted on training data only, and how stratified splitting preserves class balance.
Examined Bag-of-Words and TF-IDF representations directly, including their sparsity, and tested the effect of adding bigrams.
Evaluated a classifier with precision, recall, F1 and confusion matrices rather than accuracy alone, and used error analysis to find weaknesses.
Identified concrete limits of count-based models (word order, negation, sarcasm), which motivates the embedding and Transformer approaches covered in later weeks.