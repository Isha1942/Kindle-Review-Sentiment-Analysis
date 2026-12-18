# Kindle Review Sentiment Analysis

A Natural Language Processing (NLP) and Machine Learning project that classifies Kindle book reviews into positive and negative sentiments using Gaussian Naive Bayes.

## Project objective

Compare two text feature extraction techniques: Bag of Words (BoW) and Term Frequency–Inverse Document Frequency (TF-IDF).

## Technologies

- Python
- Pandas
- NLTK
- Beautiful Soup
- Scikit-learn
- Jupyter Notebook

## Project workflow

1. Load and clean Kindle review data.
2. Convert ratings into sentiment labels: negative (rating below 3) and positive (rating of 3 or above).
3. Preprocess reviews: lowercase conversion, HTML and URL removal, stopword removal and lemmatization.
4. Split data into 80% training and 20% testing sets.
5. Extract text features using BoW and TF-IDF.
6. Train separate Gaussian Naive Bayes models.
7. Compare accuracy, confusion matrices, precision, recall and F1-score.
8. Predict sentiment for a new review.

## Files

| File | Purpose |
| --- | --- |
| `Kindle_Review_Sentiment_Analysis.ipynb` | Complete NLP workflow and model evaluation |
| `requirements.txt` | Python dependencies |
| `README.md` | Project overview and setup instructions |

## Dataset

This notebook expects a file named `all_kindle_review.csv` with at least these two columns:

- `reviewText`: Review text
- `rating`: Numeric rating on a 1–5 scale

The dataset is not included here. Obtain it from the original source used for the project and place it next to the notebook. Check the dataset's license before publishing or redistributing it.

## How to run

1. Open a terminal in the project folder.
2. Create and activate a Python virtual environment:

   ```bash
   python -m venv .venv
   ```

   Windows (Command Prompt):

   ```bat
   .venv\Scripts\activate
   ```

   macOS/Linux:

   ```bash
   source .venv/bin/activate
   ```

3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Launch Jupyter Notebook:

   ```bash
   jupyter notebook
   ```

5. Open the notebook and choose **Run All**. The first run may require internet access for NLTK resources.

## Results

The notebook compares both models with accuracy, confusion matrices and classification reports. Actual scores are produced when the original dataset is available and the notebook is run. No unverified accuracy figures are reported here.

## Limitations and future improvements

- Three-star reviews are classified as positive according to the original labeling rule.
- Gaussian Naive Bayes is an educational baseline. Dense arrays can consume memory; the vocabulary is limited to 4,000 features to help reduce this.
- Future improvements could compare sparse-friendly Multinomial Naive Bayes, Logistic Regression and other classifiers, and consider a separate neutral class.

## Author

Ishwari Dilip Korbu

GitHub: [Isha1942](https://github.com/Isha1942)
