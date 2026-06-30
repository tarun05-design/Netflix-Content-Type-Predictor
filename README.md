## Run locally

```bash
git clone httpsgithub.comtarun05-designNetflix-Content-Type-Predictor.git
cd Netflix-Content-Type-Predictor
pip install -r requirements.txt
streamlit run app.py
```

## Model

 Feature             Description                              
---------------------------------------------------------------
 `release_year`      Year the title was released               
 `genre_count`       Number of genres listed for the title      
 `title_word_count`  Number of words in the title               

Model `RandomForestClassifier` (scikit-learn) trained on the Kaggle Netflix Titles dataset, predicting `Movie` vs `TV Show`.

## Tech stack

Streamlit · scikit-learn · Plotly · Pandas