# Crop Recommendation System

Recommends the three most suitable crops for a field from a soil test (pH, N, P, K, Zn, S, soil colour) and the local climate, using a Random Forest classifier.

## Data

`data/crop_data.csv` has 3,867 field samples covering 12 crops (Teff, Maize, Wheat, Barley, Bean, Pea, Sorghum, Dagussa, Niger seed, Potato, Red Pepper, and Fallow). Each sample has soil measurements and 21 seasonal weather variables (humidity, max/min temperature, rainfall, wind, soil wetness, cloud cover, pressure).

The weather columns come from only 16 distinct area profiles, so the app lets you pick a **climate zone** instead of typing 21 numbers. Soil colour was recorded as free text with about 45 spellings, which were cleaned into 8 groups.

## Model

The model is a Random Forest with 300 trees. With 5-fold stratified cross-validation:

| Metric | Score |
|---|---|
| Top-1 accuracy | 52% |
| Top-3 accuracy | 83% |
| Majority-class baseline | 33% |

Crops are unevenly represented, which makes rare crops harder to predict. That is why the app shows the top three suggestions with confidence scores.

The original exploration, including EDA, feature selection, XGBoost and neural-network comparisons, is in `notebooks/crop_recommendation_colab.ipynb`.

## Run locally

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Deploy

On [share.streamlit.io](https://share.streamlit.io), create an app from this repository with branch `main` and main file `streamlit_app.py`.
