# 🌾 Crop Recommendation System

A machine-learning web app that suggests the three most suitable crops for a field. It uses a soil test (pH, nitrogen, phosphorus, potassium, zinc, sulphur and soil colour) and the local climate. It is built with Python, scikit-learn and Streamlit.

**Live demo:** https://crop-recommendation-khushi.streamlit.app/

## Features

- Enter a soil test and pick a climate zone to get the **top 3 crops with confidence scores**.
- Input defaults are the dataset's median values, so the app works from the first click.
- A built-in **"How good is this model?"** section reports cross-validated accuracy.
- The model trains once when the app starts and is then cached, so predictions are instant.

## How it works

1. **Data cleaning:** soil colour was recorded as free text with about 45 different spellings, which are grouped into 8 colours.
2. **Climate zones:** the 21 seasonal weather columns come from only 16 distinct area profiles. The app offers these as presets, so you don't have to type 21 numbers.
3. **Model:** a Random Forest classifier with 300 trees is trained on 6 soil values, 21 weather values and the one-hot soil colour.
4. **Prediction:** the app ranks every crop by predicted probability and shows the top three.

## Dataset

`data/crop_data.csv` has **3,867 field samples** covering **12 classes**: Teff, Maize, Wheat, Barley, Bean, Pea, Sorghum, Dagussa, Niger seed, Potato, Red Pepper and Fallow (land left unplanted).

| Group | Columns |
|---|---|
| Soil | `Ph`, `N`, `P`, `K`, `Zn`, `S`, `Soilcolor` |
| Weather (per season: Winter, Spring, Summer, Autumn) | Humidity, max/min temperature, rainfall, wind speed, soil wetness, cloud cover, surface pressure |
| Target | `label` |

## Model performance

Results from 5-fold stratified cross-validation:

| Metric | Score |
|---|---|
| Top-1 accuracy | 52% |
| Top-3 accuracy | 83% |
| Majority-class baseline | 33% |

The crops are unevenly represented: Teff, Maize and Wheat make up most samples, so rare crops are harder to predict. For that reason the app shows three ranked suggestions instead of one answer.

The original exploration is in [`notebooks/crop_recommendation_colab.ipynb`](notebooks/crop_recommendation_colab.ipynb). It covers EDA, feature selection, and comparisons with XGBoost and a neural network. You can also [open the notebook in Google Colab](https://colab.research.google.com/drive/1rc3g2I5LVWZpKa75kXdhjE2gzn--0_bi?usp=sharing).

## Project structure

```
├── streamlit_app.py      # Streamlit user interface
├── model.py              # data cleaning, feature building, training and evaluation
├── data/crop_data.csv    # dataset
├── notebooks/            # original Colab notebook
└── requirements.txt
```

## Run locally

```bash
git clone https://github.com/KhushiRajSaxena/crop-recommendation-system.git
cd crop-recommendation-system
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Then open http://localhost:8501.

## Tech stack

Python · pandas · NumPy · scikit-learn · Streamlit

## Author

**Khushi Raj Saxena**: [GitHub](https://github.com/KhushiRajSaxena)

> This is a portfolio project, not agronomic advice.
