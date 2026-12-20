# SilaValue

Home valuation web app for EC113066 Final Project (Case CS01), Khon Kaen University.

Run locally:

    pip install -r requirements.txt
    streamlit run silavalue_web.py

Data: nakhon_sila_housing.csv (4,800 sales, 2022-2026)
Model: Linear Regression on log(price), 80/20 split, random_state=42
