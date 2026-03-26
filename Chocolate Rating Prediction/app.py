import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error

# ---------------------------
# Page Config
# ---------------------------
st.set_page_config(page_title="Chocolate Predictor", page_icon="🍫")

# ---------------------------
# Load Dataset
# ---------------------------
df = pd.read_csv("chocolate.csv")

# Clean column names
df.columns = df.columns.str.strip()
df.columns = df.columns.str.replace('\xa0', ' ')
df.columns = df.columns.str.replace('\n', ' ')
df.columns = df.columns.str.replace('.', ' ', regex=False)
df.columns = df.columns.str.lower()

# Clean Cocoa Percent
df['cocoa percent'] = df['cocoa percent'].astype(str).str.replace('%', '').astype(float)

# Fill missing values
df['bean type'] = df['bean type'].fillna('Unknown')
df['broad bean origin'] = df['broad bean origin'].fillna('Unknown')

# ---------------------------
# Sidebar
# ---------------------------
st.sidebar.title("🔍 Options")
show_data = st.sidebar.checkbox("Show Dataset")
show_graph = st.sidebar.checkbox("Show Graph")

# ---------------------------
# Encoding
# ---------------------------
le1 = LabelEncoder()
le2 = LabelEncoder()
le3 = LabelEncoder()

df['company location'] = le1.fit_transform(df['company location'])
df['bean type'] = le2.fit_transform(df['bean type'])
df['broad bean origin'] = le3.fit_transform(df['broad bean origin'])

# ---------------------------
# Features & Target
# ---------------------------
X = df[['cocoa percent','company location','bean type','broad bean origin']]
y = df['rating']

# Train Model
model = RandomForestRegressor()
model.fit(X, y)

# Model evaluation
y_pred = model.predict(X)
mae = mean_absolute_error(y, y_pred)

# ---------------------------
# UI
# ---------------------------
st.title("🍫 Chocolate Rating Predictor")
st.write("Predict chocolate rating using Machine Learning")

# Show dataset
if show_data:
    st.subheader("📊 Dataset Preview")
    st.dataframe(df.head())

# Show graph
if show_graph:
    st.subheader("📈 Cocoa % vs Rating")
    fig, ax = plt.subplots()
    ax.scatter(df['cocoa percent'], df['rating'])
    ax.set_xlabel("Cocoa Percent")
    ax.set_ylabel("Rating")
    st.pyplot(fig)

# ---------------------------
# User Inputs
# ---------------------------
st.subheader("🔢 Enter Details")

cocoa = st.slider("Cocoa Percent", 50, 100, 70)
company = st.selectbox("Company Location", le1.classes_)
bean = st.selectbox("Bean Type", le2.classes_)
origin = st.selectbox("Bean Origin", le3.classes_)

# Encode user input
company_enc = le1.transform([company])[0]
bean_enc = le2.transform([bean])[0]
origin_enc = le3.transform([origin])[0]

# ---------------------------
# Prediction
# ---------------------------
if st.button("Predict Rating"):
    input_data = np.array([[cocoa, company_enc, bean_enc, origin_enc]])
    prediction = model.predict(input_data)

    st.success(f"⭐ Predicted Rating: {round(prediction[0],2)}")

# ---------------------------
# Model Info
# ---------------------------
st.sidebar.subheader("📌 Model Info")
st.sidebar.write(f"MAE: {round(mae,2)}")
st.sidebar.write("Model: Random Forest")