import streamlit as st
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


st.set_page_config(page_title="Iris Flower Classification", layout="wide")

st.title("🌸 Iris Flower Classification (KNN / SVM / Random Forest)")
st.write("Upload Iris dataset CSV and train a model to classify flower species.")

st.sidebar.header("Settings")
model_choice = st.sidebar.selectbox("Choose Model", ["KNN", "SVM", "Random Forest"])

uploaded_file = st.file_uploader("Upload Iris CSV", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)

    st.subheader("📌 Dataset Preview")
    st.dataframe(df.head())

    expected_cols = {"Id", "SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalWidthCm", "Species"}
    if not expected_cols.issubset(set(df.columns)):
        st.error("❌ Dataset columns do not match expected Iris dataset format.")
        st.stop()

    df = df.drop("Id", axis=1)

    X = df.drop("Species", axis=1)
    y = df["Species"]

    le = LabelEncoder()
    y_encoded = le.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
    )

    if model_choice == "KNN":
        model = Pipeline([
            ("scaler", StandardScaler()),
            ("model", KNeighborsClassifier(n_neighbors=5))
        ])
    elif model_choice == "SVM":
        model = Pipeline([
            ("scaler", StandardScaler()),
            ("model", SVC(kernel="rbf", C=1.0, gamma="scale"))
        ])
    else:
        model = RandomForestClassifier(n_estimators=200, random_state=42)

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    st.success(f"✅ Model Trained Successfully! Accuracy: {acc:.4f}")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("📌 Confusion Matrix")
        cm = confusion_matrix(y_test, y_pred)
        st.write(cm)

    with col2:
        st.subheader("📌 Classification Report")
        report = classification_report(y_test, y_pred, target_names=le.classes_, output_dict=True)
        st.dataframe(pd.DataFrame(report).transpose())

    st.subheader("🔮 Predict Species (Manual Input)")

    sl = st.number_input("Sepal Length (cm)", min_value=0.0, value=5.1)
    sw = st.number_input("Sepal Width (cm)", min_value=0.0, value=3.5)
    pl = st.number_input("Petal Length (cm)", min_value=0.0, value=1.4)
    pw = st.number_input("Petal Width (cm)", min_value=0.0, value=0.2)

    if st.button("Predict"):
        sample = [[sl, sw, pl, pw]]
        pred = model.predict(sample)
        species = le.inverse_transform(pred)[0]
        st.info(f"🌸 Predicted Species: **{species}**")
else:
    st.warning("Upload Iris.csv to start training.")
