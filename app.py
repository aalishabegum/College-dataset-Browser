import streamlit as st
import pandas as pd
import sqlite3
import joblib
import base64
from sklearn.preprocessing import LabelEncoder
import os

# =====================================
# PAGE CONFIG
# =====================================

st.set_page_config(
    page_title="College Prediction System",
    page_icon="🎓",
    layout="wide"
)

# =====================================
# BACKGROUND IMAGE
# =====================================

def set_bg():

    try:
        # Try a few common file names for the background image
        img_path = "cherry.jpg.jpeg"
        if not os.path.exists(img_path):
            img_path = "cherry.jpg"
            if not os.path.exists(img_path):
                img_path = " cherry.jpg"

        with open(img_path,"rb") as img:
            encoded=base64.b64encode(img.read()).decode()
            bg_css = f'background-image:url("data:image/jpeg;base64,{encoded}");'
    except Exception:
        # Fallback if image isn't found
        bg_css = 'background-color:#1e1e1e;'

    st.markdown(f"""
    <style>

    .stApp{{
        {bg_css}
        background-size:cover;
        background-position:center;
        background-repeat:no-repeat;
        background-attachment:fixed;
    }}

    h1,h2,h3,h4,h5,h6,p,label,span{{
        color:white !important;
    }}

    .stButton>button{{
        background-color:#E91E63;
        color:white;
        border-radius:8px;
        font-weight:bold;
    }}

    </style>
    """,unsafe_allow_html=True)

set_bg()

st.markdown(
"""
<h1 style='text-align:center;color:white;'>
🎓 College Prediction System
</h1>
""",
unsafe_allow_html=True)

# =====================================
# DATABASE
# =====================================

conn=sqlite3.connect(
    "users.db",
    check_same_thread=False
)

c=conn.cursor()

c.execute("""
CREATE TABLE IF NOT EXISTS users(
username TEXT PRIMARY KEY,
password TEXT
)
""")

conn.commit()

# =====================================
# FUNCTIONS
# =====================================

def register(username,password):

    try:

        c.execute(
            "INSERT INTO users VALUES(?,?)",
            (username,password)
        )

        conn.commit()

        return True

    except:

        return False


def login(username,password):

    c.execute(
        "SELECT * FROM users WHERE username=? AND password=?",
        (username,password)
    )

    return c.fetchone()

# =====================================
# SESSION
# =====================================

if "logged_in" not in st.session_state:

    st.session_state.logged_in=False

if "page" not in st.session_state:

    st.session_state.page="Home"

if "dataset" not in st.session_state:

    st.session_state.dataset=None

if "model" not in st.session_state:

    st.session_state.model=None

# =====================================
# LOGIN / REGISTER
# =====================================

if not st.session_state.logged_in:

    st.sidebar.title("Menu")

    menu=st.sidebar.selectbox(
        "Choose",
        ["Login","Register"]
    )

    if menu=="Register":

        username=st.text_input("Username")

        password=st.text_input(
            "Password",
            type="password"
        )

        if st.button("Register"):

            if register(username,password):

                st.success("Registration Successful")

            else:

                st.error("Username already exists")

    else:

        username=st.text_input("Username")

        password=st.text_input(
            "Password",
            type="password"
        )

        if st.button("Login"):

            if login(username,password):

                st.session_state.logged_in=True

                st.rerun()

            else:

                st.error("Invalid Username or Password")

# =====================================
# DASHBOARD
# =====================================

else:

    st.sidebar.success("Welcome")

    if st.sidebar.button("🏠 Home"):

        st.session_state.page="Home"

    if st.sidebar.button("📂 Upload Dataset"):

        st.session_state.page="Upload"

    if st.sidebar.button("📊 Dataset Info"):

        st.session_state.page="Info"

    if st.sidebar.button("🤖 Prediction"):

        st.session_state.page="Prediction"

    if st.sidebar.button("🎉 Fun Facts"):

        st.session_state.page="Fun Facts"

    if st.sidebar.button("🚪 Logout"):

        st.session_state.page="Logout"

    page=st.session_state.page

    # =====================================
    # HOME
    # =====================================

    if page=="Home":

        st.header("🏠 Home")

        st.write("""
Welcome to the **College Prediction System**.

### Features

- 📂 Upload College Dataset
- 📊 View Dataset Information
- 🤖 Upload Machine Learning Model
- 🎓 Predict College
- 🎉 Explore Interesting Fun Facts
""")
    # =====================================
    # UPLOAD DATASET
    # =====================================

    elif page == "Upload":

        st.header("📂 Upload Dataset")

        uploaded_file = st.file_uploader(
            "Upload College Dataset (.csv)",
            type=["csv"]
        )

        if uploaded_file is not None:

            df = pd.read_csv(uploaded_file)

            # Remove extra spaces
            df.columns = df.columns.str.strip()

            st.session_state.dataset = df

            st.success("✅ Dataset Uploaded Successfully")

            st.dataframe(df.head())

    # =====================================
    # DATASET INFORMATION
    # =====================================

    elif page == "Info":

        if st.session_state.dataset is None:

            st.warning("Please upload a dataset first.")

        else:

            df = st.session_state.dataset

            st.header("📊 Dataset Information")

            st.subheader("First 5 Rows")
            st.dataframe(df.head())

            st.subheader("Last 5 Rows")
            st.dataframe(df.tail())

            st.subheader("Shape")
            st.write(df.shape)

            st.subheader("Columns")
            st.write(df.columns.tolist())

            st.subheader("Data Types")
            st.write(df.dtypes)

            st.subheader("Missing Values")
            st.write(df.isnull().sum())

            st.subheader("Duplicate Rows")
            st.write(df.duplicated().sum())

            st.subheader("Statistical Summary")
            st.dataframe(df.describe())

            # ==========================
            # REMOVE DUPLICATES
            # ==========================

            if st.button("Remove Duplicate Rows"):

                df = df.drop_duplicates()

                st.session_state.dataset = df

                st.success("Duplicate rows removed successfully.")

            # ==========================
            # FILL MISSING VALUES
            # ==========================

            if st.button("Fill Missing Values"):

                for col in df.columns:

                    if pd.api.types.is_numeric_dtype(df[col]):

                        df[col] = df[col].fillna(df[col].mean())

                    else:

                        df[col] = df[col].fillna(df[col].mode()[0])

                st.session_state.dataset = df

                st.success("Missing values filled successfully.")

            # ==========================
            # LABEL ENCODING
            # ==========================

            if st.button("Apply Label Encoding"):

                encoded_df = df.copy()

                encoders = {}

                for col in encoded_df.columns:

                    if not pd.api.types.is_numeric_dtype(encoded_df[col]):

                        encoder = LabelEncoder()

                        encoded_df[col] = encoder.fit_transform(
                            encoded_df[col].astype(str)
                        )

                        encoders[col] = encoder

                st.session_state.dataset = encoded_df

                st.success("✅ Label Encoding Completed")

                st.dataframe(encoded_df.head())
    # =====================================
    # PREDICTION
    # =====================================

    elif page == "Prediction":

        if st.session_state.dataset is None:

            st.warning("Please upload the dataset first.")

        else:

            st.header("🤖 College Prediction")

            model_file = st.file_uploader(
                "Upload Trained Model (.pkl)",
                type=["pkl"]
            )

            if model_file is not None:

                st.session_state.model = joblib.load(model_file)

                st.success("✅ Model Loaded Successfully")

            if st.session_state.model is not None:

                df = st.session_state.dataset.copy()

                # Remove spaces from column names
                df.columns = df.columns.str.strip()

                # Rename first column if needed
                if "Unnamed: 0" in df.columns:

                    df.rename(
                        columns={"Unnamed: 0":"College"},
                        inplace=True
                    )

                # Keep original data for building the UI
                orig_df = df.copy()

                # Encode object columns
                encoders = {}

                for col in df.columns:

                    if not pd.api.types.is_numeric_dtype(df[col]):

                        encoder = LabelEncoder()

                        df[col] = encoder.fit_transform(
                            df[col].astype(str)
                        )

                        encoders[col] = encoder

                # Target column
                target = "Grad.Rate"

                X = df.drop(columns=[target])

                y = df[target]

                # ==========================
                # DATASET PREDICTION
                # ==========================

                if st.button("Predict Dataset"):

                    try:
                        # Model expects 'Unnamed: 0'
                        X_pred = X.rename(columns={"College": "Unnamed: 0"})
                        prediction = st.session_state.model.predict(X_pred)

                        result = pd.DataFrame({

                            "Actual": y,
                            "Predicted": prediction

                        })

                        st.success("Prediction Completed")

                        st.dataframe(result)

                    except Exception as e:

                        st.error(e)

                st.markdown("---")

                st.subheader("🎓 Predict College")

                user_input = {}

                orig_X = orig_df.drop(columns=[target])

                for col in orig_X.columns:

                    if pd.api.types.is_numeric_dtype(orig_X[col]):

                        user_input[col] = st.number_input(
                            col,
                            value=float(orig_X[col].iloc[0])
                        )

                    else:

                        values = list(
                            orig_df[col]
                            .astype(str)
                            .unique()
                        )

                        user_input[col] = st.selectbox(
                            col,
                            values
                        )

                if st.button("Predict College"):

                    input_df = pd.DataFrame([user_input])

                    # Encode object columns
                    for col in input_df.columns:

                        if col in encoders:

                            input_df[col] = encoders[col].transform(
                                input_df[col].astype(str)
                            )

                    try:
                        # Model expects 'Unnamed: 0'
                        input_df_pred = input_df.rename(columns={"College": "Unnamed: 0"})
                        prediction = st.session_state.model.predict(input_df_pred)

                        if "Grad.Rate" in encoders:

                            prediction = encoders["Grad.Rate"].inverse_transform(
                                prediction
                            )

                        st.success(
                            f"🎓 Predicted Graduation Rate : {prediction[0]}%"
                        )

                    except Exception as e:

                        st.error(e)
    # =====================================
    # FUN FACTS
    # =====================================

    elif page == "Fun Facts":

        st.header("🎉 Fun Facts About Colleges")

        st.markdown("""
        ### 🎓 Did You Know?

        - 🏛️ The oldest university in the world is **University of Bologna (1088)**  
        - 📚 IITs in India are among the **most competitive institutes globally**  
        - 🌍 Harvard University has the largest academic library system in the world  
        - 🎯 Stanford University was founded with the goal of promoting public welfare  
        - 🧠 Many modern AI researchers come from top colleges like MIT & Stanford  
        - 🏫 Some universities accept less than **5% of applicants**
        
        ### 😄 Random College Fun

        - Coffee = fuel for every engineering student ☕  
        - Assignments are always due “tomorrow” 😅  
        - Exams come faster than semester starts 📅  
        - Every student becomes a programmer during exam week 💻  
        """)
        
        st.info("💡 Tip: Choose the right college = better future opportunities!")