
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os

from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    AdaBoostClassifier
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import LinearSVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
    roc_curve
)

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Hotel Booking Cancellation Prediction",
    page_icon="🏨",
    layout="wide"
)

st.title("🏨 Hotel Booking Cancellation Prediction")

st.write(
    "Machine Learning project using multiple classification "
    "algorithms, Grid Search CV and Random Search CV."
)

# ==========================================
# PATHS
# ==========================================

DATA_PATH = "E:/ML/hotel_bookings.csv"
MODEL_FOLDER = "Models"
MODEL_PATH = "Models/best_model.pkl"

os.makedirs(MODEL_FOLDER, exist_ok=True)

# ==========================================
# LOAD DATASET
# ==========================================

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

if not os.path.exists(DATA_PATH):

    st.error("Dataset not found. Please add E:/ML/hotel_bookings.csv inside Dataset folder.")
    st.stop()

df = load_data()

# ==========================================
# SIDEBAR NAVIGATION
# ==========================================

st.sidebar.title("🏨 Hotel Booking ML")

page = st.sidebar.radio(
    "Navigation",
    [
        "Home Dashboard",
        "Data Analysis",
        "Model Training",
        "Model Performance",
        "Prediction",
        "Dataset Explorer"
    ]
)

# ==========================================
# FEATURES
# ==========================================

features = [
    "hotel",
    "lead_time",
    "arrival_date_month",
    "stays_in_weekend_nights",
    "stays_in_week_nights",
    "adults",
    "children",
    "meal",
    "market_segment",
    "distribution_channel",
    "is_repeated_guest",
    "previous_cancellations",
    "deposit_type",
    "customer_type",
    "adr",
    "total_of_special_requests"
]

numeric_columns = [
    "lead_time",
    "stays_in_weekend_nights",
    "stays_in_week_nights",
    "adults",
    "children",
    "is_repeated_guest",
    "previous_cancellations",
    "adr",
    "total_of_special_requests"
]

categorical_columns = [
    "hotel",
    "arrival_date_month",
    "meal",
    "market_segment",
    "distribution_channel",
    "deposit_type",
    "customer_type"
]

# ==========================================
# PREPROCESSING FUNCTION
# ==========================================

def create_preprocessor():

    numeric_process = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_process = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        ))
    ])

    preprocessor = ColumnTransformer([
        ("num", numeric_process, numeric_columns),
        ("cat", categorical_process, categorical_columns)
    ])

    return preprocessor

# ==========================================
# HOME DASHBOARD
# ==========================================

if page == "Home Dashboard":

    st.header("Hotel Booking Dashboard")

    total_bookings = len(df)
    cancelled = int(df["is_canceled"].sum())
    not_cancelled = total_bookings - cancelled

    cancellation_rate = (
        cancelled / total_bookings * 100
        if total_bookings else 0
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Bookings", f"{total_bookings:,}")
    c2.metric("Cancelled", f"{cancelled:,}")
    c3.metric("Not Cancelled", f"{not_cancelled:,}")
    c4.metric("Cancellation Rate", f"{cancellation_rate:.2f}%")

    st.divider()

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Booking Status")

        status = df["is_canceled"].value_counts().reindex(
            [0, 1], fill_value=0
        )

        status.index = ["Not Cancelled", "Cancelled"]

        st.bar_chart(status)

    with col2:

        st.subheader("Hotel Distribution")

        st.bar_chart(df["hotel"].value_counts())

    st.subheader("Monthly Booking Trends")

    month_order = [
        "January", "February", "March",
        "April", "May", "June",
        "July", "August", "September",
        "October", "November", "December"
    ]

    monthly = df["arrival_date_month"].value_counts().reindex(
        month_order, fill_value=0
    )

    st.bar_chart(monthly)

# ==========================================
# DATA ANALYSIS
# ==========================================

elif page == "Data Analysis":

    st.header("Exploratory Data Analysis")

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Cancellation by Hotel")

        hotel_cancel = pd.crosstab(
            df["hotel"],
            df["is_canceled"]
        )

        hotel_cancel.columns = [
            "Not Cancelled",
            "Cancelled"
        ]

        st.bar_chart(hotel_cancel)

    with col2:

        st.subheader("Cancellation by Customer Type")

        customer_cancel = pd.crosstab(
            df["customer_type"],
            df["is_canceled"]
        )

        customer_cancel.columns = [
            "Not Cancelled",
            "Cancelled"
        ]

        st.bar_chart(customer_cancel)

    st.subheader("Market Segment Analysis")

    market_cancel = pd.crosstab(
        df["market_segment"],
        df["is_canceled"]
    )

    market_cancel.columns = [
        "Not Cancelled",
        "Cancelled"
    ]

    st.bar_chart(market_cancel)

    st.subheader("Average Lead Time")

    lead_time = df.groupby("is_canceled")["lead_time"].mean()

    lead_time.index = [
        "Not Cancelled",
        "Cancelled"
    ]

    st.bar_chart(lead_time)

    st.subheader("Correlation Heatmap")

    numeric_data = df.select_dtypes(include="number")

    fig, ax = plt.subplots(figsize=(14, 8))

    sns.heatmap(
        numeric_data.corr(),
        cmap="coolwarm",
        ax=ax
    )

    st.pyplot(fig)
    plt.close(fig)

# ==========================================
# MODEL TRAINING
# ==========================================

elif page == "Model Training":

    st.header("Classification Model Training")

    st.write("Train multiple models and find the best model using hyperparameter tuning.")

    if st.button("Start Model Training", type="primary"):

        with st.spinner("Training classification models..."):

            # Clean data

            data = df.drop_duplicates().copy()

            data = data.dropna(subset=["is_canceled"])

            X = data[features].copy()

            y = data["is_canceled"].astype(int)

            # Train test split

            X_train, X_test, y_train, y_test = train_test_split(
                X,
                y,
                test_size=0.20,
                random_state=42,
                stratify=y
            )

            # Classification algorithms

            models = {

                "Logistic Regression": LogisticRegression(max_iter=1000),

                "Decision Tree": DecisionTreeClassifier(random_state=42),

                "Random Forest": RandomForestClassifier(
                    n_estimators=100,
                    random_state=42,
                    n_jobs=-1
                ),

                "Extra Trees": ExtraTreesClassifier(
                    n_estimators=100,
                    random_state=42,
                    n_jobs=-1
                ),

                "KNN": KNeighborsClassifier(n_neighbors=5),

                "Naive Bayes": GaussianNB(),

                "Gradient Boosting": GradientBoostingClassifier(
                    random_state=42
                ),

                "AdaBoost": AdaBoostClassifier(random_state=42),

                "Linear SVM": LinearSVC(random_state=42)
            }

            results = []

            # Train all models

            progress = st.progress(0)

            for i, (name, algorithm) in enumerate(models.items()):

                pipeline = Pipeline([
                    ("preprocessing", create_preprocessor()),
                    ("classifier", algorithm)
                ])

                pipeline.fit(X_train, y_train)

                y_pred = pipeline.predict(X_test)

                results.append({

                    "Model": name,

                    "Accuracy": accuracy_score(y_test, y_pred),

                    "Precision": precision_score(
                        y_test, y_pred, zero_division=0
                    ),

                    "Recall": recall_score(
                        y_test, y_pred, zero_division=0
                    ),

                    "F1 Score": f1_score(
                        y_test, y_pred, zero_division=0
                    )

                })

                progress.progress((i + 1) / len(models))

            # Hyperparameter tuning

            tuning_models = {

                "Logistic Regression": (
                    LogisticRegression(max_iter=1000),
                    {
                        "classifier__C": [0.01, 0.1, 1, 10],
                        "classifier__class_weight": [None, "balanced"]
                    }
                ),

                "Decision Tree": (
                    DecisionTreeClassifier(random_state=42),
                    {
                        "classifier__max_depth": [5, 10, 15, 20, None],
                        "classifier__min_samples_split": [2, 5, 10],
                        "classifier__min_samples_leaf": [1, 2, 4]
                    }
                ),

                "Random Forest": (
                    RandomForestClassifier(
                        random_state=42,
                        n_jobs=1
                    ),
                    {
                        "classifier__n_estimators": [100, 150, 200],
                        "classifier__max_depth": [10, 20, None],
                        "classifier__min_samples_split": [2, 5],
                        "classifier__min_samples_leaf": [1, 2],
                        "classifier__class_weight": [None, "balanced"]
                    }
                )

            }

            tuning_results = []

            total_tuning = len(tuning_models) * 2
            tuning_progress = st.progress(0)
            count = 0

            for name, (algorithm, parameters) in tuning_models.items():

                pipeline = Pipeline([
                    ("preprocessing", create_preprocessor()),
                    ("classifier", algorithm)
                ])

                # Grid Search CV

                grid_search = GridSearchCV(
                    pipeline,
                    parameters,
                    cv=3,
                    scoring="f1",
                    n_jobs=-1,
                    verbose=0
                )

                grid_search.fit(X_train, y_train)

                grid_model = grid_search.best_estimator_

                tuning_results.append({

                    "Model": name,
                    "Method": "Grid Search CV",
                    "CV F1 Score": grid_search.best_score_,
                    "Best Parameters": str(grid_search.best_params_),
                    "Best Model": grid_model

                })

                count += 1
                tuning_progress.progress(count / total_tuning)

                # Random Search CV

                random_search = RandomizedSearchCV(
                    pipeline,
                    parameters,
                    n_iter=5,
                    cv=3,
                    scoring="f1",
                    random_state=42,
                    n_jobs=-1,
                    verbose=0
                )

                random_search.fit(X_train, y_train)

                random_model = random_search.best_estimator_

                tuning_results.append({

                    "Model": name,
                    "Method": "Random Search CV",
                    "CV F1 Score": random_search.best_score_,
                    "Best Parameters": str(random_search.best_params_),
                    "Best Model": random_model

                })

                count += 1
                tuning_progress.progress(count / total_tuning)

            # Select best model

            best_result = max(
                tuning_results,
                key=lambda x: x["CV F1 Score"]
            )

            best_model = best_result["Best Model"]

            best_model_name = best_result["Model"]

            best_method = best_result["Method"]

            # Final evaluation

            y_pred = best_model.predict(X_test)

            accuracy = accuracy_score(y_test, y_pred)

            precision = precision_score(
                y_test, y_pred, zero_division=0
            )

            recall = recall_score(
                y_test, y_pred, zero_division=0
            )

            f1 = f1_score(
                y_test, y_pred, zero_division=0
            )

            if hasattr(best_model, "predict_proba"):

                probabilities = best_model.predict_proba(X_test)[:, 1]

                roc_auc = roc_auc_score(y_test, probabilities)

            else:

                scores = best_model.decision_function(X_test)

                roc_auc = roc_auc_score(y_test, scores)

            # Save best model

            joblib.dump(best_model, MODEL_PATH)

            # Save baseline results

            results_df = pd.DataFrame(results)

            results_df = results_df.sort_values(
                "F1 Score",
                ascending=False
            )

            results_df.to_csv(
                "Models/model_results.csv",
                index=False
            )

            # Save tuning results

            tuning_df = pd.DataFrame([
                {
                    "Model": item["Model"],
                    "Method": item["Method"],
                    "CV F1 Score": item["CV F1 Score"],
                    "Best Parameters": item["Best Parameters"]
                }
                for item in tuning_results
            ])

            tuning_df = tuning_df.sort_values(
                "CV F1 Score",
                ascending=False
            )

            tuning_df.to_csv(
                "Models/tuning_results.csv",
                index=False
            )

            # Save evaluation information

            evaluation = {
                "Best Model": best_model_name,
                "Best Method": best_method,
                "Accuracy": accuracy,
                "Precision": precision,
                "Recall": recall,
                "F1 Score": f1,
                "ROC AUC": roc_auc
            }

            joblib.dump(
                evaluation,
                "Models/evaluation.pkl"
            )

            st.session_state["trained"] = True

            st.success("All models trained and best model saved successfully!")

            st.subheader("Best Model")

            st.write("Model:", best_model_name)
            st.write("Method:", best_method)
            st.write("Cross Validation F1 Score:", round(
                best_result["CV F1 Score"], 4
            ))

            st.subheader("Test Performance")

            c1, c2, c3, c4, c5 = st.columns(5)

            c1.metric("Accuracy", f"{accuracy:.4f}")
            c2.metric("Precision", f"{precision:.4f}")
            c3.metric("Recall", f"{recall:.4f}")
            c4.metric("F1 Score", f"{f1:.4f}")
            c5.metric("ROC AUC", f"{roc_auc:.4f}")

            st.subheader("Baseline Model Results")

            st.dataframe(results_df, use_container_width=True)

            st.subheader("Hyperparameter Tuning Results")

            st.dataframe(tuning_df, use_container_width=True)

# ==========================================
# MODEL PERFORMANCE
# ==========================================

elif page == "Model Performance":

    st.header("Model Performance Comparison")

    if not os.path.exists("Models/model_results.csv"):

        st.warning("Please train models first.")
        st.stop()

    results = pd.read_csv("Models/model_results.csv")

    tuning = pd.read_csv("Models/tuning_results.csv")

    st.subheader("All Classification Models")

    st.dataframe(results, use_container_width=True)

    st.subheader("Accuracy Comparison")

    st.bar_chart(
        results.set_index("Model")["Accuracy"]
    )

    st.subheader("F1 Score Comparison")

    st.bar_chart(
        results.set_index("Model")["F1 Score"]
    )

    st.divider()

    st.subheader("Grid Search CV and Random Search CV")

    st.dataframe(tuning, use_container_width=True)

    best = tuning.iloc[0]

    st.success(
        f"Best Tuned Model: {best['Model']} - {best['Method']}"
    )

    st.metric(
        "Best CV F1 Score",
        f"{best['CV F1 Score']:.4f}"
    )

    st.download_button(
        "Download Model Results",
        results.to_csv(index=False),
        "model_results.csv",
        "text/csv"
    )

    st.download_button(
        "Download Tuning Results",
        tuning.to_csv(index=False),
        "tuning_results.csv",
        "text/csv"
    )

# ==========================================
# PREDICTION
# ==========================================

elif page == "Prediction":

    st.header("Hotel Booking Cancellation Prediction")

    if not os.path.exists(MODEL_PATH):

        st.warning("Please train the model first.")
        st.stop()

    model = joblib.load(MODEL_PATH)

    st.write("Enter booking details below.")

    with st.form("prediction_form"):

        col1, col2 = st.columns(2)

        with col1:

            hotel = st.selectbox(
                "Hotel Type",
                ["City Hotel", "Resort Hotel"]
            )

            lead_time = st.number_input(
                "Lead Time",
                min_value=0,
                value=30
            )

            arrival_date_month = st.selectbox(
                "Arrival Month",
                [
                    "January", "February", "March",
                    "April", "May", "June",
                    "July", "August", "September",
                    "October", "November", "December"
                ]
            )

            stays_in_weekend_nights = st.number_input(
                "Weekend Nights",
                min_value=0,
                value=1
            )

            stays_in_week_nights = st.number_input(
                "Week Nights",
                min_value=0,
                value=2
            )

            adults = st.number_input(
                "Adults",
                min_value=0,
                value=2
            )

            children = st.number_input(
                "Children",
                min_value=0,
                value=0
            )

            meal = st.selectbox(
                "Meal Type",
                ["BB", "HB", "FB", "SC", "Undefined"]
            )

        with col2:

            market_segment = st.selectbox(
                "Market Segment",
                [
                    "Online TA", "Offline TA/TO",
                    "Direct", "Groups", "Corporate",
                    "Complementary", "Aviation", "Undefined"
                ]
            )

            distribution_channel = st.selectbox(
                "Distribution Channel",
                ["TA/TO", "Direct", "Corporate", "GDS", "Undefined"]
            )

            is_repeated_guest = st.selectbox(
                "Repeated Guest",
                [0, 1],
                format_func=lambda x: "Yes" if x == 1 else "No"
            )

            previous_cancellations = st.number_input(
                "Previous Cancellations",
                min_value=0,
                value=0
            )

            deposit_type = st.selectbox(
                "Deposit Type",
                ["No Deposit", "Non Refund", "Refundable"]
            )

            customer_type = st.selectbox(
                "Customer Type",
                [
                    "Transient", "Transient-Party",
                    "Contract", "Group"
                ]
            )

            adr = st.number_input(
                "Average Daily Rate",
                min_value=0.0,
                value=100.0
            )

            total_of_special_requests = st.number_input(
                "Special Requests",
                min_value=0,
                value=0
            )

        submit = st.form_submit_button(
            "Predict Booking Status",
            type="primary"
        )

    if submit:

        input_data = pd.DataFrame([{

            "hotel": hotel,
            "lead_time": lead_time,
            "arrival_date_month": arrival_date_month,
            "stays_in_weekend_nights": stays_in_weekend_nights,
            "stays_in_week_nights": stays_in_week_nights,
            "adults": adults,
            "children": children,
            "meal": meal,
            "market_segment": market_segment,
            "distribution_channel": distribution_channel,
            "is_repeated_guest": is_repeated_guest,
            "previous_cancellations": previous_cancellations,
            "deposit_type": deposit_type,
            "customer_type": customer_type,
            "adr": adr,
            "total_of_special_requests": total_of_special_requests

        }])

        prediction = model.predict(input_data)[0]

        st.divider()

        st.subheader("Prediction Result")

        if prediction == 1:

            st.error("Booking is likely to be CANCELLED ❌")

        else:

            st.success("Booking is likely to be NOT CANCELLED ✅")

        if hasattr(model, "predict_proba"):

            probability = model.predict_proba(input_data)[0]

            st.metric(
                "Cancellation Probability",
                f"{probability[1] * 100:.2f}%"
            )

            st.progress(float(probability[1]))

        st.subheader("Entered Booking Details")

        st.dataframe(input_data, use_container_width=True)

# ==========================================
# DATASET EXPLORER
# ==========================================

elif page == "Dataset Explorer":

    st.header("Hotel Booking Dataset Explorer")

    c1, c2 = st.columns(2)

    c1.metric("Total Rows", df.shape[0])

    c2.metric("Total Columns", df.shape[1])

    st.subheader("Dataset Preview")

    st.dataframe(df.head(100), use_container_width=True)

    st.subheader("Select Columns")

    selected_columns = st.multiselect(
        "Choose columns",
        df.columns.tolist(),
        default=df.columns.tolist()[:5]
    )

    if selected_columns:

        st.dataframe(
            df[selected_columns].head(100),
            use_container_width=True
        )

    st.subheader("Missing Values")

    missing = df.isnull().sum()

    missing = missing[missing > 0]

    st.dataframe(missing.rename("Missing Count"))

    st.subheader("Column Information")

    info = pd.DataFrame({
        "Column": df.columns,
        "Data Type": df.dtypes.astype(str).values
    })

    st.dataframe(info, use_container_width=True)

    st.download_button(
        "Download Dataset",
        df.to_csv(index=False).encode("utf-8"),
        "hotel_bookings.csv",
        "text/csv"
    )
