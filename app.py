
from pathlib import Path

import streamlit as st
import pandas as pd

from predict import (
    FEATURES,
    validate_house_input,
    load_model
)


# --------------------------------
# 1. Page configuration
# --------------------------------

st.set_page_config(
    page_title="House Price Predictor",
    page_icon="🏠",
    layout="wide"
)


# --------------------------------
# 2. Load saved model once
# --------------------------------

@st.cache_resource
def get_model():
    return load_model()


# --------------------------------
# 3. App heading
# --------------------------------

st.title("🏠 House Price Prediction App")

st.write(
    "Enter house details to estimate its price "
    "using our trained Machine Learning model."
)

st.info(
    "This application provides estimates based on the "
    "patterns learned from the selected housing dataset. "
    "It is not a professional property valuation."
)


# --------------------------------
# 4. Single house prediction
# --------------------------------

st.header("1. Predict price for one house")

st.write("Enter the following house details:")

with st.form("single_prediction_form"):

    col1, col2, col3 = st.columns(3)

    with col1:
        area = st.number_input(
            "Area",
            min_value=1.0,
            value=5000.0,
            step=100.0
        )

        bedrooms = st.number_input(
            "Bedrooms",
            min_value=1,
            value=3,
            step=1
        )

        bathrooms = st.number_input(
            "Bathrooms",
            min_value=1,
            value=2,
            step=1
        )

        stories = st.number_input(
            "Stories",
            min_value=1,
            value=2,
            step=1
        )

        parking = st.number_input(
            "Parking spaces",
            min_value=0,
            value=1,
            step=1
        )

    with col2:
        mainroad = st.selectbox(
            "Main road",
            ["yes", "no"]
        )

        guestroom = st.selectbox(
            "Guest room",
            ["yes", "no"]
        )

        basement = st.selectbox(
            "Basement",
            ["yes", "no"]
        )

        hotwaterheating = st.selectbox(
            "Hot water heating",
            ["yes", "no"]
        )

    with col3:
        airconditioning = st.selectbox(
            "Air conditioning",
            ["yes", "no"]
        )

        prefarea = st.selectbox(
            "Preferred area",
            ["yes", "no"]
        )

        furnishingstatus = st.selectbox(
            "Furnishing status",
            [
                "furnished",
                "semi-furnished",
                "unfurnished"
            ]
        )

    predict_button = st.form_submit_button(
        "Predict House Price"
    )


# --------------------------------
# 5. Process single prediction
# --------------------------------

if predict_button:

    house_data = {
        "area": area,
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "stories": stories,
        "parking": parking,
        "mainroad": mainroad,
        "guestroom": guestroom,
        "basement": basement,
        "hotwaterheating": hotwaterheating,
        "airconditioning": airconditioning,
        "prefarea": prefarea,
        "furnishingstatus": furnishingstatus
    }

    try:

        # Validate input before prediction
        cleaned_data = validate_house_input(house_data)

        # Load the saved model
        model = get_model()

        # Convert input into a DataFrame
        input_df = pd.DataFrame(
            [cleaned_data],
            columns=FEATURES
        )

        # Generate prediction
        prediction = model.predict(input_df)[0]

        st.success("Prediction generated successfully!")

        st.metric(
            label="Estimated House Price",
            value=f"{prediction:,.2f}"
        )

        st.caption(
            "Price is shown in the original units of the dataset."
        )

    except (ValueError, FileNotFoundError) as error:

        st.error(str(error))


# --------------------------------
# 6. Batch CSV prediction
# --------------------------------

st.divider()

st.header("2. Batch prediction using CSV")

st.write(
    "Upload a CSV file containing multiple house records. "
    "The application will predict prices for all valid rows."
)

st.write("Your CSV must contain these 12 input columns:")

st.code(", ".join(FEATURES))


uploaded_file = st.file_uploader(
    "Upload your housing CSV file",
    type=["csv"]
)


if uploaded_file is not None:

    try:

        batch_df = pd.read_csv(uploaded_file)

        # The target is not an input feature.
        # Allow users to upload the original dataset too.
        if "price" in batch_df.columns:
            batch_df = batch_df.drop(columns=["price"])

        # Check required columns
        missing_columns = [
            column
            for column in FEATURES
            if column not in batch_df.columns
        ]

        if missing_columns:

            st.error(
                f"Missing required columns: {missing_columns}"
            )

        else:

            # Keep only the expected model input columns
            batch_df = batch_df[FEATURES]

            st.write("Uploaded data preview:")
            st.dataframe(batch_df.head())

            if st.button("Generate Batch Predictions"):

                valid_rows = []
                errors = []

                # Validate every row separately
                for index, row in batch_df.iterrows():

                    try:

                        cleaned_data = validate_house_input(
                            row.to_dict()
                        )

                        valid_rows.append({
                            "row_number": index + 1,
                            "data": cleaned_data
                        })

                    except (ValueError, TypeError) as error:

                        errors.append({
                            "row_number": index + 1,
                            "error": str(error)
                        })

                # Predict all valid rows together
                if valid_rows:

                    model = get_model()

                    valid_input_df = pd.DataFrame(
                        [item["data"] for item in valid_rows],
                        columns=FEATURES
                    )

                    predictions = model.predict(valid_input_df)

                    results = valid_input_df.copy()

                    results.insert(
                        0,
                        "Row Number",
                        [item["row_number"] for item in valid_rows]
                    )

                    results["Predicted Price"] = predictions

                    st.success(
                        f"Successfully predicted "
                        f"{len(results)} houses."
                    )

                    st.subheader("Batch Prediction Results")

                    st.dataframe(results)

                    csv_output = results.to_csv(
                        index=False
                    ).encode("utf-8")

                    st.download_button(
                        label="Download Prediction Results",
                        data=csv_output,
                        file_name="house_price_predictions.csv",
                        mime="text/csv"
                    )

                else:

                    st.warning(
                        "No valid rows were found in the uploaded file."
                    )

                # Show invalid rows
                if errors:

                    st.warning(
                        f"{len(errors)} rows were rejected "
                        "because of invalid input."
                    )

                    error_df = pd.DataFrame(errors)

                    st.subheader("Rejected Rows")

                    st.dataframe(error_df)

    except Exception as error:

        st.error(
            f"Could not process the uploaded CSV: {error}"
        )


# --------------------------------
# 7. Footer
# --------------------------------

st.divider()

st.caption(
    "House Price Prediction Project | "
    "Track B - End-to-End Tabular ML App"
)
