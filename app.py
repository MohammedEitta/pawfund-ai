
import streamlit as st
import pandas as pd
import joblib
import json
import socket
import requests


# =====================================
# 1. PAGE CONFIGURATION
# =====================================

st.set_page_config(
    page_title="PawFund AI",
    page_icon="🐾",
    layout="wide"
)


# =====================================
# 2. SUPABASE SETTINGS
# =====================================

try:
    SUPABASE_URL = st.secrets["SUPABASE_URL"].rstrip("/")
    SUPABASE_KEY = st.secrets["SUPABASE_KEY"]

except Exception:
    st.error("Supabase settings are missing. Check Streamlit Secrets.")
    st.stop()


API_URL = f"{SUPABASE_URL}/rest/v1/donations"

API_HEADERS = {
    "apikey": SUPABASE_KEY,
    "Content-Type": "application/json",
    "Accept": "application/json"
}


# =====================================
# 3. SUPABASE CONNECTION TEST
# =====================================

st.write("### Database Connection")

database_available = False

try:
    hostname = SUPABASE_URL.split("://", 1)[-1].split("/", 1)[0]
    socket.gethostbyname(hostname)

    response = requests.get(
        API_URL,
        params={
            "select": "id",
            "limit": "1"
        },
        headers=API_HEADERS,
        timeout=20
    )

    if response.status_code == 200:
        database_available = True
        st.success("Supabase database connected successfully!")

    elif response.status_code == 401:
        st.error(
            "Authentication failed (401). "
            "Check that SUPABASE_KEY is the current Publishable key "
            "from the same Supabase project."
        )
        st.caption(response.text[:500])

    elif response.status_code == 403:
        st.error(
            "Access denied (403). Check the donations table RLS policies."
        )
        st.caption(response.text[:500])

    elif response.status_code == 404:
        st.error(
            "Donations table or REST endpoint was not found."
        )
        st.caption(response.text[:500])

    else:
        st.error(
            f"Supabase returned HTTP {response.status_code}."
        )
        st.caption(response.text[:500])

except requests.exceptions.RequestException as e:
    st.error(f"Network connection failed: {str(e)}")

except Exception as e:
    st.error(f"Connection test failed: {str(e)}")


# =====================================
# 4. LOAD MACHINE LEARNING MODEL
# =====================================

@st.cache_resource
def load_model_package():
    return joblib.load("pawfund_sqrtbalanced_model_package.pkl")


try:
    package = load_model_package()

    model = package["model"]
    features = package["features"]
    categorical_features = package["categorical_features"]

    with open("feature_options.json", "r") as f:
        feature_options = json.load(f)

except Exception as e:
    st.error(f"Could not load the AI model: {str(e)}")
    st.stop()


labels = {
    0: "Same day",
    1: "Within 1–7 days",
    2: "Within 8–30 days",
    3: "Within 31–90 days",
    4: "Not adopted after 100 days"
}


# =====================================
# 5. APP HEADER
# =====================================

st.title("🐾 PawFund AI")

st.subheader("AI-powered pet adoption support")

st.write(
    "Explore an adoption-speed prediction for a pet "
    "and discover how data can support animal shelters."
)

st.info(
    "This tool estimates adoption speed from historical data. "
    "It does not guarantee adoption dates or predict donation amounts."
)


# =====================================
# 6. MODEL PERFORMANCE
# =====================================

st.divider()
st.header("📈 AI Model Performance")

col1, col2 = st.columns(2)

with col1:
    st.metric(
        "Validation Accuracy",
        "38.65%"
    )

with col2:
    st.metric(
        "Validation Macro F1",
        "0.3220"
    )

st.write(
    "The SqrtBalanced CatBoost model uses 18 input features "
    "to estimate adoption speed across five classes."
)

st.caption(
    "Results are based on the validation split. "
    "They are estimates and should not be treated as guarantees."
)

st.subheader("Performance by Adoption Speed")

performance_data = pd.DataFrame({
    "Adoption Speed": [
        "Same day",
        "Within 1–7 days",
        "Within 8–30 days",
        "Within 31–90 days",
        "Not adopted after 100 days"
    ],
    "F1-score": [
        0.12,
        0.38,
        0.33,
        0.26,
        0.52
    ]
})

st.dataframe(
    performance_data,
    use_container_width=True,
    hide_index=True
)

st.bar_chart(
    performance_data.set_index("Adoption Speed")
)


# =====================================
# 7. PET INFORMATION FORM
# =====================================

st.header("Enter Pet Information")

with st.form("pet_form"):

    col1, col2 = st.columns(2)

    with col1:

        pet_type = st.selectbox(
            "Pet Type",
            ["1", "2"],
            format_func=lambda x: "Dog" if x == "1" else "Cat"
        )

        age = st.number_input(
            "Age (months)", 1, 300, 12
        )

        breed1 = st.selectbox(
            "Primary Breed",
            feature_options["Breed1"]
        )

        breed2 = st.selectbox(
            "Secondary Breed",
            feature_options["Breed2"]
        )

        gender = st.selectbox(
            "Gender",
            feature_options["Gender"]
        )

        quantity = st.number_input(
            "Number of pets", 1, 50, 1
        )

        fee = st.number_input(
            "Adoption fee", 0, 10000, 0
        )

        photo_amt = st.number_input(
            "Number of photos", 0, 30, 3
        )

        video_amt = st.number_input(
            "Number of videos", 0, 10, 0
        )

    with col2:

        color1 = st.selectbox(
            "Primary Color",
            feature_options["Color1"]
        )

        color2 = st.selectbox(
            "Secondary Color",
            feature_options["Color2"]
        )

        color3 = st.selectbox(
            "Additional Color",
            feature_options["Color3"]
        )

        maturity = st.selectbox(
            "Maturity Size",
            feature_options["MaturitySize"]
        )

        fur = st.selectbox(
            "Fur Length",
            feature_options["FurLength"]
        )

        vaccinated = st.selectbox(
            "Vaccinated",
            feature_options["Vaccinated"]
        )

        dewormed = st.selectbox(
            "Dewormed",
            feature_options["Dewormed"]
        )

        sterilized = st.selectbox(
            "Sterilized",
            feature_options["Sterilized"]
        )

        health = st.selectbox(
            "Health",
            feature_options["Health"]
        )

    submitted = st.form_submit_button(
        "Predict Adoption Speed",
        use_container_width=True
    )


# =====================================
# 8. MACHINE LEARNING PREDICTION
# =====================================

if submitted:

    pet_data = {
        "Type": pet_type,
        "Age": age,
        "Breed1": breed1,
        "Breed2": breed2,
        "Gender": gender,
        "Color1": color1,
        "Color2": color2,
        "Color3": color3,
        "MaturitySize": maturity,
        "FurLength": fur,
        "Vaccinated": vaccinated,
        "Dewormed": dewormed,
        "Sterilized": sterilized,
        "Health": health,
        "Quantity": quantity,
        "Fee": fee,
        "VideoAmt": video_amt,
        "PhotoAmt": photo_amt
    }

    input_df = pd.DataFrame(
        [pet_data],
        columns=features
    )

    for col in categorical_features:
        input_df[col] = input_df[col].astype(str)

    prediction = int(model.predict(input_df)[0][0])

    probabilities = model.predict_proba(input_df)[0]

    st.success("Prediction completed!")

    st.subheader("Predicted Adoption Speed")

    st.title(labels[prediction])

    st.subheader("Class Probabilities")

    probability_df = pd.DataFrame({
        "Adoption Speed": [labels[i] for i in range(5)],
        "Probability": probabilities
    })

    st.bar_chart(
        probability_df.set_index("Adoption Speed")
    )

    st.caption(
        "Probabilities are model estimates, not guarantees."
    )


# =====================================
# 9. DONATION SIMULATOR
# =====================================

st.divider()

st.header("💝 Support an Animal Shelter")

st.write(
    "Simulate a donation to support animal shelters. "
    "No real money is collected or transferred."
)

shelter = st.selectbox(
    "Choose a shelter",
    [
        "General Animal Shelter",
        "Dog Rescue Center",
        "Cat Rescue Center"
    ]
)

donation_amount = st.number_input(
    "Donation amount (MYR)",
    min_value=1,
    max_value=10000,
    value=10,
    step=5
)


# =====================================
# 10. SAVE SIMULATED DONATION
# =====================================

if st.button("💝 Simulate Donation"):

    if not database_available:

        st.error(
            "Donation cannot be saved because the database is unavailable."
        )

    else:

        try:

            donation_data = {
                "shelter_name": shelter,
                "amount_myr": float(donation_amount),
                "donation_type": "simulation"
            }

            save_response = requests.post(
                API_URL,
                headers={
                    **API_HEADERS,
                    "Prefer": "return=representation"
                },
                json=donation_data,
                timeout=20
            )

            if save_response.status_code in (200, 201):

                st.success(
                    "Donation simulation saved successfully!"
                )

                st.info(
                    "This is a simulated transaction. "
                    "No real money was collected or transferred."
                )

            elif save_response.status_code == 401:

                st.error("Authentication failed while saving donation.")
                st.caption(save_response.text[:500])

            elif save_response.status_code == 403:

                st.error(
                    "Permission denied. Check the INSERT policy for donations."
                )
                st.caption(save_response.text[:500])

            else:

                st.error(
                    f"Could not save donation. "
                    f"HTTP {save_response.status_code}"
                )

                st.caption(save_response.text[:500])

        except requests.exceptions.RequestException as e:

            st.error(f"Network error while saving donation: {str(e)}")


# =====================================
# 11. DONATION DASHBOARD AND HISTORY
# =====================================

st.divider()
st.header("📊 Donation Dashboard")

st.caption(
    "All amounts and records shown below are simulated demo data. "
    "They are not real donations or money transferred to shelters."
)

if database_available:

    try:

        history_response = requests.get(
            API_URL,
            params={
                "select": "shelter_name,amount_myr,created_at",
                "donation_type": "eq.simulation",
                "order": "created_at.desc",
                "limit": "1000"
            },
            headers=API_HEADERS,
            timeout=20
        )

        if history_response.status_code == 200:

            donation_records = history_response.json()
            donations = pd.DataFrame(donation_records)

            if not donations.empty:

                donations["amount_myr"] = pd.to_numeric(
                    donations["amount_myr"],
                    errors="coerce"
                ).fillna(0)

                total_simulated = donations["amount_myr"].sum()
                donation_count = len(donations)
                average_amount = donations["amount_myr"].mean()

                metric1, metric2, metric3 = st.columns(3)

                with metric1:
                    st.metric(
                        "Total Simulated Amount",
                        f"MYR {total_simulated:,.2f}"
                    )

                with metric2:
                    st.metric(
                        "Number of Simulations",
                        f"{donation_count:,}"
                    )

                with metric3:
                    st.metric(
                        "Average Simulated Amount",
                        f"MYR {average_amount:,.2f}"
                    )

                st.subheader("Simulated Amount by Shelter")

                shelter_totals = (
                    donations.groupby("shelter_name")["amount_myr"]
                    .sum()
                    .sort_values(ascending=False)
                )

                st.bar_chart(shelter_totals)

                st.subheader("Donation Records")

                st.dataframe(
                    donations,
                    use_container_width=True,
                    hide_index=True
                )

                st.caption(
                    "Dashboard totals are calculated from the latest "
                    "1,000 simulated records returned by the database."
                )

            else:

                st.info(
                    "No simulated donations yet. "
                    "Try the donation simulator above."
                )

        else:

            st.error(
                f"Could not load donation history. "
                f"HTTP {history_response.status_code}"
            )

            st.caption(history_response.text[:500])

    except requests.exceptions.RequestException as e:

        st.error(f"Could not retrieve donation history: {str(e)}")

else:

    st.warning(
        "Donation dashboard is unavailable until the database connection works."
    )


# =====================================
# 12. FOOTER
# =====================================

st.divider()

st.caption(
    "PawFund AI | AI-powered adoption support and simulated donations. "
    "No real money is collected or transferred."
)
