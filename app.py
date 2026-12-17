
import streamlit as st
import pandas as pd
import joblib
import json
import socket
import requests
from supabase import create_client


# =====================================
# 1. PAGE CONFIGURATION
# =====================================

st.set_page_config(
    page_title="PawFund AI",
    page_icon="🐾",
    layout="wide"
)


# =====================================
# 2. SUPABASE CONFIGURATION
# =====================================

SUPABASE_URL = st.secrets["SUPABASE_URL"].rstrip("/")
SUPABASE_KEY = st.secrets["SUPABASE_KEY"]


# =====================================
# 3. DNS TEST
# =====================================

st.write("### Connection Diagnostics")

try:
    supabase_host = SUPABASE_URL.split("://", 1)[-1].split("/", 1)[0]

    supabase_ip = socket.gethostbyname(supabase_host)

    st.success(f"DNS successful: {supabase_ip}")

except Exception as e:
    st.error(f"DNS failed: {repr(e)}")


# =====================================
# 4. DIRECT REST API TEST
# =====================================

def test_supabase_api():

    try:
        response = requests.get(
            f"{SUPABASE_URL}/rest/v1/donations",
            params={
                "select": "id",
                "limit": "1"
            },
            headers={
                "apikey": SUPABASE_KEY,
                "Authorization": f"Bearer {SUPABASE_KEY}"
            },
            timeout=20
        )

        return response

    except requests.exceptions.RequestException as e:
        st.error(f"REST API connection failed: {repr(e)}")
        return None


api_response = test_supabase_api()

if api_response is not None:

    st.write("Direct API status:", api_response.status_code)

    if api_response.status_code == 200:
        st.success("Supabase REST API connected successfully!")

    elif api_response.status_code == 401:
        st.error("API key authentication failed. Check SUPABASE_KEY.")

    elif api_response.status_code == 404:
        st.error("Table or API endpoint not found. Check the donations table.")

    elif api_response.status_code == 403:
        st.error("Access denied. Check your Row Level Security policies.")

    else:
        st.error(
            f"Supabase API returned {api_response.status_code}: "
            f"{api_response.text[:300]}"
        )


# =====================================
# 5. SUPABASE CLIENT
# =====================================

@st.cache_resource
def init_supabase():

    return create_client(
        SUPABASE_URL,
        SUPABASE_KEY
    )


try:
    supabase = init_supabase()
    supabase_available = True

except Exception as e:
    supabase = None
    supabase_available = False
    st.error(f"Supabase client initialization failed: {repr(e)}")


# =====================================
# 6. LOAD MACHINE LEARNING MODEL
# =====================================

@st.cache_resource
def load_model_package():

    return joblib.load("petfinder_model_package.pkl")


package = load_model_package()

model = package["model"]
features = package["features"]
categorical_features = package["categorical_features"]


with open("feature_options.json", "r") as f:
    feature_options = json.load(f)


labels = {
    0: "Same day",
    1: "Within 1–7 days",
    2: "Within 8–30 days",
    3: "Within 31–90 days",
    4: "Not adopted after 100 days"
}


# =====================================
# 7. APP HEADER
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
# 8. PET INFORMATION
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
            "Primary Breed", feature_options["Breed1"]
        )

        breed2 = st.selectbox(
            "Secondary Breed", feature_options["Breed2"]
        )

        gender = st.selectbox(
            "Gender", feature_options["Gender"]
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
            "Primary Color", feature_options["Color1"]
        )

        color2 = st.selectbox(
            "Secondary Color", feature_options["Color2"]
        )

        color3 = st.selectbox(
            "Additional Color", feature_options["Color3"]
        )

        maturity = st.selectbox(
            "Maturity Size", feature_options["MaturitySize"]
        )

        fur = st.selectbox(
            "Fur Length", feature_options["FurLength"]
        )

        vaccinated = st.selectbox(
            "Vaccinated", feature_options["Vaccinated"]
        )

        dewormed = st.selectbox(
            "Dewormed", feature_options["Dewormed"]
        )

        sterilized = st.selectbox(
            "Sterilized", feature_options["Sterilized"]
        )

        health = st.selectbox(
            "Health", feature_options["Health"]
        )

    submitted = st.form_submit_button(
        "Predict Adoption Speed",
        use_container_width=True
    )


# =====================================
# 9. MACHINE LEARNING PREDICTION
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
# 10. DONATION SIMULATOR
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
# 11. SAVE DONATION
# =====================================

if st.button("💝 Simulate Donation"):

    if not supabase_available:

        st.error("Database connection is unavailable.")

    elif api_response is None or api_response.status_code != 200:

        st.error(
            "Cannot save donation because the REST API test failed."
        )

    else:

        try:

            result = (
                supabase.table("donations")
                .insert({
                    "shelter_name": shelter,
                    "amount_myr": float(donation_amount),
                    "donation_type": "simulation"
                })
                .execute()
            )

            st.success(
                "Donation simulation saved successfully!"
            )

        except Exception as e:

            st.error(
                f"Could not save donation: {repr(e)}"
            )


# =====================================
# 12. DONATION HISTORY
# =====================================

st.subheader("📊 Donation History")

if supabase_available:

    try:

        response = (
            supabase.table("donations")
            .select("shelter_name, amount_myr, created_at")
            .eq("donation_type", "simulation")
            .order("created_at", desc=True)
            .limit(100)
            .execute()
        )

        donations = pd.DataFrame(response.data)

        if not donations.empty:

            total = donations["amount_myr"].sum()

            st.metric(
                "Total Simulated Donations",
                f"MYR {total:,.2f}"
            )

            st.dataframe(
                donations,
                use_container_width=True
            )

        else:

            st.info("No simulated donations yet.")

    except Exception as e:

        st.error(
            f"Could not load donation history: {repr(e)}"
        )

else:

    st.warning("Donation history is currently unavailable.")


# =====================================
# 13. FOOTER
# =====================================

st.divider()

st.caption(
    "PawFund AI | AI-powered adoption support and "
    "simulated donations. No real money is collected."
)
