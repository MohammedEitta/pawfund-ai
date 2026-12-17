
import streamlit as st
import pandas as pd
import joblib
import json
import socket
from supabase import create_client

# -------------------------------
# Supabase DNS Test
# -------------------------------

st.write("Checking Supabase DNS...")

try:
    supabase_ip = socket.gethostbyname(
        "lmhzkynvdrcyultukwbl.supabase.co"
    )
    st.success(f"Supabase DNS successful: {supabase_ip}")

except Exception as e:
    st.error(f"Supabase DNS failed: {e}")


# -------------------------------
# Connect to Supabase
# -------------------------------

@st.cache_resource
def init_supabase():
    return create_client(
        st.secrets["SUPABASE_URL"],
        st.secrets["SUPABASE_KEY"]
    )


supabase = init_supabase()


# -------------------------------
# Test Database Connection
# -------------------------------

try:
    test_response = (
        supabase.table("donations")
        .select("id")
        .limit(1)
        .execute()
    )

    st.success("Supabase connection successful!")

except Exception as e:
    st.error(f"Supabase connection failed: {e}")


# -------------------------------
# Load Model and Options
# -------------------------------

package = joblib.load("petfinder_model_package.pkl")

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


# -------------------------------
# App Header
# -------------------------------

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


# -------------------------------
# Pet Information Form
# -------------------------------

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


# -------------------------------
# Prediction
# -------------------------------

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


# -------------------------------
# Permanent Donation Simulator
# -------------------------------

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


# -------------------------------
# Save Simulated Donation
# -------------------------------

if st.button("💝 Simulate Donation"):

    try:

        supabase.table("donations").insert({
            "shelter_name": shelter,
            "amount_myr": float(donation_amount),
            "donation_type": "simulation"
        }).execute()

        st.success(
            "Donation simulation saved successfully!"
        )

    except Exception as e:

        st.error(
            f"Could not save donation: {e}"
        )


# -------------------------------
# Donation History
# -------------------------------

st.subheader("📊 Donation History")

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
        f"Could not load donation history: {e}"
    )
