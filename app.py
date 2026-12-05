
from pathlib import Path
import json

import joblib
import pandas as pd
import streamlit as st


# ==================================================
# 1. PROJECT PATHS AND SETTINGS
# ==================================================

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data" / "raw"

MODEL_PATH = PROJECT_DIR / "models" / "best_model.joblib"
METADATA_PATH = PROJECT_DIR / "models" / "model_metadata.json"

THRESHOLD = 0.50


st.set_page_config(
    page_title="Email Marketing Campaign Success Prediction",
    page_icon="📧",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# ==================================================
# 2. LOAD DATA AND MODEL
# ==================================================

@st.cache_data
def load_reference_data():

    customers = pd.read_csv(DATA_DIR / "customers.csv")

    engagement = pd.read_csv(
        DATA_DIR / "customer_email_engagement.csv"
    )

    campaigns = pd.read_csv(DATA_DIR / "campaigns.csv")

    return customers, engagement, campaigns


@st.cache_resource
def load_model():

    model = joblib.load(MODEL_PATH)

    with open(METADATA_PATH, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    return model, metadata


# ==================================================
# 3. PAGE NAVIGATION
# ==================================================

if "active_page" not in st.session_state:
    st.session_state["active_page"] = "overview"


def navigate_to(page):

    st.session_state["active_page"] = page


# ==================================================
# 4. APPLICATION HEADER
# ==================================================

st.title("📧 Email Campaign Engagement Prediction")

st.markdown(
    """
    <div style="
    width: 100%;
    max-width: 1300px;
    font-size: 16px;
    line-height: 1.7;
    text-align: justify;
">
        <p style="margin-bottom: 14px;">
            This application predicts customer engagement with email 
            marketing campaigns through a simulated Southwest Airlines 
            (SWA) business case study. It uses customer profiles, 
            historical email interactions and campaign characteristics 
            to estimate the likelihood of a customer opening an email.
        </p>
        <p style="margin-bottom: 0;">
            The application is designed to help SWA's marketing team 
            analyse individual customer behaviour, predict email open 
            probabilities for specific campaigns and identify customers 
            who are most likely to engage. The objective is to improve 
            audience targeting, reduce irrelevant email communication 
            and support data-driven marketing decisions.
        </p>
    </div>
    """,
    unsafe_allow_html=True
)

st.divider()


# ==================================================
# 5. DASHBOARD OVERVIEW - LANDING PAGE
# ==================================================

if st.session_state["active_page"] == "overview":

    st.header("Dashboard Overview")

    st.write(
        "Select an analysis type to get started."
    )

    col1, col2 = st.columns([1, 1], gap="large")

    # CUSTOMER ID SEARCH CARD

    with col1:

        with st.container(
            border=True,
            height=220,
            vertical_alignment="distribute"
        ):

            st.header("👤 Customer ID Search")

            st.write(
                "Explore individual customer profiles, "
                "historical email engagement and predicted "
                "email open probability for a selected campaign."
            )

            st.button(
                "Search Customer",
                key="overview_customer",
                type="primary",
                width="stretch",
                on_click=navigate_to,
                args=("customer",)
            )

    # CAMPAIGN DISCOVERY CARD

    with col2:

        with st.container(
            border=True,
            height=220,
            vertical_alignment="distribute"
        ):

            st.header("👥 Campaign-Based Customer Discovery")

            st.write(
                "Select an email campaign and identify customers "
                "who are most likely to open it, supporting "
                "targeted marketing decisions."
            )

            st.button(
                "Explore Campaign",
                key="overview_campaign",
                type="primary",
                width="stretch",
                on_click=navigate_to,
                args=("campaign",)
            )

    st.stop()


# ==================================================
# 6. HORIZONTAL FEATURE NAVIGATION
# ==================================================

nav1, nav2 = st.columns(2)

with nav1:

    st.button(
        "Customer ID Search",
        key="nav_customer",
        type=(
            "primary"
            if st.session_state["active_page"] == "customer"
            else "secondary"
        ),
        width="stretch",
        on_click=navigate_to,
        args=("customer",)
    )

with nav2:

    st.button(
        "Campaign-Based Customer Discovery",
        key="nav_campaign",
        type=(
            "primary"
            if st.session_state["active_page"] == "campaign"
            else "secondary"
        ),
        width="stretch",
        on_click=navigate_to,
        args=("campaign",)
    )

st.divider()


# ==================================================
# 7. VERIFY AND LOAD TRAINED MODEL
# ==================================================

if not MODEL_PATH.exists() or not METADATA_PATH.exists():

    st.error("Trained model files were not found.")

    st.code(
        "python train_model.py\n"
        "python -m streamlit run app.py",
        language="powershell"
    )

    st.stop()


customers, engagement, campaigns = load_reference_data()

model, metadata = load_model()


# ==================================================
# 8. COMMON PREDICTION FUNCTIONS
# ==================================================

def create_feature_row(customer, history, campaign):

    days_open = history["days_since_last_open"]
    days_click = history["days_since_last_click"]

    no_previous_open = int(pd.isna(days_open))
    no_previous_click = int(pd.isna(days_click))

    input_row = {

        "age": customer["age"],
        "gender": customer["gender"],
        "country": customer["country"],
        "acquisition_channel":
            customer["acquisition_channel"],

        "rapid_rewards_member":
            customer["rapid_rewards_member"],

        "rewards_tier": customer["rewards_tier"],

        "total_flights": customer["total_flights"],
        "total_spend": customer["total_spend"],
        "average_ticket_value":
            customer["average_ticket_value"],

        "days_since_last_flight":
            customer["days_since_last_flight"],

        "has_flown_before":
            customer["has_flown_before"],

        "previous_emails_sent":
            history["previous_emails_sent"],

        "previous_promotional_emails_sent":
            history["previous_promotional_emails_sent"],

        "previous_ticket_booked_mails_sent":
            history["previous_ticket_booked_mails_sent"],

        "previous_emails_opened":
            history["previous_emails_opened"],

        "previous_emails_clicked":
            history["previous_emails_clicked"],

        "avg_time_spent_on_website":
            history["avg_time_spent_on_website"],

        "days_since_last_open": days_open,

        "days_since_last_click": days_click,

        "campaigns_received_30d":
            history["campaigns_received_30d"],

        "campaigns_received_90d":
            history["campaigns_received_90d"],

        "preferred_device":
            history["preferred_device"],

        "campaign_type":
            campaign["campaign_type"],

        "email_category":
            campaign["email_category"],

        "target_segment":
            campaign["target_segment"],

        "no_previous_open_recorded":
            no_previous_open,

        "no_previous_click_recorded":
            no_previous_click
    }

    return input_row


# Prepare input using the original training feature order.

def prepare_model_input(rows):

    input_df = pd.DataFrame(rows)

    input_df = input_df.reindex(
        columns=metadata["feature_columns"]
    )

    return input_df


# Predict email open probability.

def get_open_probabilities(input_df):

    probabilities = model.predict_proba(input_df)

    class_one_index = list(model.classes_).index(1)

    return probabilities[:, class_one_index]


# Generate campaign labels for dropdown selection.

def get_campaign_labels():

    return {
        (
            f"{int(row.campaign_id)} — {row.campaign_name} "
            f"({row.campaign_type}, {row.email_category})"
        ): int(row.campaign_id)

        for row in campaigns.itertuples(index=False)
    }


campaign_labels = get_campaign_labels()


# ==================================================
# 9. FEATURE 1 - CUSTOMER ID SEARCH
# ==================================================

if st.session_state["active_page"] == "customer":

    st.header("Customer ID Search")

    st.write(
        "Enter a Customer ID to retrieve the customer's "
        "profile and historical email engagement."
    )

    # --------------------------------------------------
    # CUSTOMER SEARCH
    # --------------------------------------------------

    customer_id_value = st.number_input(
        "Enter Customer ID",
        min_value=int(customers["customer_id"].min()),
        max_value=int(customers["customer_id"].max()),
        value=int(customers["customer_id"].iloc[0]),
        step=1
    )

    if st.button(
        "Search Customer",
        key="search_customer"
    ):

        selected_customer = customers.loc[
            customers["customer_id"] == int(customer_id_value)
        ]

        selected_engagement = engagement.loc[
            engagement["customer_id"] == int(customer_id_value)
        ]

        if selected_customer.empty:

            st.session_state.pop(
                "selected_customer_id", None
            )

            st.error(
                "Customer ID not found. Please check the ID."
            )

        elif selected_engagement.empty:

            st.session_state.pop(
                "selected_customer_id", None
            )

            st.error(
                "No historical email engagement record "
                "found for this customer."
            )

        else:

            st.session_state["selected_customer_id"] = int(
                customer_id_value
            )

            st.success(
                f"Customer {int(customer_id_value)} found!"
            )

    # --------------------------------------------------
    # CUSTOMER INFORMATION
    # --------------------------------------------------

    if "selected_customer_id" in st.session_state:

        customer_id = st.session_state[
            "selected_customer_id"
        ]

        customer = customers.loc[
            customers["customer_id"] == customer_id
        ].iloc[0]

        history = engagement.loc[
            engagement["customer_id"] == customer_id
        ].iloc[0]

        st.divider()

        st.subheader("Customer Information")

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Customer ID",
            str(customer_id)
        )

        col2.metric(
            "Age",
            int(customer["age"])
        )

        col3.metric(
            "Total Flights",
            int(customer["total_flights"])
        )

        col4.metric(
            "Total Spend",
            f"${customer['total_spend']:,.2f}"
        )

        # --------------------------------------------------
        # CUSTOMER PROFILE AND ENGAGEMENT HISTORY
        # --------------------------------------------------

        with st.expander(
            "View Customer Profile",
            expanded=True
        ):

            left, right = st.columns(2)

            with left:

                st.write("**Customer Profile**")

                st.write(
                    f"Gender: {customer['gender']}"
                )

                st.write(
                    f"Country: {customer['country']}"
                )

                st.write(
                    f"Acquisition Channel: "
                    f"{customer['acquisition_channel']}"
                )

                st.write(
                    "Rapid Rewards Member: "
                    + (
                        "Yes"
                        if int(customer["rapid_rewards_member"]) == 1
                        else "No"
                    )
                )

                st.write(
                    f"Rewards Tier: {customer['rewards_tier']}"
                )

                st.write(
                    f"Has Flown Before: "
                    f"{'Yes' if int(customer['has_flown_before']) == 1 else 'No'}"
                )

                st.write(
                    f"Average Ticket Value: "
                    f"${customer['average_ticket_value']:,.2f}"
                )

            with right:

                st.write("**Historical Email Engagement**")

                st.write(
                    f"Previous Emails Sent: "
                    f"{int(history['previous_emails_sent'])}"
                )

                st.write(
                    f"Previous Emails Opened: "
                    f"{int(history['previous_emails_opened'])}"
                )

                st.write(
                    f"Previous Emails Clicked: "
                    f"{int(history['previous_emails_clicked'])}"
                )

                st.write(
                    f"Preferred Device: "
                    f"{history['preferred_device']}"
                )

                st.write(
                    f"Emails Received in Last 30 Days: "
                    f"{int(history['campaigns_received_30d'])}"
                )

                st.write(
                    f"Emails Received in Last 90 Days: "
                    f"{int(history['campaigns_received_90d'])}"
                )

        # --------------------------------------------------
        # CAMPAIGN SELECTION
        # --------------------------------------------------

        st.divider()

        st.subheader("Select Campaign")

        selected_campaign_label = st.selectbox(
            "Choose a Campaign",
            options=list(campaign_labels.keys()),
            key="individual_campaign"
        )

        campaign_id = campaign_labels[
            selected_campaign_label
        ]

        campaign = campaigns.loc[
            campaigns["campaign_id"] == campaign_id
        ].iloc[0]

        campaign_col1, campaign_col2, campaign_col3 = (
            st.columns(3)
        )

        campaign_col1.metric(
            "Campaign Type",
            str(campaign["campaign_type"])
        )

        campaign_col2.metric(
            "Email Category",
            str(campaign["email_category"])
        )

        campaign_col3.metric(
            "Target Segment",
            str(campaign["target_segment"])
        )

        # --------------------------------------------------
        # INDIVIDUAL CUSTOMER PREDICTION
        # --------------------------------------------------

        if st.button(
            "Predict Email Open Likelihood",
            type="primary",
            key="individual_prediction"
        ):

            input_row = create_feature_row(
                customer,
                history,
                campaign
            )

            input_df = prepare_model_input(
                [input_row]
            )

            probability = float(
                get_open_probabilities(input_df)[0]
            )

            st.divider()

            st.subheader("Prediction Result")

            result_col, probability_col = st.columns(2)

            with result_col:

                if probability >= THRESHOLD:

                    st.success(
                        "Likely to Open the Email"
                    )

                else:

                    st.warning(
                        "Less Likely to Open the Email"
                    )

            with probability_col:

                st.metric(
                    "Predicted Open Probability",
                    f"{probability:.1%}"
                )

            st.progress(probability)

            st.caption(
                "Classification threshold: 50%. "
                "The probability is a model estimate, "
                "not a guarantee of future customer behavior."
            )

    else:

        st.info(
            "Enter a Customer ID and click Search Customer "
            "to retrieve the customer information."
        )


# ==================================================
# 10. FEATURE 2 - CAMPAIGN-BASED CUSTOMER DISCOVERY
# ==================================================

if st.session_state["active_page"] == "campaign":

    st.header("Campaign-Based Customer Discovery")

    st.write(
        "Select a campaign to identify customers "
        "predicted to be likely to open its email."
    )

    st.info(
        "Customers with a predicted open probability "
        "of 50% or higher are classified as likely to open."
    )

    # --------------------------------------------------
    # SELECT CAMPAIGN
    # --------------------------------------------------

    selected_discovery_label = st.selectbox(
        "Select Campaign",
        options=list(campaign_labels.keys()),
        key="discovery_campaign"
    )

    discovery_campaign_id = campaign_labels[
        selected_discovery_label
    ]

    discovery_campaign = campaigns.loc[
        campaigns["campaign_id"] == discovery_campaign_id
    ].iloc[0]

    info1, info2, info3 = st.columns(3)

    info1.metric(
        "Campaign Type",
        str(discovery_campaign["campaign_type"])
    )

    info2.metric(
        "Email Category",
        str(discovery_campaign["email_category"])
    )

    info3.metric(
        "Target Segment",
        str(discovery_campaign["target_segment"])
    )

    # --------------------------------------------------
    # PREDICT CUSTOMER ENGAGEMENT
    # --------------------------------------------------

    if st.button(
        "Find Likely-to-Open Customers",
        type="primary",
        key="find_likely_customers"
    ):

        # Combine customer profiles and engagement history.

        all_customers = customers.merge(
            engagement,
            on="customer_id",
            how="inner",
            validate="one_to_one"
        )

        # Create one prediction input for each customer.

        prediction_rows = []

        for _, row in all_customers.iterrows():

            customer_data = row[
                customers.columns
            ]

            engagement_data = row[
                engagement.columns.drop("customer_id")
            ]

            feature_row = create_feature_row(
                customer_data,
                engagement_data,
                discovery_campaign
            )

            prediction_rows.append(feature_row)

        # Prepare model input.

        all_input_df = prepare_model_input(
            prediction_rows
        )

        # Predict open probabilities for all customers.

        all_probabilities = get_open_probabilities(
            all_input_df
        )

        # Build results table.

        results = all_customers[
            [
                "customer_id",
                "age",
                "gender",
                "country",
                "rewards_tier",
                "total_flights",
                "total_spend"
            ]
        ].copy()

        results["predicted_open_probability"] = (
            all_probabilities
        )

        results["prediction"] = (
            results["predicted_open_probability"] >= THRESHOLD
        ).map({
            True: "Likely to Open",
            False: "Less Likely to Open"
        })

        # Filter customers with probability of 50% or higher.

        likely_customers = results[
            results["predicted_open_probability"] >= THRESHOLD
        ].copy()

        # Sort customers by highest open probability.

        likely_customers = likely_customers.sort_values(
            by="predicted_open_probability",
            ascending=False
        )

        # Store campaign prediction results.

        st.session_state["campaign_results"] = (
            likely_customers
        )

        st.session_state["campaign_total_customers"] = (
            len(results)
        )

        st.session_state["campaign_id_for_results"] = (
            discovery_campaign_id
        )

    # --------------------------------------------------
    # CAMPAIGN PREDICTION SUMMARY
    # --------------------------------------------------

    if (
        "campaign_results" in st.session_state
        and st.session_state["campaign_id_for_results"]
        == discovery_campaign_id
    ):

        likely_customers = st.session_state[
            "campaign_results"
        ]

        total_customers = st.session_state[
            "campaign_total_customers"
        ]

        likely_count = len(likely_customers)

        not_likely_count = (
            total_customers - likely_count
        )

        st.divider()

        st.subheader("Campaign Prediction Summary")

        metric1, metric2, metric3 = st.columns(3)

        metric1.metric(
            "Total Customers Analysed",
            f"{total_customers:,}"
        )

        metric2.metric(
            "Likely to Open",
            f"{likely_count:,}"
        )

        metric3.metric(
            "Less Likely to Open",
            f"{not_likely_count:,}"
        )

        if total_customers > 0:

            st.metric(
                "Percentage of Likely-to-Open Customers",
                f"{(likely_count / total_customers) * 100:.1f}%"
            )

        # --------------------------------------------------
        # LIKELY-TO-OPEN CUSTOMERS
        # --------------------------------------------------

        st.divider()

        st.subheader("Likely-to-Open Customer List")

        st.write(
            f"Customers with predicted open probability "
            f"of 50% or higher: {likely_count:,}"
        )

        if not likely_customers.empty:

            display_results = likely_customers.copy()

            display_results[
                "predicted_open_probability"
            ] = display_results[
                "predicted_open_probability"
            ].map(lambda x: f"{x:.1%}")

            st.dataframe(
                display_results,
                width="stretch",
                hide_index=True
            )

            # --------------------------------------------------
            # DOWNLOAD CUSTOMER RESULTS
            # --------------------------------------------------

            csv_data = likely_customers.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                label="Download Likely-to-Open Customers",
                data=csv_data,
                file_name="likely_to_open_customers.csv",
                mime="text/csv"
            )

        else:

            st.warning(
                "No customers met the 50% predicted "
                "open probability threshold."
            )

        st.caption(
            "These are model predictions for the "
            "selected campaign."
        )


# ==================================================
# 11. BACK TO DASHBOARD OVERVIEW
# ==================================================

st.divider()

st.button(
    "← Back to Dashboard Overview",
    key="back_to_overview",
    on_click=navigate_to,
    args=("overview",)
)

