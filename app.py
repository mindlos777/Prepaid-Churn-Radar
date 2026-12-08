import os

import pandas as pd
import streamlit as st

st.set_page_config(page_title="Prepaid Churn Radar")
st.title("Prepaid Churn Radar")
st.write("Find the customers most likely to leave, and see what a retention "
         "campaign could be worth.")

if not (os.path.exists("data/scored_customers.csv") and os.path.exists("data/results.csv")):
    st.error("Files not found. Run:  python churn_model.py cell2celltrain.csv")
    st.stop()

scored = pd.read_csv("data/scored_customers.csv")
results = pd.read_csv("data/results.csv")

# Sidebar 
st.sidebar.header("Campaign settings")
share = st.sidebar.slider("Share of customers to contact (%)", 1, 30, 10)
arpu = st.sidebar.number_input("Monthly revenue per customer (R)", value=71, min_value=0)
offer_cost = st.sidebar.number_input("Cost of one retention offer (R)", value=30, min_value=0)
success = st.sidebar.slider("Offer success rate (%)", 1, 100, 20)
months = st.sidebar.slider("Months of revenue kept per saved customer", 1, 24, 12)
st.sidebar.caption("The cost and success rate are example numbers. Change them.")

# Calculations
total = len(scored)
n_contact = int(total * share / 100)

ranked = scored.sort_values("final_risk", ascending=False)
top = ranked.head(n_contact)

churn_rate = scored["churned"].mean()
found_by_model = top["churned"].sum()
found_at_random = n_contact * churn_rate


def campaign(churners_reached):
    saved = churners_reached * success / 100
    revenue_kept = saved * arpu * months
    cost = n_contact * offer_cost
    return saved, revenue_kept, cost, revenue_kept - cost


saved, revenue_kept, cost, net = campaign(found_by_model)
net_random = campaign(found_at_random)[3]

# Results
st.subheader("What the campaign could be worth")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Customers contacted", f"{n_contact:,}")
c2.metric("Churners reached", f"{int(found_by_model):,}")
c3.metric("Customers saved (estimate)", f"{saved:,.0f}")
c4.metric("Net gain", f"R{net:,.0f}")

st.write(f"Revenue kept: R{revenue_kept:,.0f}. Campaign cost: R{cost:,.0f}.")
st.write(f"If you contacted the same number of customers at random, "
         f"the net result would be R{net_random:,.0f}.")
st.write(f"In this list, {top['churned'].mean() * 100:.0f}% of customers really left. "
         f"Across all customers, {churn_rate * 100:.0f}% left.")

# Customer list
st.subheader("Customers to contact first")
table = top[["CustomerID", "final_risk", "customer_score", "network_score"]].copy()
table.columns = ["Customer ID", "Churn risk", "Customer score", "Network score"]
st.dataframe(table.head(50))
st.download_button("Download the full list (CSV)", table.to_csv(index=False),
                   file_name="contact_list.csv")

# Model results
st.subheader("How well does the model work?")
st.table(results)
st.caption("AUC runs from 0.5 (guessing) to 1.0 (perfect). "
           "Top 10% captures is the share of all churners found in the 10% "
           "of customers with the highest risk. These numbers come from "
           "customers the model had not seen.")
