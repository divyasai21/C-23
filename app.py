import streamlit as st
import pandas as pd
from transformers import pipeline
import altair as alt

# Load Hugging Face Q&A model once
@st.cache_resource
def load_model():
    return pipeline(
        "question-answering",
        model="distilbert-base-uncased-distilled-squad",
        tokenizer="distilbert-base-uncased-distilled-squad"
    )
qa_pipeline = load_model()

st.set_page_config(page_title="Personal Finance Chatbot", page_icon="💰")
st.title("💰 Personal Finance Chatbot")
st.caption("Powered by Hugging Face Models")

tab1, tab2 = st.tabs(["🤖 Chatbot", "📊 Budget Summary"])

# Chatbot tab
with tab1:
    if "messages" not in st.session_state:
        st.session_state["messages"] = [
            {"role": "assistant", "content": "Hi! Ask me about savings, taxes, or investments."}
        ]

    # Display chat messages
    for message in st.session_state["messages"]:
        st.chat_message(message["role"]).write(message["content"])

    # User input
    if prompt := st.chat_input("Ask me a question..."):
        # Display user message
        st.chat_message("user").write(prompt)
        st.session_state["messages"].append({"role": "user", "content": prompt})

        # Generate bot response with spinner
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                context = """
                Savings help individuals build financial security. Investments can grow wealth over time but involve risks.
                Taxes are mandatory payments to the government.
                """
                answer = qa_pipeline(question=prompt, context=context)["answer"]
                st.write(answer)
                st.session_state["messages"].append({"role": "assistant", "content": answer})

# Budget summary tab
with tab2:
    st.write("Upload a CSV file with your transactions to get a budget summary.")
    sample = st.checkbox("Show sample CSV format", key="budget_sample_unique")
    if sample:
        st.code("Date,Description,Amount,Type\n2025-08-01,Salary,50000,Income\n2025-08-02,Swiggy Lunch,350,Expense")

    file = st.file_uploader("Upload CSV", type=["csv"], key="budget_file_unique")
    if file:
        df = pd.read_csv(file)
        df["Type"] = df["Type"].str.title()
        df["Amount"] = df["Amount"].abs()
        income = df[df["Type"] == "Income"]["Amount"].sum()
        expenses = df[df["Type"] == "Expense"]["Amount"].sum()
        net = income - expenses

        st.metric("Income", f"₹{income:,.0f}", key="metric_income_unique")
        st.metric("Expenses", f"₹{expenses:,.0f}", key="metric_expenses_unique")
        st.metric("Net Savings", f"₹{net:,.0f}", key="metric_net_unique")

        st.subheader("Transactions", key="subheader_transactions_unique")
        st.dataframe(df, key="transactions_table_unique")

        st.subheader("💡 Spending Insights", key="subheader_insights_unique")
        if expenses > 0.8 * income:
            st.warning(
                "⚠️ Your expenses are more than 80% of your income. Try to cut down on non-essential spending.",
                key="insight_warning_unique",
            )
        elif net > 0.3 * income:
            st.success(
                "✅ Great job! You're saving more than 30% of your income.",
                key="insight_success_unique",
            )
        else:
            st.info(
                "ℹ️ You have some savings, but try to increase it to at least 20% of income.",
                key="insight_info_unique",
            )

        st.subheader("📊 Top 3 Expenses", key="subheader_top_expenses_unique")
        top_expenses = df[df["Type"] == "Expense"].nlargest(3, "Amount")
        chart = (
            alt.Chart(top_expenses)
            .mark_bar(color="orange")
            .encode(x="Description", y="Amount")
        )
        st.altair_chart(chart, use_container_width=True, key="chart_top_expenses_unique")
