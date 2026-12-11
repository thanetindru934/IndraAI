
import streamlit as st
import pandas as pd
import time
from scipy.stats import ttest_ind
from google import genai
from google.genai import types

st.set_page_config(
    page_title="Indra AI",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 Indra AI Assistant")

menu = st.sidebar.radio(
    "Select functionality",
    ["AI Chatbot", "Data Analytics"]
)


# PRIMARY AND BACKUP AI MODELS
MODELS = [
    "gemini-3.1-flash-lite",
    "gemini-3.5-flash-lite"
]


# GEMINI API WITH AUTOMATIC RETRY AND FALLBACK
def generate_ai_response(client, history):

    max_attempts = 3
    last_error = None

    for model in MODELS:

        for attempt in range(max_attempts):

            try:

                response = client.models.generate_content(
                    model=model,
                    contents=history,
                    config=types.GenerateContentConfig(
                        thinking_config=types.ThinkingConfig(
                            thinking_level="MINIMAL"
                        )
                    )
                )

                return response.text or "No text response.", model

            except Exception as e:

                last_error = e
                error_code = getattr(e, "code", None)

                # Retry temporary server errors
                if error_code in (500, 502, 503, 504):

                    if attempt < max_attempts - 1:
                        time.sleep(2 ** (attempt + 1))
                        continue

                    # Switch to backup model
                    break

                # Switch model if quota or model availability fails
                elif error_code in (429, 404):
                    break

                # Stop for other errors
                else:
                    raise

    if last_error is not None:
        raise last_error

    raise RuntimeError("No AI model available.")


# AI CHATBOT
if menu == "AI Chatbot":

    try:

        client = genai.Client(
            api_key=st.secrets["GEMINI_API_KEY"]
        )

    except Exception:

        st.error(
            "Gemini API key is missing or incorrectly configured."
        )

        st.stop()

    if "messages" not in st.session_state:
        st.session_state.messages = []

    if st.sidebar.button("Clear Chat"):

        st.session_state.messages = []
        st.rerun()

    for message in st.session_state.messages:

        with st.chat_message(message["role"]):

            st.write(message["content"])

            if "model" in message:
                st.caption(f"Powered by: {message['model']}")

    prompt = st.chat_input("Ask me anything...")

    if prompt:

        with st.chat_message("user"):
            st.write(prompt)

        st.session_state.messages.append(
            {"role": "user", "content": prompt}
        )

        history = [
            {
                "role": "model" if m["role"] == "assistant" else "user",
                "parts": [{"text": m["content"]}]
            }
            for m in st.session_state.messages
        ]

        with st.chat_message("assistant"):

            try:

                with st.spinner("Thinking..."):

                    answer, used_model = generate_ai_response(
                        client, history
                    )

                st.write(answer)

                st.caption(f"Powered by: {used_model}")

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": answer,
                        "model": used_model
                    }
                )

            except Exception as e:

                error_code = getattr(e, "code", "Unknown")
                error_status = getattr(e, "status", "Unknown")

                st.error("Gemini API request failed.")

                if error_code == 429:

                    st.warning(
                        "Rate limit or quota exceeded. Please try again later."
                    )

                elif error_code in (401, 403):

                    st.warning(
                        "Authentication or permission error. Check your API key and model access."
                    )

                elif error_code == 404:

                    st.warning(
                        "Gemini model not found or unavailable."
                    )

                elif error_code == 400:

                    st.warning(
                        "Invalid request or model configuration."
                    )

                elif error_code in (500, 502, 503, 504):

                    st.warning(
                        "Both AI models are temporarily unavailable. Please try again later."
                    )

                with st.expander("Technical Error Details"):

                    st.write("Error Type:", type(e).__name__)
                    st.write("Error Code:", error_code)
                    st.write("Error Status:", error_status)

                st.session_state.messages.pop()


# DATA ANALYTICS
else:

    file = st.file_uploader(
        "Upload CSV Dataset", type="csv"
    )

    if file is not None:

        df = pd.read_csv(file)

        st.subheader("Original Dataset")
        st.dataframe(df)

        # Data Wrangling
        df = df.drop_duplicates()

        st.subheader("Cleaned Dataset")
        st.dataframe(df)

        # Descriptive Statistics
        st.subheader("Descriptive Statistics")
        st.write(df.describe(include="all"))

        columns = df.select_dtypes(
            include="number"
        ).columns.tolist()

        # Data Visualisation
        if columns:

            st.subheader("Data Visualisation")

            column = st.selectbox(
                "Select Variable", columns
            )

            st.bar_chart(df[column])

        # Statistical Analysis
        if len(columns) >= 2:

            st.subheader("Welch's Two-Sample T-Test")

            group_a = st.selectbox("Group A", columns)

            group_b = st.selectbox(
                "Group B", columns, index=1
            )

            if st.button("Perform T-Test"):

                a = df[group_a].dropna()
                b = df[group_b].dropna()

                if group_a == group_b or min(len(a), len(b)) < 2:

                    st.error("Select two distinct, valid samples.")

                else:

                    result = ttest_ind(
                        a, b, equal_var=False
                    )

                    st.write("T-statistic:", result.statistic)
                    st.write("P-value:", result.pvalue)

                    if pd.isna(result.pvalue):

                        st.warning("Test result is undefined.")

                    elif result.pvalue < 0.05:

                        st.success("Reject the Null Hypothesis")

                    else:

                        st.info("Fail to Reject the Null Hypothesis")
