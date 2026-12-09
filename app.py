"""SpamGuard AI - Streamlit app for email / SMS spam detection."""

from __future__ import annotations

import html
from datetime import datetime

import pandas as pd
import streamlit as st

from src.pipeline import (
    explain_words,
    load_metrics,
    load_model,
    predict_many,
    predict_text,
)

st.set_page_config(page_title="SpamGuard AI", page_icon="🛡️", layout="wide")


# ----------------------------------------------------------------------
# Cached resources (loaded once, not on every click)
# ----------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading model...")
def get_model():
    return load_model()


@st.cache_data(show_spinner=False)
def get_metrics():
    return load_metrics()


model = get_model()
metrics = get_metrics()
best = metrics["best"]
info = metrics["dataset"]

# ----------------------------------------------------------------------
# Session state
# ----------------------------------------------------------------------
st.session_state.setdefault("history", [])
st.session_state.setdefault("subject", "")
st.session_state.setdefault("message", "")
st.session_state.setdefault("last_text", "")

EXAMPLES = {
    "spam": (
        "Congratulations! You won a prize",
        "Congratulations! You have won a free prize. Click now to claim your reward!",
    ),
    "ham": (
        "College Meeting",
        "Hi, the college meeting is scheduled for tomorrow at 10 AM.",
    ),
}


# Callbacks run BEFORE the widgets are drawn, so they may change widget values.
def set_example(kind: str):
    st.session_state.subject, st.session_state.message = EXAMPLES[kind]
    st.session_state.last_text = ""


def clear_inputs():
    st.session_state.subject = ""
    st.session_state.message = ""
    st.session_state.last_text = ""


def load_txt_file():
    f = st.session_state.get("txt_file")
    if f is not None:
        st.session_state.message = f.read().decode("utf-8", errors="ignore")
        st.session_state.last_text = ""


def analyze():
    text = f"{st.session_state.subject} {st.session_state.message}".strip()
    st.session_state.last_text = text
    if text:
        res = predict_text(model, text, st.session_state.threshold)
        st.session_state.history.append(
            {
                "Time": datetime.now().strftime("%d %b %Y, %H:%M:%S"),
                "Message": text[:70] + ("..." if len(text) > 70 else ""),
                "Prediction": "SPAM" if res["is_spam"] else "NOT SPAM",
                "Spam Probability (%)": round(res["spam_probability"] * 100, 2),
            }
        )


# ----------------------------------------------------------------------
# Styling
# ----------------------------------------------------------------------
st.markdown(
    """
<style>
.main-title {font-size: 44px; font-weight: 800; text-align: center; margin-bottom: 0;}
.subtitle {text-align: center; color: #6b7280; font-size: 18px; margin-bottom: 24px;}
.msgbox {background: #ffffff; border: 1px solid #e5e7eb; border-radius: 12px;
         padding: 16px 18px; line-height: 2; font-size: 16px;}
</style>
""",
    unsafe_allow_html=True,
)
st.markdown('<div class="main-title">🛡️ SpamGuard AI</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle">Intelligent Email &amp; SMS Spam Detection using Machine Learning</div>',
    unsafe_allow_html=True,
)

# ----------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------
with st.sidebar:
    st.header("🛡️ SpamGuard AI")
    st.write("Analyzes text messages and flags likely spam, with an explanation.")
    st.divider()

    st.subheader("⚙️ Detection Settings")
    st.slider(
        "Spam threshold",
        min_value=0.10,
        max_value=0.90,
        value=0.50,
        step=0.05,
        key="threshold",
        help="A message is marked SPAM when its spam probability is at or above "
        "this value. Lower = catches more spam but may flag normal messages.",
    )
    st.divider()

    st.subheader("🤖 Model")
    st.write(f"**Best model:** {metrics['best_model']}")
    st.write("**Features:** TF-IDF (1-2 word n-grams)")
    st.write(f"**F1 score:** {best['f1'] * 100:.2f}%")
    st.divider()

    st.subheader("📊 Dataset")
    st.metric("Total Messages", f"{info['total']:,}")
    st.metric("Spam Messages", f"{info['spam']:,}")
    st.metric("Normal Messages", f"{info['ham']:,}")

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["🏠 Spam Detector", "📦 Batch Check", "📊 Dashboard", "🕘 History", "ℹ️ About"]
)

# ----------------------------------------------------------------------
# TAB 1 - Spam detector
# ----------------------------------------------------------------------
with tab1:
    st.subheader("📨 Analyze Your Email / Message")
    st.text_input(
        "Email Subject (optional)",
        key="subject",
        placeholder="Example: Congratulations! You won a prize",
    )
    st.text_area(
        "Email / Message",
        key="message",
        height=180,
        placeholder="Paste your email or message here...",
    )

    st.subheader("⚡ Quick Test")
    c1, c2, c3 = st.columns(3)
    c1.button("🚨 Spam Example", on_click=set_example, args=("spam",), width="stretch")
    c2.button("✅ Normal Example", on_click=set_example, args=("ham",), width="stretch")
    c3.button("🗑️ Clear", on_click=clear_inputs, width="stretch")

    st.subheader("📁 Analyze a Text File")
    st.file_uploader(
        "Upload a .txt file containing an email/message",
        type=["txt"],
        key="txt_file",
        on_change=load_txt_file,
    )

    st.button("🔍 Analyze Message", on_click=analyze, type="primary", width="stretch")

    text = st.session_state.last_text
    if text:
        res = predict_text(model, text, st.session_state.threshold)
        spam_p = res["spam_probability"] * 100
        ham_p = res["ham_probability"] * 100
        st.divider()

        if res["is_spam"]:
            st.error("🚨 SPAM MESSAGE DETECTED")
            st.metric("Spam Confidence", f"{spam_p:.2f}%")
            st.progress(int(round(spam_p)))
        else:
            st.success("✅ MESSAGE APPEARS TO BE SAFE")
            st.metric("Not-Spam Confidence", f"{ham_p:.2f}%")
            st.progress(int(round(ham_p)))

        # ---- Explanation ----
        st.subheader("🔎 Why this result?")
        tokens, scores = explain_words(model, text)
        parts = []
        for tok, s in zip(tokens, scores):
            t = html.escape(tok)
            if s >= 0.03:
                a = min(0.15 + s * 1.2, 0.85)
                parts.append(
                    f'<span style="background:rgba(220,53,69,{a:.2f});'
                    f'padding:1px 5px;border-radius:5px">{t}</span>'
                )
            elif s <= -0.03:
                a = min(0.12 + abs(s) * 1.2, 0.6)
                parts.append(
                    f'<span style="background:rgba(40,167,69,{a:.2f});'
                    f'padding:1px 5px;border-radius:5px">{t}</span>'
                )
            else:
                parts.append(t)
        st.markdown(
            f'<div class="msgbox">{" ".join(parts)}</div>', unsafe_allow_html=True
        )
        st.caption(
            "🔴 Red words push the message towards SPAM · 🟢 Green words push it "
            "towards NOT SPAM. Each word is removed one at a time to see how much "
            "the spam probability changes."
        )

        influence = (
            pd.DataFrame({"Word": tokens, "Impact": scores})
            .assign(AbsImpact=lambda d: d["Impact"].abs())
            .sort_values("AbsImpact", ascending=False)
            .drop_duplicates("Word")
            .head(8)
            .drop(columns="AbsImpact")
        )
        influence = influence[influence["Impact"].abs() >= 0.01]
        if not influence.empty:
            influence["Impact"] = (influence["Impact"] * 100).round(1)
            st.write("**Most influential words** (change in spam probability, % points)")
            st.bar_chart(influence.set_index("Word"))

        st.subheader("📊 Prediction Analysis")
        st.bar_chart(
            pd.DataFrame(
                {"Category": ["Not Spam", "Spam"], "Probability (%)": [ham_p, spam_p]}
            ).set_index("Category")
        )
    elif st.session_state.history:
        st.info("Enter a message and press **Analyze Message**.")

# ----------------------------------------------------------------------
# TAB 2 - Batch check
# ----------------------------------------------------------------------
with tab2:
    st.header("📦 Batch Check")
    st.write(
        "Upload a CSV file with many messages and classify them all at once. "
        "A sample file is included in the repo: `data/sample_messages.csv`."
    )
    up = st.file_uploader("Upload a CSV file", type=["csv"], key="batch_file")
    if up is not None:
        try:
            df_in = pd.read_csv(up, encoding="latin-1")
        except Exception as exc:  # unreadable / empty file
            st.error(f"Could not read this file: {exc}")
            df_in = None
        if df_in is not None and not df_in.empty:
            default = next(
                (i for i, c in enumerate(df_in.columns)
                 if str(c).lower() in ("message", "text", "v2", "email", "body")),
                0,
            )
            col = st.selectbox("Column that contains the messages", df_in.columns, index=default)
            if st.button("🚀 Classify all messages", type="primary"):
                texts = df_in[col].fillna("").astype(str).tolist()
                out = predict_many(model, texts, st.session_state.threshold)
                n_spam = int((out["prediction"] == "SPAM").sum())
                a, b, c = st.columns(3)
                a.metric("Messages checked", len(out))
                b.metric("Spam found", n_spam)
                c.metric("Spam share", f"{n_spam / len(out) * 100:.1f}%")
                st.dataframe(out, width="stretch")
                st.download_button(
                    "⬇️ Download results (CSV)",
                    out.to_csv(index=False).encode("utf-8"),
                    file_name="spamguard_results.csv",
                    mime="text/csv",
                )
        elif df_in is not None:
            st.warning("The uploaded file is empty.")

# ----------------------------------------------------------------------
# TAB 3 - Dashboard
# ----------------------------------------------------------------------
with tab3:
    st.header("📊 Model Performance Dashboard")
    st.write(
        f"Results of the **{metrics['best_model']}** model on a held-out test set of "
        f"{metrics['test_size']:,} messages (20% of the data, never seen in training)."
    )

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Accuracy", f"{best['accuracy'] * 100:.2f}%")
    m2.metric("Precision", f"{best['precision'] * 100:.2f}%")
    m3.metric("Recall", f"{best['recall'] * 100:.2f}%")
    m4.metric("F1 Score", f"{best['f1'] * 100:.2f}%")
    m5.metric("ROC-AUC", f"{best['roc_auc'] * 100:.2f}%")
    st.caption(
        "**Precision** = of the messages flagged as spam, how many really were spam. "
        "**Recall** = of all real spam, how much was caught."
    )
    st.divider()

    st.subheader("🏁 Model Comparison")
    comp = pd.DataFrame(metrics["comparison"]).rename(
        columns={
            "model": "Model",
            "accuracy": "Accuracy",
            "precision": "Precision",
            "recall": "Recall",
            "f1": "F1",
            "roc_auc": "ROC-AUC",
        }
    )
    st.dataframe(
        comp.style.format({c: "{:.2%}" for c in comp.columns if c != "Model"}),
        width="stretch",
        hide_index=True,
    )
    st.bar_chart(comp.set_index("Model")[["Precision", "Recall", "F1"]])

    left, right = st.columns(2)
    with left:
        st.subheader("🔲 Confusion Matrix")
        cm = best["confusion_matrix"]
        st.dataframe(
            pd.DataFrame(
                cm,
                index=["Actual Not Spam", "Actual Spam"],
                columns=["Predicted Not Spam", "Predicted Spam"],
            ),
            width="stretch",
        )
        st.caption(
            f"{cm[1][1]} spam messages caught, {cm[1][0]} missed; "
            f"{cm[0][1]} normal messages wrongly flagged."
        )
    with right:
        st.subheader("📈 ROC Curve")
        roc = pd.DataFrame(
            {
                "False Positive Rate": metrics["roc"]["fpr"],
                "Model": metrics["roc"]["tpr"],
                "Random guess": metrics["roc"]["fpr"],
            }
        ).set_index("False Positive Rate")
        st.line_chart(roc)

    st.subheader("📈 Dataset Distribution")
    st.bar_chart(
        pd.DataFrame(
            {"Category": ["Not Spam", "Spam"], "Messages": [info["ham"], info["spam"]]}
        ).set_index("Category")
    )
    st.caption(
        f"{info['duplicates_removed']} exact duplicate messages were removed from the "
        f"original {info['raw_rows']:,} so that no test message also appears in training."
    )

# ----------------------------------------------------------------------
# TAB 4 - History
# ----------------------------------------------------------------------
with tab4:
    st.header("🕘 Prediction History")
    if not st.session_state.history:
        st.info("No predictions yet. Analyze some messages to see your history here.")
    else:
        hist = pd.DataFrame(st.session_state.history)
        st.dataframe(hist, width="stretch", hide_index=True)
        h1, h2 = st.columns(2)
        h1.download_button(
            "⬇️ Download history (CSV)",
            hist.to_csv(index=False).encode("utf-8"),
            file_name="spamguard_history.csv",
            mime="text/csv",
            width="stretch",
        )
        if h2.button("🗑️ Clear History", width="stretch"):
            st.session_state.history = []
            st.rerun()

# ----------------------------------------------------------------------
# TAB 5 - About
# ----------------------------------------------------------------------
with tab5:
    st.header("ℹ️ About SpamGuard AI")
    st.markdown(
        """
### What is SpamGuard AI?
A machine-learning application that identifies spam in emails and text messages
and explains *which words* led to its decision.

### How does it work?
1. You enter an email or message (or upload a `.txt` / `.csv` file).
2. **TF-IDF** converts the text into numbers (single words and word pairs).
3. A trained classifier predicts the **probability** that the message is spam.
4. The message is marked SPAM if that probability reaches the chosen threshold.
5. Every word is removed one at a time to show how much it influenced the result.

### Model selection
Logistic Regression, Naive Bayes and a calibrated Linear SVM are trained and compared
on the same split; the one with the best F1 score is saved and used by the app.

### Technologies
Python · Pandas · NumPy · Scikit-learn · TF-IDF · Streamlit · Joblib · Pytest · GitHub Actions

### Limitations
The model is trained on the SMS Spam Collection (short English text messages), so it
works best on short, SMS-style messages. Long marketing emails or other languages may
be classified less reliably. It is a learning project and not a replacement for a
production mail filter.
"""
    )

st.divider()
st.caption("🛡️ SpamGuard AI | Machine Learning Spam Detection Project")