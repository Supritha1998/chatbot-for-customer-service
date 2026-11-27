"""Streamlit demo: streamlit run app.py"""
import streamlit as st
from chatbot import Chatbot
from db import sample_orders, init_db

st.set_page_config(page_title="Support Chatbot", page_icon="💬")
st.title("💬 Customer Support Chatbot")
show_nlp = st.sidebar.checkbox("Show NLP pipeline steps", value=False)

init_db()
st.sidebar.subheader("Demo orders (live from the database)")
st.sidebar.dataframe(sample_orders(10), hide_index=True)
st.sidebar.caption("Use an order's email when the bot asks for verification.")
if st.sidebar.button("Reset demo data"):
    init_db(reset=True)
    st.session_state.pop("bot", None)
    st.rerun()

if "bot" not in st.session_state:
    st.session_state.bot = Chatbot()
    st.session_state.messages = [("assistant", "Hi! How can I help you today?", None)]

for role, text, info in st.session_state.messages:
    with st.chat_message(role):
        st.write(text)
        if info and show_nlp:
            st.caption(f"intent: {info['intent']} | score: {info['confidence']} | via: {info['method']}")
            st.caption(f"tokens: {info['nlp']['tokens']} → stopwords removed: {info['nlp']['after_stopwords']} → stemmed: {info['nlp']['after_stemming']}")

if prompt := st.chat_input("Type your message"):
    reply, info = st.session_state.bot.respond(prompt)
    st.session_state.messages.append(("user", prompt, None))
    st.session_state.messages.append(("assistant", reply, info))
    st.rerun()
