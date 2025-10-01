import os
import streamlit as st
from dotenv import load_dotenv

# LangChain + tools
from langchain_openai import ChatOpenAI
from langchain_community.utilities import ArxivAPIWrapper, WikipediaAPIWrapper
from langchain_community.tools import ArxivQueryRun, WikipediaQueryRun, DuckDuckGoSearchRun
from langchain.agents import initialize_agent, AgentType
from langchain_community.callbacks.streamlit import StreamlitCallbackHandler

load_dotenv()  # loads OPENAI_API_KEY if you keep it in .env

# ----- Tools -----
arxiv = ArxivQueryRun(api_wrapper=ArxivAPIWrapper(top_k_results=1, doc_content_chars_max=200))
wiki  = WikipediaQueryRun(api_wrapper=WikipediaAPIWrapper(top_k_results=1, doc_content_chars_max=200))
search = DuckDuckGoSearchRun(name="Search")

# ----- UI -----
st.title("LangChain - Chat with Search")
st.sidebar.title("Settings")
openai_key = st.sidebar.text_input("Enter your OpenAI API Key", type="password")

# keep a friendly system message
if "messages" not in st.session_state:
    st.session_state["messages"] = [
        {"role": "assistant", "content": "Hi, I'm a chatbot who can search the web. How can I help you?"}
    ]

for msg in st.session_state["messages"]:
    st.chat_message(msg["role"]).write(msg["content"])

prompt = st.chat_input(placeholder="What is machine learning?")
if prompt:
    st.session_state["messages"].append({"role": "user", "content": prompt})
    st.chat_message("user").write(prompt)

    if not openai_key:
        st.error("Please paste your OpenAI API key in the sidebar.")
    else:
        # (optional) also expose via env so other libs can see it
        os.environ["OPENAI_API_KEY"] = openai_key.strip()

        # ----- LLM (OpenAI) -----
        # Good default: fast & affordable
        llm = ChatOpenAI(api_key=openai_key.strip(), model="gpt-4o-mini", temperature=0, streaming=True)

        tools = [search, arxiv, wiki]
        agent = initialize_agent(
            tools,
            llm,
            agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
            handle_parsing_errors=True,
            verbose=False,
        )

        with st.chat_message("assistant"):
            cb = StreamlitCallbackHandler(st.container(), expand_new_thoughts=False)
            # IMPORTANT: pass the *prompt*, not the whole chat history
            response = agent.run(prompt, callbacks=[cb])
            st.session_state["messages"].append({"role": "assistant", "content": response})
            st.write(response)
