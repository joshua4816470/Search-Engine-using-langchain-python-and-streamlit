#  LangChain – Chat with Search

A **Streamlit-powered chatbot** built with **LangChain** and **OpenAI**, integrated with real-world knowledge sources like **DuckDuckGo**, **Wikipedia**, and **arXiv**.  
The app lets you ask questions in natural language and watch the agent use external tools step by step to find answers.

---

## ✨ Features

- 🤖 Conversational chat UI built with **Streamlit**
- 🌍 **Live web search** via DuckDuckGo
- 📚 **Wikipedia summaries**
- 📄 **arXiv scientific paper lookups**
- 🔄 Agent reasoning displayed inline (see tool calls and outputs)
- 🔑 OpenAI API key entry through the sidebar
- 📦 Lightweight & easy to deploy on **Streamlit Cloud**

---

## How It Works

User sends a query (e.g., "Who won the Cricket World Cup in 2023?").

The app creates an ChatOpenAI instance (gpt-4o-mini, streaming enabled).

A LangChain Zero-Shot ReAct Agent is initialized with tools:

DuckDuckGoSearchRun → web queries

WikipediaQueryRun → encyclopedia

ArxivQueryRun → academic papers

The agent chooses tools, retrieves results, and generates a response.

Intermediate reasoning is displayed live in Streamlit using StreamlitCallbackHandler.


