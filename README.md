<div align="center">

# 🔎 LangChain: Chat with Search

### Streamlit · LangChain · OpenAI · ReAct Agent

**A chatbot that shows its work.** Ask a question in plain language and watch the agent decide which tool to reach for, call it, read the result, and reason its way to an answer. All of it live, in the browser.

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-chat%20UI-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![LangChain](https://img.shields.io/badge/LangChain-ReAct%20agent-1C3C3C)](https://python.langchain.com/)
[![OpenAI](https://img.shields.io/badge/OpenAI-gpt--4o--mini-412991?logo=openai&logoColor=white)](https://platform.openai.com/)
[![Tools](https://img.shields.io/badge/tools-DuckDuckGo%20·%20Wikipedia%20·%20arXiv-blue)](#the-three-tools)

</div>

## The idea

A normal chatbot answers from whatever it memorised during training. That's fine until you ask about something recent, something niche, or something it would rather invent than admit it doesn't know.

This app gives the model three ways out of that trap: a live web search, an encyclopedia, and a database of scientific preprints. Then it hands the model the steering wheel. Nothing in the code decides which source to use. The agent reads your question, picks a tool, and if the first answer isn't enough it picks another one.

The part worth watching is the middle. `StreamlitCallbackHandler` renders every thought, action and observation into the chat as it happens, so a ReAct loop that is normally buried in stdout becomes the actual interface.

## The three tools

| Tool | Class | Good for |
|:-|:-|:-|
| 🌍 **Search** | `DuckDuckGoSearchRun` | Anything recent or current. No API key needed, which is why it's the default web tool |
| 📚 **Wikipedia** | `WikipediaQueryRun` | Stable factual lookups. People, places, definitions, history |
| 📄 **arXiv** | `ArxivQueryRun` | Academic preprints in physics, maths, CS and quantitative biology |

Each wrapper is configured for **one result, truncated to 200 characters**:

```python
arxiv  = ArxivQueryRun(api_wrapper=ArxivAPIWrapper(top_k_results=1, doc_content_chars_max=200))
wiki   = WikipediaQueryRun(api_wrapper=WikipediaAPIWrapper(top_k_results=1, doc_content_chars_max=200))
search = DuckDuckGoSearchRun(name="Search")
```

That truncation is deliberate and it's the main knob in the whole app. Every tool result gets pasted back into the ReAct scratchpad, and the scratchpad is resent to the model on every single step. Loose limits mean a three step chain re-sends the same bulk three times, which costs tokens and pushes the reasoning further from the model's attention. Tight limits keep it cheap and fast. See [tuning](#tuning-the-agent) for when to raise them.

## How it works

```mermaid
flowchart TB
    U["<b>User question</b><br/>st.chat_input"] --> A
    A["<b>Zero-Shot ReAct Agent</b><br/>gpt-4o-mini · temperature 0"]
    A -->|Action| T1["🌍 Search"]
    A -->|Action| T2["📚 Wikipedia"]
    A -->|Action| T3["📄 arXiv"]
    T1 -->|Observation| A
    T2 -->|Observation| A
    T3 -->|Observation| A
    A -->|Final Answer| R["<b>Response</b><br/>+ live reasoning trace"]
```

The loop is standard ReAct. The model emits a **Thought**, then an **Action** naming a tool and its input. LangChain runs the tool and feeds the result back as an **Observation**. The model reads it and either loops again or emits a **Final Answer**.

<table>
<tr><th align="left" width="210">Step</th><th align="left">What happens in the code</th></tr>

<tr><td><strong>1 · Collect the key</strong></td>
<td>A sidebar <code>text_input</code> with <code>type="password"</code> takes the OpenAI key. Nothing runs until it's present, and the app errors out politely rather than throwing if you hit send without it. <code>load_dotenv()</code> also runs at import, so a local <code>.env</code> works too.</td></tr>

<tr><td><strong>2 · Build the LLM</strong></td>
<td><code>ChatOpenAI(model="gpt-4o-mini", temperature=0, streaming=True)</code>. Zero temperature matters more here than in a normal chat app: ReAct depends on the model emitting an exact <code>Action:</code> / <code>Action Input:</code> format, and sampling creativity is precisely what breaks that.</td></tr>

<tr><td><strong>3 · Wire the agent</strong></td>
<td><code>initialize_agent</code> with <code>AgentType.ZERO_SHOT_REACT_DESCRIPTION</code>. "Zero shot" means there are no worked examples in the prompt. The model chooses tools purely from their names and description strings, which is why those descriptions are load bearing.</td></tr>

<tr><td><strong>4 · Handle bad formatting</strong></td>
<td><code>handle_parsing_errors=True</code>. Small models occasionally emit a malformed action block. Without this flag that's an unrecoverable exception. With it, the error is fed back to the model as an observation and the agent gets another go.</td></tr>

<tr><td><strong>5 · Render the reasoning</strong></td>
<td><code>StreamlitCallbackHandler(st.container(), expand_new_thoughts=False)</code> writes each step into the chat as a collapsed expander. Click one open to see the exact tool input and raw output. This is the feature.</td></tr>
</table>

### The design decision worth knowing about

There's a comment in `app.py` that explains more than it looks like it does:

```python
# IMPORTANT: pass the *prompt*, not the whole chat history
response = agent.run(prompt, callbacks=[cb])
```

A ReAct agent's prompt is a rigidly structured scratchpad. Injecting prior chat turns into it corrupts that structure and the agent starts hallucinating observations it never made. So each question is answered **statelessly**, and `st.session_state["messages"]` exists purely to redraw the transcript on rerun.

The honest trade-off: follow up questions don't work. Ask *"who is Ada Lovelace?"* then *"when was she born?"* and the second question arrives with no idea who "she" is. That's a real limitation, and [the fix is in the roadmap](#roadmap), but it's a deliberate choice rather than an oversight.

## Setup

### ⚠️ Fix `requirements.txt` first

**The committed `requirements.txt` does not install this app.** It's missing every package `app.py` actually imports, and includes several the app never touches. A clean `pip install -r requirements.txt` followed by `streamlit run app.py` fails immediately on `import streamlit`.

| Missing (app.py needs these) | Present but unused by app.py |
|:-|:-|
| `streamlit` | `langchain-groq` |
| `langchain-openai` | `chromadb` |
| `openai` | `huggingface-hub` |
| `arxiv` | `transformers` |
| `wikipedia` | `sentence-transformers` |
| `duckduckgo-search` | `beautifulsoup4`, `jupyter`, `ipykernel`, `langsmith` |

Replace the file with this:

```txt
streamlit>=1.32.0
langchain>=0.2.0
langchain-core>=0.2.0
langchain-community>=0.2.0
langchain-openai>=0.1.7
openai>=1.30.0

arxiv>=2.1.0
wikipedia>=1.4.0
duckduckgo-search>=6.1.0

python-dotenv>=1.0.1
```

Keep `jupyter` and `ipykernel` if you also want to run `toolagents.ipynb`.

### Install and run

```bash
git clone https://github.com/joshua4816470/Search-Engine-using-langchain-python-and-streamlit.git
cd Search-Engine-using-langchain-python-and-streamlit

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

The app opens at `http://localhost:8501`. Paste your [OpenAI API key](https://platform.openai.com/api-keys) into the sidebar and ask something.

<details>
<summary><strong>Using a .env file instead of the sidebar</strong></summary>

`load_dotenv()` runs at import, so you can keep the key on disk:

```bash
echo "OPENAI_API_KEY=sk-..." > .env
```

Note that `app.py` currently gates execution on the **sidebar** field specifically, so a `.env` key alone won't unblock the send. To make `.env` sufficient, change the guard to fall back to the environment:

```python
openai_key = st.sidebar.text_input("Enter your OpenAI API Key", type="password") \
             or os.getenv("OPENAI_API_KEY", "")
```

Add `.env` to a `.gitignore` before doing any of this. The repo currently has neither file.

</details>

### Deploying to Streamlit Cloud

Push to GitHub, connect the repo at [share.streamlit.io](https://share.streamlit.io/), and point it at `app.py`. Users supply their own key through the sidebar, so no secrets need to be configured on the platform.

> **One caveat for multi user deployments.** `app.py` writes the key to `os.environ`, which is process global and therefore shared across every visitor's session. On a public deployment, one user's key can leak into another user's request. Pass the key only as the `api_key=` argument (which the code already does) and delete the `os.environ` assignment before hosting this anywhere shared.

## Usage

Questions that route to different tools:

| Ask this | Expect the agent to reach for |
|:-|:-|
| "Who won the Cricket World Cup in 2023?" | 🌍 Search, since it postdates most training data |
| "What is the capital of Mongolia?" | 📚 Wikipedia, a stable encyclopedic fact |
| "Find recent papers on retrieval augmented generation" | 📄 arXiv |
| "What is machine learning?" | 📚 Wikipedia, or answered directly with no tool at all |

The last row is worth trying deliberately. A well behaved ReAct agent skips the tools entirely when it already knows the answer, and watching it decline to search is a good sanity check that routing is working rather than firing on everything.

Click any collapsed step in the transcript to see the literal tool input and raw response. That view is the fastest way to understand why an answer came out the way it did.

## Tuning the agent

Everything below is a one line change in `app.py`.

<details>
<summary><strong>Raise the truncation limit</strong></summary>

`doc_content_chars_max=200` is roughly thirty words. arXiv abstracts get cut mid sentence, which is fine for "does this paper exist" and useless for "what does it argue".

```python
arxiv = ArxivQueryRun(api_wrapper=ArxivAPIWrapper(top_k_results=1, doc_content_chars_max=1500))
```

Raise it when answers feel thin. Watch your token spend when you do, because the scratchpad is resent on every step of the loop, so the cost of a large observation is multiplied by the number of steps that follow it.

</details>

<details>
<summary><strong>Return more results per tool</strong></summary>

```python
wiki = WikipediaQueryRun(api_wrapper=WikipediaAPIWrapper(top_k_results=3, doc_content_chars_max=600))
```

Useful for ambiguous names where the top hit is the wrong entity. Compounds with the truncation limit, so raise them together and deliberately.

</details>

<details>
<summary><strong>Cap runaway loops</strong></summary>

A ReAct agent that can't find what it needs will keep trying. `initialize_agent` accepts limits:

```python
agent = initialize_agent(
    tools, llm,
    agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
    handle_parsing_errors=True,
    max_iterations=5,
    max_execution_time=60,
    verbose=False,
)
```

Worth adding before any public deployment, since each iteration is a paid API call.

</details>

<details>
<summary><strong>See the reasoning in your terminal too</strong></summary>

Set `verbose=True` on `initialize_agent`. The Streamlit trace is nicer to read, but terminal output survives a browser refresh and is easier to copy when debugging a bad chain.

</details>

<details>
<summary><strong>Expand thoughts by default</strong></summary>

```python
cb = StreamlitCallbackHandler(st.container(), expand_new_thoughts=True)
```

Better for demos and screen recordings, where the point is showing the reasoning rather than hiding it.

</details>

## Repository contents

| File | What it is |
|:-|:-|
| [`app.py`](app.py) | The Streamlit application. 62 lines, single file, no local imports |
| [`toolagents.ipynb`](toolagents.ipynb) | 19 cell notebook where the tool and agent patterns were worked out |
| `requirements.txt` | Dependency list. See the [warning above](#️-fix-requirementstxt-first) before trusting it |

<details>
<summary><strong>What's in the notebook</strong></summary>

`toolagents.ipynb` is the workbench that led to `app.py`, and it's interesting because it goes **further** than the app does. It covers:

- Building `WikipediaQueryRun` and `ArxivQueryRun` from their API wrappers, and inspecting the `.name` and `.description` strings the agent routes on
- The beginnings of a custom RAG tool using `WebBaseLoader`, `FAISS` and `OpenAIEmbeddings`, which never made it into the app
- Pulling a prompt from LangChain Hub with `hub.pull("hwchase17/openai-functions-agent")`
- A `@tool` decorated function, showing how to expose arbitrary Python to an agent
- **`create_openai_tools_agent` plus `AgentExecutor`**, which is the modern replacement for the `initialize_agent` call the app still uses

Two things to fix if you run it top to bottom: cell 4 references `arxiv` when the variable is named `arxiv_tool`, and cell 12 calls `create_openai_tools_agent` three cells before it gets imported. Both are ordinary notebook drift, but they'll stop a clean run.

</details>

## Known limitations

| Limitation | Detail |
|:-|:-|
| 🔴 **`requirements.txt` is broken** | It installs neither Streamlit nor the OpenAI integration, so a fresh clone cannot run. The corrected list is [above](#️-fix-requirementstxt-first) |
| 🟠 **No conversation memory** | Each question is answered independently. Pronouns and follow ups referring to earlier turns will not resolve |
| 🟠 **`os.environ` is process global** | Fine locally, unsafe on a shared deployment where sessions would share a key |
| 🟠 **`initialize_agent` is deprecated** | Modern LangChain prefers `create_react_agent` or `create_openai_tools_agent` with an explicit `AgentExecutor`. The notebook already uses the newer pattern; the app hasn't caught up |
| 🟡 **200 character truncation is aggressive** | Great for cost, thin for anything needing depth from a source |
| 🟡 **The agent rebuilds every turn** | Tools and agent are constructed inside the `if prompt:` block, so they're recreated on each message. Harmless, but `@st.cache_resource` would tidy it |
| 🟡 **No iteration cap** | A stuck agent will keep calling tools and burning tokens until it gives up on its own |
| 🟡 **DuckDuckGo can rate limit** | The unauthenticated endpoint sometimes returns errors under repeated use. There's no retry or backoff |
| 🟡 **No `.gitignore`, `.env.example` or `LICENSE`** | Worth adding all three, particularly the first, before committing anything near a real key |

## Roadmap

- [ ] Fix `requirements.txt` so a clean clone runs
- [ ] Add `.gitignore`, `.env.example` and a `LICENSE`
- [ ] Migrate from `initialize_agent` to `create_openai_tools_agent` with `AgentExecutor`
- [ ] Add memory via `RunnableWithMessageHistory` so follow up questions resolve
- [ ] Remove the global `os.environ` write and pass the key only where it's needed
- [ ] Add `max_iterations` and `max_execution_time` guards
- [ ] Promote the notebook's FAISS RAG tool into the app so it can search your own documents
- [ ] Surface tool choice and token count per turn, for cost visibility
- [ ] Add a model picker in the sidebar and let users trade cost against reasoning quality

## What this demonstrates

**Tool routing without routing code.** There is no classifier and no `if` statement deciding between web, encyclopedia and papers. The agent picks from tool descriptions alone, which means adding a fourth capability is a one line append to the `tools` list.

**Reasoning as an interface.** Most agent apps hide the loop and show only the answer. Rendering the trace turns an opaque system into something a user can audit, and it's the difference between "trust me" and "here's where I got it".

**Constraints as a cost lever.** `top_k_results=1` and `doc_content_chars_max=200` look like limitations until you notice the scratchpad is resent on every step. Tight tool outputs are what keep a multi step ReAct chain affordable on a small model.

## Author

**Joshua** · [@joshua4816470](https://github.com/joshua4816470)

Built with [Streamlit](https://streamlit.io/) · [LangChain](https://python.langchain.com/) · [OpenAI](https://openai.com/) · [DuckDuckGo](https://duckduckgo.com/) · [Wikipedia](https://www.wikipedia.org/) · [arXiv](https://arxiv.org/)

<div align="center">

⭐ If this was useful, a star is appreciated.

</div>
