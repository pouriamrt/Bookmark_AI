
# 📚 AI-Powered Bookmark Assistant
[![Tests](https://github.com/pouriamrt/Bookmark_AI/actions/workflows/tests.yml/badge.svg)](https://github.com/pouriamrt/Bookmark_AI/actions/workflows/tests.yml)
[![DOI](https://zenodo.org/badge/973468967.svg)](https://doi.org/10.5281/zenodo.19142306)

An intelligent assistant that reads your Chrome bookmarks, generates short descriptions for them, stores them in a persistent FAISS vector database, and lets you query them conversationally using **gpt-4.1** and a streaming **Gradio** chat UI.

---

## 🚀 Project Overview

This project creates a smart, searchable chatbot based on your Chrome bookmarks. It:

- Extracts all your bookmarks from Chrome automatically.
- Generates meaningful descriptions in parallel using a powerful LLM.
- Stores bookmark content and metadata in a local persistent FAISS vector database.
- Retrieves relevant bookmarks based on user queries using semantic search.
- Offers a themed chat interface with real-time streaming built with **Gradio**.

This allows you to *ask questions* like:

> _"Show me resources about machine learning fundamentals."_

> _"Find articles related to personal finance advice."_

And the assistant will retrieve the best-matching bookmarks instantly.

---

## 🛠 Features

- 📥 **Bookmark Extraction:** Recursively reads and flattens Chrome's hierarchical bookmark structure.
- ✍️ **Async Description Generation:** Opens each bookmarked page and has **gpt-4.1** summarize it, with parallel async calls (semaphore-limited).
- 🗂 **Persistent Vector Search Engine:** Embeds and indexes bookmarks using **OpenAI's text-embedding-3-large** model and stores them with **FAISS** for fast semantic search.
- 🤖 **Conversational Agent:** A ReAct-style agent using **LangGraph** that searches by meaning, and lists and counts bookmarks by folder or keyword.
- 🧠 **Per-Chat Memory:** Follow-up questions use the current chat's history. A new chat starts empty.
- 💬 **Streaming Chat UI:** Built with **Gradio** featuring a themed interface, example queries, and adjustable settings.
- ⚙️ **Configurable:** All settings (model, retrieval count, paths) configurable via `.env` file.
- 🔌 **MCP Server:** Expose bookmark tools to any MCP-compatible AI client (Claude Code, Cursor, etc.) via stdio transport.

---

## 🏗️ Architecture

![Architecture Diagram](bookmark-ai-architecture.png)

---

## 📂 Project Structure

```
Bookmark_AI/
├── .env.example              # Environment variable template
├── .gitignore
├── CLAUDE.md                 # Claude Code instructions
├── README.md
├── LICENSE
├── run.py                    # Entry point — Gradio web UI
├── run_mcp.py                # Entry point — MCP server (stdio)
├── requirements.txt          # Direct dependencies only
├── bookmark_app/
│   ├── __init__.py           # Package marker + version
│   ├── __main__.py           # python -m bookmark_app support
│   ├── config.py             # .env loading, settings, path detection, logging
│   ├── bookmarks.py          # Chrome extraction, JSON cache
│   ├── pages.py              # Fetches page text for descriptions
│   ├── descriptions.py       # Async LLM description generation with batching
│   ├── vectorstore.py        # FAISS vector store management
│   ├── agent.py              # LangGraph ReAct agent with system prompt
│   ├── ui.py                 # Gradio UI with streaming + main() orchestrator
│   └── mcp_server.py         # MCP server: tools, resources, prompt
├── tests/
│   └── test_*.py             # Tests; no API key or network needed
```

| File / Folder | Purpose |
|:--------------|:--------|
| `all_bookmarks.json` | JSON cache of enriched bookmarks with descriptions (auto-generated) |
| `vector_store/` | Persistent FAISS vector store with embedded documents |
| `.env` | Your local environment variables (copy from `.env.example`) |

---

## 📋 How It Works

1. **Load Configuration:**
   Reads `.env` file, sets up logging, and validates that the API key and bookmarks file exist.

2. **Extract Bookmarks:**
   Parses Chrome's JSON-formatted bookmark files into a flat list of `{folder, name, url}` entries.

3. **Merge with Cache:**
   Compares freshly extracted bookmarks against the JSON cache (URL-based matching). Keeps existing descriptions, picks up new names and folders, adds new bookmarks, drops removed ones.

4. **Generate Descriptions:**
   For each bookmark without a description, downloads the page (public addresses only) and sends its text to **gpt-4.1** (up to 5 concurrent calls). If the page can't be read, the description uses only the name, URL and folder. Failed calls are retried on the next run, and progress is saved every 10 bookmarks.

5. **Embed and Store:**
   Converts bookmark content into embeddings and stores them using a **FAISS** vector database. Later runs embed only new or changed bookmarks and remove deleted ones.

6. **Setup Retrieval Agent:**
   Creates a ReAct agent with a system prompt that instructs it to always look up bookmarks and format results as clickable markdown links.

7. **Launch Streaming Chat UI:**
   Runs a themed Gradio interface with token-by-token streaming, example queries, and a settings panel for adjusting the number of results retrieved.

---

## 🧩 Dependencies

- `langchain` / `langchain-community` / `langchain-openai`
- `langgraph`
- `openai`
- `faiss-cpu`
- `gradio`
- `httpx`
- `python-dotenv`
- `mcp[cli]` — Model Context Protocol server SDK

Install all dependencies via:

```bash
pip install -r requirements.txt
```

---

## 🖥️ How to Run

You need Python 3.11 or newer, Chrome, and an OpenAI API key.

1. **Clone the repository and create a virtual environment:**

```bash
git clone https://github.com/pouriamrt/Bookmark_AI.git
cd Bookmark_AI
python -m venv .venv
.venv\Scripts\activate   # Windows
# source .venv/bin/activate  # macOS/Linux
pip install -r requirements.txt
```

2. **Set up your environment:**

```bash
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY
```

3. **Run the app:**

```bash
python -m bookmark_app
# or
python run.py
```

4. **The Gradio interface will launch automatically!**
   Open the provided URL in your browser.

The app finds the bookmarks in Chrome's default profile, including ones synced to a signed-in account. For another profile or browser, set `BOOKMARKS_PATH` in your `.env` file.

---

## ⚙️ Configuration

All settings are optional and configurable via `.env`:

| Variable | Default | Description |
|:---------|:--------|:------------|
| `OPENAI_API_KEY` | *(required)* | Your OpenAI API key |
| `BOOKMARKS_PATH` | Auto-detected | Path to Chrome's Bookmarks file |
| `LLM_MODEL` | `gpt-4.1` | LLM model for descriptions and agent |
| `EMBEDDING_MODEL` | `text-embedding-3-large` | Embedding model for vector search |
| `RETRIEVAL_K` | `10` | Number of results per search query |
| `LOG_LEVEL` | `INFO` | Logging level (DEBUG, INFO, WARNING, ERROR) |

---

## 📝 Example Usage

User Input:
> _"What are some useful resources on AI ethics?"_

Bot Response:
>
> 1. [AI and Ethics Blog](https://example.com/ai-ethics) — A curated collection of articles exploring the ethical challenges in AI development and deployment.
> 2. [Responsible AI Toolkit](https://example.com/responsible-ai) — Tools and frameworks for building fair and transparent AI systems.

---

## 🔌 MCP Server

The project includes an **MCP (Model Context Protocol) server** that exposes bookmark operations to any MCP-compatible AI client — Claude Code, Cursor, Windsurf, and more.

### Available Tools

| Tool | Description |
|:-----|:------------|
| `search_bookmarks(query, k)` | Search by meaning and shared words; shows each page once, and nothing if nothing is close |
| `list_bookmarks(folder, keyword, limit)` | List and count bookmarks by folder path or whole-word keyword |
| `get_bookmark_stats()` | Summary statistics — total count, folders, coverage |
| `refresh_bookmarks()` | Re-extract from Chrome and rebuild the vector store |

### Resources & Prompts

- **`bookmarks://folders`** — List of all bookmark folder paths
- **`find_bookmarks(topic)`** — Pre-built prompt template for bookmark search

### Running the MCP Server

```bash
python run_mcp.py
```

### Connecting from Claude Code

Run the app once first (`python run.py`). The first index calls the model for every bookmark, which can take longer than an MCP client waits for a server to start.

Then, from the project folder on macOS or Linux:

```bash
claude mcp add bookmark-ai -- "$PWD/.venv/bin/python" "$PWD/run_mcp.py"
```

This adds the server for the current project only. Add `--scope user` before `bookmark-ai` to use it everywhere.

### Connecting from other clients

Use the virtual environment's Python and full paths. On Windows, Python is at `.venv\\Scripts\\python.exe`:

```json
{
  "mcpServers": {
    "bookmark-ai": {
      "command": "/path/to/Bookmark_AI/.venv/bin/python",
      "args": ["/path/to/Bookmark_AI/run_mcp.py"]
    }
  }
}
```

Once connected, any MCP client can semantically search your bookmarks, browse by folder, view statistics, and refresh the index — all without opening the Gradio UI.

---

## 🎯 Search Quality

Do the generated descriptions help? I compared three versions of the index on a personal collection of about 1,700 bookmarks, using 134 test queries:

| Indexed text | Right bookmark first | In the top 5 | In the top 10 |
|:-------------|:--------------------:|:------------:|:-------------:|
| Name and folder only | 54% | 76% | 78% |
| Plus a description guessed from the name and URL | 60% | 84% | 88% |
| Plus a description written from the page (current) | **70%** | 84% | **91%** |

An LLM wrote each query from a later part of the page than the descriptions are based on, without using the product or author name. This covers one collection and generated queries, so expect different numbers on yours.

Search also moves up bookmarks that contain the query's words. On a second set of 236 queries made the same way, that put the right bookmark first 67% of the time, up from 61%, and in the top 10 93% of the time, up from 90%.

Bookmarks that are too far from the query are left out, so a search for something you never saved usually finds nothing. The cutoff was measured with `text-embedding-3-large`; if you change `EMBEDDING_MODEL`, check `MAX_DISTANCE` in `bookmark_app/vectorstore.py`.

---

## 🧪 Tests

The tests use fakes, so they need no API key and cost nothing:

```bash
pip install pytest
python -m pytest
```

---

## 📢 Notes

- If new bookmarks are added to Chrome, the assistant will automatically detect and describe them on the next run.
- Descriptions and embeddings are stored **locally**. To create them, the app visits each bookmarked page and sends its text, name, URL and folder to **OpenAI**.
- To rewrite descriptions made by an older version, delete `all_bookmarks.json` and run the app again. This calls the model once per bookmark.
- The project uses **gpt-4.1** and **text-embedding-3-large** models via the **OpenAI** API. Make sure you have access.

---

## ⚡ Future Improvements

- Support Firefox, Edge, and other browsers.
- Add bookmark categorization and tagging.

---

## 📜 License

This project is open-source and available for use under the [MIT License](LICENSE).

---

## 🙌 Acknowledgments

Thanks to the open-source community around **LangChain**, **LangGraph**, **OpenAI**, and **Gradio** for making rapid prototyping like this possible.

## 📝 How to Cite

If you use the **AI-Powered Bookmark Assistant** in your research, projects, or publications, please cite:

**Software**
> Mortezaagha, P. (2025). *AI-Powered Bookmark Assistant (v2.0.0)*. GitHub. https://github.com/pouriamrt/Bookmark_AI

### BibTeX
```bibtex
@software{mortezaagha_ai_bookmark_assistant_2025,
  author  = {Mortezaagha, Pouria},
  title   = {AI-Powered Bookmark Assistant},
  version = {2.0.0},
  year    = {2025},
  url     = {https://github.com/pouriamrt/Bookmark_AI},
  license = {MIT},
  note    = {Gradio + LangGraph chatbot for semantic search over Chrome bookmarks with persistent FAISS vector database}
}
```
