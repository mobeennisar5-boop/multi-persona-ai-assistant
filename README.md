# Multi-Persona AI Assistant

A chat assistant with three personas that can answer from your own documents, search the web and run small
calculations in Python.

**Built with:** Python, Streamlit, Groq API (Llama 3.3 70B), ChromaDB, sentence-transformers, SQLite

## What it does

| Feature | How it works |
| --- | --- |
| **Three personas** | Customer Support, Technical Analyst and Coding Mentor, each with its own system prompt |
| **Answers from your documents** | Upload PDF, TXT or DOCX files. They are split into chunks, embedded on your computer with `all-MiniLM-L6-v2` and kept in ChromaDB. The 4 closest chunks are added to the prompt. |
| **Says when the answer is not there** | If no chunk is close enough, the assistant says so instead of guessing |
| **Web search** | Words like "latest", "today" or "news" start a live search. The answer lists the sources. |
| **Python code executor** | For calculations, the model writes a short Python snippet. The app shows the code, runs it and shows the result. |
| **Chat history** | Saved in SQLite, so it is still there after a restart |

The tool is chosen with fixed word rules, not by the model, so only one tool runs for a message.

## Code executor safety

The executor runs code written by an AI, so it does not trust that code.

1. Before running, it refuses imports other than `math`, `statistics`, `fractions`, `decimal`, `datetime` and
   `random`, and refuses internal names such as `__class__`.
2. The code runs in a separate Python process that has only a short list of safe functions. It cannot open files.
3. That process is killed after 5 seconds.

The first version ran the code inside the app with a short list of allowed functions. A snippet using
`().__class__.__base__.__subclasses__()` got past that list and could run system commands, and an endless loop kept
running after the timeout. The tests now cover both cases.

This is still not a full sandbox. Run the app only on your own computer, not as a public website.

## Run it

You need Python 3.10 or newer and a free [Groq API key](https://console.groq.com/keys).

```
python -m venv venv
venv\Scripts\activate
python -m pip install -r requirements.txt
copy .env.example .env
```

The install is large, because sentence-transformers also installs PyTorch.

Add your key to `.env`, then start the app:

```
streamlit run app.py
```

The first start downloads the embedding model (about 90 MB). After that, documents are embedded on your computer.

Run the tests with `python -m pytest`. They do not need an API key.

## Files

| File | Job |
| --- | --- |
| `app.py` | The chat page and the flow for each message |
| `personas.py` | The three persona prompts |
| `document_processor.py` | Reading files and splitting them into chunks |
| `vector_store.py` | Embeddings and search in ChromaDB |
| `tool_agent.py` | Choosing a tool, web search and the code executor |
| `database.py` | Chat history in SQLite |

## Limits

- The tool rules are simple. A question that says "current" without a word like "document" or "file" goes to web
  search even when the answer is in your files.
- The "close enough" limit for document chunks was set by hand and tested only on clear yes or no questions. A broad
  question such as "summarize this document" may be answered as not found.
- If you upload a shorter new version of a file with the same name, chunks from the old version can stay.
- When documents are uploaded, a question they do not cover gets "not found", not a general answer.
- Your questions and the document chunks found for them are sent to Groq.
