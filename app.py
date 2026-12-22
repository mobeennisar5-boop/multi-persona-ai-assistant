import time
import streamlit as st
from dotenv import load_dotenv
import os
from groq import Groq

from personas import PERSONAS
from database import init_db, save_message, load_all_messages
import document_processor
import vector_store
import tool_agent

# --- Setup ---
load_dotenv()
API_KEY = os.getenv("GROQ_API_KEY")

st.set_page_config(page_title="Multi-Persona AI Assistant", layout="centered")

# FR: Block usage if API key is missing or invalid at startup
if not API_KEY:
    st.error(
        "Groq API key is missing. Please open the .env file in your project "
        "folder and add a line like:\n\nGROQ_API_KEY=your_key_here"
    )
    st.stop()

client = Groq(api_key=API_KEY)

init_db()

# --- Sidebar: persona selector (FR-1.1) ---
st.sidebar.title("Choose a Persona")
selected_persona = st.sidebar.selectbox(
    "Active persona",
    list(PERSONAS.keys())
)

# --- Sidebar: document upload (FR-2.1) ---
st.sidebar.divider()
st.sidebar.title("Upload Documents")

if "processed_files" not in st.session_state:
    st.session_state.processed_files = set()

uploaded_files = st.sidebar.file_uploader(
    "Add PDF, TXT, or DOCX files",
    type=["pdf", "txt", "docx"],
    accept_multiple_files=True
)

if uploaded_files:
    for uploaded_file in uploaded_files:
        # Only process a file once per session (avoid re-embedding on every rerun)
        if uploaded_file.name in st.session_state.processed_files:
            continue

        file_bytes = uploaded_file.read()

        with st.sidebar.status(f"Processing {uploaded_file.name}...", expanded=False):
            try:
                chunks = document_processor.process_file(uploaded_file.name, file_bytes)
                vector_store.add_chunks(chunks)
                st.session_state.processed_files.add(uploaded_file.name)
                st.sidebar.success(f"Added '{uploaded_file.name}' ({len(chunks)} chunks)")
            except ValueError as e:
                # FR-2.1 / Section 8: reject this specific file with a clear message,
                # other already-uploaded documents remain usable.
                st.sidebar.error(str(e))
            except Exception as e:
                st.sidebar.error(f"Unexpected error reading '{uploaded_file.name}': {e}")

# Show how many chunks are currently stored, and which files
try:
    doc_count = vector_store.get_document_count()
except Exception:
    # Section 8: ChromaDB collection missing/corrupted -> don't crash the app
    doc_count = 0
    st.sidebar.warning("Could not load the document database. Starting fresh.")

if doc_count > 0:
    st.sidebar.caption(f"📄 {doc_count} chunk(s) stored in the knowledge base.")
    if st.session_state.processed_files:
        st.sidebar.caption("Uploaded this session: " + ", ".join(sorted(st.session_state.processed_files)))
else:
    st.sidebar.caption("No documents uploaded yet — chat works normally without them.")

st.title("Multi-Persona AI Assistant")
st.caption(f"Currently talking to: **{selected_persona}**")

# --- Load chat history from database on first run (FR-1.3) ---
if "messages" not in st.session_state:
    st.session_state.messages = load_all_messages()  # list of (persona, role, content)

# --- Display chat history (FR-1.2) ---
for persona, role, content in st.session_state.messages:
    with st.chat_message(role):
        st.markdown(f"*({persona})*\n\n{content}")

# --- Function to call Groq with retry logic (Section 8) ---
def call_groq_with_retry(messages):
    delays = [2, 4]  # seconds, per Section 8: retry twice with backoff
    last_error = None

    for attempt in range(3):  # 1 initial try + 2 retries
        try:
            response = client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=messages
            )
            return response.choices[0].message.content
        except Exception as e:
            last_error = e
            if attempt < 2:
                time.sleep(delays[attempt])

    # If we reach here, all 3 attempts failed
    raise last_error


# --- Chat input box ---
user_input = st.chat_input("Type your message...")

# FR: Ignore empty message silently
if user_input and user_input.strip() != "":

    # Show and save the user's message
    with st.chat_message("user"):
        st.markdown(f"*({selected_persona})*\n\n{user_input}")
    save_message(selected_persona, "user", user_input)
    st.session_state.messages.append((selected_persona, "user", user_input))

    # === NEW (Phase 3): decide which tool to use, BEFORE anything else (FR-3.1) ===
    tool_choice = tool_agent.pick_tool(user_input)

    with st.chat_message("assistant"):

        # === NEW (Phase 3): Web Search branch (FR-3.2) ===
        if tool_choice == "web_search":
            with st.spinner("Searching the web..."):
                search_result = tool_agent.run_web_search(user_input)

            if search_result["success"]:
                sources_text = "\n\n".join(
                    f"Title: {r['title']}\nSummary: {r['body']}"
                    for r in search_result["results"]
                )
                summary_prompt = (
                    PERSONAS[selected_persona]
                    + "\n\nUse the following live web search results to answer the "
                      "user's question. Summarize them clearly in your own words.\n\n"
                    + sources_text
                )
                groq_messages = [
                    {"role": "system", "content": summary_prompt},
                    {"role": "user", "content": user_input}
                ]
                with st.spinner("Thinking..."):
                    try:
                        reply_body = call_groq_with_retry(groq_messages)
                    except Exception as e:
                        reply_body = f"Something went wrong talking to Groq: {e}"

                # FR-3.2: show the source titles used
                source_titles = "\n".join(f"- {r['title']}" for r in search_result["results"])
                reply = f"{reply_body}\n\n**Sources (live web search):**\n{source_titles}"

            else:
                # Section 8: search failed/rate-limited -> fall back to a normal
                # answer, clearly noting it has no live data
                st.warning(search_result["error"])
                fallback_prompt = (
                    PERSONAS[selected_persona]
                    + "\n\nNote: live web search was unavailable, so answer using "
                      "your own general knowledge only. Do not claim this is live "
                      "or current data."
                )
                groq_messages = [
                    {"role": "system", "content": fallback_prompt},
                    {"role": "user", "content": user_input}
                ]
                with st.spinner("Thinking..."):
                    try:
                        reply = call_groq_with_retry(groq_messages)
                        reply += ("\n\n*(Note: this answer does not include live "
                                  "data, since web search failed.)*")
                    except Exception as e:
                        reply = f"Something went wrong talking to Groq: {e}"

            st.markdown(f"*({selected_persona})*\n\n{reply}")
            save_message(selected_persona, "assistant", reply)
            st.session_state.messages.append((selected_persona, "assistant", reply))

        # === NEW (Phase 3): Code Executor branch (FR-3.3) ===
        elif tool_choice == "code_executor":
            code_gen_prompt = (
                "You are a Python code generator. Write a short Python snippet "
                "that computes the answer to the user's question and prints the "
                "result using print(). You may import only math, statistics, fractions, "
                "decimal, datetime or random. Only output raw Python code. No explanation, "
                "no markdown code fences, no comments."
            )
            code_messages = [
                {"role": "system", "content": code_gen_prompt},
                {"role": "user", "content": user_input}
            ]

            generated_code = None
            with st.spinner("Writing code..."):
                try:
                    generated_code = call_groq_with_retry(code_messages)
                    # Strip markdown fences in case the model adds them anyway
                    generated_code = generated_code.replace("```python", "").replace("```", "").strip()
                except Exception as e:
                    reply = f"Something went wrong talking to Groq: {e}"

            if generated_code:
                # FR-3.3: the generated code must be shown, never hidden
                st.markdown(f"*({selected_persona})*\n\n**Generated code:**")
                st.code(generated_code, language="python")

                with st.spinner("Running code..."):
                    exec_result = tool_agent.run_code_executor(generated_code)

                if exec_result["success"]:
                    result_text = f"**Result:**\n```\n{exec_result['output']}\n```"
                else:
                    result_text = f"⚠️ {exec_result['error']}"

                st.markdown(result_text)

                full_reply = (
                    f"**Generated code:**\n```python\n{generated_code}\n```\n\n{result_text}"
                )
                save_message(selected_persona, "assistant", full_reply)
                st.session_state.messages.append((selected_persona, "assistant", full_reply))
            else:
                st.error(reply)
                save_message(selected_persona, "assistant", reply)
                st.session_state.messages.append((selected_persona, "assistant", reply))

        # --- Phase 1/2 logic, UNCHANGED (only runs when no tool is needed) ---
        else:
            # --- Phase 2: RAG retrieval (FR-2.5) ---
            rag_context = None
            rag_not_found = False

            try:
                current_doc_count = vector_store.get_document_count()
            except Exception:
                current_doc_count = 0

            if current_doc_count > 0:
                result = vector_store.query_chunks(user_input)
                if result["found"]:
                    rag_context = "\n\n".join(
                        f"[Source: {c['source']}]\n{c['text']}" for c in result["chunks"]
                    )
                else:
                    rag_not_found = True

            if rag_not_found:
                # FR-2.5: explicitly say it could not find the answer in the documents.
                # Do not fall back to general knowledge.
                reply = (
                    "I could not find an answer to that in your uploaded documents. "
                    "Try rephrasing the question, or ask something covered by the "
                    "documents you've uploaded."
                )
                st.markdown(f"*({selected_persona})*\n\n{reply}")
                save_message(selected_persona, "assistant", reply)
                st.session_state.messages.append((selected_persona, "assistant", reply))
            else:
                # Build the system prompt: persona prompt, plus document context if we have it
                system_prompt = PERSONAS[selected_persona]
                if rag_context:
                    system_prompt = (
                        system_prompt
                        + "\n\nUse the following context from the user's uploaded documents "
                          "to answer their question. Only use this context - if it does not "
                          "contain the answer, say so instead of guessing.\n\n"
                        + rag_context
                    )

                groq_messages = [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_input}
                ]

                with st.spinner("Thinking..."):
                    try:
                        reply = call_groq_with_retry(groq_messages)
                        st.markdown(f"*({selected_persona})*\n\n{reply}")
                        save_message(selected_persona, "assistant", reply)
                        st.session_state.messages.append((selected_persona, "assistant", reply))
                    except Exception as e:
                        # FR: All errors caught and shown in plain language, never crash
                        error_message = (
                            "Groq API rate limit reached — try again in a moment."
                            if "rate" in str(e).lower()
                            else f"Something went wrong talking to Groq: {e}"
                        )
                        st.error(error_message)
