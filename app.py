import uuid

import streamlit as st
from pypdf import PdfReader
import chromadb
from groq import Groq

st.set_page_config(page_title="Chat with your PDF", page_icon="📄", layout="centered")

# STYLE (works in both light and dark themes)
st.markdown("""
<style>
.hero {
    padding: 1.6rem 1.8rem;
    border-radius: 14px;
    background: #1f3a5f;
    border-left: 8px solid #ffd166;
    margin-bottom: 1.2rem;
}
.hero h1 { color: #ffffff; margin: 0; padding: 0; font-size: 2rem; }
.hero p { color: #dbe7f5; margin: 0.4rem 0 0; }
[data-testid="stChatMessage"] {
    border: 1px solid rgba(128, 128, 128, 0.25);
    border-radius: 12px;
    padding: 0.8rem 1rem;
}
</style>
<div class="hero">
    <h1>📄 Chat with your PDF</h1>
    <p>Upload a document, ask a question, and check where the answer came from.</p>
</div>
""", unsafe_allow_html=True)

if "messages" not in st.session_state:
    st.session_state.messages = []
if "name" not in st.session_state:
    st.session_state.name = f"notes-{uuid.uuid4().hex}"

# STEP 3: UPLOAD and READ the PDF
with st.sidebar:
    st.header("Your document")
    uploaded_file = st.file_uploader("Upload your PDF", type="pdf")

if uploaded_file is None:
    st.info("Upload a PDF in the sidebar to begin. On a phone, tap the arrow at the top left.")
    st.stop()

reader = PdfReader(uploaded_file)
text = ""
for page in reader.pages:
    text += page.extract_text() or ""

if not text.strip():
    st.error("No text found in this PDF. Try one with selectable text, not a scan.")
    st.stop()

# STEP 4: CUT into chunks (100 chars, 20 overlap for the short story)
chunks = []
for i in range(0, len(text), 80):
    chunks.append(text[i:i + 100])

# STEP 5: STORE (a separate collection for each visitor)
if st.session_state.get("file_id") != uploaded_file.file_id:
    with st.spinner("Reading your PDF..."):
        client = chromadb.Client()
        try:
            client.delete_collection(st.session_state.name)
        except Exception:
            pass  # it didn't exist yet
        collection = client.create_collection(st.session_state.name)
        collection.add(documents=chunks, ids=[str(i) for i in range(len(chunks))])
        st.session_state.collection = collection
        st.session_state.file_id = uploaded_file.file_id
        st.session_state.messages = []  # new PDF, new chat

collection = st.session_state.collection

with st.sidebar:
    st.success(f"Ready: {uploaded_file.name}")
    col1, col2 = st.columns(2)
    col1.metric("Pages", len(reader.pages))
    col2.metric("Chunks", collection.count())
    if st.button("Clear chat", use_container_width=True):
        st.session_state.messages = []
    with st.expander("View chunks"):
        for n, c in enumerate(chunks):
            st.caption(f"Chunk {n}")
            st.text(c)


def show_sources(sources):
    with st.expander("Sources used"):
        for doc, dist in sources:
            st.caption(f"Distance {dist} (smaller is closer)")
            st.text(doc)


# Show earlier messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])
        if message.get("sources"):
            show_sources(message["sources"])

question = st.chat_input("Ask a question about your PDF")

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.write(question)

    # STEP 6: SEARCH (closest 2 chunks)
    results = collection.query(query_texts=[question], n_results=min(2, len(chunks)))
    picked = results["documents"][0]
    sources = [(d, round(x, 3)) for d, x in zip(picked, results["distances"][0])]

    # STEP 7: ASK (send only the picked chunks + question to the LLM)
    notes = "\n\n".join(picked)
    prompt = f"""Answer ONLY using these notes.
If the answer is not in the notes, say "Not in your notes."

Notes:
{notes}

Question: {question}"""

    with st.chat_message("assistant"):
        try:
            ai = Groq(api_key=st.secrets["GROQ_API_KEY"])
            with st.spinner("Thinking..."):
                response = ai.chat.completions.create(
                    model="openai/gpt-oss-20b",
                    messages=[{"role": "user", "content": prompt}],
                )
            answer = response.choices[0].message.content
            st.write(answer)
            show_sources(sources)
            st.session_state.messages.append(
                {"role": "assistant", "content": answer, "sources": sources}
            )
        except Exception as e:
            st.error(f"Could not get an answer: {e}")