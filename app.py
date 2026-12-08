import streamlit as st
from pypdf import PdfReader
import chromadb
from groq import Groq

st.set_page_config(page_title="Chat with your PDF", page_icon="📄")
st.title("📄 Chat with your PDF")
st.caption("Upload a PDF and ask questions about it.")

# STEP 3: UPLOAD and READ the PDF
with st.sidebar:
    st.header("Your document")
    uploaded_file = st.file_uploader("Upload your PDF", type="pdf")

if uploaded_file is None:
    st.info("👈 Upload a PDF from the sidebar to begin.")
    st.stop()

reader = PdfReader(uploaded_file)
text = ""
for page in reader.pages:
    text += page.extract_text() or ""

if not text.strip():
    st.error("No text found in the PDF.")
    st.stop()

# STEP 4: CUT into chunks (100 chars, 20 overlap for the short story)
chunks = []
for i in range(0, len(text), 80):
    chunks.append(text[i:i + 100])


# STEP 5: STORE (ChromaDB turns each chunk into embeddings here)
@st.cache_resource(max_entries=1, show_spinner="Reading your PDF...")
def build_collection(chunks):
    client = chromadb.Client()
    try:
        client.delete_collection("notes")  # remove old chunks
    except Exception:
        pass  # it didn't exist yet
    collection = client.create_collection("notes")
    collection.add(
        documents=chunks,
        ids=[str(i) for i in range(len(chunks))]
    )
    return collection


collection = build_collection(chunks)

with st.sidebar:
    st.success("PDF ready!")
    col1, col2, col3 = st.columns(3)
    col1.metric("Pages", len(reader.pages))
    col2.metric("Characters", len(text))
    col3.metric("Chunks", collection.count())
    with st.expander("View chunks"):
        for n, c in enumerate(chunks):
            st.write(f"Chunk {n}:", c)

# STEP 6: SEARCH (find the closest chunks, no AI yet)
question = st.chat_input("Ask a question")

if question:
    with st.chat_message("user"):
        st.write(question)

    results = collection.query(
        query_texts=[question],
        n_results=min(3, len(chunks))
    )
    picked = results["documents"][0][:2]

    # STEP 7: ASK (send only the picked chunks + question to the LLM)
    ai = Groq(api_key=st.secrets["GROQ_API_KEY"])
    notes = "\n\n".join(picked)
    prompt = f"""Answer ONLY using these notes.
If the answer is not in the notes, say "Not in your notes."

Notes:
{notes}

Question: {question}"""

    with st.chat_message("assistant"):
        try:
            with st.spinner("Thinking..."):
                response = ai.chat.completions.create(
                    model="openai/gpt-oss-20b",
                    messages=[{"role": "user", "content": prompt}]
                )
            st.write(response.choices[0].message.content)
        except Exception as e:
            st.error(f"Groq request failed: {e}")

        with st.expander("Sources used"):
            for n, (doc, dist) in enumerate(
                zip(results["documents"][0], results["distances"][0])
            ):
                used = "✅ Used" if n < 2 else "Not used"
                st.write(f"{used} | Distance: {round(dist, 3)} | {doc}")