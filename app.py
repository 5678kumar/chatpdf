import streamlit as st
from pypdf import PdfReader
import chromadb
from groq import Groq

st.title("Chat with your PDF")

# STEP 3: READ the PDF
reader = PdfReader("story.pdf")
text = ""
for page in reader.pages:
    text += page.extract_text() or ""
st.write("Pages:", len(reader.pages))
st.write("Characters:", len(text))

# STEP 4: CUT into chunks (100 chars, 20 overlap for the short story)
chunks = []
for i in range(0, len(text), 80):
    chunks.append(text[i:i + 100])
st.write("Chunks:", len(chunks))
for n, c in enumerate(chunks):
    st.write(f"Chunk {n}:", c)

# STEP 5: STORE (ChromaDB turns each chunk into embeddings here)
client = chromadb.Client()
collection = client.get_or_create_collection("notes")
collection.upsert(
    documents=chunks,
    ids=[str(i) for i in range(len(chunks))]
)
st.write("Stored:", collection.count())

# STEP 6: SEARCH (find the closest chunks, no AI yet)
question = st.text_input("Ask a question")

if question:
    results = collection.query(query_texts=[question], n_results=3)
    st.write("All chunks and their distance (smaller = closer):")
    for doc, dist in zip(results["documents"][0], results["distances"][0]):
        st.write("Distance:", round(dist, 3), "|", doc)

    picked = results["documents"][0][:2]
    st.write("We asked for the closest 2, so these 2 were picked:")
    for doc in picked:
        st.write("->", doc)

    # STEP 7: ASK (send only the 2 picked chunks + question to the LLM)
    ai = Groq(api_key=st.secrets["GROQ_API_KEY"])
    notes = "\n\n".join(picked)
    prompt = f"""Answer ONLY using these notes.
If the answer is not in the notes, say "Not in your notes."

Notes:
{notes}

Question: {question}"""

    response = ai.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=[{"role": "user", "content": prompt}]
    )
    st.write("Answer:", response.choices[0].message.content)
