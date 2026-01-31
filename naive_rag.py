import streamlit as st
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
import requests
import PyPDF2
import os
from dotenv import load_dotenv

load_dotenv()

# Configuration
CHUNK_SIZE = 150
OVERLAP = 20
EMBEDDING_SIZE = 768
PDF_FILE = "Space.pdf"

# Get API keys from environment
NOMIC_KEY = os.getenv("nomic_api_key")
OPENROUTER_KEY = os.getenv("openrouter_api_key")

@st.cache_resource
def init_qdrant():
    """Initialize Qdrant client"""
    client = QdrantClient(":memory:")
    try:
        client.create_collection(
            collection_name="docs",
            vectors_config=VectorParams(size=EMBEDDING_SIZE, distance=Distance.COSINE)
        )
    except:
        pass
    return client

def get_embedding(text):
    """Get Nomic embedding"""
    response = requests.post(
        "https://api-atlas.nomic.ai/v1/embedding/text",
        headers={"Authorization": f"Bearer {NOMIC_KEY}", "Content-Type": "application/json"},
        json={"texts": [text], "model": "nomic-embed-text-v1.5", "task_type": "search_document"}
    )
    return response.json()["embeddings"][0]

def extract_pdf_text(pdf_file):
    """Extract text from PDF"""
    reader = PyPDF2.PdfReader(pdf_file)
    return "\n".join([page.extract_text() for page in reader.pages])

def chunk_text(text):
    """Split text into chunks with overlap"""
    words = text.split()
    chunks = []
    for i in range(0, len(words), CHUNK_SIZE - OVERLAP):
        chunks.append(' '.join(words[i:i + CHUNK_SIZE]))
    return chunks

def add_to_qdrant(client, text):
    """Add document to Qdrant"""
    chunks = chunk_text(text)
    points = []
    for i, chunk in enumerate(chunks):
        embedding = get_embedding(chunk)
        points.append(
            PointStruct(
                id=abs(hash(text + str(i))) % (10**10),
                vector=embedding,
                payload={"text": chunk}
            )
        )
    client.upsert(collection_name="docs", points=points)
    return len(chunks)

def search(client, query, top_k=3):
    """Search for relevant chunks"""
    query_vec = get_embedding(query)
    return client.query_points(
        collection_name="docs",
        query=query_vec,
        limit=top_k
    ).points

def generate_answer(context, query):
    """Generate answer using OpenRouter"""
    try:
        # Truncate context if too long
        max_context_words = 100
        context_words = context.split()
        if len(context_words) > max_context_words:
            context = ' '.join(context_words[:max_context_words]) + "..."
        
        response = requests.post(
            "https://openrouter.ai/api/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {OPENROUTER_KEY}",
                "Content-Type": "application/json"
            },
            json={
                "model": "anthropic/claude-3.5-sonnet",
                "messages": [{
                    "role": "user",
                    "content": f"""Context:\n{context}\n\nQ: {query}\n\nRules:
                          - Answer strictly from context
                          - If not found, say "Not found in document"
                           - Do not hallucinate"""
                }],
                "max_tokens": 50
            }
        )
        response_data = response.json()
        
        if "choices" in response_data:
            return response_data["choices"][0]["message"]["content"]
        elif "error" in response_data:
            return f"Error from API: {response_data['error'].get('message', 'Unknown error')}"
        else:
            return f"Unexpected API response: {response_data}"
    except Exception as e:
        return f"Error generating answer: {str(e)}"

# Initialize
st.set_page_config(page_title="RAG System", page_icon="🔍")
st.title("Naive RAG System")
st.subheader("RAG about Space")

# Check API keys
if not NOMIC_KEY or not OPENROUTER_KEY:
    st.error("Missing API keys! Set NOMIC_API_KEY and OPENROUTER_API_KEY in .env file")
    st.stop()

# Sidebar
with st.sidebar:
    st.header("Collection Stats")
    client = init_qdrant()
    try:
        count = client.get_collection("docs").points_count
        st.metric("Total Chunks", count)
    except:
        st.metric("Total Chunks", 0)
    
    st.markdown("---")
    if st.button("Clear All Documents"):
        client.delete_collection("docs")
        client.create_collection(
            "docs",
            vectors_config=VectorParams(size=EMBEDDING_SIZE, distance=Distance.COSINE)
        )
        st.rerun()

# Main tabs
tab1, tab2 = st.tabs(["Load Document", "Search"])

with tab1:
    st.header("Load Space.pdf Document")
    
    if os.path.exists(PDF_FILE):
        st.info(f"Document: **{PDF_FILE}**")
        
        col1, col2 = st.columns([3, 1])
        with col1:
            if st.button("Load & Index Document", type="primary", use_container_width=True):
                with st.spinner("Extracting and processing document..."):
                    try:
                        with open(PDF_FILE, 'rb') as f:
                            text = extract_pdf_text(f)
                            word_count = len(text.split())
                            st.success(f"Extracted {word_count:,} words from PDF")
                        
                        with st.spinner("Indexing document..."):
                            num_chunks = add_to_qdrant(client, text)
                            st.success(f"Successfully indexed {num_chunks} chunks!")
                            
                        with st.expander("Preview document content"):
                            st.text(text[:500] + "..." if len(text) > 500 else text)
                    except Exception as e:
                        st.error(f"❌ Error: {str(e)}")
        
        with col2:
            if st.button("Preview", use_container_width=True):
                try:
                    with open(PDF_FILE, 'rb') as f:
                        text = extract_pdf_text(f)
                        word_count = len(text.split())
                        st.info(f"Document contains {word_count:,} words")
                        with st.expander("Full preview", expanded=True):
                            st.text(text[:1000] + "..." if len(text) > 1000 else text)
                except Exception as e:
                    st.error(f"Error: {str(e)}")
    else:
        st.error(f"File not found: **{PDF_FILE}**")
        st.info("Please ensure Space.pdf is in the same directory as this script.")

with tab2:
    st.header("Search & Ask Questions")
    
    query = st.text_input("Your question:", placeholder="Ask anything about your documents...")
    
    col1, col2 = st.columns(2)
    top_k = col1.slider("Number of chunks to retrieve:", 1, 3, 1)
    use_llm = col2.checkbox("Generate AI answer", value=True)
    
    if st.button("Search", type="primary", use_container_width=True):
        if not query.strip():
            st.error("Please enter a question")
        else:
            with st.spinner("Searching through documents..."):
                try:
                    results = search(client, query, top_k)
                    
                    if results:
                        st.subheader("Retrieved Chunks")
                        for i, r in enumerate(results, 1):
                            with st.expander(f"Chunk {i} — Relevance: {r.score:.3f}"):
                                st.write(r.payload["text"])
                        
                        if use_llm:
                            context = "\n\n".join([r.payload["text"] for r in results])
                            with st.spinner("Generating AI answer..."):
                                answer = generate_answer(context, query)
                                st.subheader("AI Answer")
                                if answer.startswith("Error"):
                                    st.error(answer)
                                else:
                                    st.markdown(answer)
                    else:
                        st.warning("⚠️ No results found. Please add documents first!")
                except Exception as e:
                    st.error(f"Error: {str(e)}")