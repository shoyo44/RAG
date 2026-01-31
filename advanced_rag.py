import streamlit as st
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct, Filter, FieldCondition, MatchValue
import requests
import PyPDF2
import os
from dotenv import load_dotenv
from typing import List, Dict, Tuple, Optional
import logging
import time
import re
from datetime import datetime

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

load_dotenv()

# Configuration
CHUNK_SIZE = 300  # Larger chunks for better context
OVERLAP = 50
EMBEDDING_SIZE = 768
COLLECTION_NAME = "advanced_docs"
RERANK_THRESHOLD = 0.5

# Get API keys from environment
NOMIC_KEY = os.getenv("nomic_api_key")
OPENROUTER_KEY = os.getenv("openrouter_api_key")


class QdrantManager:
    """Manages Qdrant vector database operations with metadata support"""
    
    def __init__(self, collection_name: str, embedding_size: int):
        self.collection_name = collection_name
        self.embedding_size = embedding_size
        self.client = self._init_client()
    
    def _init_client(self) -> QdrantClient:
        """Initialize Qdrant client with collection"""
        client = QdrantClient(":memory:")
        try:
            client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(
                    size=self.embedding_size, 
                    distance=Distance.COSINE
                )
            )
            logger.info(f"Created collection: {self.collection_name}")
        except Exception as e:
            logger.info(f"Collection already exists or error: {e}")
        return client
    
    def get_points_count(self) -> int:
        """Get total number of points in collection"""
        try:
            return self.client.get_collection(self.collection_name).points_count
        except Exception as e:
            logger.error(f"Error getting points count: {e}")
            return 0
    
    def clear_collection(self):
        """Delete and recreate collection"""
        try:
            self.client.delete_collection(self.collection_name)
            self.client.create_collection(
                self.collection_name,
                vectors_config=VectorParams(
                    size=self.embedding_size,
                    distance=Distance.COSINE
                )
            )
            logger.info("Collection cleared successfully")
        except Exception as e:
            logger.error(f"Error clearing collection: {e}")
            raise


class EmbeddingService:
    """Handles text embedding operations with caching"""
    
    def __init__(self, api_key: str):
        self.api_key = api_key
        self.base_url = "https://api-atlas.nomic.ai/v1/embedding/text"
        self._cache = {}
    
    def get_embedding(self, text: str, use_cache: bool = True) -> List[float]:
        """Get embedding vector for text with optional caching"""
        if use_cache and text in self._cache:
            return self._cache[text]
        
        try:
            response = requests.post(
                self.base_url,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json"
                },
                json={
                    "texts": [text],
                    "model": "nomic-embed-text-v1.5",
                    "task_type": "search_document"
                },
                timeout=30
            )
            response.raise_for_status()
            embedding = response.json()["embeddings"][0]
            
            if use_cache:
                self._cache[text] = embedding
            
            return embedding
        except requests.exceptions.RequestException as e:
            logger.error(f"Error getting embedding: {e}")
            raise


class LLMService:
    """Handles LLM generation operations with retry logic"""
    
    def __init__(self, api_key: str):
        self.api_key = api_key
        self.base_url = "https://openrouter.ai/api/v1/chat/completions"
    
    def _make_request(self, messages: List[Dict], max_tokens: int = 150, max_retries: int = 3) -> str:
        """Make API request with retry logic"""
        for attempt in range(max_retries):
            try:
                response = requests.post(
                    self.base_url,
                    headers={
                        "Authorization": f"Bearer {self.api_key}",
                        "Content-Type": "application/json",
                        "HTTP-Referer": "http://localhost:8501",
                        "X-Title": "Advanced RAG System"
                    },
                    json={
                        "model": "anthropic/claude-3.5-sonnet",
                        "messages": messages,
                        "max_tokens": max_tokens
                    },
                    timeout=30
                )
                
                if response.status_code == 429:
                    if attempt < max_retries - 1:
                        wait_time = (2 ** attempt) * 2
                        logger.warning(f"Rate limited. Waiting {wait_time}s before retry {attempt + 1}/{max_retries}")
                        time.sleep(wait_time)
                        continue
                    else:
                        return "⚠️ Rate limit exceeded. Please wait a moment and try again."
                
                response.raise_for_status()
                response_data = response.json()
                
                if "choices" in response_data and len(response_data["choices"]) > 0:
                    return response_data["choices"][0]["message"]["content"]
                elif "error" in response_data:
                    error_msg = response_data["error"].get("message", "Unknown error")
                    return f"Error from API: {error_msg}"
                else:
                    return "Unexpected API response format"
                    
            except requests.exceptions.Timeout:
                if attempt < max_retries - 1:
                    time.sleep(2)
                    continue
                return "Request timed out. Please try again."
            except Exception as e:
                if attempt < max_retries - 1:
                    time.sleep(2)
                    continue
                logger.error(f"Error in request: {e}")
                return f"Error: {str(e)}"
        
        return "Failed after multiple retries."
    
    def generate_answer(self, context: str, query: str, use_cot: bool = False) -> str:
        """Generate answer using LLM with optional chain-of-thought"""
        if use_cot:
            messages = [
                {
                    "role": "user",
                    "content": f"""Context:\n{context}\n\nQuestion: {query}\n\nThink step by step:
1. First, identify the key information in the context
2. Then, reason about how it relates to the question
3. Finally, provide a clear answer

Answer:"""
                }
            ]
            max_tokens = 50
        else:
            messages = [
                {
                    "role": "user",
                    "content": f"Context:\n{context}\n\nQuestion: {query}\n\nProvide a brief answer based on the context:"
                }
            ]
            max_tokens = 50
        
        return self._make_request(messages, max_tokens)
    
    def expand_query(self, query: str) -> List[str]:
        """Expand query into multiple related queries"""
        messages = [
            {
                "role": "user",
                "content": f"""Generate 2 alternative phrasings of this question that mean the same thing:
"{query}"

Provide only the alternative questions, one per line, without numbers or labels."""
            }
        ]
        
        response = self._make_request(messages, max_tokens=100)
        
        if response.startswith("Error") or response.startswith("⚠️"):
            return [query]
        
        # Parse the response
        queries = [q.strip() for q in response.split('\n') if q.strip() and not q.strip().startswith('-')]
        queries = [query] + queries[:2]  # Original + 2 alternatives
        return queries
    
    def rerank_chunks(self, query: str, chunks: List[str]) -> List[Tuple[str, float]]:
        """Rerank chunks based on relevance (simple implementation)"""
        # Simple keyword-based reranking
        query_terms = set(query.lower().split())
        ranked = []
        
        for chunk in chunks:
            chunk_terms = set(chunk.lower().split())
            overlap = len(query_terms & chunk_terms)
            score = overlap / len(query_terms) if query_terms else 0
            ranked.append((chunk, score))
        
        return sorted(ranked, key=lambda x: x[1], reverse=True)


class DocumentProcessor:
    """Handles document processing with enhanced chunking"""
    
    @staticmethod
    def extract_pdf_text(pdf_file) -> str:
        """Extract text from PDF file"""
        try:
            reader = PyPDF2.PdfReader(pdf_file)
            text = "\n".join([page.extract_text() for page in reader.pages])
            return text
        except Exception as e:
            logger.error(f"Error extracting PDF text: {e}")
            raise
    
    @staticmethod
    def clean_text(text: str) -> str:
        """Clean and normalize text"""
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        # Remove special characters but keep punctuation
        text = re.sub(r'[^\w\s.,!?;:()\-]', '', text)
        return text.strip()
    
    @staticmethod
    def chunk_text_semantic(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = OVERLAP) -> List[Dict]:
        """Split text into overlapping chunks with metadata"""
        text = DocumentProcessor.clean_text(text)
        sentences = re.split(r'[.!?]+', text)
        
        chunks = []
        current_chunk = []
        current_length = 0
        
        for i, sentence in enumerate(sentences):
            words = sentence.split()
            if not words:
                continue
            
            sentence_length = len(words)
            
            if current_length + sentence_length > chunk_size and current_chunk:
                # Save current chunk
                chunk_text = ' '.join(current_chunk)
                chunks.append({
                    'text': chunk_text,
                    'start_sentence': i - len(current_chunk),
                    'end_sentence': i,
                    'word_count': current_length
                })
                
                # Start new chunk with overlap
                overlap_sentences = current_chunk[-2:] if len(current_chunk) >= 2 else current_chunk
                current_chunk = overlap_sentences + [sentence]
                current_length = sum(len(s.split()) for s in current_chunk)
            else:
                current_chunk.append(sentence)
                current_length += sentence_length
        
        # Add final chunk
        if current_chunk:
            chunk_text = ' '.join(current_chunk)
            chunks.append({
                'text': chunk_text,
                'start_sentence': len(sentences) - len(current_chunk),
                'end_sentence': len(sentences),
                'word_count': current_length
            })
        
        return chunks


class AdvancedRAGSystem:
    """Advanced RAG system with query expansion, reranking, and hybrid search"""
    
    def __init__(self, qdrant_manager: QdrantManager, embedding_service: EmbeddingService, llm_service: LLMService):
        self.qdrant = qdrant_manager
        self.embedding = embedding_service
        self.llm = llm_service
        self.doc_processor = DocumentProcessor()
    
    def index_document(self, text: str, filename: str) -> int:
        """Index document into vector database with metadata"""
        chunks = self.doc_processor.chunk_text_semantic(text)
        points = []
        
        for i, chunk_data in enumerate(chunks):
            try:
                embedding = self.embedding.get_embedding(chunk_data['text'])
                points.append(
                    PointStruct(
                        id=abs(hash(filename + str(i))) % (10**10),
                        vector=embedding,
                        payload={
                            "text": chunk_data['text'],
                            "filename": filename,
                            "chunk_index": i,
                            "word_count": chunk_data['word_count'],
                            "timestamp": datetime.now().isoformat()
                        }
                    )
                )
            except Exception as e:
                logger.error(f"Error processing chunk {i}: {e}")
                continue
        
        if points:
            self.qdrant.client.upsert(
                collection_name=self.qdrant.collection_name,
                points=points
            )
            logger.info(f"Indexed {len(points)} chunks from {filename}")
        
        return len(points)
    
    def search_simple(self, query: str, top_k: int = 5):
        """Simple vector search"""
        try:
            query_vec = self.embedding.get_embedding(query)
            results = self.qdrant.client.query_points(
                collection_name=self.qdrant.collection_name,
                query=query_vec,
                limit=top_k
            )
            return results.points
        except Exception as e:
            logger.error(f"Error searching: {e}")
            raise
    
    def search_with_expansion(self, query: str, top_k: int = 5):
        """Search with query expansion"""
        expanded_queries = self.llm.expand_query(query)
        logger.info(f"Expanded queries: {expanded_queries}")
        
        all_results = []
        seen_ids = set()
        
        for exp_query in expanded_queries:
            try:
                query_vec = self.embedding.get_embedding(exp_query)
                results = self.qdrant.client.query_points(
                    collection_name=self.qdrant.collection_name,
                    query=query_vec,
                    limit=top_k
                )
                
                for point in results.points:
                    if point.id not in seen_ids:
                        all_results.append(point)
                        seen_ids.add(point.id)
                        
            except Exception as e:
                logger.error(f"Error in expanded search: {e}")
                continue
        
        # Sort by score and return top_k
        all_results.sort(key=lambda x: x.score, reverse=True)
        return all_results[:top_k]
    
    def search_with_reranking(self, query: str, top_k: int = 5, initial_k: int = 10):
        """Search with retrieval and reranking"""
        # Get more results initially
        initial_results = self.search_simple(query, initial_k)
        
        if not initial_results:
            return []
        
        # Extract chunks
        chunks_with_metadata = [(r.payload["text"], r) for r in initial_results]
        
        # Rerank
        reranked = self.llm.rerank_chunks(query, [c[0] for c in chunks_with_metadata])
        
        # Combine scores (average of vector similarity and rerank score)
        final_results = []
        for (chunk_text, rerank_score), (_, result) in zip(reranked, chunks_with_metadata):
            # Normalize vector score to 0-1 range (assuming cosine similarity)
            combined_score = (result.score + rerank_score) / 2
            result.score = combined_score
            final_results.append(result)
        
        # Sort and return top_k
        final_results.sort(key=lambda x: x.score, reverse=True)
        return final_results[:top_k]


# Initialize services
@st.cache_resource
def init_services():
    """Initialize all services"""
    if not NOMIC_KEY or not OPENROUTER_KEY:
        return None, None, None
    
    qdrant_manager = QdrantManager(COLLECTION_NAME, EMBEDDING_SIZE)
    embedding_service = EmbeddingService(NOMIC_KEY)
    llm_service = LLMService(OPENROUTER_KEY)
    rag_system = AdvancedRAGSystem(qdrant_manager, embedding_service, llm_service)
    
    return qdrant_manager, rag_system, llm_service


# Streamlit UI
st.set_page_config(page_title="Advanced RAG System", page_icon="🚀", layout="wide")
st.title("🚀 Advanced RAG System")
st.caption("Enhanced retrieval with query expansion, reranking, and chain-of-thought reasoning")

# Check API keys
if not NOMIC_KEY or not OPENROUTER_KEY:
    st.error("⚠️ Missing API keys! Set `nomic_api_key` and `openrouter_api_key` in .env file")
    st.stop()

# Initialize services
qdrant_manager, rag_system, llm_service = init_services()

if not all([qdrant_manager, rag_system, llm_service]):
    st.error("Failed to initialize services")
    st.stop()

# Sidebar
with st.sidebar:
    st.header("📊 Collection Stats")
    count = qdrant_manager.get_points_count()
    st.metric("Total Chunks", count)
    
    st.markdown("---")
    st.header("⚙️ Advanced Settings")
    
    search_method = st.selectbox(
        "Search Method",
        ["Simple", "Query Expansion", "With Reranking"],
        help="Choose retrieval strategy"
    )
    
    use_cot = st.checkbox(
        "Chain-of-Thought",
        value=False,
        help="Enable step-by-step reasoning"
    )
    
    st.markdown("---")
    if st.button("🗑️ Clear All Documents", use_container_width=True):
        try:
            qdrant_manager.clear_collection()
            st.success("Collection cleared!")
            st.rerun()
        except Exception as e:
            st.error(f"Error clearing collection: {e}")

# Main tabs
tab1, tab2 = st.tabs(["📄 Load Document", "🔍 Search & Ask"])

with tab1:
    st.header("Load Documents")
    
    uploaded_files = st.file_uploader(
        "Upload PDF documents",
        type=['pdf'],
        accept_multiple_files=True,
        help="Upload one or more PDF files to index"
    )
    
    if uploaded_files:
        if st.button("📥 Index All Documents", type="primary", use_container_width=True):
            total_chunks = 0
            progress_bar = st.progress(0)
            
            for idx, uploaded_file in enumerate(uploaded_files):
                with st.spinner(f"Processing {uploaded_file.name}..."):
                    try:
                        text = DocumentProcessor.extract_pdf_text(uploaded_file)
                        word_count = len(text.split())
                        st.info(f"📄 {uploaded_file.name}: {word_count:,} words")
                        
                        num_chunks = rag_system.index_document(text, uploaded_file.name)
                        total_chunks += num_chunks
                        st.success(f"✅ Indexed {num_chunks} chunks from {uploaded_file.name}")
                        
                    except Exception as e:
                        st.error(f"❌ Error processing {uploaded_file.name}: {e}")
                
                progress_bar.progress((idx + 1) / len(uploaded_files))
            
            st.success(f"🎉 Total: {total_chunks} chunks indexed from {len(uploaded_files)} documents!")

with tab2:
    st.header("Search & Ask Questions")
    
    query = st.text_input(
        "Your question:",
        placeholder="Ask anything about your documents...",
        help="Enter your question here"
    )
    
    col1, col2, col3 = st.columns(3)
    top_k = col1.slider("Chunks to retrieve:", 1, 10, 5)
    use_llm = col2.checkbox("Generate AI answer", value=True)
    show_metadata = col3.checkbox("Show metadata", value=False)
    
    if st.button("🔍 Search", type="primary", use_container_width=True):
        if not query.strip():
            st.error("Please enter a question")
        else:
            with st.spinner(f"Searching using {search_method} method..."):
                try:
                    # Choose search method
                    if search_method == "Query Expansion":
                        results = rag_system.search_with_expansion(query, top_k)
                    elif search_method == "With Reranking":
                        results = rag_system.search_with_reranking(query, top_k)
                    else:
                        results = rag_system.search_simple(query, top_k)
                    
                    if results:
                        st.subheader(f"📑 Retrieved {len(results)} Chunks")
                        
                        for i, r in enumerate(results, 1):
                            with st.expander(f"Chunk {i} — Score: {r.score:.3f} — {r.payload.get('filename', 'Unknown')}"):
                                st.write(r.payload["text"])
                                
                                if show_metadata:
                                    st.caption(f"Metadata: Chunk {r.payload.get('chunk_index', 'N/A')} | "
                                             f"Words: {r.payload.get('word_count', 'N/A')} | "
                                             f"Indexed: {r.payload.get('timestamp', 'N/A')}")
                        
                        if use_llm:
                            context = "\n\n".join([r.payload["text"] for r in results])
                            
                            with st.spinner("Generating AI answer..." + (" (using chain-of-thought)" if use_cot else "")):
                                answer = llm_service.generate_answer(context, query, use_cot)
                                
                                st.subheader("🤖 AI Answer")
                                if answer.startswith("Error") or answer.startswith("⚠️"):
                                    st.error(answer)
                                else:
                                    st.markdown(answer)
                                    
                                    # Show sources
                                    with st.expander("📚 Sources"):
                                        sources = list(set([r.payload.get('filename', 'Unknown') for r in results]))
                                        st.write("Answer based on:", ", ".join(sources))
                    else:
                        st.warning("⚠️ No results found. Please add documents first!")
                        
                except Exception as e:
                    st.error(f"❌ Error: {str(e)}")
                    logger.exception("Error during search")

# Footer
st.markdown("---")
st.caption("💡 Tips: Use Query Expansion for broader results, Reranking for more precise answers, and Chain-of-Thought for complex questions")