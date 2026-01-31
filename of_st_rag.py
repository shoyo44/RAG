"""
Streamlit Web Application for Offline RAG System
A user-friendly interface for document Q&A using Ollama and Qdrant
"""

import streamlit as st
import os
from pathlib import Path
from rag_system import OfflineRAG
import time


# Page configuration
st.set_page_config(
    page_title="Offline RAG System",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .document-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .source-card {
        background-color: #e8f4f8;
        padding: 0.8rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
        border-left: 3px solid #1f77b4;
    }
    .stTextInput > div > div > input {
        font-size: 1.1rem;
    }
    </style>
""", unsafe_allow_html=True)


def initialize_session_state():
    """Initialize session state variables"""
    if 'rag' not in st.session_state:
        st.session_state.rag = None
    if 'chat_history' not in st.session_state:
        st.session_state.chat_history = []
    if 'documents_loaded' not in st.session_state:
        st.session_state.documents_loaded = False
    if 'collection_info' not in st.session_state:
        st.session_state.collection_info = None


def initialize_rag(collection_name, embedding_model, llm_model):
    """Initialize or reinitialize the RAG system"""
    try:
        with st.spinner("Initializing RAG system..."):
            rag = OfflineRAG(
                collection_name=collection_name,
                embedding_model=embedding_model,
                llm_model=llm_model,
                qdrant_path="./qdrant_storage"
            )
            st.session_state.rag = rag
            st.session_state.collection_info = rag.get_collection_info()
            st.success("✅ RAG system initialized successfully!")
            return True
    except Exception as e:
        st.error(f"❌ Error initializing RAG system: {str(e)}")
        return False


def main():
    initialize_session_state()
    
    # Header
    st.markdown('<div class="main-header">🤖 Offline RAG System</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Retrieval-Augmented Generation with Ollama & Qdrant</div>', unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        # Collection settings
        st.subheader("Collection Settings")
        collection_name = st.text_input(
            "Collection Name",
            value="rag_documents",
            help="Name of the Qdrant collection"
        )
        
        # Model settings
        st.subheader("Model Settings")
        embedding_model = st.selectbox(
            "Embedding Model",
            ["nomic-embed-text", "all-minilm", "mxbai-embed-large"],
            help="Model for generating embeddings"
        )
        
        llm_model = st.selectbox(
            "LLM Model",
            ["llama3.2", "llama3.1", "mistral", "phi3", "gemma2"],
            help="Model for text generation"
        )
        
        # Initialize button
        if st.button("🚀 Initialize RAG System", use_container_width=True):
            initialize_rag(collection_name, embedding_model, llm_model)
        
        st.divider()
        
        # Collection info
        if st.session_state.collection_info:
            st.subheader("📊 Collection Info")
            info = st.session_state.collection_info
            st.metric("Collection", info['name'])
            st.metric("Documents", info['points_count'])
            
            if st.button("🗑️ Delete Collection", use_container_width=True):
                if st.session_state.rag:
                    try:
                        st.session_state.rag.delete_collection()
                        st.session_state.rag = None
                        st.session_state.collection_info = None
                        st.session_state.documents_loaded = False
                        st.rerun()
                    except Exception as e:
                        st.error(f"Error: {str(e)}")
        
        st.divider()
        
        # Query settings
        st.subheader("🔍 Query Settings")
        top_k = st.slider(
            "Number of context chunks",
            min_value=1,
            max_value=10,
            value=5,
            help="Number of relevant chunks to retrieve"
        )
        
        include_sources = st.checkbox(
            "Show source documents",
            value=True,
            help="Display source chunks used for generating the answer"
        )
        
        st.divider()
        
        # Info
        st.subheader("ℹ️ About")
        st.info(
            """
            This app uses:
            - **Ollama** for local LLM inference
            - **Qdrant** for vector storage
            - **Streamlit** for the UI
            
            Everything runs offline!
            """
        )
    
    # Main content area
    if st.session_state.rag is None:
        st.warning("⚠️ Please initialize the RAG system from the sidebar first.")
        
        # Quick start guide
        with st.expander("📖 Quick Start Guide", expanded=True):
            st.markdown("""
            ### Getting Started
            
            1. **Configure Settings** (Sidebar):
               - Set your collection name
               - Choose embedding and LLM models
               - Click "Initialize RAG System"
            
            2. **Add Documents**:
               - Use the "Document Management" tab to upload documents
               - Paste text directly or upload .txt files
            
            3. **Query Your Documents**:
               - Ask questions in the "Q&A" tab
               - Or have a conversation in the "Chat" tab
            
            ### Prerequisites
            
            Make sure you have:
            - Ollama installed and running (`ollama serve`)
            - Required models pulled:
              ```bash
              ollama pull nomic-embed-text
              ollama pull llama3.2
              ```
            """)
        
        return
    
    # Tabs
    tab1, tab2, tab3, tab4 = st.tabs(["📄 Document Management", "💬 Q&A", "🗨️ Chat", "🔎 Search"])
    
    # Tab 1: Document Management
    with tab1:
        st.header("Document Management")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.subheader("Add Documents")
            
            # Method selection
            add_method = st.radio(
                "Choose method:",
                ["Paste Text", "Upload Files", "Sample Documents"],
                horizontal=True
            )
            
            if add_method == "Paste Text":
                st.markdown("**Enter your document text:**")
                doc_text = st.text_area(
                    "Document Text",
                    height=200,
                    placeholder="Paste your document text here..."
                )
                
                col_a, col_b = st.columns(2)
                with col_a:
                    doc_title = st.text_input("Title (optional)", "")
                with col_b:
                    doc_category = st.text_input("Category (optional)", "")
                
                chunk_size = st.slider("Chunk Size", 200, 1000, 500, 50)
                
                if st.button("➕ Add Document", use_container_width=True):
                    if doc_text.strip():
                        try:
                            with st.spinner("Adding document..."):
                                metadata = {}
                                if doc_title:
                                    metadata['title'] = doc_title
                                if doc_category:
                                    metadata['category'] = doc_category
                                
                                st.session_state.rag.add_documents(
                                    [{'text': doc_text, 'metadata': metadata}],
                                    chunk_size=chunk_size
                                )
                                st.session_state.collection_info = st.session_state.rag.get_collection_info()
                                st.success("✅ Document added successfully!")
                                st.rerun()
                        except Exception as e:
                            st.error(f"❌ Error: {str(e)}")
                    else:
                        st.warning("⚠️ Please enter some text.")
            
            elif add_method == "Upload Files":
                st.markdown("**Upload text or PDF files:**")
                uploaded_files = st.file_uploader(
                    "Choose files",
                    type=['txt', 'pdf'],
                    accept_multiple_files=True
                )
                
                chunk_size = st.slider("Chunk Size", 200, 1000, 500, 50, key="upload_chunk")
                
                if uploaded_files:
                    if st.button("➕ Add Uploaded Files", use_container_width=True):
                        try:
                            success_count = 0
                            error_count = 0
                            
                            with st.spinner(f"Processing {len(uploaded_files)} files..."):
                                for uploaded_file in uploaded_files:
                                    try:
                                        file_extension = uploaded_file.name.split('.')[-1].lower()
                                        
                                        if file_extension == 'pdf':
                                            # Save PDF temporarily
                                            temp_pdf_path = f"/tmp/{uploaded_file.name}"
                                            with open(temp_pdf_path, "wb") as f:
                                                f.write(uploaded_file.getbuffer())
                                            
                                            # Process PDF
                                            metadata = {
                                                'filename': uploaded_file.name,
                                                'type': 'pdf'
                                            }
                                            st.session_state.rag.add_pdf_file(temp_pdf_path, metadata=metadata)
                                            
                                            # Clean up temp file
                                            os.remove(temp_pdf_path)
                                            st.write(f"✓ Processed PDF: {uploaded_file.name}")
                                            
                                        else:  # txt file
                                            text = uploaded_file.read().decode('utf-8')
                                            metadata = {
                                                'filename': uploaded_file.name,
                                                'size': len(text),
                                                'type': 'text'
                                            }
                                            st.session_state.rag.add_documents(
                                                [{'text': text, 'metadata': metadata}],
                                                chunk_size=chunk_size
                                            )
                                            st.write(f"✓ Processed text file: {uploaded_file.name}")
                                        
                                        success_count += 1
                                        
                                    except Exception as e:
                                        st.error(f"Error processing {uploaded_file.name}: {str(e)}")
                                        error_count += 1
                                
                                st.session_state.collection_info = st.session_state.rag.get_collection_info()
                                
                                if success_count > 0:
                                    st.success(f"✅ Successfully added {success_count} documents!")
                                if error_count > 0:
                                    st.warning(f"⚠️ Failed to process {error_count} files")
                                
                                st.rerun()
                        except Exception as e:
                            st.error(f"❌ Error: {str(e)}")
            
            else:  # Sample Documents
                st.markdown("**Add sample documents for testing:**")
                
                if st.button("➕ Add Sample Documents", use_container_width=True):
                    try:
                        with st.spinner("Adding sample documents..."):
                            sample_docs = [
                                {
                                    'text': """
                                    Python Programming Language
                                    
                                    Python is a high-level, interpreted programming language created by Guido van Rossum
                                    and first released in 1991. It emphasizes code readability with significant whitespace.
                                    Python supports multiple programming paradigms including procedural, object-oriented,
                                    and functional programming.
                                    
                                    Key features of Python include:
                                    - Simple and easy to learn syntax
                                    - Extensive standard library
                                    - Dynamic typing and automatic memory management
                                    - Large ecosystem of third-party packages (PyPI)
                                    - Great for beginners and professionals alike
                                    
                                    Python is widely used in web development (Django, Flask), data science (Pandas, NumPy),
                                    machine learning (TensorFlow, PyTorch), automation, and more.
                                    """,
                                    'metadata': {'topic': 'Programming', 'language': 'Python', 'type': 'Overview'}
                                },
                                {
                                    'text': """
                                    Machine Learning Fundamentals
                                    
                                    Machine Learning (ML) is a subset of artificial intelligence that enables systems
                                    to learn and improve from experience without being explicitly programmed.
                                    
                                    Types of Machine Learning:
                                    
                                    1. Supervised Learning: Learning from labeled data to make predictions.
                                       Examples: Classification, Regression
                                       Algorithms: Linear Regression, Decision Trees, Neural Networks
                                    
                                    2. Unsupervised Learning: Finding patterns in unlabeled data.
                                       Examples: Clustering, Dimensionality Reduction
                                       Algorithms: K-Means, PCA, Autoencoders
                                    
                                    3. Reinforcement Learning: Learning through trial and error with rewards.
                                       Examples: Game playing, Robotics
                                       Algorithms: Q-Learning, Policy Gradient, Actor-Critic
                                    
                                    Popular ML frameworks include scikit-learn, TensorFlow, PyTorch, and Keras.
                                    """,
                                    'metadata': {'topic': 'AI', 'subtopic': 'Machine Learning', 'difficulty': 'Intermediate'}
                                },
                                {
                                    'text': """
                                    RAG (Retrieval-Augmented Generation) Systems
                                    
                                    RAG is a technique that combines information retrieval with text generation to
                                    create more accurate and grounded AI responses.
                                    
                                    How RAG Works:
                                    1. Document Ingestion: Text documents are split into chunks and converted to
                                       embeddings (vector representations)
                                    2. Storage: Embeddings are stored in a vector database like Qdrant, Pinecone, or Weaviate
                                    3. Retrieval: When a query comes in, it's converted to an embedding and similar
                                       documents are retrieved from the database
                                    4. Generation: Retrieved documents are provided as context to an LLM which
                                       generates a response based on this information
                                    
                                    Benefits of RAG:
                                    - Reduces hallucinations by grounding responses in actual data
                                    - Can work with up-to-date or private information
                                    - More efficient than fine-tuning for many use cases
                                    - Transparent - you can see which sources were used
                                    
                                    RAG is ideal for Q&A systems, chatbots, and knowledge bases.
                                    """,
                                    'metadata': {'topic': 'AI', 'subtopic': 'RAG', 'difficulty': 'Advanced'}
                                }
                            ]
                            
                            st.session_state.rag.add_documents(sample_docs, chunk_size=500)
                            st.session_state.collection_info = st.session_state.rag.get_collection_info()
                            st.success("✅ Sample documents added successfully!")
                            st.rerun()
                    except Exception as e:
                        st.error(f"❌ Error: {str(e)}")
        
        with col2:
            st.subheader("Quick Stats")
            if st.session_state.collection_info:
                st.metric(
                    "Total Chunks",
                    st.session_state.collection_info['points_count'],
                    help="Total number of document chunks in the database"
                )
            else:
                st.info("No documents yet")
    
    # Tab 2: Q&A
    with tab2:
        st.header("Question & Answer")
        
        if st.session_state.collection_info and st.session_state.collection_info['points_count'] == 0:
            st.warning("⚠️ No documents in the database. Please add documents first.")
        else:
            question = st.text_input(
                "Ask a question:",
                placeholder="What would you like to know?",
                key="qa_input"
            )
            
            col1, col2, col3 = st.columns([1, 1, 3])
            with col1:
                ask_button = st.button("🔍 Ask", use_container_width=True)
            with col2:
                clear_button = st.button("🗑️ Clear", use_container_width=True)
            
            if ask_button and question:
                try:
                    with st.spinner("Thinking..."):
                        result = st.session_state.rag.query(
                            question,
                            top_k=top_k,
                            include_sources=include_sources
                        )
                        
                        st.subheader("Answer:")
                        st.markdown(f"<div class='document-card'>{result['answer']}</div>", unsafe_allow_html=True)
                        
                        if include_sources and 'sources' in result:
                            st.subheader(f"Sources ({len(result['sources'])} chunks):")
                            for i, source in enumerate(result['sources'], 1):
                                with st.expander(f"Source {i} - Score: {source['score']:.3f}"):
                                    st.markdown(f"**Text:**\n{source['text']}")
                                    if source['metadata']:
                                        st.markdown(f"**Metadata:** {source['metadata']}")
                
                except Exception as e:
                    st.error(f"❌ Error: {str(e)}")
    
    # Tab 3: Chat
    with tab3:
        st.header("Chat Interface")
        
        if st.session_state.collection_info and st.session_state.collection_info['points_count'] == 0:
            st.warning("⚠️ No documents in the database. Please add documents first.")
        else:
            # Display chat history
            chat_container = st.container()
            with chat_container:
                for message in st.session_state.chat_history:
                    with st.chat_message(message["role"]):
                        st.markdown(message["content"])
            
            # Chat input
            if prompt := st.chat_input("Type your message here..."):
                # Add user message
                st.session_state.chat_history.append({"role": "user", "content": prompt})
                
                # Display user message
                with st.chat_message("user"):
                    st.markdown(prompt)
                
                # Generate response
                try:
                    with st.chat_message("assistant"):
                        with st.spinner("Thinking..."):
                            response = st.session_state.rag.chat(
                                st.session_state.chat_history,
                                top_k=top_k
                            )
                            st.markdown(response)
                            
                            # Add assistant message
                            st.session_state.chat_history.append({"role": "assistant", "content": response})
                
                except Exception as e:
                    st.error(f"❌ Error: {str(e)}")
            
            # Clear chat button
            if st.button("🗑️ Clear Chat History"):
                st.session_state.chat_history = []
                st.rerun()
    
    # Tab 4: Search
    with tab4:
        st.header("Document Search")
        
        if st.session_state.collection_info and st.session_state.collection_info['points_count'] == 0:
            st.warning("⚠️ No documents in the database. Please add documents first.")
        else:
            st.markdown("Search for relevant document chunks without generating an answer.")
            
            search_query = st.text_input(
                "Search query:",
                placeholder="Enter search terms...",
                key="search_input"
            )
            
            search_top_k = st.slider("Number of results", 1, 20, 5, key="search_top_k")
            
            if st.button("🔍 Search", use_container_width=True):
                if search_query:
                    try:
                        with st.spinner("Searching..."):
                            results = st.session_state.rag.search(search_query, top_k=search_top_k)
                            
                            st.subheader(f"Found {len(results)} results:")
                            
                            for i, result in enumerate(results, 1):
                                with st.expander(f"Result {i} - Similarity Score: {result['score']:.4f}", expanded=(i <= 3)):
                                    st.markdown(f"**Text:**\n\n{result['text']}")
                                    
                                    if result['metadata']:
                                        st.markdown("**Metadata:**")
                                        for key, value in result['metadata'].items():
                                            st.markdown(f"- **{key}:** {value}")
                    
                    except Exception as e:
                        st.error(f"❌ Error: {str(e)}")
                else:
                    st.warning("⚠️ Please enter a search query.")


if __name__ == "__main__":
    main()