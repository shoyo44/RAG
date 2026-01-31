"""
Offline RAG System with Ollama and Qdrant
A complete retrieval-augmented generation system that runs entirely offline
"""

import os
from typing import List, Dict, Any
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
import ollama
from pathlib import Path
import hashlib
try:
    import PyPDF2
    PDF_SUPPORT = True
except ImportError:
    PDF_SUPPORT = False
    print("Warning: PyPDF2 not installed. PDF support disabled. Install with: pip install PyPDF2")


class OfflineRAG:
    def __init__(
        self,
        collection_name: str = "documents",
        qdrant_path: str = "./qdrant_storage",
        embedding_model: str = "nomic-embed-text",
        llm_model: str = "llama3.2",
        vector_size: int = 768
    ):
        """
        Initialize the offline RAG system
        
        Args:
            collection_name: Name of the Qdrant collection
            qdrant_path: Path to store Qdrant data locally
            embedding_model: Ollama model for embeddings (nomic-embed-text recommended)
            llm_model: Ollama model for text generation
            vector_size: Dimension of embedding vectors (768 for nomic-embed-text)
        """
        self.collection_name = collection_name
        self.embedding_model = embedding_model
        self.llm_model = llm_model
        self.vector_size = vector_size
        
        # Initialize Qdrant client with local storage
        self.qdrant_client = QdrantClient(path=qdrant_path)
        
        # Create collection if it doesn't exist
        self._create_collection()
        
    def _create_collection(self):
        """Create Qdrant collection if it doesn't exist"""
        collections = self.qdrant_client.get_collections().collections
        collection_names = [col.name for col in collections]
        
        if self.collection_name not in collection_names:
            self.qdrant_client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(
                    size=self.vector_size,
                    distance=Distance.COSINE
                )
            )
            print(f"Created collection: {self.collection_name}")
        else:
            print(f"Collection '{self.collection_name}' already exists")
    
    def _get_embedding(self, text: str) -> List[float]:
        """
        Generate embedding for text using Ollama
        
        Args:
            text: Text to embed
            
        Returns:
            Embedding vector
        """
        response = ollama.embeddings(
            model=self.embedding_model,
            prompt=text
        )
        return response['embedding']
    
    def _chunk_text(self, text: str, chunk_size: int = 500, overlap: int = 50) -> List[str]:
        """
        Split text into overlapping chunks
        
        Args:
            text: Text to chunk
            chunk_size: Size of each chunk in characters
            overlap: Overlap between chunks
            
        Returns:
            List of text chunks
        """
        chunks = []
        start = 0
        text_length = len(text)
        
        while start < text_length:
            end = start + chunk_size
            chunk = text[start:end]
            chunks.append(chunk)
            start += chunk_size - overlap
            
        return chunks
    
    def add_documents(self, documents: List[Dict[str, Any]], chunk_size: int = 500):
        """
        Add documents to the vector database
        
        Args:
            documents: List of documents, each with 'text' and optional 'metadata'
            chunk_size: Size of text chunks
        """
        points = []
        point_id = 0
        
        for doc_idx, doc in enumerate(documents):
            text = doc.get('text', '')
            metadata = doc.get('metadata', {})
            
            # Chunk the document
            chunks = self._chunk_text(text, chunk_size=chunk_size)
            
            for chunk_idx, chunk in enumerate(chunks):
                # Generate embedding
                embedding = self._get_embedding(chunk)
                
                # Create payload with metadata
                payload = {
                    'text': chunk,
                    'doc_id': doc_idx,
                    'chunk_id': chunk_idx,
                    **metadata
                }
                
                # Create point
                point = PointStruct(
                    id=point_id,
                    vector=embedding,
                    payload=payload
                )
                points.append(point)
                point_id += 1
                
                print(f"Processed document {doc_idx + 1}, chunk {chunk_idx + 1}")
        
        # Upload to Qdrant
        self.qdrant_client.upsert(
            collection_name=self.collection_name,
            points=points
        )
        print(f"Added {len(points)} chunks to the database")
    
    def add_document_from_file(self, file_path: str, metadata: Dict = None):
        """
        Add a document from a text file
        
        Args:
            file_path: Path to the text file
            metadata: Optional metadata for the document
        """
        with open(file_path, 'r', encoding='utf-8') as f:
            text = f.read()
        
        if metadata is None:
            metadata = {'source': file_path}
        
        self.add_documents([{'text': text, 'metadata': metadata}])
    
    def add_pdf_file(self, pdf_path: str, metadata: Dict = None):
        """
        Add a document from a PDF file
        
        Args:
            pdf_path: Path to the PDF file
            metadata: Optional metadata for the document
        """
        if not PDF_SUPPORT:
            raise ImportError("PyPDF2 is not installed. Install it with: pip install PyPDF2")
        
        try:
            text = self._extract_text_from_pdf(pdf_path)
            
            if metadata is None:
                metadata = {'source': pdf_path, 'type': 'pdf'}
            else:
                metadata['type'] = 'pdf'
            
            self.add_documents([{'text': text, 'metadata': metadata}])
            
        except Exception as e:
            raise Exception(f"Error processing PDF {pdf_path}: {str(e)}")
    
    def _extract_text_from_pdf(self, pdf_path: str) -> str:
        """
        Extract text from a PDF file
        
        Args:
            pdf_path: Path to the PDF file
            
        Returns:
            Extracted text from the PDF
        """
        text = ""
        
        with open(pdf_path, 'rb') as file:
            pdf_reader = PyPDF2.PdfReader(file)
            num_pages = len(pdf_reader.pages)
            
            for page_num in range(num_pages):
                page = pdf_reader.pages[page_num]
                page_text = page.extract_text()
                
                # Add page number as a separator
                text += f"\n\n--- Page {page_num + 1} ---\n\n"
                text += page_text
        
        return text
    
    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Search for relevant documents
        
        Args:
            query: Search query
            top_k: Number of top results to return
            
        Returns:
            List of relevant documents with scores
        """
        # Generate query embedding
        query_embedding = self._get_embedding(query)
        
        # Search in Qdrant
        search_results = self.qdrant_client.search(
            collection_name=self.collection_name,
            query_vector=query_embedding,
            limit=top_k
        )
        
        # Format results
        results = []
        for result in search_results:
            results.append({
                'text': result.payload.get('text', ''),
                'score': result.score,
                'metadata': {k: v for k, v in result.payload.items() if k != 'text'}
            })
        
        return results
    
    def query(self, question: str, top_k: int = 5, include_sources: bool = True) -> Dict[str, Any]:
        """
        Query the RAG system with a question
        
        Args:
            question: Question to ask
            top_k: Number of context chunks to retrieve
            include_sources: Whether to include source documents in response
            
        Returns:
            Dictionary with answer and optional sources
        """
        # Retrieve relevant context
        context_docs = self.search(question, top_k=top_k)
        
        # Build context string
        context = "\n\n".join([doc['text'] for doc in context_docs])
        
        # Create prompt
        prompt = f"""Based on the following context, answer the question. If the answer cannot be found in the context, say so.

Context:
{context}

Question: {question}

Answer:"""
        
        # Generate answer using Ollama
        response = ollama.generate(
            model=self.llm_model,
            prompt=prompt
        )
        
        answer = response['response']
        
        result = {'answer': answer}
        
        if include_sources:
            result['sources'] = context_docs
        
        return result
    
    def chat(self, messages: List[Dict[str, str]], top_k: int = 3) -> str:
        """
        Chat with RAG context
        
        Args:
            messages: List of message dictionaries with 'role' and 'content'
            top_k: Number of context chunks to retrieve
            
        Returns:
            Response string
        """
        # Get the last user message for context retrieval
        last_user_message = None
        for msg in reversed(messages):
            if msg['role'] == 'user':
                last_user_message = msg['content']
                break
        
        if last_user_message:
            # Retrieve relevant context
            context_docs = self.search(last_user_message, top_k=top_k)
            context = "\n\n".join([doc['text'] for doc in context_docs])
            
            # Add context to the system message
            system_message = {
                'role': 'system',
                'content': f"You are a helpful assistant. Use the following context to answer questions:\n\n{context}"
            }
            
            # Prepend system message
            messages_with_context = [system_message] + messages
        else:
            messages_with_context = messages
        
        # Generate response
        response = ollama.chat(
            model=self.llm_model,
            messages=messages_with_context
        )
        
        return response['message']['content']
    
    def get_collection_info(self) -> Dict[str, Any]:
        """Get information about the collection"""
        collection_info = self.qdrant_client.get_collection(self.collection_name)
        return {
            'name': self.collection_name,
            'vectors_count': collection_info.vectors_count,
            'points_count': collection_info.points_count
        }
    
    def delete_collection(self):
        """Delete the collection"""
        self.qdrant_client.delete_collection(self.collection_name)
        print(f"Deleted collection: {self.collection_name}")


def main():
    """Example usage of the RAG system"""
    
    # Initialize RAG system
    print("Initializing RAG system...")
    rag = OfflineRAG(
        collection_name="my_documents",
        embedding_model="nomic-embed-text",  # Excellent for embeddings
        llm_model="llama3.2",  # Or llama3.1, mistral, etc.
    )
    
    # Example: Add some sample documents
    sample_docs = [
        {
            'text': """
            Python is a high-level, interpreted programming language known for its simplicity and readability.
            It was created by Guido van Rossum and first released in 1991. Python supports multiple programming
            paradigms including procedural, object-oriented, and functional programming. It has a comprehensive
            standard library and a vast ecosystem of third-party packages.
            """,
            'metadata': {'source': 'python_intro', 'topic': 'programming'}
        },
        {
            'text': """
            Machine learning is a subset of artificial intelligence that focuses on building systems that can
            learn from data. It involves training algorithms on datasets to make predictions or decisions without
            being explicitly programmed. Common types include supervised learning, unsupervised learning, and
            reinforcement learning. Popular frameworks include TensorFlow, PyTorch, and scikit-learn.
            """,
            'metadata': {'source': 'ml_intro', 'topic': 'ai'}
        },
        {
            'text': """
            RAG (Retrieval-Augmented Generation) is a technique that combines information retrieval with text
            generation. It retrieves relevant documents from a knowledge base and uses them as context for
            generating responses. This approach helps reduce hallucinations and provides more accurate,
            grounded answers based on actual stored information.
            """,
            'metadata': {'source': 'rag_intro', 'topic': 'ai'}
        }
    ]
    
    print("\nAdding documents to the database...")
    rag.add_documents(sample_docs, chunk_size=300)
    
    # Get collection info
    print("\nCollection info:")
    info = rag.get_collection_info()
    print(f"  Name: {info['name']}")
    print(f"  Points count: {info['points_count']}")
    
    # Example queries
    print("\n" + "="*50)
    print("EXAMPLE QUERIES")
    print("="*50)
    
    questions = [
        "What is Python?",
        "Tell me about machine learning",
        "How does RAG work?"
    ]
    
    for question in questions:
        print(f"\nQuestion: {question}")
        result = rag.query(question, top_k=3, include_sources=True)
        print(f"Answer: {result['answer']}")
        print(f"\nSources ({len(result['sources'])} chunks):")
        for i, source in enumerate(result['sources'], 1):
            print(f"  {i}. Score: {source['score']:.4f} | Topic: {source['metadata'].get('topic', 'N/A')}")
    
    # Example chat
    print("\n" + "="*50)
    print("EXAMPLE CHAT")
    print("="*50)
    
    messages = [
        {'role': 'user', 'content': 'What programming language should I learn for AI?'}
    ]
    
    response = rag.chat(messages)
    print(f"\nUser: {messages[0]['content']}")
    print(f"Assistant: {response}")


if __name__ == "__main__":
    main()