# c:\Users\Anifowoseat\Documents\Python\it-service-desk-AIAgent\populate_vector_store.py
import os
import sys
from datetime import datetime
import chromadb
from sentence_transformers import SentenceTransformer
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.exc import SQLAlchemyError
from dotenv import load_dotenv
import traceback
import pandas as pd # Import pandas for Excel
from PyPDF2 import PdfReader # Import PdfReader

# --- Configuration ---
load_dotenv()

# Add project root to sys.path to import ChatLog model (adjust if needed)
project_root = os.path.dirname(os.path.abspath(__file__))
if project_root not in sys.path:
    sys.path.append(project_root)

# --- Model Import ---
# Import the specific model needed from models.py
try:
    from models import ChatLog, Base as ModelsBase # Import Base for engine binding if needed
except ImportError as e:
    print(f"Error importing models: {e}")
    print("Make sure 'models.py' is in the same directory or accessible via PYTHONPATH.")
    sys.exit(1)

# --- Database Setup ---
DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///it_helpdesk.db")

# --- RAG Constants (Match app.py) ---
CHROMA_PATH = "chroma_db_rag"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
KNOWLEDGE_BASE_DIR = "knowledge_base_docs" # Directory for KB articles, FAQs, etc.
CHROMA_COLLECTION_NAME = "chat_log_context"

# --- Script Configuration ---
BATCH_SIZE = 100  # Process logs in batches
LOG_PROGRESS_INTERVAL = 500 # Print progress every N logs processed in the loop
TIMESTAMP_FILE = "last_processed_rag.txt" # File to store the last processed timestamp

def create_db_session(db_url):
    """Creates a SQLAlchemy session."""
    try:
        # Bind the engine to the Base's metadata if necessary, though often not required for sessionmaker alone
        engine = create_engine(db_url)
        # Optional: Ensure tables exist (though app.py handles this usually)
        # ModelsBase.metadata.create_all(bind=engine)
        SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
        print("Database session created successfully.")
        return SessionLocal()
    except Exception as e:
        print(f"Error creating database session: {e}")
        traceback.print_exc()
        sys.exit(1)

def initialize_rag_components():
    """Initializes embedding model and ChromaDB."""
    embedding_model_instance = None
    vector_store_instance = None
    try:
        print(f"Loading embedding model: {EMBEDDING_MODEL_NAME}...")
        embedding_model_instance = SentenceTransformer(EMBEDDING_MODEL_NAME)
        print("Embedding model loaded.")

        print(f"Initializing ChromaDB client at path: {CHROMA_PATH}...")
        chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
        print("ChromaDB client initialized.")

        print(f"Getting or creating ChromaDB collection: {CHROMA_COLLECTION_NAME}...")
        vector_store_instance = chroma_client.get_or_create_collection(name=CHROMA_COLLECTION_NAME)
        print(f"ChromaDB collection '{CHROMA_COLLECTION_NAME}' ready (Initial Count: {vector_store_instance.count()}).")

    except Exception as e:
        print(f"FATAL ERROR initializing RAG components: {e}")
        traceback.print_exc()
        sys.exit(1)

    return embedding_model_instance, vector_store_instance

def process_logs_to_vector_store(db_session, embedding_model, vector_store, last_processed_time):
    """Fetches logs, processes them, and adds them to the vector store."""
    total_processed = 0
    total_added_to_vector_store = 0
    latest_timestamp_in_batch = last_processed_time
    log_counter_for_progress = 0

    try:
        print("\n--- Starting Chat Log Processing ---")
        # Use the imported ChatLog model for the query
        query = db_session.query(ChatLog).order_by(ChatLog.session_id, ChatLog.timestamp)

        if last_processed_time:
            print(f"Filtering logs created after: {last_processed_time}")
            query = query.filter(ChatLog.timestamp > last_processed_time)

        logs = query.all()
        log_count = len(logs)
        print(f"Fetched {log_count} log entries to process.")

        if not logs:
            print("No new logs to process.")
            return last_processed_time

        documents = []
        metadatas = []
        ids = []
        current_session = None
        last_human_msg = None

        print("Starting log processing loop...")
        for i, log in enumerate(logs):
            total_processed += 1
            log_counter_for_progress += 1

            if log_counter_for_progress % LOG_PROGRESS_INTERVAL == 0:
                print(f"  Processed {log_counter_for_progress}/{log_count} logs...")

            if latest_timestamp_in_batch is None or log.timestamp > latest_timestamp_in_batch:
                 latest_timestamp_in_batch = log.timestamp

            if log.session_id != current_session:
                current_session = log.session_id
                last_human_msg = None

            if log.message_type == 'human':
                last_human_msg = log
            elif log.message_type == 'ai' and last_human_msg:
                doc_content = f"User: {last_human_msg.content}\nAssistant: {log.content}"
                doc_id = f"session_{log.session_id}_pair_{last_human_msg.id}_{log.id}"
                doc_metadata = {
                    "source_type": "chat_log", # Add source_type for chat logs
                    "session_id": log.session_id,
                    "human_msg_id": last_human_msg.id,
                    "ai_msg_id": log.id,
                    "timestamp": log.timestamp.isoformat()
                }

                documents.append(doc_content)
                metadatas.append(doc_metadata)
                ids.append(doc_id)
                last_human_msg = None

                if len(ids) >= BATCH_SIZE:
                    print(f"  Processed up to log {log_counter_for_progress}. Preparing batch of {len(ids)} documents...")
                    embeddings = embedding_model.encode(documents).tolist()
                    print(f"  Embeddings generated for batch. Adding to vector store...")
                    vector_store.add(
                        embeddings=embeddings, documents=documents, metadatas=metadatas, ids=ids
                    )
                    total_added_to_vector_store += len(ids)
                    print(f"  Batch added. Total added so far: {total_added_to_vector_store}")
                    documents, metadatas, ids = [], [], []
            else:
                last_human_msg = None # Reset if AI message is not preceded by human or other types

        if ids: # Process any remaining documents
            print(f"  Processing finished. Preparing final batch of {len(ids)} documents...")
            embeddings = embedding_model.encode(documents).tolist()
            print(f"  Embeddings generated for final batch. Adding to vector store...")
            vector_store.add(
                embeddings=embeddings, documents=documents, metadatas=metadatas, ids=ids
            )
            total_added_to_vector_store += len(ids)
            print(f"  Final batch added.")

        print("-" * 30)
        print(f"Chat Log Processing complete.")
        print(f"Total log entries processed: {total_processed}")
        print(f"Total chat log documents added/updated in vector store: {total_added_to_vector_store}")
        print(f"Vector store count after chat log processing: {vector_store.count()}")
        print(f"Latest chat log timestamp processed: {latest_timestamp_in_batch}")
        print("-" * 30)

        return latest_timestamp_in_batch

    except SQLAlchemyError as db_err:
        print(f"Database error during log processing: {db_err}")
        traceback.print_exc()
    except Exception as e:
        print(f"An error occurred during processing: {e}")
        traceback.print_exc()

    return last_processed_time

def process_kb_docs_to_vector_store(embedding_model, vector_store):
    """Scans the KNOWLEDGE_BASE_DIR, processes supported files, and adds them to the vector store."""
    print("\n--- Starting Knowledge Base Document Processing ---")
    kb_path = os.path.join(project_root, KNOWLEDGE_BASE_DIR)
    if not os.path.exists(kb_path) or not os.path.isdir(kb_path):
        print(f"Knowledge base directory '{kb_path}' not found. Skipping KB processing.")
        return

    supported_extensions = ('.txt', '.md', '.pdf', '.xlsx') # Add .xlsx
    documents = []
    metadatas = []
    ids = []
    total_files_processed = 0
    total_chunks_added = 0

    # Clear existing KB documents from the vector store to handle updates/deletions
    try:
        print(f"Attempting to delete existing KB documents from collection '{CHROMA_COLLECTION_NAME}'...")
        existing_kb_docs = vector_store.get(where={"source_type": "kb_document"}, include=[]) # Get only IDs
        if existing_kb_docs and existing_kb_docs['ids']:
            vector_store.delete(ids=existing_kb_docs['ids'])
            print(f"Deleted {len(existing_kb_docs['ids'])} existing KB documents.")
        else:
            print("No existing KB documents found to delete.")
    except Exception as e:
        print(f"Error deleting existing KB documents: {e}. Proceeding with adding new ones.")

    for filename in os.listdir(kb_path):
        if filename.lower().endswith(supported_extensions):
            total_files_processed += 1
            filepath = os.path.join(kb_path, filename)
            print(f"  Processing KB file: {filename}")
            try:
                content = ""
                file_chunks = []
                base_metadata = {
                    "source_type": "kb_document",
                    "filename": filename,
                    "doc_title": os.path.splitext(filename)[0].replace("_", " ").title() # Simple title from filename
                }

                if filename.lower().endswith(('.txt', '.md')):
                    with open(filepath, 'r', encoding='utf-8') as f:
                        content = f.read()
                    # Simple chunking by paragraphs (double newline) for text/md
                    file_chunks = [chunk.strip() for chunk in content.split('\n\n') if chunk.strip()]
                    if not file_chunks and content.strip(): # Handle files with no double newlines but content
                        file_chunks = [content.strip()]

                elif filename.lower().endswith('.pdf'):
                    try:
                        reader = PdfReader(filepath)
                        for page in reader.pages:
                            page_text = page.extract_text()
                            if page_text: # Ensure text was extracted
                                # Treat each page as a chunk for simplicity, or apply text splitting
                                file_chunks.append(page_text.strip())
                    except Exception as pdf_err:
                        print(f"    Error reading PDF file {filename}: {pdf_err}")
                        continue # Skip this file

                elif filename.lower().endswith('.xlsx'):
                    try:
                        excel_file = pd.read_excel(filepath, sheet_name=None) # Read all sheets
                        for sheet_name, df in excel_file.items():
                            # Convert each sheet (DataFrame) to a string representation (e.g., CSV)
                            sheet_content = df.to_csv(index=False) # Or df.to_string()
                            # Treat the entire sheet content as one chunk, or apply text splitting if sheets are very large
                            file_chunks.append(f"Sheet: {sheet_name}\n{sheet_content.strip()}")
                    except Exception as excel_err:
                        print(f"    Error reading Excel file {filename}: {excel_err}")
                        continue # Skip this file
                else:
                    continue # Should not happen due to supported_extensions check
            except Exception as e:
                print(f"    Error processing file {filename}: {e}")

    if ids:
        print(f"  Preparing batch of {len(ids)} KB document chunks...")
        embeddings = embedding_model.encode(documents).tolist()
        print(f"  Embeddings generated for KB batch. Adding to vector store...")

        # Process chunks from the current file
        for i, chunk_content in enumerate(file_chunks):
             doc_id = f"kb_{filename}_{i}" # Unique ID for each chunk
             doc_metadata = base_metadata.copy()
             doc_metadata["chunk_index"] = i
             # If processing Excel sheets, add sheet name to metadata
             if filename.lower().endswith('.xlsx') and "Sheet: " in chunk_content:
                 sheet_name_match = re.search(r"Sheet: ([^\n]+)", chunk_content)
                 if sheet_name_match:
                     doc_metadata["sheet_name"] = sheet_name_match.group(1)
             documents.append(chunk_content)
             metadatas.append(doc_metadata)
             ids.append(doc_id)
        total_chunks_added = len(ids)
        print(f"  KB batch added.")
    print(f"Knowledge Base Processing Complete. Processed {total_files_processed} files, added {total_chunks_added} chunks.")
    print(f"Vector store final count after KB processing: {vector_store.count()}")
    print("-" * 30)

def save_last_processed_timestamp(timestamp, filepath=TIMESTAMP_FILE):
    """Saves the timestamp to a file."""
    try:
        with open(filepath, "w") as f:
            if timestamp:
                f.write(timestamp.isoformat())
        print(f"Saved last processed timestamp ({timestamp}) to {filepath}")
    except Exception as e:
        print(f"Error saving last processed timestamp: {e}")

def load_last_processed_timestamp(filepath=TIMESTAMP_FILE):
    """Loads the timestamp from a file."""
    try:
        if os.path.exists(filepath):
            with open(filepath, "r") as f:
                ts_str = f.read().strip()
                if ts_str:
                    ts = datetime.fromisoformat(ts_str)
                    print(f"Loaded last processed timestamp: {ts}")
                    return ts
    except Exception as e:
        print(f"Error loading last processed timestamp (will process all chat logs): {e}")
    print("No valid last processed timestamp found for chat logs. Processing all chat logs.")
    return None

if __name__ == "__main__":
    print("Starting RAG population script...")

    db_session = create_db_session(DATABASE_URL)
    if not db_session: sys.exit(1)

    embedding_model_instance, vector_store_instance = initialize_rag_components()
    if not embedding_model_instance or not vector_store_instance:
         db_session.close()
         sys.exit(1)

    last_processed_time = load_last_processed_timestamp()
    
    # Process chat logs first
    new_latest_timestamp = process_logs_to_vector_store(
        db_session, embedding_model_instance, vector_store_instance, last_processed_time
    )

    if new_latest_timestamp:
        save_last_processed_timestamp(new_latest_timestamp)
    
    # Then, process knowledge base documents
    # This part does not depend on the timestamp logic for chat logs
    process_kb_docs_to_vector_store(embedding_model_instance, vector_store_instance)

    db_session.close()
    print("Database session closed.")
    print("RAG population script finished.")
