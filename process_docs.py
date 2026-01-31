import os

from langchain.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import SentenceTransformerEmbeddings
from langchain.vectorstores import Chroma

# Define paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MED_DOC_DIR = os.path.join(BASE_DIR, "Med_doc")
CHROMA_DB_DIR = os.path.join(BASE_DIR, "chroma_db") # Directory to store ChromaDB

# Define doctor attributes for metadata
# These attributes should match the folder names in Med_doc
DOCTOR_ATTRIBUTES = {
    "doctor_abbasi": {
        "city": "hamedan",
        "specialty": "neurologist",
        "experience": "10+"
    },
    "doctor_mohammadi": {
        "city": "hamedan",
        "specialty": "neurologist",
        "experience": "10+"
    },
    "doctor_sharifi": {
        "city": "shiraz",
        "specialty": "oncologist",
        "experience": "10+"
    }
    # Add other doctors here with their attributes
}

# Function to load and process documents for a specific doctor
def process_doctor_docs(doctor_name: str):
    doctor_folder = os.path.join(MED_DOC_DIR, doctor_name)
    if not os.path.exists(doctor_folder):
        print(f"Error: Folder for {doctor_name} not found at {doctor_folder}")
        return []
        
    # Get attributes for this doctor
    doctor_attrs = DOCTOR_ATTRIBUTES.get(doctor_name, {}) # Get attributes, default to empty dict
    if not doctor_attrs:
        print(f"Warning: Attributes not found for doctor {doctor_name}. No additional metadata will be added.")

    documents = []
    for filename in os.listdir(doctor_folder):
        if filename.endswith(".pdf"):
            filepath = os.path.join(doctor_folder, filename)
            print(f"Loading {filepath}")
            loader = PyPDFLoader(filepath)
            try:
                docs = loader.load()
                # Add metadata (doctor name, source file, and other attributes) to each document
                for doc in docs:
                    doc.metadata["doctor"] = doctor_name # Always add doctor name
                    doc.metadata["source"] = filepath
                    doc.metadata.update(doctor_attrs) # Add other attributes
                documents.extend(docs)
            except Exception as e:
                print(f"Error loading {filepath}: {e}")

    print(f"Loaded {len(documents)} pages from {doctor_name}'s documents.")
    return documents

# Main processing logic
if __name__ == "__main__":
    all_documents = []
    # Get list of doctors (subdirectories in Med_doc) that are also in DOCTOR_ATTRIBUTES
    doctor_folders_to_process = [d for d in os.listdir(MED_DOC_DIR) 
                                 if os.path.isdir(os.path.join(MED_DOC_DIR, d))
                                 and d in DOCTOR_ATTRIBUTES] # Only process doctors with defined attributes
    print(f"Found doctors with defined attributes to process: {doctor_folders_to_process}")
    
    # Warn about doctor folders without defined attributes
    all_doctor_folders = [d for d in os.listdir(MED_DOC_DIR) 
                          if os.path.isdir(os.path.join(MED_DOC_DIR, d))]
    doctors_without_attrs = [d for d in all_doctor_folders if d not in DOCTOR_ATTRIBUTES]
    if doctors_without_attrs:
        print(f"Warning: The following doctor folders exist but do not have defined attributes in DOCTOR_ATTRIBUTES and will NOT be processed: {doctors_without_attrs}")

    for doctor in doctor_folders_to_process:
        all_documents.extend(process_doctor_docs(doctor))

    if not all_documents:
        print("No documents found to process based on defined attributes. Please check the Med_doc folder and DOCTOR_ATTRIBUTES.")
    else:
        # Split documents into chunks
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        print(f"Splitting {len(all_documents)} documents into chunks...")
        chunks = text_splitter.split_documents(all_documents)
        print(f"Created {len(chunks)} chunks.")

        # Create embeddings using a pre-trained model
        print("Creating embeddings...")
        embedding_model = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")

        # Initialize and populate ChromaDB (This will overwrite existing data if directory exists)
        print(f"Initializing and populating ChromaDB at {CHROMA_DB_DIR}...")
        # Ensure the directory exists or ChromaDB handles creation/overwriting
        # It's safer to delete the old directory before running this script if you make changes to metadata structure
        
        # Optional: Delete existing ChromaDB directory to ensure clean rebuild
        # import shutil
        # if os.path.exists(CHROMA_DB_DIR):
        #     print(f"Deleting existing ChromaDB directory: {CHROMA_DB_DIR}")
        #     shutil.rmtree(CHROMA_DB_DIR)
        #     print("Deleted existing ChromaDB directory.")

        # Create the directory if it doesn't exist
        if not os.path.exists(CHROMA_DB_DIR):
            os.makedirs(CHROMA_DB_DIR)

        db = Chroma.from_documents(chunks, embedding_model, persist_directory=CHROMA_DB_DIR)
        print("ChromaDB populated successfully with metadata.")

        print("Document processing complete.")  