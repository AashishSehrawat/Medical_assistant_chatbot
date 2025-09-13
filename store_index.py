from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from langchain_pinecone import PineconeVectorStore
from src.helper import load_pdf_files, filter_documents, text_splitter
from src.helper import download_huggingface_model
import os
load_dotenv()

extracted_data = load_pdf_files("D:/Gen_AI_Project/medical_assistant/data")
extracted_minimal_docs = filter_documents(extracted_data)
texts_chunk = text_splitter(extracted_minimal_docs)
embedding = download_huggingface_model()

# setting the environment variables
PINECONE_API_KEY=os.getenv("PINECONE_API_KEY")
HUGGINGFACE_API_TOKEN=os.getenv("HUGGINGFACE_API_TOKEN")

print(PINECONE_API_KEY)
print(HUGGINGFACE_API_TOKEN)

os.environ["PINECONE_API_KEY"] = PINECONE_API_KEY
os.environ["HUGGINGFACEHUB_API_TOKEN"] = HUGGINGFACE_API_TOKEN

pincone_api_key = PINECONE_API_KEY
pc = Pinecone(api_key=pincone_api_key)

# creating an index if index is not existing in pincone
index_name = "medical-assistant"

if not pc.has_index(index_name):
    pc.create_index(
        name = index_name,
        dimension=384,
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1")
    )

index = pc.Index(index_name)

# store the documents in a vector database
docSearch = PineconeVectorStore.from_documents(
    index_name=index_name,
    documents=texts_chunk,
    embedding=embedding,
)
 
