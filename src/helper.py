from langchain.document_loaders import PyPDFLoader, DirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from typing import List
from langchain.schema import Document
from langchain_huggingface import HuggingFaceEmbeddings


# Extrac text from PDF
def load_pdf_files(data):
    loader = DirectoryLoader(
        data, 
        glob='*.pdf', 
        loader_cls=PyPDFLoader
    )
    documents = loader.load()
    return documents

# Filter the extracted_document as we don't need the metadata
minimal_docs: List[Document] = []
def filter_documents(documents: List[Document]) -> List[Document]:
    for doc in documents:
        src = doc.metadata.get("source")
        minimal_docs.append(
            Document(
                page_content=doc.page_content,
                metadata={"source": src}
            )
        )
    return minimal_docs 


# Split the docs into smaller chunks
def text_splitter(text):
    inbuild_text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )
    texts_chunk = inbuild_text_splitter.split_documents(text)
    return texts_chunk



def download_huggingface_model():
    """
    Download and return the Hugging Face model.
    """
    model_name = "sentence-transformers/all-MiniLM-L6-v2"
    embeddings = HuggingFaceEmbeddings(
        model_name=model_name,
    )
    return embeddings
