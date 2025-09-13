from flask import Flask, render_template, request, jsonify
import os
from langchain_pinecone import PineconeVectorStore
from src.helper import download_huggingface_model
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableParallel
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
from src.prompt import system_prompt
load_dotenv()


app = Flask(__name__)

PINECONE_API_KEY=os.getenv("PINECONE_API_KEY")
HUGGINGFACE_API_TOKEN=os.getenv("HUGGINGFACE_API_TOKEN")

os.environ["PINECONE_API_KEY"] = PINECONE_API_KEY
os.environ["HUGGINGFACEHUB_API_TOKEN"] = HUGGINGFACE_API_TOKEN

embedding = download_huggingface_model()

index_name = "medical-assistant"
# load in existing Pinecone index
docSearch = PineconeVectorStore.from_existing_index(
    index_name=index_name,
    embedding=embedding
)

retriever = docSearch.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 3}
)

# now we filler the retervied documents using the LLM
llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Meta-Llama-3-8B-Instruct",
    task="text-generation"
)

model = ChatHuggingFace(llm=llm)

prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt), 
    ("user", "{question}")
])

parser = StrOutputParser()

reteriver_chain = RunnableParallel({
    "context": lambda x : retriever.invoke(x["question"]),
    "question": lambda x : x["question"]
})

qa_chain = reteriver_chain | prompt | model | parser

@app.route("/")
def index():
    return render_template("chat.html")

@app.route("/get", methods=["POST", "GET"])
def chat():
    question = request.json["question"]
    answer = qa_chain.invoke({"question": question})
    print("Answer: ",answer)
    return jsonify({"answer": answer})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000, debug=True)

