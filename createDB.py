
import os
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings.openai import OpenAIEmbeddings
from langchain_community.vectorstores import Pinecone
from langchain_community.llms import OpenAI
import re
from pinecone import Pinecone, ServerlessSpec
import time
from langchain_pinecone import PineconeVectorStore

from dotenv import load_dotenv
load_dotenv()

embeddings = OpenAIEmbeddings(api_key=os.environ['OPENAI_API_KEY'])

def read_doc(directory):
    file_loader = PyPDFDirectoryLoader(directory)
    documents = file_loader.load()
    return documents


def clean_text(text):
    text = text.replace('\n', ' ')      # thay newline bằng khoảng trắng
    text = text.replace('\\n', ' ')     # loại bỏ ký tự escape literal
    text = text.replace('\xa0', ' ')    # xóa ký tự khoảng trắng đặc biệt trong PDF

    text = re.sub(r'\s+', ' ', text)

    text = re.sub(r'[^a-zA-Z0-9À-ỹ.,:%\-\s]', '', text)

    text = text.strip()

    return text

def chunk_data(doc,chunk_size = 400,chunk_overlap=50):
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    docs = text_splitter.split_documents(doc)
    return docs


def main():
    doc = read_doc('documents/')
    for i in range(len(doc)):
        doc[i].page_content = clean_text(doc[i].page_content)
    print(doc[0].page_content)

    documents = chunk_data(doc)

    # embeddings = OpenAIEmbeddings(api_key=os.environ['OPENAI_API_KEY'])

    sample_text = "This is a test sentence."
    embedding_vector = embeddings.embed_query(sample_text)

    pc = Pinecone(api_key=os.environ.get("PINECONE_API_KEY"))

    cloud = os.environ.get('PINECONE_CLOUD') or 'aws'
    region = os.environ.get('PINECONE_REGION') or 'us-east-1'
    spec = ServerlessSpec(cloud=cloud, region=region)

    index_name = "rag-pdf"

    if index_name not in pc.list_indexes().names():
        pc.create_index(
            name=index_name,
            dimension= 1536,
            metric="cosine",
            spec=spec
        )

    namespace = "default"

    docsearch = PineconeVectorStore.from_documents(
        documents=documents,
        index_name=index_name,
        embedding=embeddings,
        namespace=namespace
    )

    time.sleep(5)

    index = pc.Index(index_name)

    # for ids in index.list(namespace=namespace):
    #     query = index.query(
    #         id=ids[0], 
    #         namespace=namespace, 
    #         top_k=1,
    #         include_values=True,
    #         include_metadata=True
    #     )
    #     print(query)
    #     print("\n")

if __name__ == '__main__':
    main()