from langchain.memory import ConversationBufferMemory
from langchain.chains import ConversationalRetrievalChain
from langchain.embeddings import HuggingFaceEmbeddings
import gradio as gr
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
# from langchain_community.chains.combine_documents import create_stuff_documents_chain
# from langchain_community.chains import RetrievalQA
# from langchain_community.chains import create_retrieval_chain
from langchain import hub
import os
from langchain_community.vectorstores import Pinecone
from createDB import embeddings
from langchain_pinecone import PineconeVectorStore


def rag_into_llm():
    index_name = "rag-pdf"
    namespace = "default"
    # embeddings = OpenAIEmbeddings(api_key=os.environ['OPENAI_API_KEY'])

    docsearch = PineconeVectorStore.from_existing_index(
        index_name=index_name,
        embedding=embeddings,
        namespace=namespace
    )


    # create a new Chat with OpenAI
    MODEL = "gpt-4o-mini"
    llm = ChatOpenAI(temperature=0.7, model_name=MODEL)

    # Alternative - if you'd like to use Ollama locally, uncomment this line instead
    # llm = ChatOpenAI(temperature=0.7, model_name='llama3.2', base_url='http://localhost:11434/v1', api_key='ollama')

    # set up the conversation memory for the chat
    memory = ConversationBufferMemory(memory_key='chat_history', return_messages=True)

    # the retriever is an abstraction over the VectorStore that will be used during RAG
    # retriever = vectorstore.as_retriever()
    retriever = docsearch.as_retriever(
        search_kwargs={"k": 10, "namespace": namespace}
    )
    # putting it together: set up the conversation chain with the GPT 3.5 LLM, the vector store and memory
    conversation_chain = ConversationalRetrievalChain.from_llm(llm=llm, retriever=retriever, memory=memory)
    return conversation_chain

def chat(question, history):
    result = rag_into_llm().invoke({"question": question})
    return result["answer"]


# combine_docs_chain = create_stuff_documents_chain(
#     llm, retrieval_qa_chat_prompt
# )
# retrieval_chain = create_retrieval_chain(retriever, combine_docs_chain)