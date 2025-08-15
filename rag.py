import os
from dotenv import load_dotenv, find_dotenv
load_dotenv(find_dotenv(),override=True)

def load_document(file):
    import os
    name, extension = os.path.splitext(file)

    if extension == ".pdf":
        from langchain.document_loaders import PyPDFLoader
        print(f"Loading {file}")
        loader = PyPDFLoader(file)
    elif extension == ".docx":
        from langchain.document_loaders import Docx2txtLoader
        print(f"Loading {file}")
        loader = Docx2txtLoader(file)
    else:
        print("Document format is not supported!")
        return None
    
    data = loader.load()
    return data

def load_from_wikipedia(query, lang="en"):
    from langchain.document_loaders import WikipediaLoader
    loader = WikipediaLoader(query=query,lang=lang, load_max_docs=2)
    data = loader.load()
    return data

def chunk_data(data, chunk_size=256, chunk_overlap=0):
    from langchain.text_splitter import RecursiveCharacterTextSplitter
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = text_splitter.split_documents(data)
    return chunks

# index_name 是 Pinecone 里向量数据库的索引名称（index name）。
def insert_or_fetch_embeddings(index_name, chunks):
    import pinecone
    from langchain_community.vectorstores import Pinecone
    from langchain_google_genai import GoogleGenerativeAIEmbeddings
    from pinecone import PodSpec

    pc = pinecone.Pinecone()
    # 使用Google Gemini embeddings替换OpenAI
    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/text-embedding-004",
        google_api_key=os.getenv("GOOGLE_API_KEY")
    )

    if index_name in pc.list_indexes().names():
        print(f"Index {index_name} already exists")
        vector_store = Pinecone.from_existing_index(index_name, embeddings)
    else:
        print(f"Creating index {index_name} and embeddings")
        pc.create_index(
            name=index_name,
            dimensions=768,  # Google embedding维度是768，不是1536
            metric="cosine",
            spec=PodSpec(environment="gcp-starter")
        )
        vector_store = Pinecone.from_documents(chunks, embeddings, index_name=index_name)

    return vector_store
    
def delete_pinecone_index(index_name="all"):
    import pinecone
    pc = pinecone.Pinecone()
    if index_name == "all":
        indexes = pc.list_indexes().names()
        for index in indexes:
            pc.delete_index(index)
    else:
        pc.delete_index(index_name)

def ask_and_get_answer(vector_store, q):
    from langchain.chains import RetrievalQA
    from langchain_google_genai import ChatGoogleGenerativeAI

    # 使用Google Gemini替换ChatOpenAI
    llm = ChatGoogleGenerativeAI(
        model="gemini-1.5-flash",  # 使用免费的flash模型
        temperature=1,
        google_api_key=os.getenv("GOOGLE_API_KEY"),
        convert_system_message_to_human=True
    )

    retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k":3})
    chain = RetrievalQA.from_chain_type(llm=llm, chain_type="stuff", retriever=retriever)
    answer = chain.run(q)  # 修复：需要传入问题q
    return answer
    
def create_embeddings_chroma(chunks, persist_directory="./chroma_db"):
    from langchain_community.vectorstores import Chroma
    from langchain_google_genai import GoogleGenerativeAIEmbeddings

    # 使用Google Gemini embeddings替换OpenAI
    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/text-embedding-004",
        google_api_key=os.getenv("GOOGLE_API_KEY")
    )
    # 修复bug：embedding变量名错误
    vector_store = Chroma.from_documents(chunks, embeddings, persist_directory=persist_directory)
    return vector_store

def load_embeddings_chroma(persist_directory="./chroma_db"):
    from langchain_community.vectorstores import Chroma
    from langchain_google_genai import GoogleGenerativeAIEmbeddings

    # 使用Google Gemini embeddings替换OpenAI
    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/text-embedding-004",
        google_api_key=os.getenv("GOOGLE_API_KEY")
    )
    vector_store = Chroma(persist_directory=persist_directory, embedding_function=embeddings)
    return vector_store

# ConversationalRetrievalChain设置 - 第一个版本（带自定义prompt）
def setup_conversational_chain_with_prompt(vector_store):
    from langchain.chains import ConversationalRetrievalChain
    from langchain_google_genai import ChatGoogleGenerativeAI
    from langchain.memory import ConversationBufferMemory
    from langchain.prompts import ChatPromptTemplate, HumanMessagePromptTemplate, SystemMessagePromptTemplate

    # 使用Google Gemini替换ChatOpenAI
    llm = ChatGoogleGenerativeAI(
        model="gemini-1.5-flash", 
        temperature=0,
        google_api_key=os.getenv("GOOGLE_API_KEY"),
        convert_system_message_to_human=True
    )
    
    retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k":5})
    memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)

    # 原始字符串模板
    system_template = r'''
Use the following context to answer question

Context:```{context}```
'''

    user_template = '''
Question:```{question}```
Chat History:```{chat_history}```
'''

    # 修复：messages应该是列表，不是集合
    messages = [
        SystemMessagePromptTemplate.from_template(system_template),
        HumanMessagePromptTemplate.from_template(user_template)
    ]

    qa_prompt = ChatPromptTemplate.from_messages(messages)

    crc = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        memory=memory,
        chain_type="stuff",
        combine_docs_chain_kwargs={"prompt":qa_prompt},
        verbose=True
    )
    
    return crc

# ConversationalRetrievalChain设置 - 第二个版本（简化版）
def setup_conversational_chain_simple(vector_store):
    from langchain.chains import ConversationalRetrievalChain
    from langchain_google_genai import ChatGoogleGenerativeAI
    from langchain.memory import ConversationBufferMemory

    # 使用Google Gemini替换ChatOpenAI
    llm = ChatGoogleGenerativeAI(
        model="gemini-1.5-flash", 
        temperature=0,
        google_api_key=os.getenv("GOOGLE_API_KEY"),
        convert_system_message_to_human=True
    )
    
    retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k":5})
    memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)

    crc = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        memory=memory,
        chain_type="stuff",
        verbose=True
    )
    
    return crc

def ask_question(q, chain):
    result = chain.invoke({"question":q})
    return result

# 主要使用示例
def main():
    # 1. 加载文档
    # data = load_document("us_constitution.pdf")
    # print(f"文档长度: {len(data)}")

    # 2. 从Wikipedia加载数据
    # data = load_from_wikipedia("GPT-4")
    # print(data[0].page_content)

    # 3. 分块数据
    # chunks = chunk_data(data, chunk_size=256)

    # 4. 使用Pinecone创建向量存储
    # index_name = "askadocument"
    # vector_store = insert_or_fetch_embeddings(index_name, chunks)

    # 5. 或者使用Chroma创建向量存储（本地存储）
    # data = load_document("Files/XXX.pdf")  # 加载数据
    # chunks = chunk_data(data, chunk_size=256)  # 分块
    # vector_store = create_embeddings_chroma(chunks)  # embedding

    # 6. 设置对话链
    # crc = setup_conversational_chain_simple(vector_store)
    
    # 7. 询问问题
    # answer = ask_question("你的问题", crc)
    # print(answer)
    
    pass

if __name__ == "__main__":
    main()