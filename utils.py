import os
import asyncio
import nest_asyncio
from dotenv import load_dotenv, find_dotenv
load_dotenv(find_dotenv(), override=True)

# 应用 nest_asyncio 补丁解决事件循环问题
nest_asyncio.apply()

def load_document(file_path):
    """加载PDF或DOCX文档"""
    import os
    name, extension = os.path.splitext(file_path)

    if extension.lower() == ".pdf":
        from langchain_community.document_loaders import PyPDFLoader
        print(f"Loading {file_path}")
        loader = PyPDFLoader(file_path)
    elif extension.lower() == ".docx":
        from langchain.document_loaders import Docx2txtLoader
        print(f"Loading {file_path}")
        loader = Docx2txtLoader(file_path)
    else:
        print(f"Document format {extension} is not supported!")
        return None
    
    try:
        data = loader.load()
        return data
    except Exception as e:
        print(f"Error loading document: {e}")
        return None

def load_from_wikipedia(query, lang="en", max_docs=2):
    """从Wikipedia加载文档"""
    try:
        from langchain.document_loaders import WikipediaLoader
        loader = WikipediaLoader(query=query, lang=lang, load_max_docs=max_docs)
        data = loader.load()
        return data
    except Exception as e:
        print(f"Error loading from Wikipedia: {e}")
        return None

def chunk_data(data, chunk_size=512, chunk_overlap=50):
    """将文档分块"""
    try:
        from langchain.text_splitter import RecursiveCharacterTextSplitter
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size, 
            chunk_overlap=chunk_overlap
        )
        chunks = text_splitter.split_documents(data)
        return chunks
    except Exception as e:
        print(f"Error chunking data: {e}")
        return None

def create_embeddings_chroma(chunks, persist_directory="./embeddings"):
    """使用Chroma创建向量存储（修复事件循环问题）"""
    try:
        from langchain_community.vectorstores import Chroma
        from langchain_google_genai import GoogleGenerativeAIEmbeddings
        
        # 确保有事件循环
        try:
            loop = asyncio.get_event_loop()
        except RuntimeError:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)

        embeddings = GoogleGenerativeAIEmbeddings(
            model="models/text-embedding-004",
            google_api_key=os.getenv("GOOGLE_API_KEY")
        )
        
        vector_store = Chroma.from_documents(
            chunks, 
            embeddings, 
            persist_directory=persist_directory
        )
        print(f"Created embeddings in {persist_directory}")
        return vector_store
    except Exception as e:
        print(f"Error creating embeddings: {e}")
        return None

def load_embeddings_chroma(persist_directory="./embeddings"):
    """加载已存在的Chroma向量存储（修复事件循环问题）"""
    try:
        from langchain_community.vectorstores import Chroma
        from langchain_google_genai import GoogleGenerativeAIEmbeddings
        
        # 确保有事件循环
        try:
            loop = asyncio.get_event_loop()
        except RuntimeError:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)

        embeddings = GoogleGenerativeAIEmbeddings(
            model="models/text-embedding-004",
            google_api_key=os.getenv("GOOGLE_API_KEY")
        )

        vector_store = Chroma(
            persist_directory=persist_directory, 
            embedding_function=embeddings
        )
        print(f"Loaded embeddings from {persist_directory}")
        return vector_store
    except Exception as e:
        print(f"Error loading embeddings: {e}")
        return None

def get_documents_from_folder(folder_path="./docs"):
    """获取文档文件夹中的所有支持文件"""
    supported_extensions = ['.pdf', '.docx']
    documents = []
    
    if not os.path.exists(folder_path):
        print(f"Folder {folder_path} does not exist")
        return documents
    
    for filename in os.listdir(folder_path):
        if any(filename.lower().endswith(ext) for ext in supported_extensions):
            documents.append(os.path.join(folder_path, filename))
    
    return documents