import os
from langchain.chains import RetrievalQA, ConversationalRetrievalChain
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.memory import ConversationBufferMemory
from langchain.prompts import ChatPromptTemplate, HumanMessagePromptTemplate, SystemMessagePromptTemplate
from utils import load_embeddings_chroma

class DocumentQAAgent:
    def __init__(self, persist_directory="./embeddings", model="gemini-1.5-flash"):
        """
        初始化DocumentQA Agent
        """
        self.persist_directory = persist_directory
        self.model = model
        self.vector_store = None
        self.qa_chain = None
        self.conversational_chain = None
        
        # 初始化LLM
        self.llm = ChatGoogleGenerativeAI(
            model=self.model,
            temperature=0.7,
            google_api_key=os.getenv("GOOGLE_API_KEY"),
            convert_system_message_to_human=True
        )
        
    def load_vector_store(self):
        """
        加载向量存储
        """
        self.vector_store = load_embeddings_chroma(self.persist_directory)
        if self.vector_store is None:
            raise ValueError("无法加载向量存储，请先创建embeddings")
        return self.vector_store
    
    def setup_qa_chain(self, k=3):
        """
        设置简单的QA链
        """
        if self.vector_store is None:
            self.load_vector_store()
            
        retriever = self.vector_store.as_retriever(
            search_type="similarity", 
            search_kwargs={"k": k}
        )
        
        self.qa_chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",
            retriever=retriever,
            verbose=True
        )
        
        return self.qa_chain
    
    def setup_conversational_chain(self, k=5):
        """
        设置对话式QA链
        """
        if self.vector_store is None:
            self.load_vector_store()
            
        retriever = self.vector_store.as_retriever(
            search_type="similarity", 
            search_kwargs={"k": k}
        )
        
        memory = ConversationBufferMemory(
            memory_key="chat_history", 
            return_messages=True
        )
        
        # 自定义prompt模板
        system_template = """
        你是一个专业的文档问答助手。请基于提供的上下文信息回答用户的问题。
        如果上下文中没有相关信息，请诚实地说明你不知道答案。

        上下文信息:
        {context}
        """
        
        user_template = """
        问题: {question}
        聊天历史: {chat_history}
        """
        
        messages = [
            SystemMessagePromptTemplate.from_template(system_template),
            HumanMessagePromptTemplate.from_template(user_template)
        ]
        
        qa_prompt = ChatPromptTemplate.from_messages(messages)
        
        self.conversational_chain = ConversationalRetrievalChain.from_llm(
            llm=self.llm,
            retriever=retriever,
            memory=memory,
            chain_type="stuff",
            combine_docs_chain_kwargs={"prompt": qa_prompt},
            verbose=True
        )
        
        return self.conversational_chain
    
    def ask_question(self, question, use_conversation=True):
        """
        询问问题
        """
        if use_conversation:
            if self.conversational_chain is None:
                self.setup_conversational_chain()
            result = self.conversational_chain.invoke({"question": question})
            return result["answer"]
        else:
            if self.qa_chain is None:
                self.setup_qa_chain()
            return self.qa_chain.run(question)
    
    def clear_memory(self):
        """
        清空对话记忆
        """
        if self.conversational_chain and hasattr(self.conversational_chain, 'memory'):
            self.conversational_chain.memory.clear()

# 使用示例
if __name__ == "__main__":
    # 创建agent实例
    agent = DocumentQAAgent()
    
    try:
        # 加载向量存储
        agent.load_vector_store()
        
        # 设置对话链
        agent.setup_conversational_chain()
        
        # 询问问题
        while True:
            question = input("\n请输入您的问题（输入'quit'退出）: ")
            if question.lower() in ['quit', 'exit', '退出']:
                break
                
            answer = agent.ask_question(question)
            print(f"\n答案: {answer}")
            
    except Exception as e:
        print(f"错误: {e}")
        print("请先运行文档处理脚本创建embeddings")