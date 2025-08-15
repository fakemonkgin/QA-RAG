import streamlit as st
import os
from agent import DocumentQAAgent
from utils import (
    load_document, chunk_data, create_embeddings_chroma, 
    get_documents_from_folder
)

def main():
    st.set_page_config(
        page_title="DocumentQA - 智能文档问答",
        page_icon="📚",
        layout="wide"
    )
    
    st.title("📚 DocumentQA - 智能文档问答系统")
    st.markdown("基于Google Gemini的文档智能问答助手")
    
    # 检查API Key是否已配置
    if not os.getenv("GOOGLE_API_KEY"):
        st.error("❌ Google API Key未配置！")
        st.info("""
        请按以下方式之一配置API Key：
        1. 创建.env文件并添加: `GOOGLE_API_KEY=your-key`
        2. 运行前设置环境变量: `export GOOGLE_API_KEY=your-key`
        3. 部署时使用平台密钥管理功能
        """)
        st.stop()
    
    # 初始化状态
    if "processed" not in st.session_state:
        st.session_state.processed = False
    if "success_message" not in st.session_state:
        st.session_state.success_message = None
    
    # 侧边栏
    with st.sidebar:
        st.header("📄 文档管理")
        
        # 显示成功消息（如果有）
        if st.session_state.success_message:
            st.success(st.session_state.success_message)
        
        # 文件上传
        uploaded_files = st.file_uploader(
            "上传文档", 
            accept_multiple_files=True,
            type=['pdf', 'docx'],
            help="支持PDF和DOCX格式"
        )
        
        # 处理上传的文件
        if uploaded_files and st.button("处理文档"):
            with st.spinner("处理文档中..."):
                try:
                    # 保存上传的文件
                    docs_dir = "./docs"
                    os.makedirs(docs_dir, exist_ok=True)
                    
                    all_data = []
                    for uploaded_file in uploaded_files:
                        file_path = os.path.join(docs_dir, uploaded_file.name)
                        with open(file_path, "wb") as f:
                            f.write(uploaded_file.getbuffer())
                        
                        # 加载文档
                        data = load_document(file_path)
                        if data:
                            all_data.extend(data)
                    
                    if all_data:
                        # 分块
                        chunks = chunk_data(all_data, chunk_size=512, chunk_overlap=50)
                        
                        # 创建embeddings
                        vector_store = create_embeddings_chroma(chunks)
                        
                        if vector_store:
                            # 设置成功消息和状态
                            st.session_state.success_message = f"✅ 成功处理 {len(uploaded_files)} 个文档！"
                            st.session_state.processed = True
                            # 重置agent以加载新文档
                            st.session_state.agent = None
                        else:
                            st.error("创建向量存储失败")
                    else:
                        st.error("无法加载文档内容")
                        
                except Exception as e:
                    st.error(f"处理文档时出错: {e}")
        
        # 显示已有文档
        docs = get_documents_from_folder("./docs")
        if docs:
            st.subheader("📋 已有文档")
            for doc in docs:
                st.text(f"• {os.path.basename(doc)}")
    
    # 主界面
    if not os.path.exists("./embeddings") or not os.listdir("./embeddings"):
        st.warning("⚠️ 请先上传并处理文档！")
        st.info("👈 请在左侧上传PDF或DOCX文件，然后点击'处理文档'按钮")
        return
    
    # 初始化聊天历史
    if "messages" not in st.session_state:
        st.session_state.messages = []
    
    # 初始化或重置agent
    if "agent" not in st.session_state or st.session_state.agent is None:
        try:
            st.session_state.agent = DocumentQAAgent()
            st.session_state.agent.load_vector_store()
            st.session_state.agent.setup_conversational_chain()
            st.toast("文档加载完成，可以开始提问了！", icon="✅")
        except Exception as e:
            st.error(f"初始化失败: {e}")
            return
    
    # 显示聊天历史
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    
    # 聊天输入
    if prompt := st.chat_input("请输入您的问题..."):
        # 显示用户消息
        st.chat_message("user").markdown(prompt)
        st.session_state.messages.append({"role": "user", "content": prompt})
        
        # 生成回复
        with st.chat_message("assistant"):
            with st.spinner("思考中..."):
                try:
                    response = st.session_state.agent.ask_question(prompt)
                    st.markdown(response)
                    st.session_state.messages.append({"role": "assistant", "content": response})
                except Exception as e:
                    error_msg = f"抱歉，处理您的问题时出现错误: {e}"
                    st.error(error_msg)
                    st.session_state.messages.append({"role": "assistant", "content": error_msg})
    
    # 清空对话按钮
    if st.button("🗑️ 清空对话"):
        st.session_state.messages = []
        if st.session_state.agent:
            st.session_state.agent.clear_memory()
        st.toast("对话历史已清空", icon="🗑️")

if __name__ == "__main__":
    main()