# DocumentQA - 智能文档问答系统

DocumentQA 是一个基于 RAG(检索增强生成)架构的智能文档问答系统，使用 Google Gemini 大语言模型，能够对用户上传的 PDF 和 DOCX 文档进行智能问答。

## 功能亮点

- **多文档支持**：同时处理多个 PDF/DOCX 文档
- **智能问答**：使用 Google Gemini 模型理解并回答复杂问题
- **对话记忆**：支持多轮对话，理解上下文
- **本地向量存储**：使用 ChromaDB 存储文档嵌入向量
- **简洁界面**：Streamlit 构建的直观用户界面
- **中文优化**：针对中文文档优化的分块和检索策略

## 技术栈

| 组件 | 技术/库 |
|------|---------|
| 大语言模型 | Google Gemini (langchain_google_genai) |
| 向量数据库 | ChromaDB |
| 文档加载 | PyPDFLoader, Docx2txtLoader |
| 文本分块 | RecursiveCharacterTextSplitter |
| 前端框架 | Streamlit |
| 环境管理 | python-dotenv |
| 异步处理 | asyncio, nest_asyncio |

## 安装指南

### 前提条件

- Python 3.8+
- Google API Key

### 安装步骤

1. **克隆仓库**
   ```bash
   git clone 对应链接
   cd DocumentQA
   ```

2. **创建虚拟环境（推荐）**
   ```bash
   python -m venv venv
   source venv/bin/activate  # Linux/MacOS
   venv\Scripts\activate    # Windows
   ```

3. **安装依赖**
   ```bash
   pip install -r requirements.txt
   ```

4. **配置环境变量**
   创建 `.env` 文件并添加你的 Google API Key：
   ```env
   GOOGLE_API_KEY=your_api_key_here
   ```

## 使用说明

### 启动应用

```bash
streamlit run app.py
```

应用将在 http://localhost:8501 启动

### 操作流程

1. **上传文档**
   - 在左侧边栏上传 PDF 或 DOCX 文件（支持多选）
   - 点击"处理文档"按钮

2. **等待处理完成**
   - 系统将自动加载文档、分块并生成向量嵌入
   - 处理完成后会显示成功消息

3. **开始提问**
   - 在底部输入框输入你的问题
   - 系统将基于文档内容生成回答

4. **清空对话**
   - 点击"清空对话"按钮可重置对话历史

### 界面说明

1. **侧边栏**：文档管理区域
   - API Key 配置（首次使用）
   - 文档上传和处理
   - 已处理文档列表

2. **主聊天区**：问答交互区域
   - 消息历史显示
   - 问题输入框
   - 清空对话按钮

## 高级配置

### 自定义分块参数

在 `utils.py` 中修改 `chunk_data` 函数：

```python
def chunk_data(data, chunk_size=256, chunk_overlap=30):  # 减小分块大小
    ...
```

### 调整检索设置

在 `agent.py` 中修改检索参数：

```python
def setup_conversational_chain(self, k=8):  # 增加检索结果数量
    ...
```

### 模型选择

在 `agent.py` 中更换模型：

```python
def __init__(self, persist_directory="./embeddings", model="gemini-1.5-pro"):
    ...
```

## 常见问题

### Q: 处理文档时出现 API 错误怎么办？

A: 请检查：
- 确保 `.env` 文件中配置了正确的 Google API Key
- 确认 API Key 有足够的配额
- 检查网络连接是否正常

### Q: 系统无法正确回答文档中的问题怎么办？

A: 尝试以下解决方案：
- 在 `utils.py` 中减小 `chunk_size` 值（例如 256）
- 在 `agent.py` 中增加检索数量（k 值）
- 确保文档内容清晰可读（非扫描图片）

### Q: 如何重置整个系统？

A: 删除以下目录：

```bash
rm -rf ./docs      # 删除上传的文档
rm -rf ./embeddings # 删除向量数据库
```

## 项目结构

```
DocumentQA/
├── app.py                  # 主应用入口
├── agent.py                # 问答代理实现
├── utils.py                # 文档处理工具函数
├── requirements.txt        # 依赖列表
├── .env.example            # 环境变量示例
├── .gitignore
├── README.md
├── docs/                   # 文档存储目录（自动创建）
└── embeddings/             # 向量数据库存储目录（自动创建）
```

## 贡献指南

欢迎贡献代码！请遵循以下步骤：

1. Fork 本项目
2. 创建新分支 (`git checkout -b feature/your-feature`)
3. 提交修改 (`git commit -am 'Add some feature'`)
4. 推送分支 (`git push origin feature/your-feature`)
5. 创建 Pull Request

## 许可证

本项目采用 MIT 许可证。