import streamlit as st
import os
import time
import tempfile
from fast_edu_rag_with_cache import KnowledgeBaseBuilder, RAGEducationalAssistant
from fast_edu_rag_with_cache import load_cached_chunks, save_cached_chunks

# 页面配置
st.set_page_config(
    page_title="教育RAG问答系统",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 自定义CSS
st.markdown("""
<style>
    .main-header {
        text-align: center;
        color: #2c3e50;
        margin-bottom: 2rem;
    }
    .upload-section {
        background-color: #f8f9fa;
        padding: 1.5rem;
        border-radius: 8px;
        margin-bottom: 2rem;
    }
    .qa-section {
        background-color: #f8f9fa;
        padding: 1.5rem;
        border-radius: 8px;
    }
    .answer-box {
        background-color: #e8f4f8;
        padding: 1.5rem;
        border-radius: 8px;
        margin-top: 1rem;
    }
    .source-info {
        color: #6c757d;
        font-size: 0.9rem;
        margin-top: 1rem;
    }
</style>
""", unsafe_allow_html=True)

# 初始化会话状态
if "kb_builder" not in st.session_state:
    st.session_state.kb_builder = KnowledgeBaseBuilder()
    st.session_state.assistant = RAGEducationalAssistant(st.session_state.kb_builder)
    st.session_state.processed_files = []
    st.session_state.qa_history = []

# 主标题
st.markdown("<h1 class='main-header'>📚 教育RAG问答系统</h1>", unsafe_allow_html=True)

# 侧边栏
with st.sidebar:
    st.header("系统状态")
    st.info(f"已处理文件数: {len(st.session_state.processed_files)}")
    st.info(f"问答历史: {len(st.session_state.qa_history)} 条")
    
    st.header("使用说明")
    st.markdown("""
    1. 在左侧上传PDF文件
    2. 等待文件处理完成
    3. 在右侧输入问题
    4. 查看AI生成的答案
    
    **注意事项：**
    - 支持多个PDF文件上传
    - 已处理的文件会被缓存
    - 答案会显示引用来源
    """)
    
    if st.button("清除历史", type="secondary"):
        st.session_state.qa_history = []
        st.rerun()

# 主内容区 - 两列布局
col1, col2 = st.columns([1, 1])

# 第一列：文件上传和处理
with col1:
    st.header("📁 上传教学资料")
    
    with st.container():
        st.markdown("<div class='upload-section'>", unsafe_allow_html=True)
        
        # 文件上传组件
        uploaded_files = st.file_uploader(
            "选择PDF文件",
            type="pdf",
            accept_multiple_files=True,
            help="支持同时上传多个PDF文件"
        )
        
        if uploaded_files:
            # 显示上传的文件列表
            st.subheader("已上传文件:")
            for file in uploaded_files:
                st.write(f"- {file.name}")
            
            # 处理按钮
            if st.button("开始处理", type="primary", use_container_width=True):
                with st.spinner("正在处理PDF文件..."):
                    total_chunks = 0
                    
                    for file in uploaded_files:
                        if file.name in st.session_state.processed_files:
                            st.warning(f"{file.name} 已处理过，跳过")
                            continue
                        
                        # 保存上传的文件到临时目录
                        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                            tmp.write(file.getbuffer())
                            temp_file_path = tmp.name
                        
                        try:
                            # 处理PDF
                            chunks = st.session_state.kb_builder.process_pdf(temp_file_path)
                            total_chunks += len(chunks)
                            
                            # 添加到知识库
                            if chunks:
                                st.session_state.kb_builder.add_documents(chunks)
                                st.session_state.processed_files.append(file.name)
                                st.success(f"✅ {file.name} 处理完成，提取 {len(chunks)} 个文本块")
                        finally:
                            # 清理临时文件
                            os.unlink(temp_file_path)
                    
                    st.info(f"🎉 所有文件处理完成，共提取 {total_chunks} 个文本块")
        
        st.markdown("</div>", unsafe_allow_html=True)

# 第二列：问答区域
with col2:
    st.header("❓ 提问")
    
    with st.container():
        st.markdown("<div class='qa-section'>", unsafe_allow_html=True)
        
        # 问题输入
        question = st.text_input(
            "请输入您的问题",
            placeholder="例如：什么是机器学习？",
            help="输入您想了解的问题"
        )
        
        # 提问按钮
        if st.button("获取答案", type="primary", use_container_width=True):
            if not question.strip():
                st.error("请输入问题")
            elif not st.session_state.processed_files:
                st.error("请先上传并处理PDF文件")
            else:
                with st.spinner("正在生成答案..."):
                    # 调用RAG助手获取答案
                    answer = st.session_state.assistant.ask(question)
                    
                    # 保存到历史记录
                    st.session_state.qa_history.append({
                        "question": question,
                        "answer": answer,
                        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
                    })
        
        st.markdown("</div>", unsafe_allow_html=True)
    
    # 显示问答历史
    if st.session_state.qa_history:
        st.header("📝 问答历史")
        
        for i, qa in enumerate(reversed(st.session_state.qa_history)):
            with st.expander(f"问题 {len(st.session_state.qa_history) - i}: {qa['question'][:50]}..."):
                st.markdown(f"**问题：** {qa['question']}")
                st.markdown(f"**答案：** {qa['answer']}")
                st.markdown(f"**时间：** {qa['timestamp']}")
