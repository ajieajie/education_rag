# fast_edu_rag_with_cache.py
# 快速教育RAG原型 - 基于魔搭社区（带PDF解析缓存功能）
# 安装依赖: pip install openai sentence-transformers chromadb pypdf

import os
import traceback
import hashlib
import json
from typing import List, Dict
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings
from pypdf import PdfReader
from openai import OpenAI  # 使用OpenAI SDK替代requests

# ==================== 缓存配置 ====================
CACHE_DIR = "./pdf_parse_cache"  # 缓存目录
os.makedirs(CACHE_DIR, exist_ok=True)  # 确保缓存目录存在

# ==================== 配置区（魔搭API） ====================
MODELSCOPE_API_TOKEN = "ms-cdf0282d-371d-4608-a15d-a46f0e061794"  # 替换成你的Token！
MODELSCOPE_MODEL = "Qwen/Qwen3-8B"  # 可更换为魔搭上其他模型，如 "Qwen/Qwen3-72B-Instruct"
LOCAL_EMBED_MODEL_PATH = r"C:\Users\Lenovo\PycharmProjects\PythonProject1\my_models\BAAI\bge-base-zh-v1___5"  # 本地嵌入模型路径
ENABLE_THINKING = True  # 是否启用思维链功能
THINKING_BUDGET = None  # 思维链tokens预算，如 4096，None表示不限制


def get_pdf_hash(pdf_path: str) -> str:
    """
    生成PDF文件的唯一哈希值，用于缓存标识
    :param pdf_path: PDF文件路径
    :return: 文件哈希值
    """
    try:
        # 打开文件并读取内容
        with open(pdf_path, 'rb') as f:
            content = f.read()
        # 使用SHA256生成哈希值
        hash_obj = hashlib.sha256(content)
        return hash_obj.hexdigest()
    except Exception as e:
        print(f"[缓存] 生成PDF哈希失败: {e}")
        # 如果无法读取文件，使用文件名和修改时间生成哈希
        file_name = os.path.basename(pdf_path)
        file_mtime = os.path.getmtime(pdf_path)
        hash_input = f"{file_name}_{file_mtime}"
        return hashlib.sha256(hash_input.encode()).hexdigest()


def load_cached_chunks(pdf_path: str) -> List[Dict]:
    """
    加载缓存的PDF解析结果
    :param pdf_path: PDF文件路径
    :return: 解析后的文本块列表，空列表表示没有缓存
    """
    try:
        pdf_hash = get_pdf_hash(pdf_path)
        cache_file = os.path.join(CACHE_DIR, f"{pdf_hash}.json")
        
        if os.path.exists(cache_file):
            print(f"[缓存] 找到缓存文件: {cache_file}")
            with open(cache_file, 'r', encoding='utf-8') as f:
                chunks = json.load(f)
            print(f"[缓存] 加载成功，共 {len(chunks)} 个文本块")
            return chunks
        return []
    except Exception as e:
        print(f"[缓存] 加载失败: {e}")
        return []


def save_cached_chunks(pdf_path: str, chunks: List[Dict]):
    """
    保存PDF解析结果到缓存文件
    :param pdf_path: PDF文件路径
    :param chunks: 解析后的文本块列表
    """
    try:
        pdf_hash = get_pdf_hash(pdf_path)
        cache_file = os.path.join(CACHE_DIR, f"{pdf_hash}.json")
        
        with open(cache_file, 'w', encoding='utf-8') as f:
            json.dump(chunks, f, ensure_ascii=False, indent=2)
        print(f"[缓存] 保存成功: {cache_file}")
    except Exception as e:
        print(f"[缓存] 保存失败: {e}")


# ==================== 第一层：数据层（知识库构建） ====================
class KnowledgeBaseBuilder:
    def __init__(self, persist_dir="./edu_kb"):
        # 初始化嵌入模型（使用本地模型）
        print(f"[1] 正在加载本地嵌入模型: {LOCAL_EMBED_MODEL_PATH}...")

        # 检查模型路径是否存在
        if not os.path.exists(LOCAL_EMBED_MODEL_PATH):
            print(f"警告: 本地嵌入模型路径 '{LOCAL_EMBED_MODEL_PATH}' 不存在!")
            print("请先下载模型: python download_embed_model.py")
            print("或使用在线模型: 将 LOCAL_EMBED_MODEL_PATH 设置为 'BAAI/bge-base-zh-v1.5'")
            raise FileNotFoundError(f"嵌入模型路径不存在: {LOCAL_EMBED_MODEL_PATH}")

        try:
            self.embed_model = SentenceTransformer(LOCAL_EMBED_MODEL_PATH)
            print(f"[1] 本地嵌入模型加载成功: {self.embed_model.device}")
        except Exception as e:
            print(f"[1] 模型加载失败: {e}")
            # 尝试从名称加载（如果没有本地模型，会从网络下载）
            print("尝试从名称加载模型...")
            self.embed_model = SentenceTransformer("BAAI/bge-base-zh-v1.5")
            print(f"[1] 网络嵌入模型加载成功: {self.embed_model.device}")

        # 初始化向量数据库（存储和检索向量）
        self.client = chromadb.Client(Settings(persist_directory=persist_dir, is_persistent=True))
        self.collection = self.client.get_or_create_collection(
            name="teaching_materials",
            metadata={"hnsw:space": "cosine"}  # 使用余弦相似度
        )
        print(f"[1] 知识库初始化完成，存储路径: {persist_dir}")

    def process_pdf(self, pdf_path: str) -> List[Dict]:
        """解析PDF文件，提取文本并分块（带缓存功能）"""
        if not os.path.exists(pdf_path):
            print(f"错误: PDF文件不存在: {pdf_path}")
            return []

        # 检查缓存
        cached_chunks = load_cached_chunks(pdf_path)
        if cached_chunks:
            return cached_chunks

        # 缓存不存在，解析PDF
        print(f"[解析] 正在解析PDF: {pdf_path}")
        reader = PdfReader(pdf_path)
        chunks = []
        for page_num, page in enumerate(reader.pages):
            text = page.extract_text()
            if text.strip():
                # 简单按段落或固定长度分块（可按需优化）
                sentences = text.split('。')
                temp_chunk = ""
                for s in sentences:
                    if len(temp_chunk) + len(s) > 300:  # 每块约300字
                        if temp_chunk:
                            chunks.append({
                                "text": temp_chunk.strip(),
                                "metadata": {"source": os.path.basename(pdf_path), "page": page_num + 1,
                                             "full_path": pdf_path}
                            })
                        temp_chunk = s + "。"
                    else:
                        temp_chunk += s + "。"
                if temp_chunk.strip():
                    chunks.append({
                        "text": temp_chunk.strip(),
                        "metadata": {"source": os.path.basename(pdf_path), "page": page_num + 1, "full_path": pdf_path}
                    })
        print(f"[解析] 共提取 {len(chunks)} 个文本块")
        
        # 保存缓存
        save_cached_chunks(pdf_path, chunks)
        
        return chunks

    def add_documents(self, docs: List[Dict]):
        """将文档块向量化并存入数据库"""
        if not docs:
            return

        texts = [doc["text"] for doc in docs]
        metadatas = [doc["metadata"] for doc in docs]

        # 生成向量
        print(f"[2] 正在生成文本向量（共 {len(texts)} 块）...")
        try:
            embeddings = self.embed_model.encode(texts, normalize_embeddings=True).tolist()

            # 存入ChromaDB
            ids = [f"chunk_{i}_{hash(text[:50])}" for i, text in enumerate(texts)]
            self.collection.add(
                embeddings=embeddings,
                documents=texts,
                metadatas=metadatas,
                ids=ids
            )
            print(f"[2] 知识库更新完成，已存入 {len(texts)} 个文档块。")
        except Exception as e:
            print(f"[2] 向量生成失败: {e}")
            raise

    def search_similar(self, query: str, top_k: int = 5) -> List[Dict]:
        """直接搜索相似内容（用于调试）"""
        query_embedding = self.embed_model.encode([query], normalize_embeddings=True).tolist()[0]
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances"]
        )

        search_results = []
        if results['documents']:
            for i, (doc, meta, dist) in enumerate(zip(results['documents'][0],
                                                      results['metadatas'][0],
                                                      results['distances'][0])):
                search_results.append({
                    "text": doc,
                    "metadata": meta,
                    "similarity": 1 - dist  # 余弦距离转为相似度
                })

        return search_results


# ==================== 第二层：RAG引擎层 ====================
class RAGEducationalAssistant:
    def __init__(self, kb_builder: KnowledgeBaseBuilder):
        self.kb = kb_builder

        # 初始化 OpenAI 客户端（兼容 ModelScope API）
        if not MODELSCOPE_API_TOKEN:
            print("警告: 未设置 ModelScope API Token!")

        self.client = OpenAI(
            base_url='https://api-inference.modelscope.cn/v1',
            api_key=MODELSCOPE_API_TOKEN,
        )

        # 配置思维链参数
        self.extra_body = {
            "enable_thinking": ENABLE_THINKING,
        }
        if THINKING_BUDGET:
            self.extra_body["thinking_budget"] = THINKING_BUDGET

    def retrieve(self, query: str, top_k: int = 3) -> tuple:
        """检索最相关的知识片段"""
        # 将问题也转为向量
        try:
            query_embedding = self.kb.embed_model.encode([query], normalize_embeddings=True).tolist()[0]
        except Exception as e:
            print(f"[RAG] 查询编码失败: {e}")
            return [], []

        # 在向量数据库中搜索
        results = self.kb.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances"]
        )

        retrieved_docs = results['documents'][0] if results['documents'] else []
        sources = results['metadatas'][0] if results['metadatas'] else []
        distances = results['distances'][0] if results['distances'] else []

        print(f"[RAG] 检索到 {len(retrieved_docs)} 个相关片段")
        for i, (doc, meta, dist) in enumerate(zip(retrieved_docs[:2], sources[:2], distances[:2])):
            similarity = 1 - dist  # 余弦距离转为相似度
            print(
                f"    片段{i + 1} (相似度: {similarity:.3f}, 来源: {meta.get('source', '未知')} P{meta.get('page', '?')}): {doc[:80]}...")

        return retrieved_docs, sources

    def generate_with_context(self, query: str, context_docs: List[str], sources: List) -> str:
        """结合检索到的上下文，调用大模型生成答案（支持思维链显示）"""
        if not context_docs:
            return "检索到的内容为空，无法生成答案。"

        # 构建增强的提示词
        context_str = "\n\n--- 参考资料 ---\n"
        for i, (doc, meta) in enumerate(zip(context_docs, sources)):
            source_name = meta.get('source', '未知')
            page_num = meta.get('page', '?')
            context_str += f"[资料{i + 1}] (来自: {source_name} 第{page_num}页): {doc}\n"

        system_prompt = """你是一位专业的教学助手。请严格根据提供的参考资料回答问题。
回答要求：
1. 答案必须基于参考资料，未提及的内容不要杜撰。
2. 解释要清晰、准确，适合学生理解。
3. 在答案末尾，用【参考】注明所依据的资料编号。
4. 如果参考资料不足以回答问题，请如实告知。
5. 如果参考资料中有冲突信息，请指出并说明。
"""

        print(f"[RAG] 正在调用模型 {MODELSCOPE_MODEL} 生成答案...")
        if ENABLE_THINKING:
            print(f"[思维链] 正在思考...")

        try:
            # 使用 OpenAI SDK 流式调用
            response = self.client.chat.completions.create(
                model=MODELSCOPE_MODEL,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": f"问题：{query}\n{context_str}\n请根据以上资料回答："}
                ],
                stream=True,
                temperature=0.3,
                max_tokens=1000,
                extra_body=self.extra_body
            )

            # 处理流式响应，显示思维链和最终答案
            done_thinking = False
            full_answer = ""
            thinking_content = ""

            for chunk in response:
                if chunk.choices:
                    thinking_chunk = chunk.choices[0].delta.reasoning_content or ""
                    answer_chunk = chunk.choices[0].delta.content or ""

                    # 显示思维链
                    if thinking_chunk and not done_thinking:
                        print(thinking_chunk, end='', flush=True)
                        thinking_content += thinking_chunk

                    # 显示最终答案
                    elif answer_chunk:
                        if not done_thinking and ENABLE_THINKING:
                            print('\n\n=== 最终答案 ===\n')
                            done_thinking = True
                        print(answer_chunk, end='', flush=True)
                        full_answer += answer_chunk

            print()  # 换行

            return full_answer

        except Exception as e:
            print(f"[错误] 调用API失败: {e}")
            traceback.print_exc()
            return f"[错误] 调用API失败: {type(e).__name__}: {str(e)}"

    def ask(self, question: str) -> str:
        """问答主接口"""
        print(f"\n[Q] 学生提问: {question}")

        # 1. 检索
        context_docs, sources = self.retrieve(question)
        if not context_docs:
            return "未在知识库中找到相关信息。"

        # 2. 生成
        answer = self.generate_with_context(question, context_docs, sources)
        return answer


# ==================== 辅助函数：下载嵌入模型 ====================
def download_embed_model():
    """下载嵌入模型到本地"""
    import shutil

    model_name = "BAAI/bge-base-zh-v1.5"
    local_path = "./models/bge-base-zh-v1.5"

    print(f"正在下载嵌入模型: {model_name}")
    print("这可能需要几分钟，请耐心等待...")

    try:
        # 创建模型目录
        os.makedirs("./models", exist_ok=True)

        # 下载模型
        print("开始下载...")
        model = SentenceTransformer(model_name)

        # 保存到本地
        print(f"保存模型到: {local_path}")
        model.save(local_path)

        print("下载完成！")
        print(f"模型已保存到: {local_path}")
        print(f"您可以将 LOCAL_EMBED_MODEL_PATH 设置为: '{local_path}'")

        return True
    except Exception as e:
        print(f"下载失败: {e}")
        return False


# ==================== 主程序：从这里开始运行 ====================
if __name__ == "__main__":
    import sys
    from datetime import datetime

    print("=" * 60)
    print("快速教育RAG系统 - 本地嵌入模型版（带PDF缓存）")
    print("=" * 60)

    # 检查是否需要下载模型
    if len(sys.argv) > 1 and sys.argv[1] == "--download-model":
        download_embed_model()
        sys.exit(0)

    # 第一步：初始化知识库构建器
    try:
        kb_builder = KnowledgeBaseBuilder()
    except Exception as e:
        print(f"初始化失败: {e}")
        print("\n如果是因为本地模型不存在，可以运行以下命令下载:")
        print("  python fast_edu_rag_with_cache.py --download-model")
        print("或修改 LOCAL_EMBED_MODEL_PATH 使用在线模型")
        sys.exit(1)

    # 第二步：处理教学资料
    print("\n[步骤1] 准备处理教学资料")

    # 检查是否有PDF文件
    pdf_files = []
    if os.path.exists("materials"):
        # 从materials文件夹中查找PDF
        for file in os.listdir("materials"):
            if file.lower().endswith(".pdf"):
                pdf_files.append(os.path.join("materials", file))

    if not pdf_files:
        print("未找到PDF文件，将在当前目录查找...")
        # 在当前目录查找
        for file in os.listdir("."):
            if file.lower().endswith(".pdf"):
                pdf_files.append(file)

    if pdf_files:
        print(f"找到 {len(pdf_files)} 个PDF文件:")
        for i, pdf in enumerate(pdf_files):
            print(f"  {i + 1}. {pdf}")

        # 处理所有PDF文件
        all_docs = []
        for pdf_file in pdf_files:
            docs = kb_builder.process_pdf(pdf_file)
            all_docs.extend(docs)

        if all_docs:
            kb_builder.add_documents(all_docs)
        else:
            print("警告: 未从PDF中提取到任何文本内容")
            print("请检查PDF文件是否可读，或尝试其他PDF文件")
    else:
        print("警告: 未找到任何PDF文件!")
        print("请将教学PDF文件放在当前目录或 'materials/' 文件夹中")
        print("或者手动指定PDF路径:")

        # 手动输入PDF路径
        while True:
            pdf_path = input("请输入PDF文件路径(或输入'skip'跳过): ").strip()
            if pdf_path.lower() == 'skip':
                print("跳过文档添加，知识库为空")
                break
            elif os.path.exists(pdf_path):
                docs = kb_builder.process_pdf(pdf_path)
                if docs:
                    kb_builder.add_documents(docs)
                    break
                else:
                    print("未能从该PDF提取内容，请尝试其他文件")
            else:
                print("文件不存在，请重新输入")

    # 第三步：初始化RAG助手
    print("\n[步骤2] 初始化RAG助手")
    try:
        assistant = RAGEducationalAssistant(kb_builder)
        print("RAG助手初始化成功!")
    except Exception as e:
        print(f"RAG助手初始化失败: {e}")
        print("请检查 ModelScope API Token 是否正确设置")
        sys.exit(1)

    # 第四步：开始问答测试
    print("\n" + "=" * 60)
    print("RAG教学助手已启动！")
    print("命令:")
    print("  exit/退出 - 退出程序")
    print("  search [关键词] - 直接搜索知识库")
    print("  test - 测试默认问题")
    print("=" * 60)

    # 测试问题
    test_questions = [
        "什么是机器学习？",
        "解释一下神经网络的基本原理",
        "什么是过拟合？如何避免？"
    ]

    while True:
        user_input = input("\n请输入问题或命令: ").strip()

        if user_input.lower() in ['exit', '退出']:
            print("感谢使用，再见！")
            break
        elif user_input.lower() == 'test':
            print("执行测试问题...")
            for i, question in enumerate(test_questions):
                print(f"\n测试问题 {i + 1}: {question}")
                answer = assistant.ask(question)
                print(f"\n测试完成。")
            continue
        elif user_input.lower().startswith('search '):
            keyword = user_input[7:].strip()
            if keyword:
                print(f"搜索关键词: {keyword}")
                results = kb_builder.search_similar(keyword, top_k=3)
                if results:
                    for i, result in enumerate(results):
                        print(f"\n搜索结果 {i + 1}:")
                        print(f"  相似度: {result['similarity']:.3f}")
                        print(f"  来源: {result['metadata'].get('source', '未知')} 第{result['metadata'].get('page', '?')}页")
                        print(f"  内容: {result['text'][:200]}...")
                else:
                    print("未找到相关内容")
            continue
        elif not user_input:
            continue

        # 正常问答
        answer = assistant.ask(user_input)
