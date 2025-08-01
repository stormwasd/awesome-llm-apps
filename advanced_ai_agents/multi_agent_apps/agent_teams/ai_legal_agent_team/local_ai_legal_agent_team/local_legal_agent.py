import streamlit as st
from agno.agent import Agent
from agno.knowledge.pdf import PDFKnowledgeBase, PDFReader
from agno.vectordb.milvus import Milvus
from agno.models.ollama import Ollama
from agno.embedder.ollama import OllamaEmbedder
import tempfile
import os
import re
import uuid
import time
import threading
from typing import Optional, List

def filter_think_tags(content):
    """过滤掉内容中的<think>标签"""
    if not content:
        return content
    # 移除所有<think>...</think>标签及其内容
    filtered = re.sub(r'<think>.*?</think>', '', content, flags=re.DOTALL)
    # 移除所有<think>标签（没有结束标签的情况）
    filtered = re.sub(r'<think>.*', '', filtered, flags=re.DOTALL)
    # 清理多余的空行
    filtered = re.sub(r'\n\s*\n\s*\n', '\n\n', filtered)
    return filtered.strip()

def init_session_state():
    if 'vector_db' not in st.session_state:
        st.session_state.vector_db = None
    if 'legal_team' not in st.session_state:
        st.session_state.legal_team = None
    if 'knowledge_base' not in st.session_state:
        st.session_state.knowledge_base = None
    if 'legal_knowledge_base' not in st.session_state:
        st.session_state.legal_knowledge_base = None
    if 'temp_collections' not in st.session_state:
        st.session_state.temp_collections = []

def init_milvus():
    """Initialize local Milvus vector database"""
    return Milvus(
        collection="legal_knowledge",
        uri="http://localhost:19530",
        embedder=OllamaEmbedder(id="qwen3:8b")
    )

def init_legal_knowledge_base():
    """Initialize legal knowledge base for storing legal documents"""
    return Milvus(
        collection="legal_documents",
        uri="http://localhost:19530",
        embedder=OllamaEmbedder(id="qwen3:8b")
    )

def process_document(uploaded_file) -> tuple[PDFKnowledgeBase, str]:
    """
    Process document using independent temporary collection
    
    Returns:
        tuple: (knowledge_base, collection_name)
    """
    # Generate unique collection name
    timestamp = int(time.time())
    unique_id = uuid.uuid4().hex[:8]
    collection_name = f"legal_analysis_{timestamp}_{unique_id}"
    
    # 获取文件名（不含扩展名）用于引用标注
    file_name = os.path.splitext(uploaded_file.name)[0]
    
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_file_path = os.path.join(temp_dir, uploaded_file.name)
        with open(temp_file_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        try:
            st.write("处理文件中...")
            
            # Create independent temporary vector database
            temp_vector_db = Milvus(
                collection=collection_name,
                uri="http://localhost:19530",
                embedder=OllamaEmbedder(id="qwen3:8b")
            )
            
            # Create knowledge base with temporary collection
            knowledge_base = PDFKnowledgeBase(
                path=temp_dir,
                vector_db=temp_vector_db,
                reader=PDFReader(chunk=True),
                recreate_vector_db=True  # 确保重新创建，避免重复
            )
            
            st.write("加载文档内容...")
            knowledge_base.load()
            
            # Verify knowledge base
            st.write("验证文档内容...")
            test_results = knowledge_base.search("test")
            if not test_results:
                raise Exception("Document processing failed")
                
            st.write("文档处理完成!")
            
            # Track temporary collection for cleanup
            if 'temp_collections' not in st.session_state:
                st.session_state.temp_collections = []
            st.session_state.temp_collections.append(collection_name)
            
            # 存储文件名用于引用标注
            if 'current_file_name' not in st.session_state:
                st.session_state.current_file_name = file_name
            else:
                st.session_state.current_file_name = file_name
            
            return knowledge_base, collection_name
            
        except Exception as e:
            # Cleanup on error
            try:
                temp_vector_db.drop()
            except:
                pass
            raise Exception(f"Error processing document: {str(e)}")

def cleanup_temp_collections():
    """Clean up temporary collections"""
    if 'temp_collections' not in st.session_state:
        return
    
    for collection_name in st.session_state.temp_collections:
        try:
            # Create temporary vector db to drop collection
            temp_vector_db = Milvus(
                collection=collection_name,
                uri="http://localhost:19530",
                embedder=OllamaEmbedder(id="qwen3:8b")
            )
            temp_vector_db.drop()  # 使用drop方法而不是delete_collection
        except Exception as e:
            st.warning(f"清理临时集合 {collection_name} 时出错: {str(e)}")
    
    st.session_state.temp_collections = []

def add_to_legal_knowledge_base(uploaded_file, legal_kb: Milvus):
    """Add legal document to knowledge base for future reference"""
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_file_path = os.path.join(temp_dir, uploaded_file.name)
        with open(temp_file_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        try:
            st.write("添加到法律知识库...")
            # Add to legal knowledge base
            knowledge_base = PDFKnowledgeBase(
                path=temp_dir,
                vector_db=legal_kb,
                reader=PDFReader(chunk=True),
                recreate_vector_db=False  # Don't recreate, add to existing
            )
            
            st.write("存储到知识库...")
            knowledge_base.load()
            
            st.write("法律文档已添加到知识库!")
            return True
            
        except Exception as e:
            raise Exception(f"Error adding to legal knowledge base: {str(e)}")

def main():
    st.set_page_config(page_title="本地AI法律文档分析器", layout="wide")
    init_session_state()

    st.title("本地AI法律代理团队")

    # Initialize local Milvus
    if not st.session_state.vector_db:
        try:
            st.session_state.vector_db = init_milvus()
            st.success("✅ 已连接到本地Milvus数据库！")
        except Exception as e:
            st.error(f"❌ 连接Milvus失败: {str(e)}")
            return

    # Initialize legal knowledge base
    if not st.session_state.legal_knowledge_base:
        try:
            st.session_state.legal_knowledge_base = init_legal_knowledge_base()
        except Exception as e:
            st.error(f"❌ 初始化法律知识库失败: {str(e)}")
            return

    # 创建标签页
    tab1, tab2 = st.tabs(["📄 文档分析", "📚 知识库管理"])
    
    with tab1:
        st.header("📄 文档分析")
        
        # 分析模式选择
        analysis_mode = st.radio(
            "选择分析模式",
            ["仅使用模型知识", "引用法律知识库"],
            help="仅使用模型知识：基于AI模型的训练知识进行分析\n引用法律知识库：同时引用您维护的法律条文知识库"
        )
        
        uploaded_file = st.file_uploader("上传待分析文档", type=['pdf'])
        
    with tab2:
        st.header("📚 知识库管理")
        st.info("在这里上传法律条文、法规等可信文档，供分析时引用")
        
        legal_file = st.file_uploader("上传法律条文到知识库", type=['pdf'])
        if legal_file:
            if st.button("添加到知识库"):
                with st.spinner("正在添加到知识库..."):
                    try:
                        add_to_legal_knowledge_base(legal_file, st.session_state.legal_knowledge_base)
                        st.success("✅ 法律文档已成功添加到知识库！")
                    except Exception as e:
                        st.error(f"❌ 添加失败: {str(e)}")
    
    if uploaded_file:
        # 清理之前的临时集合（如果有的话）
        cleanup_temp_collections()
        
        with st.spinner("正在处理文档..."):
            try:
                # 处理待分析文档（创建独立临时集合）
                knowledge_base, collection_name = process_document(uploaded_file)
                st.session_state.knowledge_base = knowledge_base
                st.session_state.current_collection = collection_name
                
                st.success("✅ 文档处理完成，团队已初始化！")
                    
            except Exception as e:
                st.error(f"处理文档时出错: {str(e)}")

        st.divider()
        st.header("🔍 分析选项")
        analysis_type = st.selectbox(
            "选择分析类型",
            [
                "合同审查",
                "法律研究",
                "风险评估",
                "合规检查",
                "自定义查询"
            ]
        )

    # Main content area
    if not st.session_state.vector_db:
        st.info("👈 等待Milvus连接...")
    elif not uploaded_file:
        st.info("👈 请上传法律文档开始分析")
    elif st.session_state.knowledge_base:
        st.header("文档分析")
  
        analysis_configs = {
            "合同审查": {
                "query": "审查此合同并识别关键条款、义务和潜在问题。",
                "agents": ["合同分析师"],
                "description": "详细的合同分析，重点关注条款和义务"
            },
            "法律研究": {
                "query": "研究与本文档相关的案例和先例。",
                "agents": ["法律研究员"],
                "description": "研究相关法律案例和先例"
            },
            "风险评估": {
                "query": "分析本文档中的潜在法律风险和责任。",
                "agents": ["合同分析师", "法律策略师"],
                "description": "综合风险分析和战略评估"
            },
            "合规检查": {
                "query": "检查本文档的监管合规问题。",
                "agents": ["法律研究员", "合同分析师", "法律策略师"],
                "description": "全面的合规分析"
            },
            "自定义查询": {
                "query": None,
                "agents": ["法律研究员", "合同分析师", "法律策略师"],
                "description": "使用所有可用代理的自定义分析"
            }
        }

        st.info(f"📋 {analysis_configs[analysis_type]['description']}")
        st.write(f"🤖 活跃代理: {', '.join(analysis_configs[analysis_type]['agents'])}")

        user_query = st.text_area(
            "输入您的具体查询:",
            help="添加您想要分析的具体问题或要点"
        )

        if st.button("开始分析"):
            # 不要在这里清理，因为当前文档的集合还在使用中
            # cleanup_temp_collections()
            
            if user_query or analysis_type != "自定义查询":
                # 初始化AI代理
                with st.spinner("正在初始化AI代理..."):
                    try:
                        # 根据分析模式决定知识库配置
                        if analysis_mode == "引用法律知识库":
                            # 使用待分析文档 + 法律知识库
                            # 注意：agno的Agent期望单个知识库对象，我们需要合并或选择其中一个
                            knowledge_for_agents = st.session_state.knowledge_base
                            search_knowledge = True
                            current_file_name = st.session_state.get('current_file_name', '待分析文档')
                            instructions_suffix = f"，并引用相关的法律条文。请明确标注引用来源：{current_file_name}请标注'[{current_file_name} - 第X页]'，法律条文请标注'[法律条文 - 第Y页]'"
                        else:
                            # 仅使用待分析文档
                            knowledge_for_agents = st.session_state.knowledge_base
                            search_knowledge = True
                            current_file_name = st.session_state.get('current_file_name', '待分析文档')
                            instructions_suffix = f"。请明确标注引用来源：'[{current_file_name} - 第X页]'"

                        # Initialize agents with Qwen model
                        # 配置知识库：使用单个知识库对象
                        legal_researcher = Agent(
                            name="法律研究员",
                            role="法律研究专家",
                            model=Ollama(id="qwen3:8b"),  
                            knowledge=knowledge_for_agents,
                            search_knowledge=search_knowledge,
                            instructions=[
                                "查找并引用相关的法律案例和先例" + instructions_suffix,
                                "提供详细的研究摘要并注明来源",
                                "分析上传文档中的具体章节"
                            ],
                            markdown=True
                        )

                        contract_analyst = Agent(
                            name="合同分析师",
                            role="合同分析专家",
                            model=Ollama(id="qwen3:8b"),
                            knowledge=knowledge_for_agents,
                            search_knowledge=search_knowledge,
                            instructions=[
                                "全面审查合同内容",
                                "识别关键条款和潜在问题",
                                "分析文档中的具体条款" + instructions_suffix
                            ],
                            markdown=True
                        )

                        legal_strategist = Agent(
                            name="法律策略师", 
                            role="法律策略专家",
                            model=Ollama(id="qwen3:8b"),
                            knowledge=knowledge_for_agents,
                            search_knowledge=search_knowledge,
                            instructions=[
                                "制定全面的法律策略",
                                "提供可操作的建议",
                                "同时考虑风险和机遇" + instructions_suffix
                            ],
                            markdown=True
                        )

                        # Legal Agent Team
                        legal_team = Agent(
                            name="法律团队负责人",
                            role="法律团队协调员",
                            model=Ollama(id="qwen3:8b"),
                            team=[legal_researcher, contract_analyst, legal_strategist],
                            knowledge=knowledge_for_agents,
                            search_knowledge=search_knowledge,
                            instructions=[
                                "协调团队成员之间的分析",
                                "提供全面的回应",
                                "确保所有建议都有适当的来源",
                                "分析上传文档的具体部分" + instructions_suffix
                            ],
                            markdown=True
                        )
                        
                        st.success("✅ AI代理初始化完成！")
                        
                    except Exception as e:
                        st.error(f"初始化AI代理时出错: {str(e)}")
                        return
                
                with st.spinner("正在分析文档..."):
                    try:
                        # Combine predefined and user queries
                        if analysis_type != "自定义查询":
                            if analysis_mode == "引用法律知识库":
                                combined_query = f"""
                                请使用知识库搜索功能，分析上传的文档内容：
                                
                                主要分析任务：{analysis_configs[analysis_type]['query']}
                                用户额外查询：{user_query if user_query else '无'}
                                
                                重点关注领域：{', '.join(analysis_configs[analysis_type]['agents'])}
                                
                                请通过知识库搜索获取文档内容，并引用相关的法律条文作为依据。
                                请确保引用具体的文档页码和条款。
                                """
                            else:
                                combined_query = f"""
                                请使用知识库搜索功能，分析上传的文档内容：
                                
                                主要分析任务：{analysis_configs[analysis_type]['query']}
                                用户额外查询：{user_query if user_query else '无'}
                                
                                重点关注领域：{', '.join(analysis_configs[analysis_type]['agents'])}
                                
                                请通过知识库搜索获取文档内容，基于您的法律知识进行分析。
                                请确保引用具体的文档页码和条款。
                                """
                        else:
                            combined_query = f"""
                            请使用知识库搜索功能，分析上传的文档内容：
                            
                            用户查询：{user_query}
                            
                            请通过知识库搜索获取文档内容，进行详细分析。
                            请确保引用具体的文档页码和条款。
                            """

                        response = legal_team.run(combined_query)
                        
                        # Display results in tabs
                        tabs = st.tabs(["详细分析", "关键要点", "建议"])
                        
                        with tabs[0]:
                            st.markdown("### 详细分析")
                            if response.content:
                                filtered_content = filter_think_tags(response.content)
                                st.markdown(filtered_content)
                            else:
                                for message in response.messages:
                                    if message.role == 'assistant' and message.content:
                                        filtered_content = filter_think_tags(message.content)
                                        st.markdown(filtered_content)
                        
                        with tabs[1]:
                            st.markdown("### 关键要点")
                            key_points_response = legal_team.run(
                                f"""基于之前的分析：    
                                {response.content}
                                
                                请以要点形式总结关键内容。
                                重点关注来自以下代理的见解：{', '.join(analysis_configs[analysis_type]['agents'])}"""
                            )
                            if key_points_response.content:
                                filtered_content = filter_think_tags(key_points_response.content)
                                st.markdown(filtered_content)
                            else:
                                for message in key_points_response.messages:
                                    if message.role == 'assistant' and message.content:
                                        filtered_content = filter_think_tags(message.content)
                                        st.markdown(filtered_content)
                        
                        with tabs[2]:
                            st.markdown("### 建议")
                            recommendations_response = legal_team.run(
                                f"""基于之前的分析：
                                {response.content}
                                
                                根据分析，您的主要建议是什么，最佳行动方案是什么？
                                请提供来自以下代理的具体建议：{', '.join(analysis_configs[analysis_type]['agents'])}"""
                            )
                            if recommendations_response.content:
                                filtered_content = filter_think_tags(recommendations_response.content)
                                st.markdown(filtered_content)
                            else:
                                for message in recommendations_response.messages:
                                    if message.role == 'assistant' and message.content:
                                        filtered_content = filter_think_tags(message.content)
                                        st.markdown(filtered_content)
                        
                        # 分析完成后清理临时集合
                        st.success("✅ 分析完成！")
                        cleanup_temp_collections()
                        
                    except Exception as e:
                        st.error(f"分析过程中出错: {str(e)}")
                        # 出错时也要清理
                        cleanup_temp_collections()
            else:
                st.warning("请输入查询或选择分析类型")
    else:
        st.info("请上传法律文档开始分析")

if __name__ == "__main__":
    main()
