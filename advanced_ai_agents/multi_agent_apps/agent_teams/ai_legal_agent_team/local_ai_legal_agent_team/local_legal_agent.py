import streamlit as st
from agno.agent import Agent
from agno.knowledge.pdf import PDFKnowledgeBase, PDFReader
from agno.vectordb.milvus import Milvus
from agno.models.ollama import Ollama
from agno.embedder.ollama import OllamaEmbedder
import tempfile
import os
import re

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

def init_milvus():
    """Initialize local Milvus vector database"""
    return Milvus(
        collection="legal_knowledge",
        uri="http://localhost:19530",
        embedder=OllamaEmbedder(id="qwen3:8b")
    )

def process_document(uploaded_file, vector_db: Milvus):
    """Process document using local resources"""
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_file_path = os.path.join(temp_dir, uploaded_file.name)
        with open(temp_file_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        try:
            st.write("处理文件中...")
            # Create knowledge base with local embedder
            knowledge_base = PDFKnowledgeBase(
                path=temp_dir,
                vector_db=vector_db,
                reader=PDFReader(chunk=True),
                recreate_vector_db=True
            )
            
            st.write("加载知识库...")
            knowledge_base.load()
            
            # Verify knowledge base
            st.write("验证知识库...")
            test_results = knowledge_base.search("test")
            if not test_results:
                raise Exception("Knowledge base verification failed")
                
            st.write("知识库加载完成!")
            return knowledge_base
            
        except Exception as e:
            raise Exception(f"Error processing document: {str(e)}")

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

    # Document upload section
    st.header("📄 文档上传")
    uploaded_file = st.file_uploader("上传法律文档", type=['pdf'])
    
    if uploaded_file:
        with st.spinner("正在处理文档..."):
            try:
                knowledge_base = process_document(uploaded_file, st.session_state.vector_db)
                st.session_state.knowledge_base = knowledge_base
                
                # Initialize agents with Qwen model
                legal_researcher = Agent(
                    name="法律研究员",
                    role="法律研究专家",
                    model=Ollama(id="qwen3:8b"),  
                    knowledge=st.session_state.knowledge_base,
                    search_knowledge=False,
                    instructions=[
                        "查找并引用相关的法律案例和先例",
                        "提供详细的研究摘要并注明来源",
                        "引用上传文档中的具体章节"
                    ],
                    markdown=True
                )

                contract_analyst = Agent(
                    name="合同分析师",
                    role="合同分析专家",
                    model=Ollama(id="qwen3:8b"),
                    knowledge=knowledge_base,
                    search_knowledge=False,
                    instructions=[
                        "全面审查合同内容",
                        "识别关键条款和潜在问题",
                        "引用文档中的具体条款"
                    ],
                    markdown=True
                )

                legal_strategist = Agent(
                    name="法律策略师", 
                    role="法律策略专家",
                    model=Ollama(id="qwen3:8b"),
                    knowledge=knowledge_base,
                    search_knowledge=False,
                    instructions=[
                        "制定全面的法律策略",
                        "提供可操作的建议",
                        "同时考虑风险和机遇"
                    ],
                    markdown=True
                )

                # Legal Agent Team
                st.session_state.legal_team = Agent(
                    name="法律团队负责人",
                    role="法律团队协调员",
                    model=Ollama(id="qwen3:8b"),
                    team=[legal_researcher, contract_analyst, legal_strategist],
                    knowledge=st.session_state.knowledge_base,
                    search_knowledge=False,
                    instructions=[
                        "协调团队成员之间的分析",
                        "提供全面的回应",
                        "确保所有建议都有适当的来源",
                        "引用上传文档的具体部分"
                    ],
                    markdown=True
                )
                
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
    elif st.session_state.legal_team:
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
            if user_query or analysis_type != "自定义查询":
                with st.spinner("正在分析文档..."):
                    try:
                        # Combine predefined and user queries
                        if analysis_type != "自定义查询":
                            combined_query = f"""
                            使用上传的文档作为参考：
                            
                            主要分析任务：{analysis_configs[analysis_type]['query']}
                            用户额外查询：{user_query if user_query else '无'}
                            
                            重点关注领域：{', '.join(analysis_configs[analysis_type]['agents'])}
                            
                            请搜索知识库并提供文档中的具体引用。
                            """
                        else:
                            combined_query = user_query

                        response = st.session_state.legal_team.run(combined_query)
                        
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
                            key_points_response = st.session_state.legal_team.run(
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
                            recommendations_response = st.session_state.legal_team.run(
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

                    except Exception as e:
                        st.error(f"分析过程中出错: {str(e)}")
            else:
                st.warning("请输入查询或选择分析类型")
    else:
        st.info("请上传法律文档开始分析")

if __name__ == "__main__":
    main()
