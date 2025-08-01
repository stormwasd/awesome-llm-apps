# 本地AI法律代理团队

这是一个基于本地AI模型的法律文档分析工具，使用Milvus向量数据库和Ollama本地模型。

## 前置要求

1. **Python 3.8+**
2. **Milvus服务** (已运行在localhost:9091)
3. **Ollama** (用于本地AI模型)

## 安装步骤

### 1. 安装Python依赖
```bash
pip install -r requirements.txt
```

### 2. 安装Ollama
```bash
# Ubuntu/Debian
curl -fsSL https://ollama.ai/install.sh | sh

# 或者从官网下载: https://ollama.ai/download
```

### 3. 下载AI模型
```bash
# 下载qwen3:8b模型（推荐）
ollama pull qwen3:8b

# 或者下载其他模型
ollama pull llama3.1:8b
ollama pull openhermes
```

### 4. 确保Milvus服务运行
```bash
# 检查Milvus服务状态
curl http://localhost:9091/api/v1/health

# 如果返回 {"status":"ok"} 说明服务正常
# 注意：Milvus的连接端口是19530，9091是管理端口
```

### 5. 运行应用程序
```bash
streamlit run local_legal_agent.py
```

## 故障排除

### Milvus连接问题
如果遇到"Failed to connect to Milvus"错误：
1. 确保Milvus服务正在运行：`curl http://localhost:9091/api/v1/health`
2. 检查端口19530是否被占用：`netstat -tulpn | grep 19530`
3. 如果Milvus运行在其他端口，修改代码中的uri参数

### Ollama模型问题
如果遇到模型相关错误：
1. 检查可用模型：`ollama list`
2. 确保模型已下载：`ollama pull qwen3:8b`
3. 测试模型：`ollama run qwen3:8b "Hello"`

### 端口冲突
如果19530端口被占用，修改代码中的uri：
```python
def init_milvus():
    return Milvus(
        collection="legal_knowledge",
        uri="localhost:你的端口号",  # 修改这里
        embedder=OllamaEmbedder(id="qwen3:8b")
    )
```

## 使用说明

1. 启动应用程序后，页面会显示"Local AI Legal Agent Team"
2. 上传PDF法律文档
3. 选择分析类型（合同审查、法律研究等）
4. 输入自定义查询（可选）
5. 点击"Analyze"开始分析
6. 查看分析结果、关键点和建议

## 支持的模型

- **qwen3:8b** (推荐，已配置)
- **llama3.1:8b** (需要修改代码)
- **openhermes** (需要修改代码)

## 注意事项

- 首次运行可能需要较长时间来下载模型和初始化向量数据库
- 确保有足够的磁盘空间存储模型和向量数据
- 建议使用至少8GB内存的机器以获得更好的性能
- 确保Milvus服务正常运行，这是向量数据库的核心组件
