# 📊 智能数据分析 Agent

基于 Streamlit 的自然语言驱动数据分析工具，支持上传 CSV/Excel，用自然语言描述需求，Agent 自动拆解步骤、完成数据清洗、统计分析、可视化与报告生成。

## ✨ 核心特性

- 🤖 **自然语言驱动**：输入"按地区统计销售额并画柱状图"，Agent 自动解析并执行
- 🧠 **DeepSeek 增强解析**（可选）：配置 API Key 后启用大模型精准需求理解
- 📂 **多格式支持**：CSV (自动编码检测) / Excel (.xlsx/.xls)
- 🧹 **智能清洗**：去重、缺失填充、3σ 异常检测
- 📈 **多维度分析**：描述统计、分组对比、趋势、相关性、占比、TopN
- 🎨 **自动可视化**：智能匹配图表类型（折线/柱状/饼图/直方图/热力图）
- 📝 **结构化报告**：自动生成中文分析结论
- 🔄 **多轮对话**：上下文复用，迭代分析无需重复加载

## 🛠 技术架构

```
data_analysis_agent/
├── app.py                  # Streamlit Web 入口
├── requirements.txt        # 依赖清单
├── README.md               # 项目文档
├── agent/                  # Agent 调度核心
│   ├── task_parser.py      # 需求解析 (DeepSeek API + 规则兜底)
│   └── scheduler.py        # 任务调度器
├── core/                   # 核心业务模块
│   ├── data_loader.py      # 数据加载与探查
│   ├── data_cleaner.py     # 智能数据清洗
│   ├── analyzer.py         # 统计分析引擎
│   ├── visualizer.py       # 可视化引擎
│   └── reporter.py         # 分析报告生成
├── utils/                  # 工具层
│   ├── config.py           # 全局配置
│   ├── exceptions.py       # 自定义异常
│   └── font_helper.py      # 中文字体适配
└── cache/                  # 临时缓存
```

## 🚀 快速开始

### 环境要求
- Python 3.10+
- pip

### 安装

```bash
cd data_analysis_agent
pip install -r requirements.txt
```

### 启动

```bash
streamlit run app.py
```

浏览器自动打开 `http://localhost:8501`，即可使用。

### 配置 DeepSeek API（可选，增强自然语言理解）

设置环境变量：

```bash
# Windows PowerShell
$env:DEEPSEEK_API_KEY="your-api-key"

# macOS/Linux
export DEEPSEEK_API_KEY="your-api-key"
```

不配置 API Key 时，系统自动使用内置**关键词规则匹配**，同样可以完成常见分析任务。

## 📖 使用教程

1. **上传数据**：左侧边栏拖拽或点击上传 CSV/Excel 文件
2. **查看概览**：展开"数据概览"查看数据规模、字段分类
3. **输入需求**：在主界面输入框用自然语言描述分析需求
4. **查看结果**：执行过程按步骤展示，包含统计表格与图表
5. **多轮迭代**：继续输入新的分析指令，Agent 复用已加载数据

### 分析需求示例

| 需求 | Agent 执行 |
|------|-----------|
| "统计各地区的销售额" | 分组聚合 → TopN排名 |
| "分析销售额的时间趋势" | 时间序列 → 月同比 |
| "各地区销售占比" | 占比分析 → 饼图 |
| "销量和利润的相关性" | 相关系数矩阵 → 热力图 |
| "画销售额分布图" | 分布分析 → 直方图 |
| "导出分析结果" | 导出 Excel |

## ⚠️ 注意事项

1. 首次运行会自动创建 `cache/` 和 `outputs/` 目录
2. 图表保存在 `outputs/` 目录，PNG 格式
3. 大文件（>10万行）自动启用采样绘图模式
4. 中文显示依赖系统安装的中文字体，无字体时自动降级英文
5. DeepSeek API 需要网络连接，离线环境下使用规则模式

## 📄 License

MIT
