# JobFlow Agent

[![CI](https://github.com/952712356/jobflow-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/952712356/jobflow-agent/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-Stateful_Agent-1C3C3C)
![Local first](https://img.shields.io/badge/Data-Local_first-0F766E)

面向个人本地求职场景的受约束 Agent。输入 PDF/TXT 简历和岗位 JD，输出可解释的匹配分析、简历优化稿、求职信、面试准备与 Markdown 投递报告。

项目重点不是“调用一次大模型生成文本”，而是把求职任务实现为一套有状态、有边界、可降级、可恢复、可评测的 AI 应用工作流。

![JobFlow Agent 工作台](docs/assets/jobflow-ui.png)

## 项目亮点

| 能力 | 工程实现 |
|---|---|
| 有状态 Agent 编排 | 使用 LangGraph 管理输入、规划、7 个领域工具、反思修正、记忆和报告导出 |
| 事实接地 | 基于原始简历和 JD 进行结构化归一化、质量门检查和幻觉事件审计 |
| 失败可控 | 模型请求支持超时、有限重试、显式失败和确定性规则降级 |
| 中断恢复 | LangGraph SQLite checkpoint 保存节点状态，可按 `session_id` 恢复 |
| 长期记忆 | Chroma 保存脱敏后的投递摘要、岗位缺口和历史报告片段 |
| 可观测性 | 记录模型、状态、重试、耗时、token 和执行模式，不记录 Prompt 正文 |
| 本地隐私 | 简历、检查点、向量记忆、日志和报告默认仅保存在本机 |
| 可验证交付 | Pytest、Ruff、离线黄金集评测、GitHub Actions 和 Windows 便携构建 |

## 可复现证据

仓库中的验证不依赖真实 API Key，也不会写入项目运行目录。

| 验证项 | 当前范围 | 命令 |
|---|---:|---|
| 自动化测试 | 24 项核心回归 | `pytest` |
| 离线黄金集 | 2/2 端到端用例 | `python scripts/run_evals.py` |
| 静态检查 | Python 3.11 规则集 | `ruff check app.py src scripts tests` |
| 核心烟测 | Agent、Chroma、报告全链路 | `python scripts/smoke_test.py` |

评测口径和未覆盖范围见 [评测说明](docs/EVALUATION.md)。

## 工作流

```mermaid
flowchart LR
    Input["简历与 JD"] --> Ingest["输入解析与安全校验"]
    Ingest --> Plan["受依赖约束的规划"]
    Plan --> Tools["7 个领域工具"]
    Tools --> Reflect["事实审计与反思"]
    Reflect -->|最多修正一次| Tools
    Reflect --> Memory["Chroma 长期记忆"]
    Reflect --> Report["Markdown 报告"]
    Plan <--> Checkpoint["SQLite 检查点"]
    LLM["OpenAI 兼容模型"] --> Plan
    LLM --> Tools
    LLM --> Reflect
```

完整节点和状态契约见 [架构说明](docs/ARCHITECTURE.md)。

### 7 个领域工具

1. `resume_profiler`：提取技能、项目证据、教育经历和简历风险。
2. `jd_parser`：结构化岗位、公司、硬技能、职责和加分项。
3. `resume_matcher`：输出技能覆盖、关键词覆盖、证据密度和可解释分项。
4. `resume_quality_checker`：检查红旗风险、证据缺口和投递建议。
5. `resume_optimizer`：只基于已有经历生成定制化简历修改稿。
6. `cover_letter_generator`：生成岗位定制求职信。
7. `interview_predictor`：生成岗位问题、回答框架与简历证据锚点。

模型参与任务规划和生成，但代码负责工具白名单、依赖排序、循环上限、输入边界和持久化。因此这是受约束 Agent，而不是无限自主执行系统。

## 快速开始

要求 Python 3.11+，推荐 Python 3.12。

```powershell
git clone https://github.com/952712356/jobflow-agent.git
cd jobflow-agent
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
python app.py
```

打开 `http://127.0.0.1:7860`。未配置 API Key 时，系统会进入 `local_rules` 模式，仍可使用脱敏示例完成工作流演示。

## 模型配置

项目调用 OpenAI 兼容的 Chat Completions 接口。

```env
OPENAI_API_KEY=your-key
OPENAI_BASE_URL=https://your-compatible-api-root/v1
OPENAI_MODEL=your-model
ALLOW_RULE_FALLBACK=true
```

`OPENAI_BASE_URL` 只填写 API 根地址，不要追加 `/responses` 或 `/chat/completions`。配置页会对常见误填进行规范化，并提供 DeepSeek、火山方舟和 OpenAI 预设。

| 服务商 | Base URL 示例 | 模型字段 |
|---|---|---|
| DeepSeek 官方 | `https://api.deepseek.com` | 当前开放模型 ID |
| 火山方舟（北京） | `https://ark.cn-beijing.volces.com/api/v3` | 模型 ID 或 Endpoint ID |
| OpenAI 官方 | 留空 | 账户可用模型 ID |

`ALLOW_RULE_FALLBACK=false` 时，模型不可用会使工作流显式失败并保留检查点，不会用本地规则伪装成模型结果。

## 执行模式

| 模式 | 含义 |
|---|---|
| `model` | 本次生成调用全部由配置模型完成 |
| `hybrid` | 部分模型调用成功，部分使用规则降级 |
| `local_rules` | 未配置模型，或全部生成使用本地规则 |
| `failed` | 禁止降级时发生模型失败 |

执行模式会出现在结果概览、工具轨迹、日志和最终报告中。

## 测试与评测

```powershell
pip install -r requirements-dev.txt
ruff check app.py src scripts tests
pytest
python scripts\run_evals.py
python scripts\smoke_test.py
```

CI 在每次 push 和 pull request 时执行编译检查、Ruff 和 Pytest。测试通过 `JOBFLOW_RUNTIME_DIR` 使用临时目录，不接触本地真实简历、记忆或报告。

## 安全与隐私

- 默认只监听 `127.0.0.1`；局域网模式强制配置页面账号和密码。
- JD URL 只允许 HTTP(S)，逐次校验重定向并拒绝本机、内网、链路本地和保留地址。
- 简历和网页正文均设置文件大小、响应大小和字符数上限。
- 页面只显示脱敏错误编号，完整异常写入本地滚动日志。
- API Key 仅保存在被 Git 忽略的 `.env`，UI 不回显明文。
- 第三方模型可能接收必要的简历/JD 上下文，使用前应确认供应商隐私条款。

详细说明见 [SECURITY.md](SECURITY.md)。

## 项目结构

```text
.
├── app.py                       # Gradio 启动入口
├── src/job_agent/
│   ├── agent_graph.py           # LangGraph 状态、节点与路由
│   ├── tools.py                 # 7 个领域工具与事实守卫
│   ├── llm.py                   # 模型适配、重试、降级与调用指标
│   ├── memory.py                # Chroma 与 SQLite 持久化
│   ├── document_loader.py       # PDF/TXT/JD URL 安全解析
│   ├── report.py                # 报告生成
│   └── ui.py                    # Gradio UI
├── tests/                       # 单元与集成测试
├── evals/                       # 脱敏黄金用例
├── scripts/                     # 评测、烟测和便携构建脚本
├── examples/                    # 虚构简历与 JD
└── docs/                        # 架构与评测说明
```

## 已知边界

- 扫描版 PDF 暂无 OCR，需要先转换为可复制文本。
- 动态渲染、登录态或强反爬 JD 页面可能无法抓取，粘贴正文更稳定。
- 当前 384 维 Hashing Embedding 以零下载和本地可演示为目标，不等同于生产语义检索模型。
- 当前评测集可证明核心回归稳定性，不能证明跨行业、跨语言简历的通用准确率。
- 当前定位是单机个人工具，不包含多租户权限、云端密钥托管和职位数据供应链。

## 技术栈

`Python 3.11+` · `LangGraph` · `OpenAI SDK` · `ChromaDB` · `SQLite` · `Gradio` · `PyPDF` · `BeautifulSoup` · `Pytest` · `Ruff` · `GitHub Actions` · `PyInstaller`

## 使用许可

本仓库公开用于作品展示和技术审阅，未授予复制、再分发、商业使用或衍生开发许可。详见 [LICENSE](LICENSE)。
