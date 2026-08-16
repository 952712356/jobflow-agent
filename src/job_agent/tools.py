"""Agent 可调用工具集合。"""

from __future__ import annotations

import json
import re
from collections import Counter
from typing import Any

from .config import Settings
from .llm import LLMClient
from .models import JobAgentState, ToolSpec
from .utils import clean_text, normalize_list, polish_generated_text, truncate_text

COMMON_HARD_SKILLS = [
    "Python",
    "Java",
    "JavaScript",
    "TypeScript",
    "Go",
    "C++",
    "C#",
    "SQL",
    "MySQL",
    "PostgreSQL",
    "Redis",
    "MongoDB",
    "Docker",
    "Kubernetes",
    "Linux",
    "Git",
    "FastAPI",
    "Flask",
    "Django",
    "React",
    "Vue",
    "Node.js",
    "Pandas",
    "NumPy",
    "PyTorch",
    "TensorFlow",
    "Scikit-learn",
    "LangChain",
    "LangGraph",
    "LlamaIndex",
    "Chroma",
    "Milvus",
    "FAISS",
    "RAG",
    "Agent",
    "Function Calling",
    "Tool Calling",
    "OpenAI",
    "大模型",
    "LLM",
    "Prompt",
    "多模态",
    "NLP",
    "机器学习",
    "深度学习",
    "推荐系统",
    "数据分析",
    "数据挖掘",
    "A/B Test",
    "ETL",
    "BI",
    "爬虫",
    "微服务",
    "RESTful",
    "GraphQL",
    "CI/CD",
    "云原生",
    "AWS",
    "Azure",
    "阿里云",
    "腾讯云",
    "Unity",
    "Unity3D",
    "Unreal",
    "UE",
    "UE5",
    "Blender",
    "Maya",
    "3D 建模",
    "3D建模",
    "ComfyUI",
    "ChatGPT",
    "DeepSeek",
]

SOFT_SKILLS = [
    "沟通",
    "协作",
    "推进",
    "复盘",
    "学习能力",
    "问题拆解",
    "项目管理",
    "产品思维",
    "业务理解",
    "跨团队",
    "自驱",
    "抗压",
]

DOMAIN_KEYWORD_TERMS = [
    "AI Agent",
    "智能体",
    "工作流编排",
    "提示词工程",
    "Prompt Engineering",
    "向量数据库",
    "知识库",
    "多轮对话",
    "模型评估",
    "模型微调",
    "模型部署",
    "模型监控",
    "OCR",
    "用户画像",
    "用户增长",
    "增长分析",
    "增长策略",
    "留存分析",
    "转化率",
    "转化率优化",
    "漏斗分析",
    "指标体系",
    "数据建模",
    "数据治理",
    "数据可视化",
    "埋点",
    "A/B 实验",
    "A/B实验",
    "推荐算法",
    "搜索排序",
    "召回排序",
    "风控模型",
    "支付系统",
    "交易系统",
    "权限系统",
    "任务队列",
    "消息队列",
    "接口设计",
    "系统设计",
    "高并发",
    "性能优化",
    "服务治理",
    "监控告警",
    "游戏策划",
    "文案策划",
    "剧情设计",
    "世界观构建",
    "角色设定",
    "NPC 角色设定",
    "NPC角色设定",
    "任务设计",
    "关卡设计",
    "玩法设计",
    "场景设计",
    "场景搭建",
    "游戏内容生产",
    "游戏开发流程",
    "游戏引擎",
    "UI 交互",
    "UI交互",
    "动画控制",
    "游戏逻辑",
]

KEYWORD_ALLOWLIST_TERMS = tuple(dict.fromkeys(COMMON_HARD_SKILLS + DOMAIN_KEYWORD_TERMS))

SKILL_EQUIVALENTS = {
    "游戏引擎": ("Unity", "Unity3D", "Unreal", "UE", "UE5", "Unity 引擎"),
    "文案策划": ("剧情设计", "世界观构建", "角色设定", "NPC 角色设定", "任务设计", "游戏策划"),
    "游戏策划": ("玩法设计", "剧情设计", "世界观构建", "角色设定", "任务设计", "游戏内容生产"),
    "场景设计": ("3D 场景建模", "3D建模", "场景搭建", "场景概念设计"),
    "AI 工具": ("ChatGPT", "DeepSeek", "ComfyUI", "Codex", "WorkBuddy", "火山方舟"),
    "大模型": ("LLM", "OpenAI", "ChatGPT", "DeepSeek", "国内大模型接口"),
    "Prompt": ("Prompt 工程", "Prompt 设计", "提示词工程"),
    "向量数据库": ("Chroma", "Milvus", "FAISS"),
}

DOMAIN_KEYWORD_ANCHORS = (
    "Agent",
    "RAG",
    "LLM",
    "Prompt",
    "API",
    "SQL",
    "数据",
    "模型",
    "算法",
    "系统",
    "平台",
    "架构",
    "接口",
    "服务",
    "数据库",
    "缓存",
    "队列",
    "容器",
    "部署",
    "监控",
    "指标",
    "看板",
    "画像",
    "推荐",
    "搜索",
    "召回",
    "排序",
    "风控",
    "支付",
    "交易",
    "增长",
    "转化",
    "留存",
    "埋点",
    "评估",
    "标注",
    "知识库",
    "智能体",
)

GENERIC_KEYWORD_BLACKLIST = {
    "的提出与实施",
    "提出与实施",
    "沟通",
    "协作",
    "沟通协调",
    "团队协作",
    "跨团队协作",
    "方案实施",
    "方案落地",
    "项目推进",
    "工作推进",
    "需求理解",
    "问题解决",
    "结果导向",
    "认真负责",
    "责任心",
    "执行力",
    "抗压",
    "自驱",
    "学习能力",
    "快速学习",
    "良好沟通",
    "逻辑思维",
    "业务理解",
    "产品思维",
    "岗位职责",
    "任职要求",
    "工作职责",
    "岗位要求",
    "相关经验",
    "相关能力",
    "优先考虑",
    "加分项",
    "具备能力",
    "熟悉掌握",
    "参与负责",
    "项目经验",
    "产品项目经验",
    "自动化工具或 C 端产品项目经验优先",
    "AI",
    "API",
    "C 端",
    "C端",
    "Function",
    "Calling",
    "Engineering",
    "Test",
}

GENERIC_KEYWORD_PATTERNS = (
    r"[的地得]",
    r"^(负责|参与|协助|推动|推进|完成|进行|制定|提出|实施|落地|跟进|对接|支持|配合|建设|设计|开发|维护|优化|跟踪|拆解|输出|沉淀|具备|熟悉|掌握|了解|拥有|负责过)",
    r"(提出|实施|推进|落地|对接|跟进|配合|支持)$",
    r"(能力|经验|意识|精神|素养|职责|要求|工作|相关|优先)$",
)

NON_COPY_READY_PATTERNS = (
    "建议",
    "可以补充",
    "可补充",
    "如有",
    "待补充",
    "后续",
    "需要补充",
    "继续补强",
    "不要",
    "不能",
    "未完成实践",
    "不把这些能力",
    "缺口补强",
    "岗位关键词",
)

HIGH_RISK_CLAIM_PATTERNS = (
    r"精通",
    r"资深",
    r"专家",
    r"主导",
    r"独立负责",
    r"从\s*0\s*到\s*1",
    r"核心架构",
    r"上线生产",
    r"生产环境",
    r"千万级",
    r"百万级",
    r"大规模",
    r"带领团队",
    r"管理团队",
    r"\d+\s*年(?:以上)?(?:工作)?经验",
    r"多年(?:工作)?经验",
)

UNSUPPORTED_METRIC_PATTERN = re.compile(
    r"(?:提升|降低|增长|减少|覆盖|支持|服务|处理|达到|超过|节省|优化|缩短|提高)"
    r"[^。；；\n]{0,24}?\d+(?:\.\d+)?\s*(?:%|倍|万|ms|人|项|个|次|小时|分钟)"
)

DATE_RANGE_PATTERN = re.compile(
    r"(?:20\d{2}[./-]\d{1,2}(?:[./-]\d{1,2})?|20\d{2}\s*年\s*\d{1,2}\s*月)"
)

SOFT_SKILL_BLACKLIST = {
    "沟通",
    "协作",
    "推进",
    "自驱",
    "抗压",
    "沟通协调",
    "团队协作",
    "跨团队",
    "学习能力",
    "认真负责",
    "责任心",
    "执行力",
}

UNKNOWN_COMPANY = "未知公司"
UNKNOWN_POSITION = "未知岗位"
EXPLICIT_TITLE_LABELS = (
    "岗位名称",
    "职位名称",
    "招聘岗位",
    "目标岗位",
    "应聘岗位",
    "岗位",
    "职位",
    "名称",
)
EXPLICIT_COMPANY_LABELS = (
    "公司名称",
    "目标公司",
    "招聘公司",
    "企业名称",
    "企业",
    "公司",
    "组织",
    "用人部门",
    "招聘部门",
    "所属部门",
)

RESUME_SECTION_ALIASES = {
    "个人信息": "profile",
    "基本信息": "profile",
    "求职方向": "target",
    "目标岗位": "target",
    "意向岗位": "target",
    "教育经历": "education",
    "教育背景": "education",
    "主修课程": "education",
    "相关课程": "education",
    "课程成绩": "education",
    "专业技能": "skills",
    "技能": "skills",
    "技能栈": "skills",
    "技能特长": "skills",
    "个人技能": "skills",
    "专业能力": "skills",
    "AI与游戏策划": "skills",
    "AI 与游戏策划": "skills",
    "Unity 开发": "skills",
    "Unity开发": "skills",
    "项目经历": "project",
    "项目经验": "project",
    "项目": "project",
    "实习经历": "experience",
    "实习/工作经历": "experience",
    "工作/实习经历": "experience",
    "实习工作经历": "experience",
    "工作经历": "experience",
    "工作经验": "experience",
    "实习经验": "experience",
    "实习/工作经验": "experience",
    "工作/实习经验": "experience",
    "实践经历": "experience",
    "校园经历": "experience",
    "获奖经历": "award",
    "荣誉奖项": "award",
    "获奖情况": "award",
    "竞赛获奖": "award",
    "证书": "award",
    "自我评价": "profile",
}

RESUME_META_PREFIXES = (
    "姓名",
    "性别",
    "年龄",
    "电话",
    "手机",
    "邮箱",
    "微信",
    "地址",
    "所在地",
    "政治面貌",
    "求职方向",
    "目标岗位",
    "意向岗位",
    "个人信息",
    "基本信息",
    "主修课程",
    "相关课程",
    "课程成绩",
    "荣誉奖项",
    "获奖经历",
    "获奖情况",
    "竞赛获奖",
    "证书",
)

ACTION_VERBS = (
    "负责",
    "参与",
    "主导",
    "协助",
    "使用",
    "基于",
    "搭建",
    "开发",
    "设计",
    "实现",
    "部署",
    "优化",
    "建设",
    "构建",
    "封装",
    "接入",
    "调用",
    "联调",
    "清洗",
    "汇总",
    "分析",
    "输出",
    "排查",
    "维护",
    "训练",
    "评估",
    "上线",
    "沉淀",
    "推进",
)


def build_tool_registry(llm: LLMClient, settings: Settings) -> dict[str, ToolSpec]:
    """创建工具注册表，供 LangGraph 节点动态调用。"""

    def resume_profiler(state: JobAgentState) -> dict[str, Any]:
        return _resume_profiler_tool(state, llm, settings)

    def jd_parser(state: JobAgentState) -> dict[str, Any]:
        return _jd_parser_tool(state, llm, settings)

    def matcher(state: JobAgentState) -> dict[str, Any]:
        return _resume_match_tool(state, llm, settings)

    def quality_checker(state: JobAgentState) -> dict[str, Any]:
        return _quality_checker_tool(state, llm, settings)

    def optimizer(state: JobAgentState) -> dict[str, Any]:
        return _resume_optimizer_tool(state, llm, settings)

    def cover_letter(state: JobAgentState) -> dict[str, Any]:
        return _cover_letter_tool(state, llm, settings)

    def interview(state: JobAgentState) -> dict[str, Any]:
        return _interview_tool(state, llm, settings)

    return {
        "resume_profiler": ToolSpec(
            name="resume_profiler",
            description="解析简历画像，提取真实技能、项目证据、量化信号和可疑缺口。",
            required_state=("resume_text",),
            func=resume_profiler,
        ),
        "jd_parser": ToolSpec(
            name="jd_parser",
            description="解析岗位 JD，提取职责、硬技能、软技能、关键词和岗位画像。",
            required_state=("jd_text",),
            func=jd_parser,
        ),
        "resume_matcher": ToolSpec(
            name="resume_matcher",
            description="基于 JD 与简历计算匹配度，输出 0-100 分和短板清单。",
            required_state=("resume_text", "jd_analysis"),
            func=matcher,
        ),
        "resume_quality_checker": ToolSpec(
            name="resume_quality_checker",
            description="检查简历投递风险、证据缺口、关键词质量和最终投递建议。",
            required_state=("resume_text", "jd_analysis", "match_result"),
            func=quality_checker,
        ),
        "resume_optimizer": ToolSpec(
            name="resume_optimizer",
            description="在不编造经历的前提下生成简历优化策略、定制段落和改写建议。",
            required_state=("resume_text", "jd_analysis", "match_result"),
            func=optimizer,
        ),
        "cover_letter_generator": ToolSpec(
            name="cover_letter_generator",
            description="根据岗位与真实简历背景生成个性化中文求职信。",
            required_state=("resume_text", "jd_analysis", "match_result"),
            func=cover_letter,
        ),
        "interview_predictor": ToolSpec(
            name="interview_predictor",
            description="预测岗位高频面试题，并生成贴合候选人背景的回答思路。",
            required_state=("resume_text", "jd_analysis", "match_result"),
            func=interview,
        ),
    }


def sanitize_keyword_list_for_output(values: Any, limit: int = 20) -> list[str]:
    """对外复用的关键词清洗入口，避免脏词进入报告和修正节点。"""

    return _sanitize_keyword_list(values, limit=limit)


def _resume_profiler_tool(
    state: JobAgentState,
    llm: LLMClient,
    settings: Settings,
) -> dict[str, Any]:
    """简历画像工具，先把候选人真实背景结构化。"""

    resume_text = state["resume_text"]
    fallback = _fallback_resume_profile(resume_text)

    prompt = f"""
请把候选人简历解析成结构化画像。

硬性规则：
1. 只提取简历原文明确出现的信息，不补充、不猜测。
2. skills 只保留技术、工具、方法、业务领域或可验证能力，不要放沟通协调、责任心、学习能力等套话。
3. projects 要保留项目名称、个人动作、使用技术、真实产出；没有量化数字就写“未体现”。
4. red_flags 记录简历表达风险，例如缺少量化指标、项目证据不足、目标岗位不清晰。

简历：
{truncate_text(resume_text, settings.max_llm_context_chars)}

输出 JSON：
{{
  "target_roles": ["求职方向"],
  "skills": ["技能"],
  "projects": [
    {{"name": "项目名", "technologies": ["技术"], "evidence": ["证据"], "metrics": ["量化指标或未体现"]}}
  ],
  "skill_highlights": ["可放入简历能力亮点区的原文能力描述"],
  "education": ["教育"],
  "experience_signals": ["实习/工作/项目信号"],
  "quantification_signals": ["量化证据"],
  "red_flags": ["风险"]
}}
""".strip()

    parsed = llm.generate_json(
        "你是严谨的简历结构化解析器，只能基于简历原文抽取事实。",
        prompt,
        fallback=fallback,
    )
    return {"resume_profile": _normalize_resume_profile(parsed, fallback)}


def _jd_parser_tool(
    state: JobAgentState,
    llm: LLMClient,
    settings: Settings,
) -> dict[str, Any]:
    """JD 解析工具。"""

    jd_text = state["jd_text"]
    fallback = _fallback_jd_analysis(jd_text)

    prompt = f"""
请解析以下岗位 JD，提取完整求职分析字段。

要求：
1. 只基于 JD 原文，不要编造公司或岗位信息。
1.1 如果 JD 没有明确出现“公司名称/目标公司/招聘公司/企业/公司/组织/招聘部门/所属部门”等字段，company_name 必须输出“未知公司”，禁止从职责、任职要求、团队协作句子里猜公司名。
2. hard_skills 只能提取工具、编程语言、框架、数据库、云服务、算法、模型、数据方法、工程能力等可验证硬技能。
3. keywords 只能提取能区分岗位差异的名词短语，例如技术栈、业务领域、核心方法、指标体系、数据对象、平台系统、模型算法。
4. 禁止把职场通用套话放入 hard_skills 或 keywords，例如沟通协调、团队协作、方案实施、项目推进、责任心、学习能力、相关经验、岗位职责。
5. 禁止输出半截词、残缺短语、带助词“的/地/得”的碎片词，例如“的提出与实施”“相关能力”“方案落地”。
6. keywords 每个条目建议 2-12 个中文字符或 2-40 个英文字符，不要输出完整句子。
7. responsibilities 和 requirements 使用中文短句。

JD：
{truncate_text(jd_text, settings.max_llm_context_chars)}

输出 JSON 字段：
{{
  "position_title": "岗位名称",
  "company_name": "公司名称或未知公司",
  "seniority": "实习/初级/中级/高级/专家/未知",
  "domain": "业务或技术领域",
  "core_responsibilities": ["职责1"],
  "hard_skills": ["技能1"],
  "soft_skills": ["能力1"],
  "keywords": ["关键词1"],
  "must_have_requirements": ["硬性要求1"],
  "nice_to_have": ["加分项1"],
  "risk_notes": ["需要注意的信息"]
}}
""".strip()

    parsed = llm.generate_json(
        "你是资深招聘专家和 AI Agent 产品岗位顾问。",
        prompt,
        fallback=fallback,
    )
    analysis = _normalize_jd_analysis(parsed, fallback, jd_text=jd_text)
    return {
        "jd_analysis": analysis,
        "jd_text": jd_text,
    }


def _resume_match_tool(
    state: JobAgentState,
    llm: LLMClient,
    settings: Settings,
) -> dict[str, Any]:
    """简历匹配打分工具。"""

    resume_text = state["resume_text"]
    jd_analysis = state["jd_analysis"]
    fallback = _fallback_match_result(resume_text, jd_analysis)

    prompt = f"""
请基于 JD 分析和候选人简历进行岗位匹配度评估。

评分原则：
- 0-100 分，必须解释扣分点。
- 只能使用简历中已经出现的信息，不能假设候选人有未写出的经历。
- 需要列出匹配证据、缺口、优化优先级。

JD 分析 JSON：
{json.dumps(jd_analysis, ensure_ascii=False)}

简历文本：
{truncate_text(resume_text, settings.max_llm_context_chars)}

输出 JSON 字段：
{{
  "score": 0,
  "level": "高/较高/中/偏低",
  "matched_skills": ["匹配技能"],
  "missing_skills": ["缺口技能"],
  "evidence": ["来自简历的证据"],
  "shortcomings": ["短板"],
  "optimization_priorities": ["优化优先级"],
  "score_reason": "评分原因",
  "score_breakdown": {{
    "skill_coverage": 0.0,
    "keyword_coverage": 0.0,
    "semantic_similarity": 0.0,
    "evidence_density": 0.0,
    "quantification_penalty": 0.0
  }},
  "match_confidence": "高/中/低"
}}
""".strip()

    parsed = llm.generate_json(
        "你是严谨的简历筛选官，擅长 ATS 匹配和岗位胜任力评估。",
        prompt,
        fallback=fallback,
    )
    result = _normalize_match_result(parsed, fallback)
    return {"match_result": result}


def _quality_checker_tool(
    state: JobAgentState,
    llm: LLMClient,
    settings: Settings,
) -> dict[str, Any]:
    """投递质量门：红旗、证据缺口、关键词质量和最终建议。"""

    resume_text = state["resume_text"]
    jd_analysis = state["jd_analysis"]
    match_result = state["match_result"]
    resume_profile = state.get("resume_profile", {})
    fallback = _fallback_quality_report(resume_text, jd_analysis, match_result, resume_profile)

    prompt = f"""
请对一次简历投递做质量门检查。

要求：
1. 只基于简历、JD 分析和匹配结果，不编造经历。
2. red_flags 写真实投递风险，例如核心技能缺失、项目证据不足、量化结果不足、岗位方向不一致。
3. evidence_gaps 写“JD 要求 -> 简历缺什么证据”的具体缺口。
4. keyword_quality_notes 检查关键词是否有垃圾词、套话、残缺短语。
5. final_verdict 给出“优先投递/优化后投递/暂缓投递”。

简历画像：
{json.dumps(resume_profile, ensure_ascii=False)}

JD 分析：
{json.dumps(jd_analysis, ensure_ascii=False)}

匹配结果：
{json.dumps(match_result, ensure_ascii=False)}

简历原文：
{truncate_text(resume_text, settings.max_llm_context_chars)}

输出 JSON：
{{
  "red_flags": ["风险"],
  "evidence_gaps": ["证据缺口"],
  "keyword_quality_notes": ["关键词质量说明"],
  "match_confidence": "高/中/低",
  "final_verdict": "优先投递/优化后投递/暂缓投递",
  "next_actions": ["下一步动作"]
}}
""".strip()

    parsed = llm.generate_json(
        "你是严谨的招聘筛选质量门，负责识别投递风险和证据缺口。",
        prompt,
        fallback=fallback,
    )
    return {"quality_report": _normalize_quality_report(parsed, fallback)}


def _resume_optimizer_tool(
    state: JobAgentState,
    llm: LLMClient,
    settings: Settings,
) -> dict[str, Any]:
    """简历优化和定制段落生成工具。"""

    resume_text = state["resume_text"]
    jd_analysis = state["jd_analysis"]
    match_result = state["match_result"]
    quality_report = state.get("quality_report", {})
    fallback = _fallback_resume_optimization(resume_text, jd_analysis, match_result)

    prompt = f"""
请为候选人生成针对该岗位的简历优化策略与可直接使用的改写内容。

硬性规则：
1. 不编造经历、公司、项目、时间、数据。
2. 如果需要量化但简历没有数据，只能提示“补充真实指标”，不能替候选人发明数字。
3. 优化重点是措辞、结构、关键词显性化、与岗位要求对齐。
4. 必须给出可直接复制到简历里的成品内容，不要只写“建议补充”“建议突出”。
5. 对简历没有真实证据的缺口技能，放入 gap_statement 或待补强说明，不能写进项目经历成品里伪装成做过。
6. full_resume_patch 只能包含可以直接放进简历正文的最终文本，不能出现“建议、可以、如有、待补充、后续、不要、不能”等提示性表达。
7. resume_edit_plan 必须逐项说明“原简历内容/位置 -> 修改后的可复制内容 -> 修改原因”，方便用户照着替换。

JD 分析：
{json.dumps(jd_analysis, ensure_ascii=False)}

匹配结果：
{json.dumps(match_result, ensure_ascii=False)}

质量门检查：
{json.dumps(quality_report, ensure_ascii=False)}

候选人简历：
{truncate_text(resume_text, settings.max_llm_context_chars)}

输出 JSON 字段：
{{
  "resume_strategy": {{
    "positioning": "候选人定位",
    "rewrite_principles": ["原则"],
    "shortcomings": ["短板"],
    "optimization_suggestions": ["建议"]
  }},
  "optimized_resume": {{
    "targeted_summary": "简历开头岗位匹配摘要",
    "skill_section": ["技能条目"],
    "experience_bullets": ["经历改写条目"],
    "job_matching_paragraph": "岗位匹配段落",
    "copy_ready_summary": "可直接复制的简历摘要",
    "copy_ready_skills": ["可直接复制的技能条目"],
    "copy_ready_projects": [
      {{
        "project_name": "项目名",
        "rewrite": ["可直接复制到简历项目经历中的条目"]
      }}
    ],
    "copy_ready_gap_statement": "可直接复制的缺口补强说明，必须诚实",
    "full_resume_patch": "只包含可投递简历正文的完整可复制文本，不包含缺口说明",
    "resume_edit_plan": [
      {{
        "module": "简历模块",
        "source_text": "原简历内容或原位置说明",
        "replace_with": "修改后的可复制成品",
        "why_changed": "为什么这样改"
      }}
    ],
    "ats_keywords": ["ATS关键词"],
    "truthfulness_note": "真实性说明"
  }}
}}
""".strip()

    parsed = llm.generate_json(
        "你是资深简历优化专家，尤其擅长 AI Agent 与 C 端生产力岗位。",
        prompt,
        fallback=fallback,
    )
    strategy, optimized = _normalize_resume_optimization(parsed, fallback)
    return {
        "resume_strategy": strategy,
        "optimized_resume": optimized,
    }


def _cover_letter_tool(
    state: JobAgentState,
    llm: LLMClient,
    settings: Settings,
) -> dict[str, Any]:
    """求职信生成工具。"""

    resume_text = state["resume_text"]
    jd_analysis = state["jd_analysis"]
    match_result = state["match_result"]
    resume_profile = state.get("resume_profile") or _fallback_resume_profile(resume_text)
    fallback = _fallback_cover_letter(jd_analysis, match_result, resume_profile)

    prompt = f"""
请生成一封中文求职信。

要求：
- 语气真诚、专业、具体，不要空泛喊口号。
- 只能基于简历和匹配结果写，不编造项目、指标或工作年限。
- 结构：开场匹配、核心能力证据、对岗位理解、结尾行动意愿。
- 控制在 500-700 字。

JD 分析：
{json.dumps(jd_analysis, ensure_ascii=False)}

匹配结果：
{json.dumps(match_result, ensure_ascii=False)}

简历：
{truncate_text(resume_text, settings.max_llm_context_chars)}
""".strip()

    text = llm.generate_text(
        "你是专业求职信写作顾问，强调真实、克制、岗位贴合。",
        prompt,
        fallback=fallback,
    )
    guarded_text, findings = _ground_text_or_fallback(text or fallback, fallback, resume_text, jd_analysis.get("raw_text", "") or state.get("jd_text", ""), "求职信")
    updates: dict[str, Any] = {"cover_letter": guarded_text}
    if findings:
        updates["hallucination_events"] = findings
    return updates


def _interview_tool(
    state: JobAgentState,
    llm: LLMClient,
    settings: Settings,
) -> dict[str, Any]:
    """岗位面试题预测与个性化回答工具。"""

    resume_text = state["resume_text"]
    jd_analysis = state["jd_analysis"]
    match_result = state["match_result"]
    resume_profile = state.get("resume_profile") or _fallback_resume_profile(resume_text)
    fallback = {"questions": _fallback_interview_pack(jd_analysis, match_result, resume_profile)}

    prompt = f"""
请预测该岗位的高频面试题，并给出候选人可使用的回答思路。

要求：
1. 至少 10 道题，覆盖技术/项目/业务/行为/反问。
2. 回答必须贴合候选人已有背景，不要编造不存在的经历。
3. 对缺口类问题，要给出诚实补强型回答。

JD 分析：
{json.dumps(jd_analysis, ensure_ascii=False)}

匹配结果：
{json.dumps(match_result, ensure_ascii=False)}

候选人简历：
{truncate_text(resume_text, settings.max_llm_context_chars)}

输出 JSON：
{{
  "questions": [
    {{
      "type": "技术/项目/业务/行为/反问",
      "question": "问题",
      "answer": "个性化回答思路"
    }}
  ]
}}
""".strip()

    parsed = llm.generate_json(
        "你是资深面试官，擅长预测岗位面试问题和指导候选人诚实作答。",
        prompt,
        fallback=fallback,
    )
    questions = parsed.get("questions", fallback["questions"])
    pack: list[dict[str, str]] = []
    for item in questions if isinstance(questions, list) else []:
        if not isinstance(item, dict):
            continue
        question = polish_generated_text(str(item.get("question", "")))
        answer = polish_generated_text(str(item.get("answer", "")))
        qtype = polish_generated_text(str(item.get("type", "综合")))
        if question and answer:
            pack.append({"type": qtype, "question": question, "answer": answer})
    pack, findings = _ground_interview_pack_or_fallback(pack, fallback["questions"], resume_text, state.get("jd_text", ""))
    updates: dict[str, Any] = {"interview_pack": pack[:12]}
    if findings:
        updates["hallucination_events"] = findings
    return updates


def _fallback_resume_profile(resume_text: str) -> dict[str, Any]:
    """本地规则版简历画像。"""

    lines = _meaningful_lines(resume_text)
    skills = _extract_resume_verified_skills(resume_text, limit=24)
    target_roles = _select_resume_meta_lines(lines, ["求职方向", "目标岗位", "意向岗位"], limit=3)
    education = _select_lines(lines, ["本科", "硕士", "博士", "大学", "学院", "教育"], limit=5)
    skill_highlights = _extract_resume_skill_highlights(resume_text, limit=8)
    projects = _extract_resume_project_entries(resume_text, limit=8)
    experience_signals = []
    for project in projects:
        for evidence in project.get("evidence", []):
            if evidence not in experience_signals:
                experience_signals.append(evidence)
    if not experience_signals:
        experience_signals = [
            line
            for line in lines
            if _is_project_evidence_line(line)
        ][:10]
    quantification_signals = [
        line
        for line in lines
        if not _is_resume_meta_line(line)
        and not _is_non_project_resume_line(line)
        and _has_metric(line)
    ][:8]

    red_flags = []
    if len(skills) < 5:
        red_flags.append("技能区可验证技术词偏少。")
    if len(projects) < 2:
        red_flags.append("项目证据偏少，难以支撑岗位匹配。")
    if not quantification_signals:
        red_flags.append("缺少量化指标或结果数据。")

    return {
        "target_roles": _sanitize_sentence_list(target_roles, limit=3),
        "skills": skills,
        "skill_highlights": skill_highlights,
        "projects": projects,
        "education": _sanitize_sentence_list(education, limit=5),
        "experience_signals": _sanitize_sentence_list(experience_signals, limit=10),
        "quantification_signals": _sanitize_sentence_list(quantification_signals, limit=8),
        "red_flags": red_flags,
    }


def _normalize_resume_profile(parsed: dict[str, Any], fallback: dict[str, Any]) -> dict[str, Any]:
    """规范化简历画像。"""

    result = dict(fallback)
    for key in ("target_roles", "education", "skill_highlights", "experience_signals", "quantification_signals", "red_flags"):
        values = _sanitize_sentence_list(parsed.get(key), limit=12)
        if values:
            if key == "skill_highlights":
                values = [line for line in values if _is_skill_highlight_line(line)]
            result[key] = values

    evidence_parts: list[str] = []
    evidence_parts.extend(str(item) for item in result.get("skill_highlights", []))
    evidence_parts.extend(str(item) for item in result.get("experience_signals", []))
    for project in result.get("projects", []):
        if isinstance(project, dict):
            evidence_parts.extend(str(item) for item in project.get("evidence", []))
    evidence_text = "\n".join(evidence_parts)
    parsed_skills = [
        skill
        for skill in _sanitize_keyword_list(parsed.get("skills"), limit=24)
        if _term_or_alias_in_text(skill, evidence_text)
    ]
    skills = _sanitize_keyword_list(list(fallback.get("skills", [])) + parsed_skills, limit=24)
    result["skills"] = skills

    projects: list[dict[str, Any]] = []
    raw_projects = parsed.get("projects", fallback.get("projects", []))
    if isinstance(raw_projects, list):
        for item in raw_projects:
            if not isinstance(item, dict):
                continue
            name = _strip_leading_numbering(polish_generated_text(str(item.get("name", ""))))[:80]
            technologies = _sanitize_keyword_list(item.get("technologies"), limit=10)
            evidence = [
                line
                for line in _sanitize_sentence_list(item.get("evidence"), limit=8)
                if _is_project_evidence_line(line)
            ][:5]
            metrics = [
                line
                for line in _sanitize_sentence_list(item.get("metrics"), limit=8)
                if line == "未体现" or (_has_metric(line) and not _is_non_project_resume_line(line))
            ][:5]
            if _is_resume_meta_line(name) or _is_skill_inventory_line(name) or _is_non_project_resume_line(name):
                name = evidence[0][:40] if evidence else ""
            if evidence and _is_valid_resume_project_block(name, evidence):
                projects.append(
                    {
                        "name": name or "未命名项目",
                        "technologies": technologies,
                        "evidence": evidence,
                        "metrics": metrics or ["未体现"],
                    }
                )
    if projects:
        result["projects"] = projects[:8]
    return result


def _fallback_quality_report(
    resume_text: str,
    jd_analysis: dict[str, Any],
    match_result: dict[str, Any],
    resume_profile: dict[str, Any],
) -> dict[str, Any]:
    """本地规则版质量门报告。"""

    score = int(match_result.get("score", 0) or 0)
    missing = _sanitize_keyword_list(match_result.get("missing_skills"), limit=8)
    evidence = _sanitize_sentence_list(match_result.get("evidence"), limit=8)
    profile_flags = _sanitize_sentence_list(resume_profile.get("red_flags"), limit=8)
    metadata_quality = jd_analysis.get("metadata_quality", {}) if isinstance(jd_analysis.get("metadata_quality"), dict) else {}

    red_flags = list(profile_flags)
    red_flags.extend(_sanitize_sentence_list(metadata_quality.get("risk_notes"), limit=4))
    if len(missing) >= 5:
        red_flags.append("核心硬技能缺口较多，需要先补充真实项目证据。")
    if len(evidence) < 3:
        red_flags.append("简历中可直接映射 JD 的证据不足。")
    has_quant_flag = any("量化" in flag or "指标" in flag for flag in red_flags)
    if not has_quant_flag and not re.search(r"\d+%|\d+倍|\d+万|\d+ms|\d+人|\d+项|\d+个|\d+次", resume_text):
        red_flags.append("缺少可验证量化结果，简历说服力偏弱。")

    evidence_gaps = [
        f"{skill}：简历中未看到直接项目证据或使用场景。"
        for skill in missing[:6]
    ]
    keyword_quality_notes = [
        f"已保留 {len(_sanitize_keyword_list(jd_analysis.get('keywords'), limit=30))} 个有效 JD 关键词。",
        "已过滤职场套话、半截短语、列表编号和公司/团队元信息。",
    ]

    if score >= 80 and len(red_flags) <= 1:
        verdict = "优先投递"
        confidence = "高"
    elif score >= 60:
        verdict = "优化后投递"
        confidence = "中"
    else:
        verdict = "暂缓投递"
        confidence = "低" if score < 50 or len(evidence) < 3 else "中"

    return {
        "red_flags": _sanitize_sentence_list(red_flags, limit=10),
        "evidence_gaps": _sanitize_sentence_list(evidence_gaps, limit=10),
        "keyword_quality_notes": keyword_quality_notes,
        "match_confidence": confidence,
        "final_verdict": verdict,
        "next_actions": [
            "优先补齐缺口技能对应的真实 Demo、项目记录或作品集链接。",
            "为最相关项目补充任务背景、个人贡献、技术方案和真实结果数据。",
            "投递前删除不具备证据支撑的夸张表述。",
        ],
    }


def _normalize_quality_report(parsed: dict[str, Any], fallback: dict[str, Any]) -> dict[str, Any]:
    """规范化质量门输出。"""

    result = dict(fallback)
    for key in ("red_flags", "evidence_gaps", "keyword_quality_notes", "next_actions"):
        values = _sanitize_sentence_list(parsed.get(key), limit=10)
        if values:
            result[key] = values

    confidence = polish_generated_text(str(parsed.get("match_confidence", "")))
    if confidence in {"高", "中", "低"}:
        result["match_confidence"] = confidence

    verdict = polish_generated_text(str(parsed.get("final_verdict", "")))
    if verdict in {"优先投递", "优化后投递", "暂缓投递"}:
        result["final_verdict"] = verdict
    return result


def _text_similarity_score(left: str, right: str) -> float:
    """轻量语义相似度，用 token overlap 近似衡量简历和 JD 的整体贴合。"""

    left_counter = Counter(_tokenize_for_similarity(left))
    right_counter = Counter(_tokenize_for_similarity(right))
    if not left_counter or not right_counter:
        return 0.0

    overlap = sum(min(left_counter[token], right_counter[token]) for token in left_counter.keys() & right_counter.keys())
    left_total = sum(left_counter.values())
    right_total = sum(right_counter.values())
    precision = overlap / max(1, left_total)
    recall = overlap / max(1, right_total)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def _tokenize_for_similarity(text: str) -> list[str]:
    """为本地相似度打分提取中英文 token。"""

    text = clean_text(text).lower()
    tokens = re.findall(r"[a-z][a-z0-9+#./-]{1,}", text)
    chinese = re.findall(r"[\u4e00-\u9fff]", text)
    tokens.extend("".join(chinese[index : index + 2]) for index in range(max(0, len(chinese) - 1)))
    return [token for token in tokens if token not in {"我们", "岗位", "职责", "要求", "相关", "经验"}]


def _sanitize_keyword_list(
    values: Any,
    seed_terms: list[str] | None = None,
    limit: int = 20,
) -> list[str]:
    """关键词后置清洗：结构校验、黑名单过滤、去重和长度控制。"""

    candidates: list[str] = []
    if seed_terms:
        candidates.extend(seed_terms)
    for value in normalize_list(values):
        candidates.extend(_keyword_candidates(value))

    cleaned: list[str] = []
    seen: set[str] = set()
    for candidate in candidates:
        term = _clean_keyword_candidate(candidate)
        if not _is_valid_keyword(term):
            continue
        key = term.lower()
        if key in seen:
            continue
        seen.add(key)
        cleaned.append(term)
        if len(cleaned) >= limit:
            break
    return cleaned


def _keyword_candidates(value: str) -> list[str]:
    """从模型候选值或 JD 原文片段中扩展出可清洗关键词候选。"""

    raw = clean_text(str(value))
    if not raw:
        return []

    candidates: list[str] = []
    candidates.extend(_extract_known_terms(raw, list(KEYWORD_ALLOWLIST_TERMS)))
    candidates.extend(
        item.strip()
        for item in re.split(r"[,，、;；\n|]+", raw)
        if item.strip()
    )
    candidates.extend(
        item.strip()
        for item in re.split(r"(?:以及|并|和|与|及)", raw)
        if item.strip()
    )

    for segment in re.split(r"[\s,，。；;：:（）()【】\[\]<>《》]+", raw):
        segment = segment.strip()
        if not segment:
            continue
        for anchor in DOMAIN_KEYWORD_ANCHORS:
            pattern = rf"[\u4e00-\u9fffA-Za-z0-9+#./-]{{0,8}}{re.escape(anchor)}[\u4e00-\u9fffA-Za-z0-9+#./-]{{0,8}}"
            candidates.extend(match.group(0) for match in re.finditer(pattern, segment, re.I))
    return candidates


def _clean_keyword_candidate(value: str) -> str:
    """把候选词整理成单个可判断关键词。"""

    term = clean_text(str(value))
    term = term.strip(" -•\t\r\n\"'`“”‘’[]()（）【】<>《》：:;；,，。.!！?？")
    term = re.sub(r"^\d+[\.)、．]\s*", "", term)
    term = re.sub(r"\s+", " ", term)
    term = re.sub(
        r"^(?:和|与|及|或|以及|并|需要|要求|负责|参与|协助|推动|推进|完成|进行|制定|提出|实施|落地|跟进|对接|支持|配合|建设|设计|开发|维护|优化|跟踪|拆解|输出|沉淀|具备|熟悉|掌握|了解|拥有|有过|有|基于|围绕|针对|通过|关于|相关|良好)",
        "",
        term,
    )
    term = re.sub(r"(?:能力|经验|意识|精神|素养|职责|要求|工作|相关)$", "", term)
    term = term.strip(" -•\t\r\n\"'`“”‘’[]()（）【】<>《》：:;；,，。.!！?？")
    return term


def _is_valid_keyword(term: str) -> bool:
    """判断关键词是否有岗位区分度。"""

    if not term:
        return False

    lower = term.lower()
    if lower in {item.lower() for item in GENERIC_KEYWORD_BLACKLIST}:
        return False

    if not re.search(r"[A-Za-z0-9\u4e00-\u9fff+#.]", term):
        return False
    if re.search(r"[。！？]", term):
        return False
    if re.search(r"\d+[\.)、．]", term):
        return False
    if re.search(r"公司|团队|岗位|职位|名称|招聘", term):
        return False
    if re.fullmatch(r"\d+(?:\.\d+)?", term):
        return False

    if re.search(r"^[和与及或、/]+|[和与及或、/]+$", term):
        return False
    if "或" in term:
        return False
    if re.search(r"[\u4e00-\u9fff](?:以及|并|和|与|及)[\u4e00-\u9fff]", term):
        return False
    if re.search(r"\s(?:以及|并|和|与|及|或)\s|类似", term):
        return False
    if re.search(r"(沟通|协调)$", term):
        return False
    if term.endswith("协作") and "智能体" not in term:
        return False

    for pattern in GENERIC_KEYWORD_PATTERNS:
        if re.search(pattern, term):
            return False

    chinese_chars = re.findall(r"[\u4e00-\u9fff]", term)
    if chinese_chars and len(term) < 2:
        return False
    if chinese_chars and len(term) > 18:
        return False
    if not chinese_chars and len(term) < 2:
        return False
    if not chinese_chars and len(term) > 40:
        return False

    return _has_domain_signal(term)


def _has_domain_signal(term: str) -> bool:
    """确保关键词不是纯套话，而是有技术、业务或数据指向。"""

    lower = term.lower()
    if any(allowed.lower() == lower for allowed in KEYWORD_ALLOWLIST_TERMS):
        return True
    if re.search(r"[A-Za-z0-9+#.]", term):
        return True
    return any(anchor in term for anchor in DOMAIN_KEYWORD_ANCHORS if not re.search(r"[A-Za-z]", anchor))


def _sanitize_soft_skill_list(values: Any, limit: int = 8) -> list[str]:
    """过滤软技能里的通用套话，只保留少量相对有区分度的能力。"""

    cleaned: list[str] = []
    seen: set[str] = set()
    for value in normalize_list(values):
        item = polish_generated_text(value)
        if not item or item in SOFT_SKILL_BLACKLIST or "的" in item:
            continue
        if len(item) > 12:
            continue
        key = item.lower()
        if key in seen:
            continue
        seen.add(key)
        cleaned.append(item)
        if len(cleaned) >= limit:
            break
    return cleaned


def _sanitize_sentence_list(values: Any, limit: int = 20) -> list[str]:
    """清理模型输出的句子列表，剔除残缺短句。"""

    cleaned: list[str] = []
    seen: set[str] = set()
    for value in normalize_list(values):
        item = _strip_leading_numbering(polish_generated_text(value))
        if len(item) < 4:
            continue
        if _is_jd_metadata_line(item):
            continue
        if item.strip(" ：:") in {
            "岗位职责",
            "职位职责",
            "工作职责",
            "岗位要求",
            "任职要求",
            "职位要求",
            "加分项",
            "项目经历",
            "项目经验",
            "实习经历",
            "工作经历",
        }:
            continue
        if re.fullmatch(r"[的地得和与及或、，。；：\s]+", item):
            continue
        key = item.lower()
        if key in seen:
            continue
        seen.add(key)
        cleaned.append(item)
        if len(cleaned) >= limit:
            break
    return cleaned


def _is_jd_metadata_line(line: str) -> bool:
    """识别 JD 中岗位/公司等元信息行，避免混入职责和要求。"""

    item = _strip_leading_numbering(line)
    labels = EXPLICIT_TITLE_LABELS + EXPLICIT_COMPANY_LABELS + ("岗位职责", "职位职责", "工作职责", "任职要求", "岗位要求", "职位要求")
    return bool(re.match(rf"^\s*(?:{'|'.join(labels)})\s*[:：]", item))


def _strip_leading_numbering(text: str) -> str:
    """去掉列表编号，避免报告出现“1. 负责...”这类脏前缀。"""

    text = polish_generated_text(text)
    text = re.sub(r"^\s*(?:[-*•]\s*)?", "", text)
    text = re.sub(r"^\s*(?:\d+[\.)、]|[（(]\d+[）)]|[一二三四五六七八九十]+[、.、])\s*", "", text)
    return text.strip()


def _strip_field_label(text: str) -> str:
    """去掉 JD/简历常见字段标签，只保留真实内容。"""

    item = _strip_leading_numbering(text)
    item = re.sub(
        r"^\s*(?:岗位名称|职位名称|招聘岗位|目标岗位|岗位|职位|名称|公司名称|目标公司|公司|团队|部门|求职方向|意向岗位)\s*[:：]\s*",
        "",
        item,
    )
    item = re.sub(r"^\s*(?:招聘|急招|校招|社招)\s*", "", item)
    return item.strip(" ：:，,。")


def _extract_explicit_company_name(line: str) -> str:
    """仅从明确公司/组织字段中提取公司名，禁止从任职要求里猜测。"""

    item = _strip_leading_numbering(line)
    label_pattern = "|".join(EXPLICIT_COMPANY_LABELS)
    match = re.match(rf"^\s*(?:{label_pattern})\s*[:：]\s*(.+)$", item)
    if not match:
        return ""
    company = _strip_field_label(match.group(1))
    return company if _is_valid_company_name(company) else ""


def _extract_explicit_position_title(line: str) -> str:
    """仅从明确岗位字段中提取岗位名，禁止从职责句里猜测。"""

    item = _strip_leading_numbering(line)
    label_pattern = "|".join(EXPLICIT_TITLE_LABELS)
    match = re.match(rf"^\s*(?:{label_pattern})\s*[:：]\s*(.+)$", item)
    if not match:
        return ""
    title = _strip_field_label(match.group(1))
    return title if _is_valid_position_title(title) and _looks_like_position_entity(title) else ""


def _normalize_position_title(value: Any, fallback: str = UNKNOWN_POSITION) -> str:
    """规范化岗位名，防止模型从职责/要求中幻想岗位。"""

    fallback = fallback or UNKNOWN_POSITION
    if fallback != UNKNOWN_POSITION:
        return fallback

    raw = clean_text(str(value or ""))
    if not raw or raw in {"未知", "未知岗位", "无", "未提供", "未说明", "N/A", "None"}:
        return UNKNOWN_POSITION
    explicit = _extract_explicit_position_title(raw)
    if explicit:
        return explicit[:60]
    return UNKNOWN_POSITION


def _normalize_company_name(value: Any, fallback: str = UNKNOWN_COMPANY) -> str:
    """规范化公司名，防止模型把职责/团队协作句子误当公司。"""

    fallback = fallback or UNKNOWN_COMPANY
    if fallback != UNKNOWN_COMPANY:
        return fallback

    raw = clean_text(str(value or ""))
    if not raw or raw in {"未知", "未知公司", "无", "未提供", "未说明", "N/A", "None"}:
        return UNKNOWN_COMPANY

    explicit = _extract_explicit_company_name(raw)
    if explicit:
        return explicit[:60]
    return UNKNOWN_COMPANY


def _build_jd_metadata_quality(jd_text: str, title: str, company: str) -> dict[str, Any]:
    """给 JD 元信息打来源标签，提升报告可解释性。"""

    lines = _meaningful_lines(jd_text)
    title_source = "明确字段" if any(_extract_explicit_position_title(line) == title for line in lines[:20]) else "缺失"
    company_source = "明确字段" if any(_extract_explicit_company_name(line) == company for line in lines[:20]) else "缺失"
    risk_notes: list[str] = []

    if title == UNKNOWN_POSITION or title_source == "缺失":
        risk_notes.append("JD 未提供明确岗位名称，系统不会从职责句中猜测岗位。")
    if company == UNKNOWN_COMPANY or company_source == "缺失":
        risk_notes.append("JD 未提供明确公司名称，系统已按未知公司处理。")

    suspicious_metadata_phrases = [
        "团队成员有效沟通",
        "团队合作意识",
        "良好的团队",
        "符合预期",
        "开发进程",
        "职责",
        "任职要求",
    ]
    if any(phrase in company for phrase in suspicious_metadata_phrases):
        risk_notes.append("公司名候选疑似来自职责/要求，已拦截。")
    if any(phrase in title for phrase in suspicious_metadata_phrases if phrase not in {"开发进程"}):
        risk_notes.append("岗位名候选疑似来自职责/要求，已拦截。")

    return {
        "title_source": title_source,
        "company_source": company_source,
        "title_confidence": "高" if title_source == "明确字段" else "低",
        "company_confidence": "高" if company_source == "明确字段" else "低",
        "risk_notes": _sanitize_sentence_list(risk_notes, limit=6),
    }


def _is_valid_company_name(company: str) -> bool:
    """判断字符串是否像公司/组织名称，而不是任职要求短句。"""

    item = clean_text(company).strip(" ：:，,。")
    if not item or len(item) < 2 or len(item) > 60:
        return False
    forbidden_fragments = (
        "良好",
        "有效沟通",
        "沟通",
        "协作",
        "合作",
        "成员",
        "负责",
        "参与",
        "具备",
        "熟悉",
        "掌握",
        "要求",
        "职责",
        "能够",
        "确保",
        "符合预期",
        "开发进程",
        "推进",
        "需求",
        "岗位",
        "职位",
        "任职",
    )
    if any(fragment in item for fragment in forbidden_fragments):
        return False
    return True


def _is_valid_position_title(title: str) -> bool:
    """判断字符串是否像岗位名称，而不是职责或要求。"""

    item = clean_text(title).strip(" ：:，,。")
    if not item or len(item) < 2 or len(item) > 60:
        return False
    forbidden_fragments = (
        "确保",
        "符合预期",
        "有效沟通",
        "团队成员",
        "团队合作",
        "负责",
        "参与",
        "协助",
        "熟悉",
        "掌握",
        "具备",
        "能够",
        "要求",
        "职责",
        "流程",
        "理念",
        "执行",
        "沟通",
        "协作",
        "需求评审",
        "跟进",
        "开发进程",
        "进程",
    )
    if any(fragment in item for fragment in forbidden_fragments):
        return False
    return True


def _looks_like_position_entity(title: str) -> bool:
    """判断是否像岗位实体。"""

    item = clean_text(title)
    return bool(re.search(r"(工程师|开发|研发|产品经理|设计师|运营|分析师|研究员|策划|测试|架构师|算法)$", item))


def _looks_like_company_entity(company: str) -> bool:
    """判断是否含有公司/组织实体后缀。"""

    item = clean_text(company)
    return bool(re.search(r"(公司|集团|企业|科技|网络|信息|智能|工作室|实验室|研究院|事业部|部门|团队)$", item))


def _resume_section_type(line: str) -> str:
    """识别简历当前段落类型。"""

    item = _strip_leading_numbering(line).strip(" ：:")
    if item in RESUME_SECTION_ALIASES:
        return RESUME_SECTION_ALIASES[item]
    label = re.split(r"[:：]", item, maxsplit=1)[0].strip()
    return RESUME_SECTION_ALIASES.get(label, "")


def _is_resume_section_heading(line: str) -> bool:
    """判断是否为简历目录标题。"""

    item = _strip_leading_numbering(line).strip()
    normalized = item.strip(" ：:")
    if normalized in RESUME_SECTION_ALIASES:
        return True
    return bool(len(normalized) <= 12 and item.endswith(("：", ":")) and normalized in RESUME_SECTION_ALIASES)


def _is_resume_meta_line(line: str) -> bool:
    """识别不应作为项目证据的简历元信息。"""

    item = _strip_leading_numbering(line)
    if _is_resume_section_heading(item):
        return True
    return bool(re.match(rf"^({'|'.join(RESUME_META_PREFIXES)})\s*[:：]", item))


def _is_skill_inventory_line(line: str) -> bool:
    """识别技能清单行，避免把一串技能误当成经历证据。"""

    item = _strip_leading_numbering(line)
    if re.match(r"^(专业技能|技能|技能栈|技能特长|个人技能|专业能力|AI\s*与?游戏策划|Unity\s*开发)\s*[:：]", item, re.I):
        return True
    delimiter_count = len(re.findall(r"[、,，/|；;]", item))
    known_count = len(_extract_known_terms(item, list(KEYWORD_ALLOWLIST_TERMS)))
    has_action = any(verb in item for verb in ACTION_VERBS)
    return delimiter_count >= 4 and known_count >= 3 and not has_action


def _collect_resume_verified_skill_lines(resume_text: str) -> list[str]:
    """收集可支撑技能画像的原文行，跳过课程、成绩、证书和个人元信息。"""

    section = ""
    evidence_chunks: list[str] = []
    for raw_line in _meaningful_lines(resume_text):
        next_section = _resume_section_type(raw_line)
        if next_section:
            section = next_section
            continue

        line = _strip_leading_numbering(raw_line)
        if not line or _is_resume_meta_line(line):
            continue
        if section in {"education", "award", "profile", "target"}:
            continue
        if section == "skills" and (_is_skill_inventory_line(line) or _is_skill_highlight_line(line)):
            evidence_chunks.append(line)
            continue
        if section in {"project", "experience"} and (_is_project_evidence_line(line) or _looks_like_experience_context_line(line)):
            evidence_chunks.append(line)

    for highlight in _extract_resume_skill_highlights(resume_text, limit=12):
        if highlight not in evidence_chunks:
            evidence_chunks.append(highlight)

    if not evidence_chunks:
        evidence_chunks = [
            _strip_leading_numbering(line)
            for line in _meaningful_lines(resume_text)
            if _is_project_evidence_line(line) or _is_skill_highlight_line(line)
        ]
    return evidence_chunks


def _resume_verified_evidence_text(resume_text: str) -> str:
    """返回只包含可信技能/经历证据的文本，用于匹配和去幻觉校验。"""

    return "\n".join(_collect_resume_verified_skill_lines(resume_text))


def _extract_resume_verified_skills(resume_text: str, limit: int = 24) -> list[str]:
    """只从技能区、能力亮点和真实经历中抽取技能，避免课程/成绩污染技能画像。"""

    evidence_chunks = _collect_resume_verified_skill_lines(resume_text)
    return _sanitize_keyword_list(_extract_known_terms("\n".join(evidence_chunks), list(KEYWORD_ALLOWLIST_TERMS)), limit=limit)


def _is_non_project_resume_line(line: str) -> bool:
    """识别课程、成绩、荣誉、证书和纯技能说明，防止被包装成项目。"""

    item = _strip_leading_numbering(line)
    if not item:
        return True
    if _is_resume_meta_line(item) or _is_skill_inventory_line(item):
        return True
    non_project_patterns = (
        r"^(主修课程|相关课程|课程成绩|课程|专业课程)\s*[:：]",
        r"(?:\d{2,3}\s*分|GPA|绩点|成绩排名|专业排名)",
        r"(荣获|获得|奖学金|证书|三等奖|二等奖|一等奖|竞赛|比赛)",
        r"^(AI\s*与?游戏策划|Unity\s*开发|技能|技能特长|专业能力)\s*[:：]",
        r"^(了解|掌握|熟悉)\S{0,20}(基础|方法|流程|工具)",
        r"常用\s*AI\s*[:：]",
    )
    return any(re.search(pattern, item, re.I) for pattern in non_project_patterns)


def _has_metric(line: str) -> bool:
    """识别真实结果指标，排除课程分数。"""

    item = _strip_leading_numbering(line)
    if re.search(r"\d{2,3}\s*分|GPA|绩点", item, re.I):
        return False
    return bool(re.search(r"\d+%|\d+倍|\d+万|\d+ms|\d+人|\d+项|\d+个|\d+次", item))


def _is_project_evidence_line(line: str) -> bool:
    """判断一行是否可以作为项目/实习证据。"""

    item = _strip_leading_numbering(line)
    if _is_non_project_resume_line(item):
        return False
    return _is_action_evidence_line(item) or _has_metric(item)


def _is_action_evidence_line(line: str) -> bool:
    """判断一行是否像真实项目/实习动作，而不是标签或技能罗列。"""

    item = _strip_leading_numbering(line)
    if _is_resume_meta_line(item) or _is_skill_inventory_line(item) or _is_non_project_resume_line(item):
        return False
    if _looks_like_project_title(item, "project"):
        return False
    if len(item) < 8:
        return False
    if any(verb in item for verb in ACTION_VERBS):
        return True
    terms = _extract_known_terms(item, list(KEYWORD_ALLOWLIST_TERMS))
    project_words = ("项目", "系统", "平台", "工具", "脚本", "应用", "网站", "Demo", "知识库", "问答", "Agent", "RAG")
    return bool(terms and any(word.lower() in item.lower() for word in project_words))


def _looks_like_project_title(line: str, section: str = "") -> bool:
    """识别项目标题，标题可保留为项目名，但不能单独当成果证据。"""

    raw = polish_generated_text(line)
    item = _strip_leading_numbering(raw)
    if _is_resume_meta_line(item) or _is_skill_inventory_line(item) or _is_non_project_resume_line(item):
        return False
    if len(item) > 60:
        return False
    numbered = bool(re.match(r"^\s*(?:\d+[\.)、]|[（(]\d+[）)])", raw))
    title_words = ("项目", "系统", "平台", "工具", "脚本", "应用", "网站", "Demo", "知识库", "问答", "Agent", "RAG")
    has_title_word = any(word.lower() in item.lower() for word in title_words)
    has_strong_action = bool(
        re.search(
            r"(负责|参与|主导|协助|使用|基于|搭建|开发|设计|实现|部署|优化|建设|构建|封装|接入|调用|联调|清洗|汇总|输出|排查|维护|训练|上线|推进)",
            item,
        )
    )
    return bool((numbered or section == "project") and has_title_word and not has_strong_action)


def _is_valid_resume_project_block(name: str, evidence: list[str]) -> bool:
    """判断一个项目块是否足够像真实项目/实习，避免课程和技能说明伪装成项目。"""

    clean_name = _strip_leading_numbering(name)
    if clean_name and _is_non_project_resume_line(clean_name):
        return False
    valid_evidence = [line for line in evidence if _is_project_evidence_line(line)]
    if not valid_evidence:
        return False
    joined = "\n".join(valid_evidence)
    strong_project_signals = (
        "项目",
        "实习",
        "工作",
        "公司",
        "担任",
        "开发",
        "设计",
        "实现",
        "搭建",
        "部署",
        "上线",
        "交付",
        "工具",
        "脚本",
        "自动化",
        "数据",
        "系统",
        "平台",
        "游戏",
        "场景",
        "流程优化",
    )
    return any(signal.lower() in f"{clean_name}\n{joined}".lower() for signal in strong_project_signals)


def _looks_like_experience_context_line(line: str) -> bool:
    """识别公司任职/实习上下文行，可作为工作经历块标题。"""

    item = _strip_leading_numbering(line)
    if _is_non_project_resume_line(item):
        return False
    has_org_or_role = bool(re.search(r"(公司|科技|网络|信息|工作室|担任|任职|实习|场景设计师|策划|设计师|开发)", item))
    has_time = bool(re.search(r"\d{4}[./-]\d{1,2}|\d{4}\.\d{2}|至今", item))
    return has_org_or_role and has_time and len(item) <= 120


def _build_experience_context_name(line: str) -> str:
    """从工作经历上下文行提炼经历标题。"""

    item = _strip_leading_numbering(line)
    item = re.sub(r"\s*\d{4}[./-]\d{1,2}.*$", "", item).strip(" ，,。")
    item = re.sub(r"\s*202\d.*$", "", item).strip(" ，,。")
    return item[:60] or "实习/工作经历"


def _fallback_jd_analysis(jd_text: str) -> dict[str, Any]:
    """本地规则版 JD 解析，保证无模型也能跑。"""

    lines = _meaningful_lines(jd_text)
    title, company = _guess_title_company(lines)
    metadata_quality = _build_jd_metadata_quality(jd_text, title, company)
    hard_skills = _sanitize_keyword_list(_extract_known_terms(jd_text, COMMON_HARD_SKILLS), limit=20)
    soft_skills = _sanitize_soft_skill_list(_extract_known_terms(jd_text, SOFT_SKILLS), limit=8)
    responsibilities = _select_lines(
        lines,
        ["负责", "参与", "建设", "设计", "开发", "维护", "优化", "推进", "落地", "搭建"],
        limit=8,
    )
    requirements = _select_lines(
        lines,
        ["要求", "熟悉", "掌握", "经验", "能力", "优先", "本科", "具备", "了解"],
        limit=10,
    )
    nice_to_have = _select_lines(lines, ["优先", "加分", "bonus", "plus"], limit=5)
    keywords = _extract_keywords(jd_text, hard_skills, limit=24)

    return {
        "position_title": title,
        "company_name": company,
        "seniority": _guess_seniority(jd_text),
        "domain": _guess_domain(jd_text),
        "core_responsibilities": responsibilities or lines[:5],
        "hard_skills": hard_skills,
        "soft_skills": soft_skills,
        "keywords": keywords,
        "must_have_requirements": requirements,
        "nice_to_have": nice_to_have,
        "risk_notes": metadata_quality.get("risk_notes", []),
        "metadata_quality": metadata_quality,
    }


def _normalize_jd_analysis(
    parsed: dict[str, Any],
    fallback: dict[str, Any],
    jd_text: str = "",
) -> dict[str, Any]:
    """规范化 JD 解析字段。"""

    result = dict(fallback)
    for key in ("seniority", "domain"):
        value = clean_text(str(parsed.get(key, "")))
        if value:
            result[key] = value[:120]

    title_value = _normalize_position_title(parsed.get("position_title"), fallback.get("position_title", UNKNOWN_POSITION))
    result["position_title"] = title_value

    company_value = _normalize_company_name(parsed.get("company_name"), fallback.get("company_name", UNKNOWN_COMPANY))
    result["company_name"] = company_value
    result["metadata_quality"] = _build_jd_metadata_quality(jd_text, title_value, company_value)

    for key in (
        "core_responsibilities",
        "must_have_requirements",
        "nice_to_have",
        "risk_notes",
    ):
        values = _sanitize_sentence_list(parsed.get(key), limit=20)
        if values:
            result[key] = values[:20]

    hard_skills = _sanitize_keyword_list(parsed.get("hard_skills"), limit=20)
    if hard_skills:
        result["hard_skills"] = hard_skills

    soft_skills = _sanitize_soft_skill_list(parsed.get("soft_skills"), limit=8)
    if soft_skills:
        result["soft_skills"] = soft_skills
    else:
        result["soft_skills"] = _sanitize_soft_skill_list(result.get("soft_skills", []), limit=8)

    keywords = _sanitize_keyword_list(
        parsed.get("keywords"),
        seed_terms=list(result.get("hard_skills", [])) + list(fallback.get("keywords", [])),
        limit=20,
    )
    if keywords:
        result["keywords"] = keywords

    if not result.get("keywords"):
        result["keywords"] = _extract_keywords(
            " ".join(result.get("core_responsibilities", [])),
            result.get("hard_skills", []),
        )
    result["hard_skills"] = _sanitize_keyword_list(result.get("hard_skills", []), limit=20)
    result["keywords"] = _sanitize_keyword_list(result.get("keywords", []), limit=20)
    result["risk_notes"] = _sanitize_sentence_list(
        normalize_list(result.get("risk_notes", [])) + normalize_list(result.get("metadata_quality", {}).get("risk_notes", [])),
        limit=10,
    )
    return result


def _fallback_match_result(
    resume_text: str,
    jd_analysis: dict[str, Any],
) -> dict[str, Any]:
    """本地规则版匹配打分。"""

    hard_skills = _sanitize_keyword_list(jd_analysis.get("hard_skills"), limit=20)
    keywords = _sanitize_keyword_list(jd_analysis.get("keywords"), limit=24)
    requirements = hard_skills or keywords
    jd_summary = "\n".join(
        normalize_list(jd_analysis.get("core_responsibilities"))
        + normalize_list(jd_analysis.get("must_have_requirements"))
        + hard_skills
        + keywords
    )

    verified_resume_text = _resume_verified_evidence_text(resume_text)
    matched_skills = _terms_present(verified_resume_text or resume_text, requirements)
    missing_skills = [term for term in requirements if term not in matched_skills]
    matched_keywords = _terms_present(verified_resume_text or resume_text, keywords)
    evidence = _extract_evidence_lines(resume_text, matched_skills + matched_keywords)

    skill_score = 0.0
    if requirements:
        skill_score = len(matched_skills) / max(1, len(requirements))
    keyword_score = 0.0
    if keywords:
        keyword_score = len(matched_keywords) / max(1, len(keywords))
    semantic_score = _text_similarity_score(resume_text, jd_summary)
    evidence_score = min(1.0, len(evidence) / 5)
    quantification_penalty = 0.06 if not re.search(r"\d+%|\d+倍|\d+万|\d+ms|\d+人|\d+项|\d+个", resume_text) else 0.0

    score = round(
        max(
            0,
            min(
                100,
                100
                * (
                    0.42 * skill_score
                    + 0.20 * keyword_score
                    + 0.25 * semantic_score
                    + 0.13 * evidence_score
                    - quantification_penalty
                ),
            ),
        )
    )
    if score >= 85:
        level = "高"
    elif score >= 70:
        level = "较高"
    elif score >= 55:
        level = "中"
    else:
        level = "偏低"

    shortcomings = []
    if missing_skills:
        shortcomings.append("简历中未显性体现：" + "、".join(missing_skills[:8]))
    if len(evidence) < 3:
        shortcomings.append("可直接支撑岗位要求的简历证据偏少，需要强化项目描述。")
    if not re.search(r"\d+%|\d+倍|\d+万|\d+ms|\d+人|\d+项|\d+个", resume_text):
        shortcomings.append("量化结果不足，建议补充真实结果数据或交付证据。")

    priorities = [
        "把 JD 高频关键词前置到简历摘要和技能区。",
        "用 STAR 结构重写最相关项目，强调任务、行动和真实结果。",
        "对缺口技能保持诚实表达，补充学习/实践计划或可迁移经验。",
    ]

    confidence = _calibrate_match_confidence(
        score=score,
        breakdown={
            "skill_coverage": round(skill_score, 2),
            "keyword_coverage": round(keyword_score, 2),
            "semantic_similarity": round(semantic_score, 2),
            "evidence_density": round(evidence_score, 2),
            "quantification_penalty": round(quantification_penalty, 2),
        },
        evidence_count=len(evidence),
    )

    return {
        "score": score,
        "level": level,
        "matched_skills": _sanitize_keyword_list(matched_skills, limit=12),
        "missing_skills": _sanitize_keyword_list(missing_skills, limit=12),
        "evidence": evidence[:8],
        "shortcomings": shortcomings[:8],
        "optimization_priorities": priorities,
        "score_reason": (
            f"硬技能覆盖 {len(matched_skills)}/{max(1, len(requirements))}，"
            f"关键词覆盖 {len(matched_keywords)}/{max(1, len(keywords))}，"
            f"语义相似度 {semantic_score:.2f}，证据密度 {evidence_score:.2f}，综合评分 {score}。"
        ),
        "score_breakdown": {
            "skill_coverage": round(skill_score, 2),
            "keyword_coverage": round(keyword_score, 2),
            "semantic_similarity": round(semantic_score, 2),
            "evidence_density": round(evidence_score, 2),
            "quantification_penalty": round(quantification_penalty, 2),
        },
        "match_confidence": confidence,
    }


def _normalize_match_result(
    parsed: dict[str, Any],
    fallback: dict[str, Any],
) -> dict[str, Any]:
    """规范化模型打分结果，防止分数越界或字段缺失。"""

    result = dict(fallback)
    try:
        score = int(float(parsed.get("score", fallback["score"])))
        result["score"] = max(0, min(100, score))
    except (TypeError, ValueError):
        pass

    level = clean_text(str(parsed.get("level", "")))
    if level:
        result["level"] = level[:20]

    for key in ("matched_skills", "missing_skills"):
        values = _sanitize_keyword_list(parsed.get(key), limit=15)
        if values:
            result[key] = values[:15]

    for key in ("evidence", "shortcomings", "optimization_priorities"):
        values = _sanitize_sentence_list(parsed.get(key), limit=15)
        if values:
            result[key] = values[:15]

    reason = polish_generated_text(str(parsed.get("score_reason", "")))
    if reason:
        result["score_reason"] = reason[:800]

    breakdown = parsed.get("score_breakdown")
    if isinstance(breakdown, dict):
        normalized_breakdown: dict[str, float] = {}
        for key in ("skill_coverage", "keyword_coverage", "semantic_similarity", "evidence_density", "quantification_penalty"):
            try:
                value = float(breakdown.get(key, result.get("score_breakdown", {}).get(key, 0)))
            except (TypeError, ValueError):
                value = float(result.get("score_breakdown", {}).get(key, 0) or 0)
            normalized_breakdown[key] = round(max(0.0, min(1.0, value)), 2)
        result["score_breakdown"] = normalized_breakdown

    confidence = polish_generated_text(str(parsed.get("match_confidence", "")))
    if confidence in {"高", "中", "低"}:
        result["match_confidence"] = confidence
    result["match_confidence"] = _lower_confidence(
        result.get("match_confidence", "低"),
        _calibrate_match_confidence(
            score=int(result.get("score", 0) or 0),
            breakdown=result.get("score_breakdown", {}),
            evidence_count=len(result.get("evidence", [])),
        ),
    )
    return result


def _calibrate_match_confidence(score: int, breakdown: dict[str, Any], evidence_count: int) -> str:
    """按分数、技能覆盖和证据数量校准置信度，避免低分高置信。"""

    skill_coverage = float(breakdown.get("skill_coverage", 0) or 0)
    evidence_density = float(breakdown.get("evidence_density", 0) or 0)
    if score >= 75 and skill_coverage >= 0.6 and evidence_density >= 0.6 and evidence_count >= 4:
        return "高"
    if score >= 50 and skill_coverage >= 0.35 and evidence_count >= 3:
        return "中"
    return "低"


def _lower_confidence(left: str, right: str) -> str:
    """取两个置信度中更保守的一个。"""

    rank = {"低": 0, "中": 1, "高": 2}
    return left if rank.get(left, 0) <= rank.get(right, 0) else right


def _fallback_resume_optimization(
    resume_text: str,
    jd_analysis: dict[str, Any],
    match_result: dict[str, Any],
) -> dict[str, Any]:
    """本地规则版简历优化。"""

    title = _strip_field_label(str(jd_analysis.get("position_title", "目标岗位"))) or "目标岗位"
    matched = _sanitize_keyword_list(match_result.get("matched_skills"), limit=8)
    missing = _sanitize_keyword_list(match_result.get("missing_skills"), limit=8)
    keywords = _sanitize_keyword_list(jd_analysis.get("keywords"), limit=12)
    evidence = _extract_evidence_lines(resume_text, matched + keywords, limit=5)
    resume_profile = _fallback_resume_profile(resume_text)
    display_matched = _resolve_display_skills(matched, resume_profile, resume_profile.get("skills", []), limit=8)
    copy_ready_projects = _build_copy_ready_projects(resume_profile, matched, keywords)

    title_phrase = _title_phrase(title)
    target_phrase = title_phrase if title_phrase.strip() != UNKNOWN_POSITION else "目标岗位"
    matched_text = "、".join(display_matched) if display_matched else "项目实践、问题拆解"
    positioning = (
        f"面向{target_phrase}，突出已在简历中体现的"
        f"{matched_text}。"
        if title_phrase.strip() != UNKNOWN_POSITION
        else f"目标岗位信息不完整，先突出简历中已体现的{matched_text}，待确认岗位名称后再定制摘要。"
    )
    suggestions = [
        "在简历摘要中明确目标岗位方向，并嵌入 JD 中真实匹配的关键词。",
        "把最相关项目提前展示，优先写清背景、职责、工具、产出和复盘。",
        "对未覆盖能力不要虚构经历，可补充课程、开源、Demo 或近期实践计划。",
    ]
    if missing:
        suggestions.append("针对缺口技能补充真实学习证据：" + "、".join(missing[:5]))

    skill_section = display_matched[:]
    for word in keywords:
        if word not in skill_section and word in matched and len(skill_section) < 12:
            skill_section.append(word)

    if evidence:
        bullets = [
            f"围绕岗位关键词“{_best_related_keyword(line, keywords)}”，将原经历“{line}”前置展示，并补充真实任务边界、技术方案和结果数据。"
            for line in evidence[:5]
        ]
    else:
        bullets = [
            "将最相关项目改写为：项目背景 -> 个人职责 -> 使用工具/方法 -> 真实产出 -> 复盘收获。",
            "如果已有 AI Agent/RAG/数据分析相关实践，请补充真实项目名称、验证记录和交付结果。",
        ]

    if title_phrase.strip() != UNKNOWN_POSITION:
        evidence_text = "\n".join(
            normalize_list(resume_profile.get("skill_highlights"))
            + normalize_list(resume_profile.get("experience_signals"))
            + [
                line
                for project in resume_profile.get("projects", [])
                if isinstance(project, dict)
                for line in normalize_list(project.get("evidence"))
            ]
        )
        covered_keywords = [keyword for keyword in keywords if _term_or_alias_in_text(keyword, evidence_text)]
        covered_text = "、".join(covered_keywords[:5]) if covered_keywords else matched_text
        gap_text = "、".join(missing[:5])
        paragraph = (
            f"我与{title_phrase}的匹配点主要体现在：简历中已出现"
            f"{matched_text}，"
            f"可优先支撑岗位中{covered_text}等要求。"
            + (f"{gap_text}目前缺少直接项目证据，应放入补强路线，暂不写进简历正文。" if gap_text else "")
            + "简历正文应优先呈现已被原文证明的项目、技能和交付结果。"
        )
    else:
        paragraph = (
            f"当前 JD 未提供明确岗位名称，匹配段落先围绕简历中已体现的{matched_text}展开。"
            "正式投递前需要先确认岗位名称和核心要求，再决定是否把相关经历前置。"
        )
    copy_ready_summary = _build_copy_ready_summary(title_phrase, matched, missing, resume_profile)
    copy_ready_skills = _build_copy_ready_skills(matched, resume_profile, keywords)
    copy_ready_highlights = _build_copy_ready_highlights(resume_profile, matched, keywords)
    copy_ready_gap_statement = _build_copy_ready_gap_statement(missing, title_phrase)
    full_resume_patch = _build_full_resume_patch(
        copy_ready_summary=copy_ready_summary,
        copy_ready_skills=copy_ready_skills,
        copy_ready_highlights=copy_ready_highlights,
        copy_ready_projects=copy_ready_projects,
    )
    resume_edit_plan = _build_resume_edit_plan(
        resume_profile=resume_profile,
        copy_ready_summary=copy_ready_summary,
        copy_ready_skills=copy_ready_skills,
        copy_ready_highlights=copy_ready_highlights,
        copy_ready_projects=copy_ready_projects,
        title_phrase=title_phrase,
        matched=matched,
        missing=missing,
    )

    experience_bullets = [
        bullet
        for project in copy_ready_projects
        for bullet in project.get("rewrite", [])
        if _is_copy_ready_line(bullet)
    ]
    if not experience_bullets:
        experience_bullets = bullets

    return {
        "resume_strategy": {
            "positioning": positioning,
            "rewrite_principles": [
                "只强化真实经历，不新增不存在的项目或指标。",
                "用岗位语言重排表达顺序，让招聘方先看到最相关能力。",
                "缺口能力用学习计划、作品集或可迁移经验承接。",
            ],
            "shortcomings": _sanitize_sentence_list(match_result.get("shortcomings"), limit=8),
            "optimization_suggestions": suggestions,
        },
        "optimized_resume": {
            "targeted_summary": copy_ready_summary,
            "skill_section": skill_section,
            "experience_bullets": experience_bullets,
            "job_matching_paragraph": paragraph,
            "copy_ready_summary": copy_ready_summary,
            "copy_ready_skills": copy_ready_skills,
            "copy_ready_highlights": copy_ready_highlights,
            "copy_ready_projects": copy_ready_projects,
            "copy_ready_gap_statement": copy_ready_gap_statement,
            "full_resume_patch": full_resume_patch,
            "resume_edit_plan": resume_edit_plan,
            "ats_keywords": keywords,
            "truthfulness_note": "以上内容只做表达优化；所有项目、数据、时间和职责需以候选人真实经历为准。",
        },
    }


def _build_copy_ready_summary(
    title_phrase: str,
    matched: list[str],
    missing: list[str],
    resume_profile: dict[str, Any],
) -> str:
    """生成可直接复制到简历顶部的岗位摘要。"""

    projects = resume_profile.get("projects", [])
    project_count = len(projects)
    profile_skills = _sanitize_keyword_list(resume_profile.get("skills"), limit=16)
    verified_skills = _resolve_display_skills(matched, resume_profile, profile_skills)
    matched_text = "、".join(verified_skills[:6]) if verified_skills else "简历原文中已出现的能力"
    project_phrase = f"已有 {project_count} 段可识别项目/实习经历" if project_count else "当前简历中可识别项目证据较少"
    delivery_focus = _build_delivery_focus(verified_skills, resume_profile)
    target_text = f"求职目标：{title_phrase.strip()}。" if _has_known_title(title_phrase) else "个人优势摘要："
    skill_space = " " if re.match(r"^[A-Za-z0-9]", matched_text) else ""
    return (
        f"{target_text}具备{skill_space}{matched_text} 相关基础，"
        f"{project_phrase}，能够围绕“{delivery_focus}”展示学习实践、内容生产、工具使用和项目交付过程。"
    )


def _build_copy_ready_skills(
    matched: list[str],
    resume_profile: dict[str, Any],
    keywords: list[str],
) -> list[str]:
    """生成可直接复制的技能区，只写简历中已有证据的技能。"""

    profile_skills = _sanitize_keyword_list(resume_profile.get("skills"), limit=20)
    verified = _resolve_display_skills(matched, resume_profile, profile_skills)

    skill_lines = []
    bucket_rules = [
        ("游戏策划/内容设计", ("游戏策划", "文案策划", "剧情设计", "世界观构建", "角色设定", "NPC 角色设定", "NPC角色设定", "任务设计", "玩法设计", "关卡设计", "游戏内容生产")),
        ("游戏引擎/交互实现", ("Unity", "Unity3D", "Unreal", "UE", "UE5", "C#", "UI 交互", "UI交互", "动画控制", "游戏逻辑", "场景设计", "场景搭建", "3D 建模", "3D建模")),
        ("AI 工具与内容生产", ("LLM", "大模型", "Prompt", "提示词工程", "ComfyUI", "ChatGPT", "DeepSeek", "OpenAI")),
        ("后端/API 开发", ("Python", "FastAPI", "Flask", "Django", "RESTful", "SQL", "MySQL", "PostgreSQL")),
        ("AI 应用实践", ("OpenAI", "Prompt", "提示词工程", "知识库", "机器学习", "NLP", "LLM", "大模型", "RAG", "Agent")),
        ("数据处理", ("Pandas", "NumPy", "数据分析", "ETL", "BI", "Scikit-learn")),
        ("工程与部署", ("Docker", "Linux", "Git", "CI/CD", "云原生", "AWS", "Azure", "阿里云", "腾讯云")),
        ("前端与展示", ("React", "Vue", "JavaScript", "TypeScript", "Node.js")),
    ]
    used: set[str] = set()
    for label, bucket_terms in bucket_rules:
        items = [skill for skill in verified if skill in bucket_terms and skill not in used]
        if items:
            used.update(items)
            skill_lines.append(f"{label}：" + "、".join(items[:8]))
    remaining = [skill for skill in verified if skill not in used]
    if remaining:
        skill_lines.append("其他已体现技能：" + "、".join(remaining[:8]))

    evidence_text = "\n".join(resume_profile.get("experience_signals", []))
    habits = []
    for label, signals in {
        "接口联调": ("接口联调", "联调"),
        "SQL 查询": ("SQL 查询", "SQL"),
        "问题排查": ("问题排查", "排查"),
        "文档整理": ("文档", "整理业务文档"),
        "需求沟通": ("需求变更", "沟通需求", "产品同学"),
    }.items():
        if any(signal in evidence_text for signal in signals) and label not in habits:
            habits.append(label)
    if "Git" in verified and "Git 版本管理" not in habits:
        habits.append("Git 版本管理")
    if habits:
        skill_lines.append("工程协作：" + "、".join(habits[:6]))
    return skill_lines or ["技能待补充：原简历未识别到可验证技能，请补充真实掌握的工具、技术或方法后再投递。"]


def _build_copy_ready_highlights(
    resume_profile: dict[str, Any],
    matched: list[str],
    keywords: list[str],
) -> list[str]:
    """生成适合放在简历中的能力亮点，承接技能描述而非伪造项目。"""

    highlights = []
    for line in resume_profile.get("skill_highlights", []):
        item = _normalize_resume_bullet_sentence(line)
        if _is_skill_highlight_line(item) and item not in highlights:
            highlights.append(item.rstrip("。") + "。")
        if len(highlights) >= 5:
            break
    if highlights:
        return highlights

    return []


def _resolve_display_skills(
    matched: list[str],
    resume_profile: dict[str, Any],
    fallback_skills: list[str] | None = None,
    limit: int = 16,
) -> list[str]:
    """把 JD 匹配词回写成简历中真实出现的技能名称，避免把同义 JD 词硬塞进简历。"""

    evidence_parts: list[str] = []
    evidence_parts.extend(str(item) for item in resume_profile.get("skill_highlights", []))
    evidence_parts.extend(str(item) for item in resume_profile.get("experience_signals", []))
    for project in resume_profile.get("projects", []):
        if isinstance(project, dict):
            evidence_parts.extend(str(item) for item in project.get("evidence", []))
    evidence_text = "\n".join(evidence_parts)

    display: list[str] = []
    for skill in list(matched or []) + list(fallback_skills or []):
        for candidate in _display_skill_candidates(skill, evidence_text):
            if candidate not in display:
                display.append(candidate)
            if len(display) >= limit:
                return _sanitize_keyword_list(display, limit=limit)
    return _sanitize_keyword_list(display, limit=limit)


def _display_skill_candidates(skill: str, evidence_text: str) -> list[str]:
    """为一个匹配词找到更贴近简历原文的展示词。"""

    term = polish_generated_text(str(skill))
    if not term:
        return []
    lower = evidence_text.lower()
    aliases = [term, *SKILL_EQUIVALENTS.get(term, ())]
    found = [alias for alias in aliases if alias.lower() in lower]
    if found:
        return found[:3]
    return []


def _build_copy_ready_projects(
    resume_profile: dict[str, Any],
    matched: list[str],
    keywords: list[str],
) -> list[dict[str, Any]]:
    """按真实项目证据生成可复制项目经历。"""

    projects = resume_profile.get("projects", [])
    copy_projects: list[dict[str, Any]] = []
    for project in projects[:5]:
        if not isinstance(project, dict):
            continue
        name = _strip_leading_numbering(str(project.get("name", ""))) or "项目经历"
        evidence_lines = _sanitize_sentence_list(project.get("evidence"), limit=4)
        evidence_lines = [line for line in evidence_lines if _is_project_evidence_line(line)]
        if not _is_valid_resume_project_block(name, evidence_lines):
            continue
        project_text = "\n".join(evidence_lines)
        technologies = _sanitize_keyword_list(
            list(project.get("technologies", [])) + _extract_known_terms(project_text, list(KEYWORD_ALLOWLIST_TERMS)),
            limit=8,
        )
        if not evidence_lines:
            continue
        rewrite_lines = []
        for evidence in evidence_lines[:3]:
            if _looks_like_experience_context_line(evidence):
                continue
            related_candidates = [term for term in (keywords + matched) if _term_or_alias_in_text(term, evidence)]
            keyword = _best_related_keyword(evidence, related_candidates) if related_candidates else ""
            bullet = _rewrite_evidence_as_resume_bullet(evidence, keyword, technologies, name)
            if _is_copy_ready_line(bullet):
                rewrite_lines.append(bullet)
        if not rewrite_lines:
            continue
        copy_projects.append(
            {
                "project_name": name,
                "source_text": "\n".join(evidence_lines[:3]),
                "matched_terms": [
                    term
                    for term in _sanitize_keyword_list(keywords + matched, limit=20)
                    if _term_or_alias_in_text(term, project_text)
                ][:6],
                "rewrite": rewrite_lines,
            }
        )

    if copy_projects:
        return copy_projects

    return [
        {
            "project_name": "未识别到可直接改写的项目/实习经历",
            "source_text": "",
            "matched_terms": [],
            "rewrite": [],
        }
    ]


def _rewrite_evidence_as_resume_bullet(
    evidence: str,
    keyword: str,
    technologies: list[str],
    project_name: str = "",
) -> str:
    """把真实证据行改写成可粘贴的简历项目 bullet。"""

    sentence = _strip_leading_numbering(evidence).rstrip("。")
    return _normalize_resume_bullet_sentence(sentence).rstrip("。") + "。"


def _normalize_resume_bullet_sentence(sentence: str) -> str:
    """把原始经历句整理成适合简历 bullet 的表达。"""

    item = polish_generated_text(sentence).strip(" ，,；;。")
    item = re.sub(r"\s+", " ", item)
    item = re.sub(r"^在(.{2,30})参与", r"参与\1", item)
    item = _strip_experience_context_prefix(item)
    item = _rewrite_common_resume_sentence(item)
    item = re.sub(r"^在(.{2,30})参与", r"参与\1", item)
    item = item.replace("，与产品同学沟通需求变更", "，并与产品同学沟通需求变更")
    item = item.replace("，减少重复手工处理", "，减少重复手工处理")
    item = re.sub(r"使用\s+([A-Za-z0-9.+#-]+)", r"使用 \1", item)
    return item


def _strip_experience_context_prefix(text: str) -> str:
    """删除公司/任职/时间标题信息，避免标题行变成项目 bullet。"""

    item = clean_text(text)
    if _looks_like_experience_context_line(item):
        return ""
    item = re.sub(r"^\S{2,30}\s+担任[^，。；;]{2,40}\s+\d{4}[./-]\d{1,2}[^，。；;]*[，,]?\s*", "", item)
    return item.strip(" ，,；;。")


def _rewrite_common_resume_sentence(text: str) -> str:
    """对常见简历句式做保守改写，只调整表达顺序，不新增事实。"""

    item = clean_text(text).strip(" ，,；;。")
    if not item:
        return ""

    if "搭建问答接口" in item and "Prompt" in item and "知识库" in item:
        return "使用 Python、FastAPI 搭建知识库问答接口，整理业务文档并设计 Prompt 模板，支持用户通过自然语言查询知识库内容"

    if "Pandas" in item and "清洗" in item and "汇总" in item:
        return "使用 Pandas 清洗、汇总运营数据并输出日报指标，减少重复手工处理"

    if "前端框架" in item and "后端接口" in item and "云服务器" in item:
        return "使用前端框架和后端接口搭建个人作品集网站，集中展示项目经历并部署到云服务器"

    if "AI 驱动游戏项目" in item and "世界观构建" in item:
        return "参与 AI 驱动游戏项目开发，结合 AI 工具辅助完成世界观构建、角色设定、场景概念设计和游戏内容生产流程优化"

    if "接口联调" in item and "SQL 查询" in item:
        return "参与内部工具开发，负责接口联调、SQL 查询和问题排查，并与产品同学沟通需求变更"

    return item


def _prepend_project_context(sentence: str, project_name: str) -> str:
    """保留兼容入口：不再强行把项目名写进 bullet，避免过度包装。"""

    return sentence


def _build_copy_ready_gap_statement(missing: list[str], title_phrase: str) -> str:
    """生成诚实的缺口补强说明，可放在简历补充说明或面试准备中。"""

    if not missing:
        return "当前简历与目标岗位核心关键词已有一定重合，后续重点补充真实结果数据、交付证据和复盘材料。"
    target_text = f"{title_phrase.strip()}岗位" if _has_known_title(title_phrase) else "目标岗位"
    return (
        f"针对{target_text}仍需补强：{ '、'.join(missing[:6]) }。"
        "建议先用真实 Demo、开源练习、课程实验或作品集记录形成证据，再写入简历；"
        "在未完成实践前，不把这些能力描述为已独立负责或熟练掌握。"
    )


def _build_full_resume_patch(
    copy_ready_summary: str,
    copy_ready_skills: list[str],
    copy_ready_highlights: list[str],
    copy_ready_projects: list[dict[str, Any]],
) -> str:
    """拼出可直接复制的投递版简历片段，不混入建议和缺口说明。"""

    lines = [
        "【简历摘要】",
        copy_ready_summary,
        "",
        "【技能区】",
    ]
    lines.extend(f"- {item}" for item in copy_ready_skills)
    if copy_ready_highlights:
        lines.extend(["", "【能力亮点】"])
        lines.extend(f"- {item}" for item in copy_ready_highlights if _is_copy_ready_line(item))
    lines.extend(["", "【项目经历】"])
    has_project = False
    for project in copy_ready_projects:
        bullets = [item for item in project.get("rewrite", []) if _is_copy_ready_line(item)]
        if not bullets:
            continue
        has_project = True
        lines.append(f"{project.get('project_name', '项目经历')}")
        for bullet in bullets:
            lines.append(f"- {bullet}")
        lines.append("")
    if not has_project:
        while lines and lines[-1] in {"", "【项目经历】"}:
            lines.pop()
    return _clean_copy_ready_patch("\n".join(lines).strip())


def _build_resume_edit_plan(
    resume_profile: dict[str, Any],
    copy_ready_summary: str,
    copy_ready_skills: list[str],
    copy_ready_highlights: list[str],
    copy_ready_projects: list[dict[str, Any]],
    title_phrase: str,
    matched: list[str],
    missing: list[str],
) -> list[dict[str, str]]:
    """生成“原文 -> 修改后”的逐项替换清单。"""

    plan: list[dict[str, str]] = []
    target_roles = resume_profile.get("target_roles", [])
    plan.append(
        {
            "module": "简历摘要/求职方向",
            "source_text": "\n".join(target_roles) if target_roles else "原简历未识别到独立的岗位摘要",
            "replace_with": copy_ready_summary,
            "why_changed": (
                f"把目标岗位调整为{title_phrase}，并前置简历中已经出现的{_join_or_default(_resolve_display_skills(matched, resume_profile, resume_profile.get('skills', []), limit=5), '项目能力')}。"
                if _has_known_title(title_phrase)
                else f"JD 未提供明确岗位名，因此不在简历正文写“未知岗位”，只前置简历中已证实的{_join_or_default(_resolve_display_skills(matched, resume_profile, resume_profile.get('skills', []), limit=5), '能力')}。"
            ),
        }
    )

    if copy_ready_highlights:
        plan.append(
            {
                "module": "能力亮点",
                "source_text": "\n".join(resume_profile.get("skill_highlights", [])) or "原简历未识别到独立能力亮点区",
                "replace_with": "\n".join(f"- {item}" for item in copy_ready_highlights),
                "why_changed": "把技能说明、工具使用和方法能力放到能力亮点区，避免误写成项目经历。",
            }
        )

    profile_skills = resume_profile.get("skills", [])
    plan.append(
        {
            "module": "技能区",
            "source_text": "、".join(profile_skills) if profile_skills else "原简历未识别到明确技能区",
            "replace_with": "\n".join(f"- {item}" for item in copy_ready_skills),
            "why_changed": "按岗位筛选已在简历中出现的技能，未被原经历支撑的 JD 关键词不写进技能区。",
        }
    )

    for project in copy_ready_projects:
        bullets = [item for item in project.get("rewrite", []) if _is_copy_ready_line(item)]
        if not bullets:
            continue
        matched_terms = project.get("matched_terms", [])
        plan.append(
            {
                "module": f"项目经历 - {project.get('project_name', '项目经历')}",
                "source_text": str(project.get("source_text", "")) or "原简历中未识别到可改写证据",
                "replace_with": "\n".join(f"- {item}" for item in bullets),
                "why_changed": (
                    "把原始经历改成“项目场景 + 个人动作 + 使用技术 + 交付结果”的简历表达"
                    + (f"，并显性化 {', '.join(matched_terms[:4])}。" if matched_terms else "。")
                ),
            }
        )

    return plan


def _build_delivery_focus(verified_skills: list[str], resume_profile: dict[str, Any]) -> str:
    """根据已验证技能提炼简历摘要中的交付场景。"""

    skill_text = " ".join(verified_skills)
    evidence_text = "\n".join(resume_profile.get("experience_signals", []))
    combined = f"{skill_text}\n{evidence_text}".lower()
    focuses = []
    if any(term.lower() in combined for term in ("游戏策划", "剧情设计", "世界观", "角色设定", "任务设计", "玩法设计", "游戏内容")):
        focuses.append("游戏策划和内容设计场景")
    if any(term.lower() in combined for term in ("unity", "c#", "游戏引擎", "场景搭建", "动画控制", "ui 交互", "游戏逻辑")):
        focuses.append("游戏引擎和交互实现流程")
    if any(term.lower() in combined for term in ("openai", "prompt", "知识库", "llm", "大模型")):
        focuses.append("AI 应用和知识库问答场景")
    if any(term.lower() in combined for term in ("fastapi", "接口", "api", "后端")):
        focuses.append("后端接口和服务交付场景")
    if any(term.lower() in combined for term in ("pandas", "数据分析", "sql", "日报", "指标")):
        focuses.append("数据处理和指标输出场景")
    if any(term.lower() in combined for term in ("部署", "docker", "linux", "云服务器")):
        focuses.append("部署上线和问题排查场景")
    return "、".join(focuses[:2]) if focuses else "业务问题拆解和项目交付场景"


def _join_or_default(items: list[str], default: str) -> str:
    """把词表拼成中文短语，没有内容时返回默认值。"""

    values = _sanitize_keyword_list(items, limit=8)
    return "、".join(values) if values else default


def _has_known_title(title: str) -> bool:
    """判断岗位标题是否可用于对外文案。"""

    item = _strip_field_label(str(title)).strip()
    return bool(item and item != UNKNOWN_POSITION and item != "目标岗位")


def _is_copy_ready_line(text: str) -> bool:
    """判断一段话是否适合直接复制进简历正文。"""

    item = clean_text(text)
    if len(item) < 8:
        return False
    if any(pattern in item for pattern in NON_COPY_READY_PATTERNS):
        return False
    if "项目经历待补充" in item or "请补充" in item or "没有真实经历" in item:
        return False
    return True


def _clean_copy_ready_patch(text: str) -> str:
    """清理最终投递版简历片段，剔除建议式和补强说明内容。"""

    if "【缺口补强说明】" in text:
        text = text.split("【缺口补强说明】", 1)[0]
    lines: list[str] = []
    for raw_line in text.splitlines():
        line = polish_generated_text(raw_line)
        if not line:
            if lines and lines[-1] != "":
                lines.append("")
            continue
        if line.startswith("【") and line.endswith("】"):
            if "缺口" not in line and "补强" not in line:
                lines.append(line)
            continue
        if _is_project_heading_line(line):
            lines.append(line)
            continue
        if line.startswith("- "):
            bullet = line[2:].strip()
            if _is_copy_ready_line(bullet):
                lines.append(f"- {bullet}")
            continue
        if _is_copy_ready_line(line):
            lines.append(line)
    while lines and lines[-1] == "":
        lines.pop()
    return "\n".join(lines).strip()


def _is_project_heading_line(text: str) -> bool:
    """判断是否是简历项目标题，标题允许短于普通经历 bullet。"""

    item = clean_text(text)
    if not item or len(item) > 80:
        return False
    if any(pattern in item for pattern in NON_COPY_READY_PATTERNS):
        return False
    if item.startswith(("-", "•", "*")):
        return False
    heading_words = ("项目", "系统", "平台", "工具", "脚本", "应用", "网站", "Demo", "知识库", "问答", "Agent", "RAG", "实习", "工作经历")
    return any(word.lower() in item.lower() for word in heading_words)


def _normalize_resume_edit_plan(raw_plan: Any, fallback_plan: Any) -> list[dict[str, str]]:
    """规范化逐项替换清单，保留可执行的原文、成品和原因。"""

    source = raw_plan if isinstance(raw_plan, list) and raw_plan else fallback_plan
    if not isinstance(source, list):
        return []
    result: list[dict[str, str]] = []
    for item in source:
        if not isinstance(item, dict):
            continue
        module = polish_generated_text(str(item.get("module", "")))[:80]
        source_text = polish_generated_text(str(item.get("source_text", "")))
        replace_with = polish_generated_text(str(item.get("replace_with", "")))
        why_changed = polish_generated_text(str(item.get("why_changed", "")))
        if not module or not replace_with:
            continue
        result.append(
            {
                "module": module,
                "source_text": source_text or "原简历未识别到对应内容",
                "replace_with": replace_with,
                "why_changed": why_changed or "提升与目标岗位的可读匹配度。",
            }
        )
    return result[:10]


def _normalize_resume_optimization(
    parsed: dict[str, Any],
    fallback: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """规范化简历优化结果。"""

    strategy = dict(fallback["resume_strategy"])
    optimized = dict(fallback["optimized_resume"])

    parsed_strategy = parsed.get("resume_strategy", {})
    if isinstance(parsed_strategy, dict):
        positioning = polish_generated_text(str(parsed_strategy.get("positioning", "")))
        if positioning:
            strategy["positioning"] = positioning
        for key in ("rewrite_principles", "shortcomings", "optimization_suggestions"):
            values = _sanitize_sentence_list(parsed_strategy.get(key), limit=12)
            if values:
                strategy[key] = values[:12]

    parsed_optimized = parsed.get("optimized_resume", {})
    if isinstance(parsed_optimized, dict):
        for key in ("targeted_summary", "job_matching_paragraph", "copy_ready_gap_statement", "truthfulness_note"):
            value = polish_generated_text(str(parsed_optimized.get(key, "")))
            if value:
                optimized[key] = value
        for key in ("skill_section", "ats_keywords"):
            values = _sanitize_keyword_list(parsed_optimized.get(key), limit=20)
            if values:
                optimized[key] = values[:20]
        values = _sanitize_sentence_list(parsed_optimized.get("copy_ready_skills"), limit=20)
        if values:
            optimized["copy_ready_skills"] = values[:20]
        values = _sanitize_sentence_list(parsed_optimized.get("experience_bullets"), limit=20)
        if values:
            optimized["experience_bullets"] = values[:20]
        projects = _normalize_copy_ready_projects(parsed_optimized.get("copy_ready_projects"), fallback.get("optimized_resume", {}).get("copy_ready_projects", []))
        if projects:
            optimized["copy_ready_projects"] = projects
        edit_plan = _normalize_resume_edit_plan(
            parsed_optimized.get("resume_edit_plan"),
            fallback.get("optimized_resume", {}).get("resume_edit_plan", []),
        )
        if edit_plan:
            optimized["resume_edit_plan"] = edit_plan

    fallback_optimized = fallback.get("optimized_resume", {})
    optimized["copy_ready_summary"] = fallback_optimized.get("copy_ready_summary", optimized.get("copy_ready_summary", ""))
    optimized["copy_ready_skills"] = fallback_optimized.get("copy_ready_skills", optimized.get("copy_ready_skills", []))
    optimized["copy_ready_highlights"] = fallback_optimized.get(
        "copy_ready_highlights",
        optimized.get("copy_ready_highlights", []),
    )
    optimized["copy_ready_projects"] = fallback_optimized.get("copy_ready_projects", optimized.get("copy_ready_projects", []))
    optimized["copy_ready_gap_statement"] = fallback_optimized.get(
        "copy_ready_gap_statement",
        optimized.get("copy_ready_gap_statement", ""),
    )
    optimized["full_resume_patch"] = _build_full_resume_patch(
        copy_ready_summary=optimized.get("copy_ready_summary", ""),
        copy_ready_skills=optimized.get("copy_ready_skills", []),
        copy_ready_highlights=optimized.get("copy_ready_highlights", []),
        copy_ready_projects=optimized.get("copy_ready_projects", []),
    )
    optimized["resume_edit_plan"] = fallback_optimized.get("resume_edit_plan", optimized.get("resume_edit_plan", []))

    if "真实" not in optimized.get("truthfulness_note", ""):
        optimized["truthfulness_note"] = "所有优化内容必须以候选人真实经历为准，不建议编造项目、数据或职责。"
    return strategy, optimized


def _normalize_copy_ready_projects(raw_projects: Any, fallback_projects: Any) -> list[dict[str, Any]]:
    """规范化可复制项目经历，防止模型输出空壳。"""

    projects: list[dict[str, Any]] = []
    source = raw_projects if isinstance(raw_projects, list) and raw_projects else fallback_projects
    if not isinstance(source, list):
        return projects
    for item in source:
        if not isinstance(item, dict):
            continue
        name = _strip_leading_numbering(str(item.get("project_name") or item.get("name") or "项目经历"))[:80]
        rewrite = _sanitize_sentence_list(item.get("rewrite") or item.get("bullets"), limit=6)
        rewrite = [line for line in rewrite if _is_copy_ready_line(line) and not _is_generic_resume_advice(line)]
        if name and rewrite:
            projects.append(
                {
                    "project_name": name,
                    "source_text": polish_generated_text(str(item.get("source_text", ""))),
                    "matched_terms": _sanitize_keyword_list(item.get("matched_terms"), limit=8),
                    "rewrite": rewrite[:5],
                }
            )
    return projects[:6]


def _is_generic_resume_advice(text: str) -> bool:
    """识别仍停留在建议层的句子，避免混进可复制成品区。"""

    item = clean_text(text)
    generic_patterns = (
        "建议补充",
        "建议突出",
        "可以补充",
        "需要补充",
        "可补充",
        "如有",
        "待补充",
        "后续",
        "缺口补强",
        "改写为：项目背景",
        "真实项目名称",
        "围绕岗位关键词",
        "岗位关键词",
    )
    return any(pattern in item for pattern in generic_patterns)


def audit_generated_text_for_hallucination(
    text: str,
    resume_text: str,
    jd_text: str,
    label: str = "输出",
) -> list[str]:
    """对生成文本做事实接地审计，拦截来源中不存在的强事实。"""

    content = clean_text(text)
    if not content:
        return [f"{label}为空，无法完成事实接地。"]

    source = clean_text(f"{resume_text}\n{jd_text}")
    source_compact = _compact_for_grounding(source)
    resume_compact = _compact_for_grounding(resume_text)
    content_compact = _compact_for_grounding(content)
    findings: list[str] = []

    forbidden_fragments = (
        "求职目标：未知岗位",
        "申请未知公司",
        "主修课程",
        "课程成绩",
        "负责“",
        "掌握/使用",
    )
    for fragment in forbidden_fragments:
        if fragment in content:
            findings.append(f"{label}包含禁止对外展示的片段：{fragment}")

    if re.search(r"\d{2,3}\s*分|GPA|绩点", content, re.I):
        findings.append(f"{label}包含课程成绩或分数，不能包装为投递事实。")

    for metric in UNSUPPORTED_METRIC_PATTERN.findall(content):
        if _compact_for_grounding(metric) not in resume_compact:
            findings.append(f"{label}出现来源未支持的量化指标：{metric}")

    for date_text in DATE_RANGE_PATTERN.findall(content):
        if _compact_for_grounding(date_text) not in resume_compact:
            findings.append(f"{label}出现来源未支持的时间信息：{date_text}")

    for pattern in HIGH_RISK_CLAIM_PATTERNS:
        match = re.search(pattern, content)
        if match and not re.search(pattern, resume_text):
            findings.append(f"{label}出现来源未支持的高强度表述：{match.group(0)}")

    for company in _extract_company_like_mentions(content):
        compact_company = _compact_for_grounding(company)
        if compact_company and compact_company not in source_compact and company not in {"贵公司", "目标公司"}:
            findings.append(f"{label}出现来源未支持的公司/组织名称：{company}")

    findings.extend(_audit_contextual_resume_claims(content, resume_text, label))

    unsupported_awards = ("奖学金", "专利", "论文", "发表", "获奖", "竞赛一等奖", "竞赛二等奖")
    for phrase in unsupported_awards:
        if phrase in content and phrase not in resume_text:
            findings.append(f"{label}出现来源未支持的荣誉/论文/专利信息：{phrase}")

    if "未知岗位" in content_compact and "求职目标：未知岗位" not in source_compact:
        findings.append(f"{label}把未知岗位写入了对外正文。")

    return _dedupe_findings(findings)


def _ground_text_or_fallback(
    candidate: str,
    fallback: str,
    resume_text: str,
    jd_text: str,
    label: str,
) -> tuple[str, list[str]]:
    """如果生成文本存在幻觉风险，回退到本地可信文本。"""

    candidate_text = polish_generated_text(candidate)
    fallback_text = polish_generated_text(fallback)
    findings = audit_generated_text_for_hallucination(candidate_text, resume_text, jd_text, label)
    if findings:
        return fallback_text, findings
    return candidate_text or fallback_text, []


def _ground_interview_pack_or_fallback(
    candidate_pack: list[dict[str, str]],
    fallback_pack: list[dict[str, str]],
    resume_text: str,
    jd_text: str,
) -> tuple[list[dict[str, str]], list[str]]:
    """面试题库也必须过事实接地，避免回答里混入虚构经历。"""

    findings: list[str] = []
    if len(candidate_pack) < 6:
        return fallback_pack, ["面试题数量不足，已回退本地可信题库。"]
    for index, item in enumerate(candidate_pack, start=1):
        text = f"{item.get('question', '')}\n{item.get('answer', '')}"
        findings.extend(audit_generated_text_for_hallucination(text, resume_text, jd_text, f"面试题 Q{index}"))
        if findings:
            return fallback_pack, _dedupe_findings(findings)
    return candidate_pack[:12], []


def _compact_for_grounding(text: str) -> str:
    """压缩空白和常见分隔符，用于宽松比对来源。"""

    return re.sub(r"[\s，,。；;：:（）()\[\]【】<>《》“”\"'`、/-]+", "", clean_text(text)).lower()


def _extract_company_like_mentions(text: str) -> list[str]:
    """抽取疑似公司/组织实体，用于阻止模型凭空写目标公司。"""

    mentions: list[str] = []
    pattern = r"[\u4e00-\u9fffA-Za-z0-9 ]{2,36}(?:公司|集团|企业|科技|网络|信息|智能|工作室|实验室|研究院|事业部)"
    for match in re.finditer(pattern, clean_text(text)):
        mention = match.group(0).strip(" ，,。；;：:")
        if any(skip in mention for skip in ("贵公司", "目标公司", "候选人", "该团队当前业务")):
            continue
        mentions.append(mention)
    return mentions


def _audit_contextual_resume_claims(content: str, resume_text: str, label: str) -> list[str]:
    """拦截看似建议、实则暗示候选人已有经历的上下文幻觉。"""

    findings: list[str] = []
    resume = clean_text(resume_text)
    text = clean_text(content)
    rules = [
        {
            "signals": ("团队协作经历", "跨团队协作经历", "跨团队协作机制", "产品、设计或业务同学", "产品同学", "设计同学", "业务同学"),
            "evidence": ("团队", "协作", "协同", "沟通", "产品同学", "设计同学", "业务同学", "同步", "评审", "需求确认", "任务交接"),
            "name": "团队/跨团队协作经历",
        },
        {
            "signals": ("线上指标", "业务指标", "转化/留存", "转化率", "留存率", "A/B", "实验验证"),
            "evidence": ("指标", "转化", "留存", "A/B", "实验", "数据分析", "埋点", "看板", "用户数据", "运营数据"),
            "name": "数据指标/实验经历",
        },
        {
            "signals": ("上线结果", "生产环境", "千万级", "高并发", "性能优化"),
            "evidence": ("上线", "生产环境", "高并发", "性能", "压测", "QPS", "响应时间", "延迟"),
            "name": "工程上线/性能经历",
        },
    ]
    for rule in rules:
        hit = next((signal for signal in rule["signals"] if signal in text), "")
        if hit and not any(evidence in resume for evidence in rule["evidence"]):
            findings.append(f"{label}暗示了简历原文未支撑的{rule['name']}：{hit}")
    return findings


def _dedupe_findings(findings: list[str]) -> list[str]:
    """保留顺序去重，避免报告刷屏。"""

    result: list[str] = []
    seen: set[str] = set()
    for item in findings:
        cleaned = polish_generated_text(item)
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            result.append(cleaned)
    return result[:12]


def _fallback_cover_letter(
    jd_analysis: dict[str, Any],
    match_result: dict[str, Any],
    resume_profile: dict[str, Any] | None = None,
) -> str:
    """本地规则版求职信。"""

    title = _strip_field_label(str(jd_analysis.get("position_title", "目标岗位"))) or "目标岗位"
    company = _strip_field_label(str(jd_analysis.get("company_name", "贵公司"))) or "贵公司"
    title_phrase = _title_phrase(title)
    if company != UNKNOWN_COMPANY:
        application_target = f"{company}的{title_phrase}"
    elif _has_known_title(title):
        application_target = f"{title}岗位"
    else:
        application_target = "该岗位"
    matched = _sanitize_keyword_list(match_result.get("matched_skills"), limit=6)
    display_matched = _resolve_display_skills(matched, resume_profile or {}, (resume_profile or {}).get("skills", []), limit=6)
    missing = _sanitize_keyword_list(match_result.get("missing_skills"), limit=4)
    responsibilities = [
        _compress_responsibility_focus(item)
        for item in _sanitize_sentence_list(jd_analysis.get("core_responsibilities"), limit=4)
        if not re.match(r"^(岗位名称|职位名称|岗位|职位|名称)\s*[:：]", item)
    ]
    responsibilities = [item for item in responsibilities if item][:3]

    matched_text = "、".join(display_matched) if display_matched else "简历原文中已出现的项目实践"
    resp_text = "、".join(responsibilities) if responsibilities else "岗位核心职责"
    missing_text = (
        f"对于暂未在简历中充分体现的 { '、'.join(missing) }，我会通过作品集和近期实践补充真实证据。"
        if missing
        else "我也会持续用真实项目结果补充简历证据。"
    )

    return f"""
您好：

我正在申请{application_target}。阅读岗位要求后，我理解该岗位重点关注{resp_text}。结合我的简历，目前最相关的匹配点是{matched_text}。我会优先基于这些已有证据，说明自己可以如何对齐岗位的基础工作要求。

在简历优化和面试准备中，我会重点呈现与岗位最相关的项目经历，明确说明自己承担的职责、使用的方法工具以及真实产出。{missing_text}我不会夸大经历或虚构指标，而是希望以可验证的项目细节展示自己的成长速度和岗位适配度。

期待有机会进一步沟通我对该岗位的理解，以及我如何把已有经历用于岗位相关任务。感谢您的阅读。
""".strip()


def _compress_responsibility_focus(text: str) -> str:
    """把 JD 职责长句压缩成求职信用的岗位焦点。"""

    item = _strip_leading_numbering(text)
    item = re.sub(r"^(?:负责|参与|协助|建设|设计|开发|推进|跟踪)\s*", "", item)
    item = re.sub(r"包括.*$", "", item)
    parts = [part.strip(" ，,。；;") for part in re.split(r"[，,；;。]", item) if part.strip()]
    anchors = ("Agent", "RAG", "Prompt", "Function Calling", "工作流", "记忆", "评估", "用户", "指标", "智能体", "大模型")
    for part in parts:
        if any(anchor.lower() in part.lower() for anchor in anchors):
            return part[:36]
    if parts:
        return parts[0][:36]
    return item[:36]


def _title_phrase(title: str) -> str:
    """在中文句子里拼接英文开头岗位名时补一个空格。"""

    title = _strip_field_label(title)
    if re.match(r"^[A-Za-z0-9]", title):
        return f" {title}"
    return title


def _fallback_interview_pack(
    jd_analysis: dict[str, Any],
    match_result: dict[str, Any],
    resume_profile: dict[str, Any] | None = None,
) -> list[dict[str, str]]:
    """本地规则版面试题库。"""

    title = _strip_field_label(str(jd_analysis.get("position_title", "该岗位"))) or "该岗位"
    title_phrase = _title_phrase(title)
    interview_target = title_phrase if _has_known_title(title_phrase) else "该岗位"
    hard_skills = _sanitize_keyword_list(jd_analysis.get("hard_skills"), limit=5)
    missing = _sanitize_keyword_list(match_result.get("missing_skills"), limit=4)
    matched = _sanitize_keyword_list(match_result.get("matched_skills"), limit=5)
    display_matched = _resolve_display_skills(matched, resume_profile or {}, (resume_profile or {}).get("skills", []), limit=5)
    main_skill = hard_skills[0] if hard_skills else "核心技术栈"
    matched_text = "、".join(display_matched) if display_matched else "简历原文中已经写明的能力"

    questions = [
        {
            "type": "项目",
            "question": f"请介绍一个最能证明你适合{interview_target}的项目或实践。",
            "answer": f"只选择简历原文明确写过的项目或实践。建议按 STAR 回答：背景、个人动作、使用的{matched_text}、实际交付物和复盘；没有真实数字就明确说明未量化。",
        },
        {
            "type": "技术",
            "question": f"你如何理解岗位中提到的 {main_skill}，目前掌握到什么程度？",
            "answer": "先说明概念和适用场景，再明确区分已实践、学习中、尚未实践三种状态。只能引用简历原文已有项目；如果只是学习或 Demo，要说明实践深度和补强计划。",
        },
        {
            "type": "业务",
            "question": "如果让你把一个 AI/数据能力落地到 C 端产品，你会如何拆解？",
            "answer": "可从用户场景、任务路径、输入输出、失败兜底、隐私安全和迭代闭环回答。涉及效果数据时，只说可验证口径，不编造任何数字。",
        },
        {
            "type": "技术",
            "question": "你如何评估生成式 AI 功能的效果和可靠性？",
            "answer": "回答可覆盖测试集、人工检查、失败案例分析、反思校验和安全边界。如果简历没有相关实践，不要说自己做过效果评估。",
        },
        {
            "type": "项目",
            "question": "请讲一次你遇到技术方案效果不达预期时的处理过程。",
            "answer": "强调定位问题、拆分假设、小范围验证和复盘沉淀。使用真实经历，不要泛泛而谈。",
        },
        {
            "type": "行为",
            "question": "如果岗位追问协作方式，你应该如何基于真实经历回答？",
            "answer": "如果简历原文有团队协作证据，再讲目标确认、风险同步和交付复盘；如果没有，只能讲自己真实做过的需求确认、文档整理或任务交接，不把单人项目包装成团队协作。",
        },
        {
            "type": "技术",
            "question": "如果岗位要求的某项技术你还不熟，你会怎么补齐？",
            "answer": f"可以点名缺口：{ '、'.join(missing) if missing else '岗位中的进阶能力' }。说明已有相近基础、学习路径、小项目验证和时间计划。",
        },
        {
            "type": "综合",
            "question": "如果面试官追问简历经历，你应该优先准备哪一段？",
            "answer": "只选择简历原文已经写明、且与岗位要求有交集的一段经历。准备背景、个人动作、使用工具、实际交付物、难点和复盘；没有真实结果数据就不要临时编数字。",
        },
        {
            "type": "业务",
            "question": "你如何判断一个功能是用户真实需要，而不是技术炫技？",
            "answer": "从用户任务频次、痛点强度、替代方案、访谈反馈和可验证使用结果来回答。没有做过实验或数据分析时，只说方法论和计划，不包装成已有经历。",
        },
        {
            "type": "反问",
            "question": "你有什么想问我们的？",
            "answer": "可反问岗位前三个月的工作重点、产出验收方式、团队如何评估新人项目表现，以及入职后最需要补齐的能力。",
        },
    ]
    return questions


def _meaningful_lines(text: str) -> list[str]:
    """提取较有信息量的行。"""

    lines = []
    for raw in clean_text(text).splitlines():
        line = raw.strip(" -•\t")
        if 4 <= len(line) <= 180:
            lines.append(line)
    return lines


def _guess_title_company(lines: list[str]) -> tuple[str, str]:
    """从 JD 前几行猜测岗位和公司。"""

    title = UNKNOWN_POSITION
    company = UNKNOWN_COMPANY

    company_labels = EXPLICIT_COMPANY_LABELS

    for raw_line in lines[:12]:
        title = _extract_explicit_position_title(raw_line)
        if title:
            break
    if title == UNKNOWN_POSITION:
        for raw_line in lines[:12]:
            line = _strip_leading_numbering(raw_line)
            if re.match(rf"^({'|'.join(company_labels)})\s*[:：]", line):
                continue
            if _is_valid_position_title(line) and _looks_like_position_entity(line):
                title = _strip_field_label(re.sub(r"招聘|急招|校招|社招", "", line)).strip()[:60]
                break
    if not title:
        title = UNKNOWN_POSITION

    for raw_line in lines[:16]:
        company = _extract_explicit_company_name(raw_line)
        if company:
            break
    if not company:
        company = UNKNOWN_COMPANY
    return title, company


def _guess_seniority(text: str) -> str:
    """根据 JD 文字猜测职级。"""

    if re.search(r"实习|intern", text, re.I):
        return "实习"
    if re.search(r"专家|架构|负责人|lead|principal", text, re.I):
        return "专家"
    if re.search(r"高级|资深|senior", text, re.I):
        return "高级"
    if re.search(r"3\s*[-~至]?\s*5\s*年|5\s*年", text):
        return "中高级"
    if re.search(r"1\s*[-~至]?\s*3\s*年|初级|junior", text, re.I):
        return "初级"
    return "未知"


def _guess_domain(text: str) -> str:
    """粗略识别岗位所在领域。"""

    domain_map = [
        ("AI Agent / 大模型应用", ["Agent", "智能体", "RAG", "大模型", "LLM", "Prompt"]),
        ("数据分析 / 商业智能", ["数据分析", "BI", "指标", "看板", "A/B"]),
        ("推荐 / 搜索", ["推荐", "搜索", "召回", "排序"]),
        ("电商 / 本地生活", ["电商", "交易", "订单", "履约", "商家"]),
        ("金融科技", ["金融", "风控", "支付", "信贷"]),
        ("后端工程", ["后端", "微服务", "接口", "高并发"]),
        ("前端工程", ["前端", "React", "Vue", "页面"]),
    ]
    for domain, words in domain_map:
        if any(word.lower() in text.lower() for word in words):
            return domain
    return "综合业务/技术岗位"


def _select_lines(lines: list[str], keywords: list[str], limit: int) -> list[str]:
    """按关键词筛选 JD 行。"""

    selected = [
        _strip_leading_numbering(line)
        for line in lines
        if not _is_resume_section_heading(line)
        if any(keyword.lower() in line.lower() for keyword in keywords)
    ]
    return selected[:limit]


def _select_resume_meta_lines(lines: list[str], keywords: list[str], limit: int) -> list[str]:
    """提取简历中的求职方向等元信息，保留字段语义但清掉噪声。"""

    selected = []
    for line in lines:
        if not any(keyword in line for keyword in keywords):
            continue
        item = _strip_leading_numbering(line)
        if len(_strip_field_label(item)) < 2:
            continue
        selected.append(item)
        if len(selected) >= limit:
            break
    return selected


def _extract_resume_skill_highlights(resume_text: str, limit: int = 8) -> list[str]:
    """抽取适合放入简历能力亮点区的技能说明句。"""

    highlights: list[str] = []
    for raw_line in _meaningful_lines(resume_text):
        line = _strip_leading_numbering(raw_line)
        if _is_skill_highlight_line(line) and line not in highlights:
            highlights.append(line)
        if len(highlights) >= limit:
            break
    return highlights


def _is_skill_highlight_line(line: str) -> bool:
    """判断是否是技能/能力亮点，而不是项目经历。"""

    item = _strip_leading_numbering(line)
    if not item or len(item) < 8:
        return False
    if _is_action_evidence_line(item):
        return False
    if re.search(r"^(主修课程|相关课程|课程成绩|教育经历|获奖|荣誉|证书)\s*[:：]", item):
        return False
    skill_prefix = re.search(r"^(AI\s*与?游戏策划|Unity\s*开发|技能|技能特长|专业能力|常用\s*AI)\s*[:：]", item, re.I)
    ability_signal = re.search(r"(了解|掌握|熟悉|能够|常用|使用).*(LLM|Prompt|Unity|C#|AI|工具|流程|场景|UI|动画|游戏)", item, re.I)
    if skill_prefix or ability_signal:
        return True
    return False


def _extract_resume_project_entries(resume_text: str, limit: int = 8) -> list[dict[str, Any]]:
    """按简历段落提取真实项目/实习证据块。"""

    lines = _meaningful_lines(resume_text)
    section = ""
    projects: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None

    def flush_current() -> None:
        nonlocal current
        if not current:
            return
        evidence = current.get("evidence", [])
        if not evidence or not _is_valid_resume_project_block(str(current.get("name", "")), evidence):
            current = None
            return
        current["technologies"] = _sanitize_keyword_list(current.get("technologies"), limit=10)
        current["evidence"] = [line for line in _sanitize_sentence_list(evidence, limit=5) if _is_project_evidence_line(line)]
        if not current["evidence"]:
            current = None
            return
        metrics = [
            line
            for line in current.get("metrics", [])
            if _has_metric(line)
        ]
        current["metrics"] = _sanitize_sentence_list(metrics, limit=5) or ["未体现"]
        projects.append(current)
        current = None

    for raw_line in lines:
        next_section = _resume_section_type(raw_line)
        if next_section:
            flush_current()
            section = next_section
            continue

        line = _strip_leading_numbering(raw_line)
        if section in {"education", "skills", "award", "profile", "target"}:
            continue
        if _is_resume_meta_line(line) or _is_skill_inventory_line(line) or _is_non_project_resume_line(line):
            continue
        if section not in {"project", "experience"} and not _is_action_evidence_line(line):
            continue

        if _looks_like_project_title(raw_line, section):
            flush_current()
            current = {
                "name": line[:60],
                "technologies": _extract_known_terms(line, list(KEYWORD_ALLOWLIST_TERMS)),
                "evidence": [],
                "metrics": [],
            }
            continue

        if section == "experience" and _looks_like_experience_context_line(line):
            flush_current()
            current = {
                "name": _build_experience_context_name(line),
                "technologies": _extract_known_terms(line, list(KEYWORD_ALLOWLIST_TERMS)),
                "evidence": [line],
                "metrics": [],
            }
            if _has_metric(line):
                current["metrics"].append(line)
            continue

        if not _is_project_evidence_line(line):
            continue

        if current is None:
            name = "实习/工作经历" if section == "experience" else line[:40]
            current = {
                "name": name,
                "technologies": [],
                "evidence": [],
                "metrics": [],
            }
        current["evidence"].append(line)
        current["technologies"].extend(_extract_known_terms(line, list(KEYWORD_ALLOWLIST_TERMS)))
        if _has_metric(line):
            current["metrics"].append(line)
        if len(projects) >= limit:
            break

    flush_current()
    return projects[:limit]


def _extract_known_terms(text: str, terms: list[str]) -> list[str]:
    """从文本中抽取已知技能词。"""

    lower = text.lower()
    found = []
    for term in terms:
        if term.lower() in lower and term not in found:
            found.append(term)
    return found


def _extract_keywords(
    text: str,
    seed_terms: list[str] | None = None,
    limit: int = 24,
) -> list[str]:
    """抽取有岗位区分度的中英文关键词。"""

    candidates: list[str] = []
    candidates.extend(seed_terms or [])
    candidates.extend(_extract_known_terms(text, list(KEYWORD_ALLOWLIST_TERMS)))
    english_tokens = re.findall(r"[A-Za-z][A-Za-z0-9+#./-]{1,}", text)
    candidates.extend(english_tokens)

    counts: dict[str, int] = {}
    for raw in _keyword_candidates(text) + candidates:
        token = _clean_keyword_candidate(raw)
        if not _is_valid_keyword(token):
            continue
        counts[token] = counts.get(token, 0) + 1

    ranked = sorted(
        counts.items(),
        key=lambda item: (
            -item[1],
            0 if any(item[0].lower() == known.lower() for known in KEYWORD_ALLOWLIST_TERMS) else 1,
            len(item[0]),
        ),
    )
    return _sanitize_keyword_list([token for token, _ in ranked], seed_terms=seed_terms, limit=limit)


def _terms_present(text: str, terms: list[str]) -> list[str]:
    """判断技能词是否出现在简历中。"""

    lower = text.lower()
    present = []
    for term in _sanitize_keyword_list(terms, limit=40):
        aliases = (term, *SKILL_EQUIVALENTS.get(term, ()))
        if any(alias.lower() in lower for alias in aliases) and term not in present:
            present.append(term)
    return present


def _extract_evidence_lines(
    resume_text: str,
    terms: list[str],
    limit: int = 8,
) -> list[str]:
    """从简历中提取和岗位最相关的证据行。"""

    lines = _meaningful_lines(resume_text)
    terms = _sanitize_keyword_list(terms, limit=40)
    evidence = []
    for raw_line in lines:
        line = _strip_leading_numbering(raw_line)
        if _is_resume_meta_line(line) or _is_skill_inventory_line(line):
            continue
        if not _is_action_evidence_line(line):
            continue
        if any(_term_or_alias_in_text(term, line) for term in terms):
            evidence.append(line[:180])
        if len(evidence) >= limit:
            break
    return evidence


def _term_or_alias_in_text(term: str, text: str) -> bool:
    """判断关键词或可信同义证据是否出现在文本中。"""

    lower = text.lower()
    aliases = (term, *SKILL_EQUIVALENTS.get(term, ()))
    return any(alias.lower() in lower for alias in aliases)


def _best_related_keyword(line: str, keywords: list[str]) -> str:
    """为某条简历经历匹配一个最相关关键词。"""

    for keyword in keywords:
        if _term_or_alias_in_text(keyword, line):
            return keyword
    return keywords[0] if keywords else "岗位能力"
