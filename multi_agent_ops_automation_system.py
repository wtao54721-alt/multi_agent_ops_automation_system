"""
多 Agent 协同运营自动化系统 - 完整可运行 MVP

功能：
1. 接收运营任务，例如：活动复盘、用户召回、内容运营、工单分流、数据分析。
2. Orchestrator 负责任务拆解与调度。
3. 多 Agent 协同：Planner、DataAnalyst、ContentWriter、RiskChecker、Executor。
4. 支持工具调用：读取 CSV 数据、生成 SQL 草案、生成消息文案、风险审查、输出执行计划。
5. 提供 FastAPI 接口，方便接入后台系统。

运行方式：
    pip install fastapi uvicorn pydantic pandas openai python-dotenv
    export OPENAI_API_KEY="你的 key"
    uvicorn multi_agent_ops_automation_system:app --reload --port 8000

测试：
    curl -X POST http://127.0.0.1:8000/run \
      -H "Content-Type: application/json" \
      -d '{"goal":"为近30天未活跃用户设计一次召回运营方案，并生成短信、push和邮件文案","context":{"product":"在线学习App","target":"沉默用户","budget":"低预算"}}'

如果没有 OPENAI_API_KEY，系统会自动走 mock 模式，便于本地演示。
"""

from __future__ import annotations

import os
import json
import uuid
import datetime as dt
from enum import Enum
from typing import Any, Dict, List, Optional

import pandas as pd
from pydantic import BaseModel, Field
from fastapi import FastAPI, HTTPException

try:
    from openai import OpenAI
except Exception:  # pragma: no cover
    OpenAI = None


# =========================
# 基础配置
# =========================

MODEL_NAME = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")


def now_iso() -> str:
    return dt.datetime.now().isoformat(timespec="seconds")


class AgentRole(str, Enum):
    PLANNER = "PlannerAgent"
    DATA_ANALYST = "DataAnalystAgent"
    CONTENT_WRITER = "ContentWriterAgent"
    RISK_CHECKER = "RiskCheckerAgent"
    EXECUTOR = "ExecutorAgent"


class AgentMessage(BaseModel):
    role: str
    content: str
    metadata: Dict[str, Any] = Field(default_factory=dict)


class TaskRequest(BaseModel):
    goal: str = Field(..., description="运营自动化目标")
    context: Dict[str, Any] = Field(default_factory=dict, description="业务上下文")
    data_csv_path: Optional[str] = Field(default=None, description="可选：本地 CSV 数据路径")


class AgentResult(BaseModel):
    agent: AgentRole
    output: Dict[str, Any]
    reasoning_summary: str
    created_at: str = Field(default_factory=now_iso)


class WorkflowResult(BaseModel):
    workflow_id: str
    goal: str
    results: List[AgentResult]
    final_answer: Dict[str, Any]
    created_at: str = Field(default_factory=now_iso)


# =========================
# LLM Client
# =========================

class LLMClient:
    def __init__(self) -> None:
        self.mock = not OPENAI_API_KEY or OpenAI is None
        self.client = OpenAI(api_key=OPENAI_API_KEY) if not self.mock else None

    def chat_json(self, system: str, user: str, fallback: Dict[str, Any]) -> Dict[str, Any]:
        """要求模型返回 JSON。失败时返回 fallback。"""
        if self.mock:
            return fallback

        try:
            resp = self.client.chat.completions.create(
                model=MODEL_NAME,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                response_format={"type": "json_object"},
                temperature=0.2,
            )
            content = resp.choices[0].message.content or "{}"
            return json.loads(content)
        except Exception as exc:
            return {**fallback, "llm_error": str(exc)}


llm = LLMClient()


# =========================
# 工具层 Tools
# =========================

class OpsTools:
    @staticmethod
    def read_csv_summary(path: Optional[str]) -> Dict[str, Any]:
        if not path:
            return {
                "available": False,
                "message": "未提供 CSV，使用业务上下文进行策略生成。",
            }
        if not os.path.exists(path):
            return {
                "available": False,
                "message": f"CSV 文件不存在：{path}",
            }
        df = pd.read_csv(path)
        return {
            "available": True,
            "rows": int(len(df)),
            "columns": list(df.columns),
            "sample": df.head(5).to_dict(orient="records"),
            "missing_values": df.isna().sum().to_dict(),
        }

    @staticmethod
    def generate_sql_draft(goal: str, context: Dict[str, Any]) -> str:
        target = context.get("target", "目标用户")
        return f"""
-- SQL 草案：筛选 {target}
SELECT
    user_id,
    last_active_date,
    lifecycle_stage,
    total_orders,
    preferred_channel
FROM user_profile
WHERE last_active_date < CURRENT_DATE - INTERVAL '30 days'
  AND is_unsubscribed = false
  AND account_status = 'active'
LIMIT 10000;
-- 业务目标：{goal}
""".strip()

    @staticmethod
    def estimate_impact(context: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "estimated_reach": context.get("estimated_reach", "5万-20万用户"),
            "expected_conversion_lift": context.get("expected_conversion_lift", "3%-8%"),
            "expected_manual_time_saved": context.get("expected_manual_time_saved", "每周节省8-15小时运营人力"),
            "token_plan": context.get("token_plan", "日均约50万-200万 tokens，按任务量动态扩缩"),
        }


# =========================
# Agent 基类
# =========================

class BaseAgent:
    role: AgentRole
    system_prompt: str

    def run(self, goal: str, context: Dict[str, Any], memory: List[AgentResult]) -> AgentResult:
        raise NotImplementedError

    def _memory_text(self, memory: List[AgentResult]) -> str:
        return json.dumps([m.model_dump() for m in memory], ensure_ascii=False, indent=2)


class PlannerAgent(BaseAgent):
    role = AgentRole.PLANNER
    system_prompt = "你是运营自动化多 Agent 系统中的规划 Agent。你负责拆解目标、定义工作流、识别依赖和验收指标。只返回 JSON。"

    def run(self, goal: str, context: Dict[str, Any], memory: List[AgentResult]) -> AgentResult:
        fallback = {
            "task_breakdown": [
                "明确目标用户与触达场景",
                "分析用户数据并生成分层策略",
                "生成多渠道运营文案",
                "进行合规与品牌风险检查",
                "输出执行计划、指标看板与复盘方案",
            ],
            "agents_needed": [a.value for a in AgentRole],
            "success_metrics": ["触达率", "点击率", "转化率", "退订率", "人工节省时长"],
            "dependencies": ["用户画像数据", "渠道发送能力", "合规规则", "历史活动效果数据"],
        }
        output = llm.chat_json(
            self.system_prompt,
            json.dumps({"goal": goal, "context": context}, ensure_ascii=False),
            fallback,
        )
        return AgentResult(agent=self.role, output=output, reasoning_summary="完成任务拆解、Agent 分工和指标定义。")


class DataAnalystAgent(BaseAgent):
    role = AgentRole.DATA_ANALYST
    system_prompt = "你是数据分析 Agent。你负责根据目标和数据摘要设计用户分层、SQL 草案、实验指标和预估收益。只返回 JSON。"

    def __init__(self, csv_summary: Dict[str, Any]) -> None:
        self.csv_summary = csv_summary

    def run(self, goal: str, context: Dict[str, Any], memory: List[AgentResult]) -> AgentResult:
        fallback = {
            "data_summary": self.csv_summary,
            "segmentation": [
                {"segment": "高价值沉默用户", "rule": "近30天未活跃且历史付费>=2次", "strategy": "权益唤醒"},
                {"segment": "新手流失用户", "rule": "注册7天内未完成核心动作", "strategy": "引导教程+低门槛福利"},
                {"segment": "价格敏感用户", "rule": "多次浏览优惠但未购买", "strategy": "限时券触达"},
            ],
            "sql_draft": OpsTools.generate_sql_draft(goal, context),
            "experiment_design": {
                "method": "A/B test",
                "control_group": "10% 不触达或原文案触达",
                "metrics": ["open_rate", "click_rate", "conversion_rate", "unsubscribe_rate"],
            },
            "impact_estimate": OpsTools.estimate_impact(context),
        }
        output = llm.chat_json(
            self.system_prompt,
            json.dumps({"goal": goal, "context": context, "csv_summary": self.csv_summary, "memory": self._memory_text(memory)}, ensure_ascii=False),
            fallback,
        )
        return AgentResult(agent=self.role, output=output, reasoning_summary="完成数据口径、用户分层、SQL 草案和实验设计。")


class ContentWriterAgent(BaseAgent):
    role = AgentRole.CONTENT_WRITER
    system_prompt = "你是运营文案 Agent。你负责生成短信、Push、邮件、站内信等多渠道文案，要求分人群、可直接上线。只返回 JSON。"

    def run(self, goal: str, context: Dict[str, Any], memory: List[AgentResult]) -> AgentResult:
        product = context.get("product", "产品")
        fallback = {
            "copywriting": {
                "sms": [
                    f"你有一份{product}专属福利待领取，今晚24点前有效。点击查看，继续完成你的目标。退订回T",
                    f"好久不见！{product}为你准备了回归礼包，立即领取并解锁新内容。退订回T",
                ],
                "push": [
                    f"你的专属学习计划已更新，回来继续完成上次未完成的目标吧。",
                    f"限时回归福利已到账，今天打开{product}即可领取。",
                ],
                "email": {
                    "subject": f"回来看看，你在{product}的专属计划已更新",
                    "body": "我们根据你的历史偏好，为你准备了新的内容和回归权益。点击按钮即可继续上次进度，并领取限时福利。",
                },
                "in_app": "欢迎回来！你的专属权益已解锁，继续上次进度可获得额外奖励。",
            },
            "personalization_variables": ["nickname", "last_active_content", "coupon_amount", "expire_time"],
        }
        output = llm.chat_json(
            self.system_prompt,
            json.dumps({"goal": goal, "context": context, "memory": self._memory_text(memory)}, ensure_ascii=False),
            fallback,
        )
        return AgentResult(agent=self.role, output=output, reasoning_summary="完成多渠道触达文案与个性化变量设计。")


class RiskCheckerAgent(BaseAgent):
    role = AgentRole.RISK_CHECKER
    system_prompt = "你是风控与合规 Agent。你负责检查文案、用户筛选和执行计划中的隐私、骚扰、合规、品牌风险。只返回 JSON。"

    def run(self, goal: str, context: Dict[str, Any], memory: List[AgentResult]) -> AgentResult:
        fallback = {
            "risk_level": "medium",
            "risks": [
                {"type": "隐私合规", "issue": "触达前需过滤退订用户和未授权营销用户", "action": "加入 consent=true 和 is_unsubscribed=false 条件"},
                {"type": "频控", "issue": "短期多渠道触达可能造成骚扰", "action": "限制单用户7天内最多2次触达"},
                {"type": "文案", "issue": "避免绝对化承诺和夸大收益", "action": "使用温和表达"},
            ],
            "approved_with_changes": True,
            "required_rules": [
                "退订用户不触达",
                "未成年人或敏感人群按业务规则排除",
                "所有短信包含退订方式",
                "A/B 实验保留对照组",
            ],
        }
        output = llm.chat_json(
            self.system_prompt,
            json.dumps({"goal": goal, "context": context, "memory": self._memory_text(memory)}, ensure_ascii=False),
            fallback,
        )
        return AgentResult(agent=self.role, output=output, reasoning_summary="完成合规、隐私、频控和品牌风险审查。")


class ExecutorAgent(BaseAgent):
    role = AgentRole.EXECUTOR
    system_prompt = "你是执行 Agent。你负责把前面 Agent 的结论整合为可执行 SOP、排期、渠道配置、监控指标和复盘模板。只返回 JSON。"

    def run(self, goal: str, context: Dict[str, Any], memory: List[AgentResult]) -> AgentResult:
        fallback = {
            "execution_plan": [
                {"day": "D-2", "task": "确认用户筛选 SQL、排除退订与高风险人群"},
                {"day": "D-1", "task": "配置短信、Push、邮件素材和 A/B 实验组"},
                {"day": "D-day", "task": "分批发送，实时监控发送成功率、退订率和投诉率"},
                {"day": "D+1", "task": "分析点击率、转化率和异常指标"},
                {"day": "D+7", "task": "输出复盘报告并沉淀策略到知识库"},
            ],
            "channel_config": {
                "sms": {"rate_limit": "每小时不超过2万条", "frequency_cap": "7天最多1次"},
                "push": {"send_window": "12:00-14:00 或 19:00-21:00", "frequency_cap": "7天最多2次"},
                "email": {"send_window": "工作日10:00", "frequency_cap": "14天最多1次"},
            },
            "dashboard_metrics": ["reach", "delivery_rate", "open_rate", "click_rate", "conversion_rate", "unsubscribe_rate", "complaint_rate"],
            "rollback_policy": "若投诉率或退订率超过阈值，自动暂停该人群触达并通知运营负责人。",
        }
        output = llm.chat_json(
            self.system_prompt,
            json.dumps({"goal": goal, "context": context, "memory": self._memory_text(memory)}, ensure_ascii=False),
            fallback,
        )
        return AgentResult(agent=self.role, output=output, reasoning_summary="完成可执行 SOP、渠道配置、监控指标和回滚策略。")


# =========================
# Orchestrator
# =========================

class Orchestrator:
    def __init__(self, data_csv_path: Optional[str] = None) -> None:
        csv_summary = OpsTools.read_csv_summary(data_csv_path)
        self.agents: List[BaseAgent] = [
            PlannerAgent(),
            DataAnalystAgent(csv_summary),
            ContentWriterAgent(),
            RiskCheckerAgent(),
            ExecutorAgent(),
        ]

    def run(self, req: TaskRequest) -> WorkflowResult:
        workflow_id = str(uuid.uuid4())
        memory: List[AgentResult] = []

        for agent in self.agents:
            result = agent.run(req.goal, req.context, memory)
            memory.append(result)

        final_answer = self._summarize(req.goal, req.context, memory)
        return WorkflowResult(
            workflow_id=workflow_id,
            goal=req.goal,
            results=memory,
            final_answer=final_answer,
        )

    def _summarize(self, goal: str, context: Dict[str, Any], memory: List[AgentResult]) -> Dict[str, Any]:
        fallback = {
            "project_name": "多Agent协同运营自动化系统",
            "core_pain_point": "运营活动从人群筛选、策略制定、文案生产、合规检查到执行复盘高度依赖人工，效率低且质量不稳定。",
            "core_workflow": [
                "PlannerAgent 拆解运营目标并制定指标",
                "DataAnalystAgent 读取数据、做人群分层、生成 SQL 和实验设计",
                "ContentWriterAgent 生成多渠道个性化文案",
                "RiskCheckerAgent 审查隐私、频控、品牌和合规风险",
                "ExecutorAgent 输出 SOP、渠道配置、监控指标和回滚策略",
            ],
            "business_value": {
                "efficiency": "运营方案产出从 1-2 天缩短到 10-30 分钟",
                "quality": "统一策略、文案、合规和复盘标准",
                "scale": context.get("token_plan", "日均约50万-200万 tokens，可按活动量扩展"),
                "impact": "预计节省 50% 以上重复运营工作，并提升活动转化率 3%-8%",
            },
            "deliverables": {
                "segments": self._find(memory, AgentRole.DATA_ANALYST).get("segmentation"),
                "copywriting": self._find(memory, AgentRole.CONTENT_WRITER).get("copywriting"),
                "risk_rules": self._find(memory, AgentRole.RISK_CHECKER).get("required_rules"),
                "execution_plan": self._find(memory, AgentRole.EXECUTOR).get("execution_plan"),
            },
        }
        return fallback

    @staticmethod
    def _find(memory: List[AgentResult], role: AgentRole) -> Dict[str, Any]:
        for item in memory:
            if item.agent == role:
                return item.output
        return {}


# =========================
# FastAPI 服务
# =========================

app = FastAPI(title="Multi-Agent Ops Automation System", version="1.0.0")


@app.get("/health")
def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "model": MODEL_NAME,
        "mock_mode": llm.mock,
        "time": now_iso(),
    }


@app.post("/run", response_model=WorkflowResult)
def run_workflow(req: TaskRequest) -> WorkflowResult:
    if not req.goal.strip():
        raise HTTPException(status_code=400, detail="goal 不能为空")
    orchestrator = Orchestrator(req.data_csv_path)
    return orchestrator.run(req)


# =========================
# 命令行运行
# =========================

if __name__ == "__main__":
    demo = TaskRequest(
        goal="为近30天未活跃用户设计一次召回运营方案，并生成短信、push和邮件文案",
        context={
            "product": "在线学习App",
            "target": "沉默用户",
            "budget": "低预算",
            "token_plan": "日均约120万 tokens，活动高峰约300万 tokens",
            "estimated_reach": "12万用户",
        },
    )
    result = Orchestrator().run(demo)
    print(json.dumps(result.model_dump(), ensure_ascii=False, indent=2))
