# okx-multiasset-ai-trader

一个运行在 OKX 永续合约上的多资产 AI 交易系统。它把「周期性的 LLM 多智能体分析」和「7×24 小时本地条件监控」拆成两条独立进程：每周生成一次带入场/止损/止盈点位的条件规则，守护进程每 30 秒检查行情并自动执行，同时用本地 FinBERT 模型做零成本新闻情绪分析，附带一个 Flask 可视化面板。

> ⚠️ **风险提示（请先读）**
> 本项目仅用于学习与研究，不构成任何投资建议。加密合约与杠杆交易风险极高，可能导致本金全部损失。系统默认运行在 **OKX 模拟盘（demo）**，在你没有完整跑通模拟盘、充分理解每一行交易逻辑之前，请勿切换到实盘。作者不对任何资金损失负责。

---

## 一、它能做什么

- **多资产覆盖**：默认 11 个 USDT 本位永续标的（见 `src/utils/config.py` 的 `ASSETS`），可自行增删。
- **周度多智能体分析**：技术面（TA）、宏观、美联储政策、新闻情绪、风险、组合、融合裁判（Judge）等 Agent 经 LangGraph 编排，输出每个标的的方向与具体点位。
- **LLM 点位质量门**：硬性要求盈亏比（R:R）≥ 1.5、止损距离落在 1%–10%，不达标直接否决或回退到 ATR 标准点位，避免低质量计划进入下单环节。
- **7×24 条件监控**：守护进程轮询行情，支持 8 种 K 线确认形态、同标的多规则互斥、最多 6 个并行持仓、满仓时信号排队补位。
- **本地 FinBERT 情绪**：`ProsusAI/finbert` 本地推理，新闻情绪不消耗 LLM token，仅在超过阈值时才调用大模型，降低成本。
- **对账安全机制**：「接口失败 ≠ 空仓」。持仓快照异常时重试并跳过对账，经多重确认才判定平仓，杜绝因网络抖动产生的幽灵平仓。
- **Flask 面板**：本地 `http://127.0.0.1:8888` 查看持仓、规则、绩效与历史报告。
- **Telegram 通知（可选）**：开仓、平仓、止损止盈、下单失败等事件推送。

## 二、整体架构

```
                         周度分析进程（低频，耗 token）
  行情/宏观/新闻  →  TA / Macro / Fed / News / Risk / Portfolio Agents
                         ↓  LangGraph 编排 + LLM Judge 质量门
                  condition_rules.json（入场/止损/止盈条件单）
                                      ↓ 读取
  监控守护进程（7×24，每 30 秒）  →  条件匹配 / K线确认 / 仓位与风控
        ↑                                              ↓
  FinBERT 本地情绪（零 token）                  OKX 下单 / 移动止损 / 平仓
                                      ↓
                  monitor_state.json、trade_log.json、绩效 + Telegram 通知
                                      ↓
                          Flask Dashboard（只读展示，不触发交易）
```

流程图另见 `docs/v2_flowchart.html`（浏览器直接打开）。

## 三、目录结构

```
okx-multiasset-ai-trader/
├── src/
│   ├── main.py                 # CLI 入口：run / schedule / monitor
│   ├── agents/                 # 各类分析智能体与融合裁判
│   ├── workflow/graph.py       # LangGraph 周度分析编排
│   ├── monitor/                # 守护进程、条件检查、状态机、形态、绩效、资金管理
│   ├── data/                   # OKX/行情/新闻/FOMC/FinBERT 数据层
│   ├── account/                # 账户只读快照
│   ├── report/                 # HTML/Markdown 报告、Telegram
│   ├── dashboard/              # Flask 面板
│   └── utils/                  # 配置、规则校验（质量门）、数据库、盈亏计算
├── scripts/                    # Windows 启动脚本与计划任务安装（路径自适应）
├── templates/report.html       # 报告模板
├── docs/v2_flowchart.html      # 架构流程图
├── data/                       # 运行期状态（自动生成，已被 git 忽略）
├── logs/  reports/             # 日志与报告输出（自动生成，已被 git 忽略）
├── .env.example                # 配置模板（复制为 .env 后填自己的密钥）
├── requirements.txt
├── pyproject.toml
└── LICENSE
```

## 四、安装

要求 **Python 3.11+**。

```bash
# 1. 克隆并进入项目
git clone https://github.com/<你的用户名>/okx-multiasset-ai-trader.git
cd okx-multiasset-ai-trader

# 2. 创建并激活虚拟环境
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

# 3. 安装依赖
pip install -r requirements.txt
```

首次运行新闻情绪分析时会自动从 HuggingFace 下载 FinBERT 模型（约数百 MB，缓存到 `data/finbert_model/`）。网络受限可在 `.env` 配置 `PROXY_URL`。

## 五、配置

复制模板并填入你自己的密钥：

```bash
# Windows
copy .env.example .env
# macOS/Linux
cp .env.example .env
```

| 变量 | 是否必填 | 说明 |
| --- | --- | --- |
| `OKX_API_KEY` / `OKX_SECRET_KEY` / `OKX_PASSPHRASE` | 交易必填 | OKX API 三件套。**权限只勾「读取 + 交易」，切勿勾「提币」**，并绑定 IP 白名单。 |
| `OKX_DEMO` | 必填 | `true`=模拟盘（默认，安全）；`false`=实盘（真实资金）。 |
| `OPENAI_API_KEY` / `OPENAI_BASE_URL` / `OPENAI_MODEL` | 分析必填 | 任意兼容 OpenAI 接口的服务（OpenRouter、官方 OpenAI、本地 vLLM 等）。 |
| `TELEGRAM_BOT_TOKEN` / `TELEGRAM_CHAT_ID` | 可选 | 留空则不推送，系统照常运行。 |
| `FRED_API_KEY` | 可选 | 宏观利率数据，留空自动跳过该部分。 |
| `PROXY_URL` | 可选 | 留空全程直连；需要代理时填 `http://127.0.0.1:端口`。 |
| `SCHEDULE_DAY` / `SCHEDULE_HOUR` | 可选 | 周度分析调度，默认周五 21 点。 |

所有密钥只从本地 `.env` 读取，`.env` 已在 `.gitignore` 中，不会被提交。

## 六、运行

建议先在模拟盘完整跑通。

```bash
# 手动执行一次周度分析，生成条件规则与 HTML 报告
python -m src.main run

# 启动 7×24 监控守护进程（按 condition_rules.json 自动交易）
python -m src.main monitor

# 启动内置定时调度（按 SCHEDULE_DAY/HOUR 周期性触发周度分析）
python -m src.main schedule

# 启动本地面板，浏览器打开 http://127.0.0.1:8888
python -m src.dashboard
```

Windows 用户可直接用 `scripts/` 下的脚本（已用相对路径自适应，不依赖固定安装目录）：

- `start_monitor.bat`：后台启动监控守护进程
- `start_dashboard.bat`：启动面板
- `run_weekly.bat`：执行一次周度分析并记录日志
- `stop_monitor.bat`：停止守护进程
- `install_service.bat`：注册「开机自启监控 + 每周定时分析」计划任务（建议右键以管理员身份运行）
- `reset_state.py`：状态漂移时重置本地记账（**不会**触碰交易所订单，使用前先停守护进程）

## 七、运行期数据说明

`data/`、`logs/`、`reports/` 在首次运行时自动创建，内容均为个人交易记录，默认不纳入版本控制：

- `condition_rules.json`：当前条件规则
- `monitor_state.json`：各资产状态机
- `trade_log.json` / `trade_history.json`：开仓与平仓记录
- `trades.db`：历史与权重学习的 SQLite 库
- `entry_queue.json`：满仓时的信号排队

## 八、从模拟盘到实盘的检查清单

1. 模拟盘至少完整运行一个周期，核对开仓、止损、止盈、对账、通知均符合预期。
2. 确认 `.env` 中 `OKX_DEMO=false`，并清楚这是真实资金。
3. API 密钥未开提币权限、已绑定 IP 白名单。
4. 先用小资金验证下单手数、最小名义本金与保证金逻辑。
5. 自行评估默认参数（15% 名义本金/仓、最多 6 仓、R:R≥1.5、ATR 倍数等）是否适合你的风险承受能力，相关常量集中在 `src/utils/rule_validator.py`、`src/agents/risk_agent.py`、`src/monitor/`。

## 九、常见问题

- **网络请求失败 / 模型下载慢**：在 `.env` 设置 `PROXY_URL`；留空即直连，无需代理的用户不用改。
- **某些标的在实盘不可用**：OKX 模拟盘与实盘的合约列表存在差异，请以实盘实际可交易的 `instId` 为准，按需修改 `ASSETS` 与 `asset_to_symbol`。
- **守护进程重启后状态不对**：以交易所持仓为唯一权威，必要时运行 `scripts/reset_state.py` 后重启。
- **没有 Telegram 通知**：检查机器人 token/chat_id；不配置时系统只写本地日志。

## 十、免责声明

本软件按「现状」提供，作者不作任何明示或暗示的担保。交易有风险，入市需谨慎。使用者需自行承担因使用、修改本软件而产生的一切后果。请遵守所在地法律法规与交易所规则。

## 许可证

[MIT License](LICENSE)
