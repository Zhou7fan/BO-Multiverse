# Paper2Agent 架构与 Prompt（参考）

> 来源：Nature 论文 "Reimagining research papers as interactive and reliable AI agents"（s41586-026-11044-y），
> 及官方仓库 https://github.com/jmiao24/Paper2Agent

## 核心思想

把研究论文 + 公开代码库**自动转成一个 MCP server**，再包装成可对话的 AI agent（"paper agent"）。
两个组件：**Paper2MCP**（从论文+代码库提取信息、构建 MCP server）+ **agent 层**（把 MCP server 包装成论文专属 agent）。
任何 LLM / 外部 agent 都能通过 MCP 调用这些工具。

## 六步流水线（多 agent 协作）

1. **定位并下载代码库**：从论文文本/参考文献/补充材料里自动找仓库 URL（找不到或用户指定则直接用），clone 仓库 + 补充数据。输出：clone 的仓库 + 检测到的语言。
2. **环境搭建**（environment manager 子代理）：建隔离虚拟环境、装依赖。输出：隔离环境 + 测试配置。
3. **教程发现**（tutorial scanner 子代理）：扫描仓库，区分真教程和其它文件，产出分类索引 JSON。
4. **教程执行与审计**（tutorial executor 子代理）：端到端跑教程，抓取输入/输出/图/运行时约束，记录隐含假设。输出：已执行 notebook + 每教程执行报告（作为 gold-standard 参考）。
5. **工具提取、测试与精化**（两个子代理串行）：
   - tutorial tool extractor–implementor：把每个教程转成独立可复用函数，参数化硬编码值（路径/阈值/列名），强制文件式输入输出，装饰成 MCP tool；
   - test verifier–improver：用教程自身示例数据建测试；数值 3% 容差、图用感知哈希（Hamming<20）；最多 6 轮，反复失败的函数摘掉 MCP 装饰、踢出最终 server。
6. **MCP server 组装**（orchestrator）：把验证过的 tool 模块整合成带 manifest、版本、安全默认的 MCP server。

## 子代理（各自 = 独立 LLM session + 角色 system prompt + 允许的工具）

- **environment manager**：建干净可复现环境、装依赖、保证代码能跑。
- **tutorial scanner**：扫描代码库、识别并组织教程资源、给摘要。
- **tutorial executor**：端到端跑教程、产出 gold-standard 输出与参考数据。
- **tutorial tool extractor–implementor**：把教程转成干净、单用途、可复用的函数库（参数化硬编码、文件式 I/O）。
- **test verifier–improver**：建/跑/改测试，直到数值与图都复现（或踢除失败函数）。

## MCP server 三要素

- **tools**：可执行函数，封装论文的方法贡献（带预配置环境）。
- **resources**：静态资产（正文、代码、补充材料、数据集、表格、图）。
- **prompts**：把多步科学工作流编成"按正确顺序执行工具"的模板，降低 prompting 负担。

## 完整 prompt 在哪（本仓库 / 官方仓库）

- `skills/paper2agent/paper2mcp/SKILL.md`：顶层工作流指令。
- `skills/paper2agent/paper2mcp/references/agents/*.md`：各子代理的 system prompt。
- `skills/paper2agent/paper2mcp/references/prompts/*.md`：各阶段 prompt 模板（setup/discovery、tutorial-execution、tool-extraction-and-testing、mcp-integration、usage-documentation、runtime-requirements）。
- `references/orchestration.md`、`runtime.md`、`workflow-state.md`、`tool-selection-and-wrapping.md`、`output-delivery.md`：编排/运行时/状态机等约定。
