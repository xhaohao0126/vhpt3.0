以下是为您翻译的文档内容，保留了破折号前的英文术语，并按照您的要求在括号内补充了中文释义：

**diagnose (诊断)** — 针对棘手 Bug 和性能倒退的严谨诊断循环：复现 → 最小化 → 假设 → 埋点/插桩分析 → 修复 → 回归测试。
**grill-with-docs (结合文档拷问)** — 拷问环节，根据现有的领域模型对你的计划提出质疑，精炼术语，并内联更新 CONTEXT.md 和 ADR（架构决策记录）。
**triage (分类/分流)** — 通过分流角色的状态机对问题 (issues) 进行分类处理。
**improve-codebase-architecture (改进代码库架构)** — 在 CONTEXT.md 中的领域语言和 docs/adr/ 中的决策指导下，寻找代码库中可深入改进的机会。
**setup-matt-pocock-skills (设置 Matt Pocock 技能)** — 搭建供其他工程技能消费的单仓库配置（问题追踪器、分类标签词汇表、领域文档布局）。在使用 to-issues、to-prd、triage、diagnose、tdd、improve-codebase-architecture 或 zoom-out 之前，针对每个仓库运行一次。
**tdd (测试驱动开发)** — 带有“红-绿-重构”循环的测试驱动开发。通过一次一个垂直切片的方式来构建功能或修复 Bug。
**to-issues (转化为 Issues)** — 使用垂直切片，将任何计划、规范或产品需求文档 (PRD) 拆分为可独立认领的 GitHub issues。
**to-prd (转化为 PRD)** — 将当前的对话上下文转化为产品需求文档 (PRD) 并作为 GitHub issue 提交。无需访谈——只需综合你们已经讨论过的内容。
**zoom-out (缩小/全局视角)** — 让智能体缩小视角，对陌生的代码段提供更广泛的上下文或更高维度的视角。
**prototype (原型设计)** — 构建一个用完即弃的原型以充实设计——可以是一个用于验证状态/业务逻辑问题的可运行终端应用，也可以是能够在一个路由下切换的几种截然不同的 UI 变体。

### Productivity (生产力)
通用的工作流工具，非特定于代码。

**caveman (穴居人模式)** — 超高压缩比的沟通模式。通过省去废话同时保持完全的技术准确性，可减少约 75% 的 token 消耗。
**grill-me (拷问我)** — 针对某个计划或设计接受无情的盘问，直到决策树的每一个分支都被解决。
**handoff (交接)** — 将当前的对话压缩成一份交接文档，以便另一个智能体可以继续接手这项工作。
**teach (教学)** — 使用当前目录作为有状态的教学工作区，在多个会话中教授用户一项新技能或新概念。
**write-a-skill (编写技能)** — 创建具有适当结构、渐进式披露和捆绑资源的新技能。

### Misc (杂项)
我保留着但很少使用的工具。

**git-guardrails-claude-code (Git 护栏 Claude Code)** — 设置 Claude Code 钩子，在危险的 git 命令（如 push、reset --hard、clean 等）执行之前对其进行拦截。
**migrate-to-shoehorn (迁移至 shoehorn)** — 将测试文件从 `as` 类型断言迁移到 `@total-typescript/shoehorn`。
**scaffold-exercises (搭建练习脚手架)** — 创建包含章节、问题、解答和讲解部分的练习目录结构。
**setup-pre-commit (设置 pre-commit)** — 设置 Husky pre-commit 钩子，包含 lint-staged、Prettier、类型检查和测试功能。