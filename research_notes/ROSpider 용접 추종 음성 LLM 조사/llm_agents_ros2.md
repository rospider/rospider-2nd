# LLM agent frameworks and integration patterns for a ROS 2 Humble mobile manipulator (as of 2026-11-14)

Scope: putting an LLM agent in front of a hexapod with an arm (lidar, depth camera, microphone; Jetson Orin Nano 8GB on board, optional stronger PC and internet) so that "go to the workbench and trace the seam" becomes safe calls to a small set of robot skills. Repository metadata (stars, last push, latest release, licence) was read from the public GitHub API on 2026-11-14.

## 1. Which open-source ROS 2 agent frameworks exist and how mature are they

### Takeaway
Of the frameworks surveyed, only NASA-JPL ROSA, llama_ros, ros2ai and robotmcp/ros-mcp-server are both actively maintained in November 2026 and still state Humble / Python 3.10 compatibility; RobotecAI RAI is the most complete "embodied agent" framework (speech, perception, benchmarks) but its current README and docs list only ROS 2 Jazzy, Ubuntu 24.04 and Python 3.12. Auromix ROS-LLM is Humble-native but has had no push since July 2023.

### Cited Findings

Summary table (all values from the linked repository pages / GitHub API on 2026-11-14):

| Project | Repo | Licence | ROS distros stated | Python | Model providers stated | Tool/skill definition | Last push / latest release |
|---|---|---|---|---|---|---|---|
| NASA-JPL ROSA | https://github.com/nasa-jpl/rosa | Apache-2.0 | ROS 1 and ROS 2 ("ROS Noetic or higher"; no distro list) | 3.9+ | Any LangChain chat model; paper lists GPT-4o, Claude 3.5 Sonnet, Llama 3.x | Python functions with LangChain `@tool`; custom agent by subclassing/instantiating `ROSA` | push 2026-11-03; v1.0.10 (2026-03-17); ~1.7k stars |
| RobotecAI RAI | https://github.com/RobotecAI/rai | Apache-2.0 | README/docs now: Jazzy only (Ubuntu 24.04) | 3.12 | Not listed on README; paper tested GPT-4o, GPT-4o mini, Claude 3.5 Sonnet | LangChain-compatible tools over "connectors" (ROS2Connector; e.g. CallROS2Service) | push 2026-11-11; 2.12.4 (2026-09-08); 616 stars |
| robotmcp ros-mcp-server | https://github.com/robotmcp/ros-mcp-server | Apache-2.0 | ROS 2 Jazzy, Humble "and others"; ROS 1 | 3.10+ | Any MCP client (Claude Code, Claude Desktop, Codex CLI, Gemini CLI, ChatGPT, Cursor) | Generic MCP tools for topics/services/actions/params via rosbridge; no per-skill definition | push 2026-11-13; v3.1.2 (2026-09-23); ~1.5k stars |
| Auromix ROS-LLM | https://github.com/Auromix/ROS-LLM | Apache-2.0 | Humble only (default branch `ros2-humble`) | not stated | OpenAI (GPT-4 / ChatGPT); ASR via AWS or local Whisper | "Function interface" in `llm_robot` / `llm_config` packages | push 2023-07-10; no releases; 833 stars |
| llama_ros | https://github.com/mgonzs13/llama_ros | MIT | Humble, Iron, Jazzy, Kilted, Lyrical | not stated | Local GGUF via llama.cpp (LLM, VLM, embeddings, rerank) | OpenAI-compatible chat completions with tool calling; `llama_ros_langchain`; GBNF grammars | push 2026-11-06; 6.2.4 (2026-11-06); 268 stars |
| ros2ai | https://github.com/fujitatomoya/ros2ai | Apache-2.0 | Rolling, Lyrical, Kilted, Jazzy, Humble | not stated | OpenAI, Anthropic (via OpenAI-SDK-compatible endpoint), Ollama, any OpenAI-compatible endpoint | No custom skills: the LLM tool-calls `ros2` CLI commands | push 2026-11-12; no releases; 338 stars |
| NVIDIA ReMEmbR | https://github.com/NVIDIA-AI-IOT/remembr | Custom `LICENSE.md` (GitHub reports no SPDX match) | "ROS2" (distro not stated) | not stated | VILA VLM; Ollama LLM (example `command-r`), "LLM-agnostic" | Memory-retrieval agent returning answers with goal poses | push 2026-08-24; no releases; 361 stars |

Per-project detail:

- ROSA is described by its authors as "an operator interface" rather than a direct LLM controller; it is a LangChain ReAct agent whose tools are Python functions registered with `@tool`, with separate `ros1.py` / `ros2.py` tool modules. — [ROSA paper, arXiv 2410.06472v2](https://arxiv.org/html/2410.06472v2)
- ROSA installs with `pip3 install jpl-rosa`; usage is to import `ROSA`, pass a LangChain-compatible LLM instance and `ros_version`. Python 3.9+. — [nasa-jpl/rosa](https://github.com/nasa-jpl/rosa)
- ROSA requires a model that supports tool calling with at least 8192 tokens of context; GPT-4o is recommended for API use and Llama 3.1 8B is cited for local inference. — [ROSA paper](https://arxiv.org/html/2410.06472v2)
- ROSA licence: the GitHub API and repo licence link report Apache-2.0; a third-party summary claimed the PyPI licence field reads "jpl-rosa". The repository LICENSE is the authoritative one. — [nasa-jpl/rosa](https://github.com/nasa-jpl/rosa); conflicting aggregator note at [sourcepulse](https://www.sourcepulse.org/projects/1827782)
- RAI packages: `rai core` (multi-agent, HRI, multimodal), `rai whoami` (embodiment info from docs/images/URDF), `rai_asr`, `rai_tts`, `rai_sim`, `rai_bench`, `rai_perception` (open-set detection); `rai_finetune` is listed but not checked off as complete. Demos: tractor in simulation, Franka Panda manipulation with Grounded SAM 2, Husarion ROSbot XL navigation, RB-KAIROS mobile manipulator with on-board execution. — [RobotecAI/rai README](https://github.com/RobotecAI/rai)
- RAI docs state it "provides first-class support for the ROS 2 Jazzy distribution", badge Python 3.12 / Ubuntu 24.04; Humble is not mentioned in the current README or docs landing page. — [RAI docs](https://robotecai.github.io/rai/)
- The ROSCon 2024 RAI talk listed "ROS 2 (Jazzy / Humble)" and described RAI as a developer framework for R&D built on LangChain and LangGraph. — [ROSCon 2024 slides](https://roscon.ros.org/2024/talks/Agent-based_AI_Framework_for_ROS_2.pdf). This conflicts with the current README (Jazzy only), i.e. Humble support appears to have been dropped or de-emphasised between 2024 and v2.12.
- RAI architecture: agents with `run()`/`stop()`; four packaged agents (VoiceRecognition, TextToSpeech, Conversational ReAct, StateBased FSM); connectors (ROS2Connector, SoundDeviceConnector) for pub/sub, services, actions; LangChain-compatible tools; integration with Nav2 and MoveIt 2. — [RAI paper, arXiv 2505.07532](https://arxiv.org/html/2505.07532v1)
- ros-mcp-server needs "no robot source code changes": you add the `rosbridge` node on the robot and the MCP server talks to it; capabilities are publish/subscribe topics, call services and actions, set parameters, read sensors, monitor state. — [robotmcp/ros-mcp-server](https://github.com/robotmcp/ros-mcp-server)
- Other ROS 2 MCP servers exist: `kakimochi/ros2-mcp-server` (Humble + Python 3.10, last push 2025-06-27, no licence detected, 84 stars) and a WiseVision `mcp_server_ros_2` (stdio; repository has moved). — [kakimochi/ros2-mcp-server](https://github.com/kakimochi/ros2-mcp-server); [wise-vision README mirror](https://cdn.jsdelivr.net/gh/wise-vision/mcp_server_ros_2@main/README.md)
- ROS-LLM (Auromix) lists as still-planned: an agent mechanism, feedback from external functions, a navigation interface, more sensor inputs and vision-model integration. — [Auromix/ROS-LLM](https://github.com/Auromix/ROS-LLM)
- llama_ros runs GGUF models through llama.cpp inside ROS 2, exposes an OpenAI-compatible chat-completions interface with tool calling, reasoning and streaming, supports GBNF grammars, and builds with CUDA via `-DGGML_CUDA=ON` (CPU-only is the default). Each supported distro including Humble has a CI badge and Docker image. — [mgonzs13/llama_ros](https://github.com/mgonzs13/llama_ros)
- ros2ai is a `ros2` CLI extension: read-only commands (`topic list`, `node info`) run automatically; mutating commands (`topic pub`, `service call`, `param set`) and long-running ones (`run`, `launch`) ask for confirmation unless `-y`; `--dry-run` prints without executing; commands run without a shell so only `ros2` commands can be executed. — [fujitatomoya/ros2ai](https://github.com/fujitatomoya/ros2ai)
- ReMEmbR "uses LLMs + VLMs to build and reason over long horizon spatio-temporal memories"; it uses VILA for captioning, MilvusDB (Docker) as the vector store and an Ollama-served LLM; the agent returns structured answers including a goal position; the demo robot is Nova Carter with Isaac ROS. — [NVIDIA-AI-IOT/remembr](https://github.com/NVIDIA-AI-IOT/remembr)

### Inferences
- For a Humble / Python 3.10 robot the directly usable options are: ROSA (Apache-2.0) as an agent shell, llama_ros (MIT) for local models, ros-mcp-server (Apache-2.0) with the MCP server off-board, and ros2ai (Apache-2.0) as an operator debugging aid. RAI (Apache-2.0) should be treated as "needs Jazzy / Python 3.12" unless an older release is pinned; it is the best source of design ideas (StateBased agent, whoami embodiment, ASR/TTS agents) rather than a drop-in.
- ROSA, RAI and ROS-LLM all converge on the same skill-definition idiom: a typed Python function with a docstring exposed as a LangChain tool. A hand-written set of 3 to 6 such functions wrapping Nav2 and arm-task action clients is small enough that a framework is optional.
- ROS-LLM should be considered unmaintained (3+ years without a push); ReMEmbR is a reference design for "where did I see X" memory, not a general command agent, and its licence must be read before reuse.
- ros2ai and generic MCP servers expose the whole ROS graph rather than a skill whitelist, so they fit a developer-at-keyboard use, not the spoken-command path.

### Gaps
- Exact list of LLM vendors RAI supports today (the vendor-setup docs page was not retrieved); whether any RAI 2.x release still builds on Humble / Python 3.10.
- Whether ROSA 1.0.10 is tested on Humble specifically (README only says ROS 1 and ROS 2).
- ReMEmbR licence text, required Jetson model and ROS distro were not stated on the repo landing page.
- No search was run for additional 2025-2026 frameworks beyond those named in the brief; there may be newer projects not covered here.

## 2. Model Context Protocol for robots

### Takeaway
A ROS MCP server is a thin bridge: the robot runs `rosbridge` (WebSocket), an MCP server process translates MCP tool calls into rosbridge operations, and any MCP client (Claude Code, Claude Desktop, etc.) can then list/pub/sub/call across the whole ROS graph. That generality is its strength for development and its weakness for deployment: the main ROS MCP server has no permission model, so it should stay on a developer PC, not be the production command path.

### Cited Findings
- ros-mcp-server deployment layout: the developer machine runs the AI client and the MCP server; the robot runs ROS and rosbridge (`sudo apt install ros-<distro>-rosbridge-server`, `ros2 launch rosbridge_server rosbridge_websocket_launch.xml`); both on the same LAN, with a VPN suggested for remote use. The documented transport to the client is stdio (`claude mcp add ros-mcp -- uvx ros-mcp --transport=stdio`). — [ros-mcp-server installation guide](https://github.com/robotmcp/ros-mcp-server/blob/main/docs/install/installation.md)
- The ros-mcp-server README gives no security warning and lists "permissions" only as a suggested future contribution. — [robotmcp/ros-mcp-server README](https://raw.githubusercontent.com/robotmcp/ros-mcp-server/main/README.md)
- MCP security guidance for locally run servers: use the `stdio` transport to limit access to just the MCP client; if HTTP is used, require an authorization token or use Unix domain sockets; clients should show the exact launch command and get explicit consent, and run servers sandboxed with minimal privileges. — [MCP Security Best Practices](https://modelcontextprotocol.io/specification/2025-06-18/basic/security_best_practices)
- The same document lists DNS rebinding against an insecure server left running on localhost as an attack on local MCP servers, and states MCP servers "MUST NOT use sessions for authentication" and must use non-deterministic session IDs. — [MCP Security Best Practices](https://modelcontextprotocol.io/specification/2025-06-18/basic/security_best_practices)
- Scope minimisation: avoid wildcard/omnibus scopes; start with low-risk discovery/read operations and elevate incrementally. The page cross-references the 2025-11-25 authorization specification (latest spec revision referenced). — [MCP Security Best Practices](https://modelcontextprotocol.io/specification/2025-06-18/basic/security_best_practices)
- The Claude Messages API can connect to remote MCP servers directly through the "MCP connector" without a separate MCP client. — [Anthropic tool use overview](https://platform.claude.com/docs/en/agents-and-tools/tool-use/overview)
- ROSA's answer to the same exposure problem is a blacklist injected into tools (`inject_blacklist`) to exclude critical nodes, topics or services. — [ROSA paper](https://arxiv.org/html/2410.06472v2)

### Inferences
- rosbridge itself is the real attack surface: anything that can reach its WebSocket can publish to any topic, including velocity commands. If rosbridge is ever run on the robot it should be bound to a trusted interface/VPN and only while a developer session is active.
- A better MCP shape for this robot is a small custom MCP server (or plain tool definitions) exposing only `navigate_to(place)`, `run_arm_task(name)`, `get_status()`, `stop()`; the generic topic/service bridge is useful for introspection and debugging from Claude Code.
- On-robot suitability: an MCP server process is light (Python 3.10+ is satisfied on the Jetson), but MCP adds nothing for a single in-process agent node calling the Claude API directly; its value is client interchangeability. For the Jetson, direct tool definitions inside one ROS 2 node are simpler and remove one network hop and one unauthenticated port.

### Gaps
- The rosbridge port and the ros-mcp-server environment variables/tool names were not stated on the pages retrieved (the commonly used rosbridge default port was not confirmed from a source in this session).
- No published security audit or incident report specific to ROS MCP servers was found.
- Whether ros-mcp-server v3.x supports streamable HTTP transport was not confirmed.

## 3. Using the Anthropic Claude API tool use directly from a ROS 2 node

### Takeaway
Direct tool use is the lowest-dependency path: define each robot skill as a tool (`name`, `description`, `input_schema`, `strict: true`), run the `tool_use` / `tool_result` loop inside a ROS 2 Python node, and execute the calls through action clients. With current pricing, a short two-round-trip command costs well under one US cent on Claude Haiku 5.5 and roughly one to four cents on the larger models (estimate, see Inferences).

### Cited Findings

Current models and prices (official docs, retrieved 2026-11-14):

| Model | API ID | Input / output per MTok | Cache read | Comparative latency | Default effort |
|---|---|---|---|---|---|
| Claude Fable 5.2 | `claude-fable-5-2` | $8 / $40 | $0.20 | Moderate | high |
| Claude Opus 5.5 | `claude-opus-5-5` | $4 / $20 | $0.20 | Moderate | medium |
| Claude Sonnet 5.5 | `claude-sonnet-5-5` | $2 / $10 | $0.10 | Fast | high |
| Claude Haiku 5.5 | `claude-haiku-5-5` | $0.10 / $0.50 (prompts up to 100,000 tokens; $0.50 / $2.50 above) | $0.01 | Fastest | medium |
| Claude Haiku 4.5 (older) | `claude-haiku-4-5` | $1 / $5 | $0.10 | n/a | n/a |

- All four current models have a 1M-token context window, 128K max output, and "support text and image input, text output, multilingual capabilities, vision, and tool use". The docs recommend starting with Claude Opus 5.5 for most workloads and describe Claude Haiku 5.5 as "for high-volume, latency-sensitive tasks such as classification, extraction, and routing". — [Models overview](https://platform.claude.com/docs/en/about-claude/models/overview)
- Prices, cache-write/read rates, the Haiku 5.5 100,000-token threshold and the 50% Batch API discount. — [Pricing](https://platform.claude.com/docs/en/about-claude/pricing)
- Client tool round trip: you pass tools with an `input_schema`; Claude responds with `stop_reason: "tool_use"` and one or more `tool_use` blocks; your code runs the operation and sends back a `tool_result` block referencing `tool_use_id`. — [Tool use overview](https://platform.claude.com/docs/en/agents-and-tools/tool-use/overview)
- `tool_choice={"type": "auto", "disable_parallel_tool_use": True}` asks for at most one tool call per turn (shown in the official example). — [Tool use overview](https://platform.claude.com/docs/en/agents-and-tools/tool-use/overview)
- The SDK "tool runner" runs your tools and sends results back automatically, as an alternative to writing the loop by hand. — [Tool use overview](https://platform.claude.com/docs/en/agents-and-tools/tool-use/overview)
- Tool use adds a fixed system-prompt overhead when at least one tool is supplied: 286 tokens for Claude Opus 5.5, Sonnet 5.5 and Haiku 5.5 (`auto`/`none`). The table shows no `any`/`tool` value for Opus 5.5 and Sonnet 5.5 (Haiku 5.5: 406), consistent with forced tool choice not being offered on those two models. Tool definitions, `tool_use` and `tool_result` blocks are billed as ordinary tokens. — [Tool use overview, Pricing section](https://platform.claude.com/docs/en/agents-and-tools/tool-use/overview)
- Missing arguments: "Claude Opus is much more likely to recognize that a parameter is missing and ask for it. Claude Sonnet might ask... But it might also infer a reasonable value"; the docs show a guessed `location` as an example and say this behaviour "is not guaranteed, especially for more ambiguous prompts and for less capable models". — [Tool use overview](https://platform.claude.com/docs/en/agents-and-tools/tool-use/overview)
- `strict: true` on a tool definition uses grammar-constrained sampling so that the tool `input` strictly follows `input_schema` and the tool `name` is always valid; examples require `additionalProperties: false` and `required`; `enum` is supported. Available on all current models including `claude-haiku-5-5`. Compiled schemas are cached up to 24 hours. — [Strict tool use](https://platform.claude.com/docs/en/agents-and-tools/tool-use/strict-tool-use)
- Tool-calling behaviour can be steered through the system prompt (e.g. "Use your judgment about whether to call a tool or respond directly"). — [Tool use overview](https://platform.claude.com/docs/en/agents-and-tools/tool-use/overview)
- The Models API reports per-model capabilities (`max_input_tokens`, `max_tokens`, `capabilities`) programmatically. — [Models overview](https://platform.claude.com/docs/en/about-claude/models/overview)
- Thinking is "Adaptive (always on)" for Fable 5.2 and Opus 5.5 and "Adaptive" for Sonnet 5.5 and Haiku 5.5; effort is the control. — [Models overview](https://platform.claude.com/docs/en/about-claude/models/overview)

### Inferences
- Cost per spoken command (estimate, not a documented figure). Assume a system prompt plus 5 tool definitions of about 1,200 tokens, 286 tokens tool overhead, a 30-token instruction, and two requests (tool call, then a spoken confirmation after the tool result): roughly 3,300 input and 300 output tokens in total without caching. That gives about $0.0005 on Claude Haiku 5.5, $0.010 on Sonnet 5.5, $0.019 on Opus 5.5 and $0.038 on Fable 5.2. Thinking tokens are billed as output, so actual output cost will be higher on models with always-on thinking unless effort is set to `low`. Prompt caching of the system prompt and tool list reduces the input share further.
- Model choice: mapping one utterance to one of a handful of whitelisted skills is a routing/extraction task, which the docs position Claude Haiku 5.5 for; a larger model (Sonnet 5.5 or Opus 5.5) is justified for multi-step plans, clarifying questions and ambiguous instructions (the docs' own note on missing parameters favours more capable models).
- `strict: true` with an `enum` of known place names and arm-task names removes syntactically invalid arguments (unknown place, wrong type) but does not guarantee the choice is semantically right; server-side validation and confirmation are still required.
- In a ROS 2 node the blocking HTTP call should run off the executor thread (separate thread or async client) so that the node keeps servicing callbacks, cancellation and the stop topic while waiting for the model.
- Streaming the final text lets TTS start speaking earlier; the tool call itself should be executed only once its input block is complete and validated.

### Gaps
- Anthropic's documentation gives only comparative latency (Fastest / Fast / Moderate); no time-to-first-token or tokens-per-second figures were found in official docs, so round-trip latency for a command must be measured on the target network.
- The official Python SDK's minimum Python version and current package version were not checked against the SDK repository in this session; Python 3.10 on the robot needs to be confirmed against the SDK release in use (the Claude Code bundled API reference notes that SDK 1.x requires Python >= 3.10, which would be satisfied, but this was not verified on a docs page).
- The bundled Claude Code API reference (not a docs.anthropic.com page) additionally states that forced `tool_choice` (`any`/`tool`) returns a 400 on Claude Opus 5.5 and Sonnet 5.5, that streaming client tools can set `eager_input_streaming: true`, and that `stop_reason: "refusal"` must be handled; these were not re-verified on official pages beyond the blank cells in the tool-overhead table.
- Streaming and prompt-caching documentation pages were not fetched individually.

## 4. Local/on-device LLMs on Jetson Orin Nano 8GB versus off-board

### Takeaway
Jetson AI Lab figures put 1B to 3B models at roughly 22 to 55 tokens/s on the original Orin Nano (about 35 to 65 on Orin Nano Super settings) and 7B to 8B models at about 14 tokens/s, with VLMs far slower. A 1B to 3B model with grammar-constrained tool calling is feasible on-device as an offline fallback for a tiny skill whitelist, but no source found quantifies the memory left beside navigation and speech, so the primary path should be off-board (cloud API or the PC).

### Cited Findings
- Jetson AI Lab benchmark table (MLC, INT4 quantisation), tokens/s on Jetson Orin Nano original vs Orin Nano Super: Llama 3.1 8B 14 / 19.14; Llama 3.2 3B 27.7 / 43.07; Qwen2.5 7B 14.2 / 21.75; Gemma 2 2B 21.5 / 34.97; Gemma 2 9B 7.2 / 9.21; Phi 3.5 3B 24.7 / 38.1; SmolLM2 41 / 64.5. The page is marked work in progress. — [Jetson AI Lab benchmarks (archive)](https://www.jetson-ai-lab.com/archive/benchmarks.html)
- VLM table on the same page (unit not labelled): VILA 1.5 3B 0.7 / 1.06; VILA 1.5 8B 0.574 / 0.83; LLaVA 1.6 7B 0.412 / 0.57; Qwen2 VL 2B 2.8 / 4.4; InternVL2.5 4B 2.5 / 5.1; PaliGemma2 3B 13.7 / 21.6; SmolVLM 2B 8.1 / 12.9. — [Jetson AI Lab benchmarks (archive)](https://www.jetson-ai-lab.com/archive/benchmarks.html)
- SLM tutorial: Llama-3.2-1B 54.8 tokens/s and Llama-3.2-3B 27.7 tokens/s on Jetson Orin Nano with MLC INT4 (`dustynv/mlc:0.1.2-r36.3.0`); the memory footnote says the measure covers "4-bit weights and KV cache at full context length" but the numbers are only in a chart. Nemotron-Mini-4B-Instruct is described as "tuned for on-device deployment, RAG, and function calling" and is run with llama.cpp `llama-server` (Q4_K_M GGUF); its quoted 38.44 tokens/s is for AGX Orin, not Orin Nano. — [Jetson AI Lab SLM tutorial (archive)](https://www.jetson-ai-lab.com/archive/tutorial_slm.html)
- Community (secondary) figures on Orin Nano Super with llama.cpp CUDA at 25 W: SmolLM2-135M 165 tokens/s, LFM2.5-1.2B 54.1 tokens/s; Cosmos-Reason2-2B Q4_K_M 38 tokens/s in MAXN_SUPER. — [aggregated summary](https://signal-ia-rouge.vercel.app/en/article/tiny-llm-benchmark-jetson-orin-nano-super-8gb-four-power-modes-eight-models-76f0b9); [hokwangchoi/jetson-orin-nano-benchmarks](https://github.com/hokwangchoi/jetson-orin-nano-benchmarks)
- ROSA paper on local models: any model must support tool calling with at least 8192 context tokens; Llama 3.1 8B is cited for local inference; a 70B model at 4-bit needs about 43 GB. — [ROSA paper](https://arxiv.org/html/2410.06472v2)
- llama_ros provides llama.cpp inside ROS 2 Humble with tool calling, GBNF grammars and CUDA build option (MIT). — [mgonzs13/llama_ros](https://github.com/mgonzs13/llama_ros)
- Hiwonder's own stack has an offline mode that uses `qwen3:0.6b` served by Ollama at a configurable `ollama_host` when `ASR_MODE` is `offline`. — [Hiwonder ROSpider wiki, chapter 11](https://wiki.hiwonder.com/projects/ROSpider/en/jetson-nano-version/docs/11_Large_AI_Model_Course.html)

### Inferences
- An 8B-class model (about 14 tokens/s, and by size alone most of the 8 GB shared CPU/GPU memory) is not realistic alongside Nav2, depth processing and speech on the same board; the practical on-device range is 0.6B to 3B at 4-bit.
- For a whitelist of a few skills with enumerated arguments, a 1B to 3B model plus a GBNF/JSON-schema grammar (llama.cpp / llama_ros) can produce syntactically valid calls; accuracy on ambiguous or multi-step instructions will be well below cloud models, so local mode should be limited to simple single-skill commands and "stop".
- A 30-token tool call at 25 to 50 tokens/s takes about 1 s of decode time, so generation speed is not the bottleneck on-device; prompt processing of the system prompt/tool list and memory pressure are.
- `ollama_host` being configurable in the vendor stack suggests the simplest hybrid: run Ollama or llama.cpp on the more powerful PC over the LAN and keep the Jetson for perception/navigation, with the cloud API as the default when internet is available.
- On-board VLM use is impractical for interactive commands at the listed rates; image questions should go off-board.

### Gaps
- No Jetson AI Lab memory-footprint numbers per model were retrievable (chart only), and no source gives measured free memory on an Orin Nano 8GB while Nav2, a depth camera pipeline and ASR/TTS are running. This must be measured on the robot.
- No benchmark of function-calling accuracy for sub-3B models on robot-skill selection was found.
- Ollama-versus-llama.cpp-versus-MLC speed on the same Orin Nano with the same model was not found from a primary source; MLC, NanoLLM maintenance status in late 2026 was not checked.
- Whether the robot's Orin Nano runs with Super power settings (JetPack 6.2+) is unknown; the two benchmark columns differ by about 1.4 to 1.6x.

## 5. Design patterns and safety

### Takeaway
Published systems agree on one architecture: the LLM selects among pre-built, pre-validated skills (SayCan's affordance-scored skills, ROSA's tool set with blacklist, RAI's tools over Nav2/MoveIt 2) and never emits raw motion; reported failures are dominated by wrong sequencing, wrong spatial reasoning, wrong belief about task completion and hallucinated values, which are caught by validation, feasibility checks and human confirmation rather than by better prompting alone.

### Cited Findings
- SayCan: the LLM scores how useful each candidate skill is for the instruction, an affordance (value) function scores how likely the skill is to succeed from the current state, and the product selects the next skill. On 101 natural-language tasks PaLM-SayCan chose the correct skill sequence 84% of the time and executed successfully 74% of the time. — [SayCan project page](https://say-can.github.io/)
- Code as Policies: an LLM writes policy code that composes perception and control primitive APIs from few-shot prompts; the page reports long pauses "mostly caused by OpenAI API query times and rate limiting", uses separate prompt sets per domain, and gives no robot success rates (39.8% on HumanEval for hierarchical code generation). — [Code as Policies project page](https://code-as-policies.github.io/)
- ROSA safety features as described: parameter validation and constraint enforcement in tools, an injected blacklist of nodes/topics/services, fail-safe defaults returning to idle pending human clarification, external e-stop integration and command multiplexers that give human commands precedence, logged decision traces. The paper states ROSA does not enforce collision avoidance or human detection by default. — [ROSA paper](https://arxiv.org/html/2410.06472v2)
- ROSA grounding example: asked to go to an unspecified rock, the agent proposed coordinate-based waypoints instead of inventing coordinates. — [ROSA paper](https://arxiv.org/html/2410.06472v2)
- ROSA stated limitations: hallucinations "can be reduced but not eliminated"; system prompts act as heuristics and contradictory prompts give inconsistent behaviour; memory limited to chat history and scratchpad; demonstrations are small-scale proofs of concept (Spot, EELS, simulated Nova Carter) with no quantitative success rates; proposed future metrics are mean time between human interventions, task completion rate and incident reporting rate. — [ROSA paper](https://arxiv.org/html/2410.06472v2)
- RAI paper failure analysis (GPT-4o, GPT-4o mini, Claude 3.5 Sonnet; qualitative, no success rates): manipulation agents failed at spatial reasoning and action sequencing (stacking objects "inside" each other, swapping without an intermediate position), misjudged task completion from camera images and needed very explicit prompts; the tractor agent was over-cautious with language-only embodiment and misidentified hazards; on ROSBot XL, LLM agents had unreliable mission-state synchronisation, difficulty with long-running background tasks and inconsistent error handling and mission-success detection. — [RAI paper](https://arxiv.org/html/2505.07532v1)
- RAI motivates its design with general LLM limitations: hallucinations, lack of interpretability and susceptibility to jailbreak attacks. — [RAI paper](https://arxiv.org/html/2505.07532v1)
- ros2ai's execution policy is a concrete confirmation pattern: read-only operations run automatically, state-changing or long-running ones require confirmation, and a dry-run mode prints the commands. — [fujitatomoya/ros2ai](https://github.com/fujitatomoya/ros2ai)
- Anthropic docs: less capable models may infer values for missing required parameters rather than ask; `strict: true` guarantees schema-valid inputs and valid tool names. — [Tool use overview](https://platform.claude.com/docs/en/agents-and-tools/tool-use/overview); [Strict tool use](https://platform.claude.com/docs/en/agents-and-tools/tool-use/strict-tool-use)
- Counter-example in the vendor stack: the Hiwonder navigation demo executes each model-returned action string with `eval(f'self.{a}')` on the node. — [Hiwonder ROSpider wiki, chapter 11](https://wiki.hiwonder.com/projects/ROSpider/en/jetson-nano-version/docs/11_Large_AI_Model_Course.html)

### Inferences
Recommended pattern for this robot, derived from the findings above:
- Skill whitelist only: `navigate_to(place)`, `run_arm_task(task)`, `get_status()`, `cancel()/stop()`, with `place` and `task` as JSON-schema enums generated from the robot's own registries (named poses in the map, registered arm tasks) and `strict: true`. The LLM never sees velocity topics, joint commands or generic service callers.
- Grounding named locations: resolve "workbench" to a pose only through a lookup table owned by the robot; unknown names return a `tool_result` error listing valid places so the model asks the user instead of inventing coordinates (matches the ROSA EELS behaviour and avoids the free-string `move('Kitchen')` style).
- Skills are ROS 2 actions executed by the existing deterministic stack (Nav2 `NavigateToPose` under its behaviour tree; an arm task server), so planning, collision checking and recovery stay outside the LLM. A SayCan-style feasibility check maps to simple preconditions (localised, battery, arm stowed, e-stop clear) evaluated in code before a goal is sent.
- Validation layer between model and robot: schema validation, precondition checks, rate limiting, and a rule that only one motion skill is active at a time (`disable_parallel_tool_use`). Invalid or infeasible calls are returned to the model as error tool results rather than executed.
- Confirmation before motion: read-only tools run immediately; motion tools require a spoken/typed read-back and explicit confirmation (ros2ai-style split), at least until a track record exists.
- Timeouts and stop: every action goal gets a deadline and is cancelled on timeout or on loss of the agent process; "stop" is detected by a local keyword/intent path that cancels goals without any LLM round trip; the hardware e-stop and any velocity multiplexer stay independent of and higher priority than the agent (ROSA's command-multiplexer point).
- Do not trust the model's belief that a task finished (RAI's failure mode): completion is reported from action results, and the model only verbalises it.
- Never `eval` or execute model output as code on the robot; Code-as-Policies-style code generation is out of scope for a welding-seam task.
- Log every utterance, model response, tool call, validation decision and action result for later failure analysis (ROSA's decision traces; its proposed metrics are a usable evaluation template).

### Gaps
- No quantitative, peer-reviewed evaluation of ROSA or RAI success rates on real robots was found; both papers are qualitative. The rai_bench results were not retrieved.
- SayCan and Code as Policies are 2022-era results; no 2025-2026 benchmark of tool-calling LLMs on ROS 2 navigation plus manipulation with safety metrics was found in this session.
- No source was found on LLM-commanded hexapods or on LLM front-ends for welding/seam-tracing tasks specifically.
- Prompt-injection through perceived text or speech from bystanders was not researched beyond the general MCP and RAI remarks.

## 6. What the Hiwonder ROSpider official "large AI model" stack does

### Takeaway
The vendor stack is a cloud-first voice pipeline (wake word, ASR, LLM/VLM, TTS) wrapped in ROS 2 nodes; robot actions are produced by prompting the model to return JSON of the form `{"action": [...], "response": "..."}` whose action strings are executed by the example node (including via `eval`). Providers are configured through keys, a model name and a base URL in a single `config.py`, so OpenAI-compatible endpoints are swappable, but the action mapping is prompt-and-string based rather than native tool calling and would need a new client to use Claude tool use properly.

### Cited Findings
All from the ROSpider wiki chapter "11. Large AI Model Courses" unless noted — [Hiwonder ROSpider wiki, chapter 11](https://wiki.hiwonder.com/projects/ROSpider/en/jetson-nano-version/docs/11_Large_AI_Model_Course.html)
- Providers in the basic lessons: OpenAI for LLM (voice interaction demo calls `gpt-4o-mini`), OpenAI ASR (`whisper-1`, with `gpt-4o-transcribe` suggested as an alternative) and OpenAI TTS (`tts-1`, `tts-1-hd`, `gpt-4o-mini-tts`; the last recommended for real-time use); OpenRouter for the vision-language model (`vllm_api_key`); a Qwen-named detection demo (`qwen_vllm_detect_demo.py`) and the `dashscope` package are present; the ROS 2 section names StepFun for Chinese-language VLM use.
- Keys: `llm_api_key` (OpenAI) and `vllm_api_key` (OpenRouter) in `~/large_models/config.py` for the standalone lessons and in `ros2_ws/src/large_models/large_models/large_models/config.py` for the ROS 2 packages; other variables include `llm_model`, `api_key`, `base_url`, `ollama_host`, `PROMPT`; `ASR_LANGUAGE` selects Chinese versus other languages.
- Offline option: when the `ASR_MODE` environment variable is `offline`, the code uses model `qwen3:0.6b` at `ollama_host`; otherwise the online model.
- Voice hardware and wake word: WonderEcho Pro USB voice module or a 6-microphone circular array; wake word "HELLO HIWONDER"; flow is wake word, ASR, LLM, TTS.
- ROS 2 packages and nodes: `large_models` (config and `start.launch.py`), `large_models_examples` (feature nodes and launch files). Nodes: `agent_process` (topic `agent_process/result`; services `set_model`, `set_prompt`, `set_vllm_content`), `vocal_detect` (topic `vocal_detect/wakeup`; services `enable_wakeup`, `set_mode`), `tts_node` (topics `tts_node/tts_text`, `tts_node/play_finish`). Robot-side interfaces used: `/controller/cmd_vel`, `servo_controller`, `depth_cam/rgb/image_raw`, `navigation_controller/set_pose` and `navigation_controller/reach_goal`.
- Examples and launch files: `vllm_with_camera.launch.py` (scene description), `vllm_track.launch.py` (follow an object), `vllm_navigation.launch.py map:=map_01` ("smart home assistant"), `vllm_navigation_transport.launch.py map:=map_01` (transport), `automatic_pick.launch.py debug:=pick|place` (pick/place calibration).
- Output-to-action mapping:
  - Hexapod motion: prompt requires `{"action": [[direction, rotation, step], ...], "response": "..."}` with direction in [0, 3.14] and rotation in [-0.2, 0.2].
  - Line following and colour tracking: `{"action": ["line_following('color')"], ...}` / `{"action": ["color_track('color')"], ...}`.
  - Navigation: prompt lists a function library `move('Kitchen')`, `vision('What do you see')`, `play_audio()`; the node extracts the JSON and runs each action string on itself (`eval(f'self.{a}')`); `move` goes to a preset pose.
  - Tracking: model returns `object`, `xyxy` bounding box and `response`; the node drives the tracker and chassis from the box.
- Example spoken commands: "Go to the front desk to see if the main door is closed, and then come back to report"; "Put the red block into the blue box".
- The official repository `Hiwonder/ROSpider` (default branch `Jetson_Nano_ROS2`, last push 2026-06-15, 10 stars) has no licence detected by GitHub. — [Hiwonder/ROSpider](https://github.com/Hiwonder/ROSpider)
- Platform: ROSpider runs Ubuntu 22.04 with ROS 2 Humble. — [ROSpider user manual](https://wiki.hiwonder.com/projects/ROSpider/en/jetson-nano-version/docs/1_ROSpider_User_Manual.html)

### Inferences
- Provider replaceability is moderate: because the LLM client is configured by `llm_model` / `api_key` / `base_url` and an Ollama host, any OpenAI-compatible endpoint can likely be substituted without code changes; ASR and TTS are tied to OpenAI-style speech APIs and would need code changes for a different vendor. Using Claude with native tool use means replacing the `agent_process` client logic rather than changing a config value.
- The vendor mapping is unsafe as a baseline for a welding-seam robot: free-form numeric motion parameters and `eval` of model-produced strings give no schema, whitelist or validation boundary. It is useful as a reference for the audio pipeline (wake word, `vocal_detect`, `tts_node` topic contract) and for which robot interfaces the examples drive.
- The reusable seam is the node/topic contract: a replacement agent node could consume the ASR result and publish to `tts_node/tts_text` while calling this project's own navigation and arm-task actions instead of the vendor functions.
- The wiki mixes provider names across sections (Qwen/dashscope in demos, OpenRouter for VLM keys, StepFun for Chinese VLM), which suggests region-dependent defaults (international versus China) selected by language settings.
- No licence on the vendor repository means its code should be treated as reference only, not copied into a repository intended to set a clean baseline.

### Gaps
- The wiki retrieved is labelled "jetson-nano-version" and the repository branch is `Jetson_Nano_ROS2`; a separate Jetson Orin Nano edition of the large-model chapter was not located, so differences for the Orin Nano image are unverified.
- The exact default online LLM/VLM model names in the ROS 2 `config.py`, and the `large_models_msgs` interface definitions, were not visible in the pages retrieved; they should be read from the robot's installed packages (read-only).
- Roughly the last 19,000 characters of the wiki chapter (pick-and-place/transport details) were not read.
- Whether the `large_models` source is fully present in the public GitHub repository (versus only on the robot image) was not checked.
