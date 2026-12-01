# Optional course agent

The course agent turns text and conversation history into structured plans. The engine validates and compiles the plan before the browser loads it. It supports runs, gap/long jumps, vaults, slides, climbs, wall runs, balancing and left/right turns, within the existing procedural grammar.

Examples:

- “Create three 3-meter rooftop gaps followed by a slide.”
- “Keep the action order and reduce the second gap to 2 meters.”
- “Add a short recovery run after each obstacle.”

Create a separate environment with a suitable CUDA PyTorch wheel, then install `requirements-agent.txt`. Download Qwen3-VL-8B-Instruct separately and set `PARKOUR_AGENT_MODEL_PATH` and its GPU selection in `.env`.

```bash
python scripts/serve.py --agent
# In the main application environment, in another terminal:
python scripts/serve.py --whitebox-only
```

The agent worker listens on local port 17862. The main app connects through `PARKOUR_AGENT_URL`. Its input contains text, the current structured plan and optional player-action records; it does not currently receive screenshots. If generation or validation fails, the API reports the failure instead of substituting an unreported random plan.

The browser can store action outcomes, request a simpler obstacle or generate practice for a selected action. These are engine/controller interactions, not online training of the video model or the language model. The kinematic validation checks geometry, supported trajectories and continuity; it is not a guarantee that every player can complete a course.

Source: `backend/world_agent.py` is the player API; `agent_backend/server.py` is the model worker; `backend/course_plan.py` defines plans, compilation and validation. Plans and player records are local generated state under ignored `artifacts/agent/` directories. The release contains no paper agent-evaluation tasks or results.
