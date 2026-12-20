# Workspace Rules — media_project

- **在 Antigravity 对话中制作动物深度短视频时，默认必须使用 Antigravity 额度版流程**（读取并遵循 `.agents/skills/animal-deep-agy/SKILL.md`，通过 `scripts/deep_agy.py` 执行本地免费步骤），做到 **0 次调用用户自己的 `gemini_api_key`**。
- 只有在用户**明确要求**测试/运行独立批处理版（`make_animal.bat` / `make_animal_video.py --deep`）时，才调用消耗用户 Gemini API Key 的独立脚本。
