---
name: animal-deep-agy
description: >-
  在 Antigravity 内使用 Antigravity 自身额度制作“单点讲透”动物冷知识中英文短视频（0 消耗用户的 Gemini API Key 额度）。
  当用户在 media_project 工程内要求生成深度模式动物短视频（如“生成下一期”“做一条 rabbit 深度视频”“用 Antigravity 额度生成 xxx”）时使用本技能；
  严禁在 Antigravity 对话内直接跑消耗用户 gemini_api_key 的 `make_animal.bat --deep`（除非用户明确要求测试独立批处理版）。
---

# Antigravity 额度版 · 动物深度短视频流水线（0 消耗用户 Gemini API Key）

本技能将所有智能推理、视觉验收与 AI 特写生图全部交由 **Antigravity 自身能力（Antigravity 额度）** 完成，仅由本地脚本 `scripts/deep_agy.py` 执行免费的 Edge TTS、Pixabay/Pexels 搜索下载、本地 SFX/BGM 混音与 FFmpeg/MoviePy 渲染，**全流程 0 次调用用户的 `gemini_api_key`**。

Python 解释器固定使用：
`D:\work_file\media_project\MoneyPrinterTurbo\.venv\Scripts\python.exe`

---

## 执行流程（5 步闭环）

### 第 1 步：初始化目录与查重
运行：
```powershell
cd d:\work_file\media_project
.\MoneyPrinterTurbo\.venv\Scripts\python.exe scripts\deep_agy.py init <animal_en> --animal-zh "<animal_zh>"
```
同时可按需读取 `发布计划.csv`（确定下一期动物）与返回的 `past_angles`（严格避免重复已做角度）。

### 第 2 步：Antigravity 编写脚本、分镜与二次事实核查 -> 写入 `<out_dir>/script.json`
由 Antigravity 直接完成创作并自查以下铁律：
1. **固定 5 段结构**（共 8–10 句，英文 90–115 词，35–45 秒）：
   - `hook`（1 句，$\le 10$ 英文词，反常识冲击/打破刻板印象开场，禁止 `Did you know` 与 `"Dogs tend to..."` 等平铺直叙下定义；**必须**在前 5 个词内包含 `emphasis_en` 且中文前半句包含 `emphasis_zh`，保证 0.0–1.5 秒内必出黄字高亮）
   - `observation`（2–3 句，具体实验或肉眼可见观察）
   - `explanation`（2–3 句，原理解释）
   - `try_it`（2 句，观众在家可做的安全小测试，野生动物改为观察提示）
   - `question`（1 句，与小测试强相关的互动提问）
2. **严格防幻觉核查**：不编造不存在的大学、科学家、论文或数字；无确切来源一律用客观观察表述（`evidence.type = "observation"`）；核对中英文语义一致、中文口语自然无翻译腔、测试对动物安全。
3. **关键词强调**：挑 3–5 句设置 `emphasis_en`（1–3 词，**原样出现**在 `en` 中）与 `emphasis_zh`（2–5 字，**原样出现**在 `zh` 中），且第 1 句必须有高亮词。
4. **分镜与色彩铁律**：
   - **第一镜（0–3s）强制优先使用彩色真实动态视频**（动物主体占画面 $\ge 50\%$、动作明显或近景特写），严禁直接退回 AI 静图；
   - **过滤黑白、纯灰或重度低饱和滤镜素材**，保证全片自然彩色统一；
   - **AI 兜底静图 `still_prompt` 禁止“物体悬空/正在下落”的瞬间**（如半空中掉落的零食），必须构图为静态下也自然的摆放/栖息姿态，避免 Ken Burns 缩放穿帮。

保存为 `<out_dir>/script.json`：
```json
{
  "animal_en": "rabbit",
  "animal_zh": "兔子",
  "angle": "One-sentence core fact",
  "topic_key": "kebab-case-slug",
  "evidence": {"type": "observation", "citation": "", "confidence": 9},
  "fact_check": {"ok": true, "notes": "Antigravity self-verified ..."},
  "lines": [
    {
      "role": "hook",
      "en": "...",
      "zh": "...",
      "emphasis_en": "...",
      "emphasis_zh": "...",
      "visual": "...",
      "must_show": "...",
      "framing": "close-up",
      "queries": ["rabbit ...", "..."],
      "still_prompt": "Photorealistic vertical 9:16 photo ...",
      "animal_sound": "none"
    }
  ]
}
```

### 第 3 步：本地准备免费配音与候选素材拼图（0 API 消耗）
运行：
```powershell
.\MoneyPrinterTurbo\.venv\Scripts\python.exe scripts\deep_agy.py prepare "<out_dir>" --langs zh,en --max-candidates 5
```
脚本自动完成 Edge TTS 双语配音、Pixabay/Pexels 检索下载，并在 `<out_dir>/_work/sheets/` 为每个分镜生成一张带编号与三分线的候选拼图 `shot_01.jpg ... shot_NN.jpg`。

### 第 4 步：Antigravity 视觉验收 + Nano Banana 特写兜底 -> 写入 `picks.json` 与 `titles.json`
1. **逐镜视觉审查**：用 `read_file` 查看每张 `<out_dir>/_work/sheets/shot_XX.jpg`（可每批并行读 4 张）：
   - 按 0–10 分严格判断：**物种正确 + `must_show` 部位/动作清晰可见 + 9:16 竖屏裁切后动物不会跑出画面 + 无文字水印**。
   - **不要在不同分镜重复选同一条实拍素材**；实拍达标（$\ge 7$ 分）时记下 `candidate_index`、`focus_time`（优先用较佳帧的 `t=...s`）与 `subject_x`（结合拼图上的三分线估算 0.0–1.0）。
2. **特写静图兜底（走 Antigravity 额度）**：凡是没有 $\ge 7$ 分实拍的分镜，**并行调用内置 `image-generator` subagent**（Nano Banana）生成 9:16 写实特写图（要求自然光、真实摄影感、无文字水印、主体居中），并用 `read_file` 复检确认画面准确。
3. **写入 `<out_dir>/picks.json`**（数组长度与 `lines` 一致）：
   ```json
   [
     {"kind": "video", "candidate_index": 2, "score": 9, "focus_time": 4.2, "subject_x": 0.5, "reason": "..."},
     {"kind": "kenburns", "still_path": "C:/.../generated.png", "score": 10, "reason": "..."}
   ]
   ```
4. **后置生成 `<out_dir>/titles.json`**：严格基于最终定稿文案生成，避免标题党或与正文不符：
   ```json
   {
     "youtube_title": "<=70 chars",
     "youtube_description": "2-3 sentences + Try it line",
     "youtube_tags": ["shorts", "animalfacts", "..."],
     "douyin_title": "<=30字",
     "douyin_desc": "60-100字口语化",
     "kuaishou_desc": "【大标题】+悬念+要点 120-180字",
     "zh_tags": ["动物冷知识", "..."],
     "pinned_comment_en": "...",
     "pinned_comment_zh": "..."
   }
   ```

### 第 5 步：本地混音合成、复检 QA 拼图与交付
运行：
```powershell
.\MoneyPrinterTurbo\.venv\Scripts\python.exe scripts\deep_agy.py render "<out_dir>"
```
脚本完成高清实拍下载/Ken Burns 渲染、本地 SFX 踩点 + 缓存分段 BGM 混音（`-14 LUFS`）、安全区强调字幕合成、`*-titles.txt` / `storyboard.json` / `_topic_history.json` 写入，并自动生成最终成片抽帧总览 `<out_dir>/_work/qa_en.jpg` 与 `qa_zh.jpg`。

最后用 `read_file` 检查 `qa_en.jpg` 与 `qa_zh.jpg` 确认首帧清晰、字幕不越界、全镜无错位后交付用户。
