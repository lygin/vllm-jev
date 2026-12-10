# imajev 适配说明

本文简要说明 vllm-jev 如何适配 [mohit67890/imajev-4b](https://huggingface.co/mohit67890/imajev-4b)：模型结构、在 vLLM 上的实现、已做的验证，以及还需要在 GPU 上确认的事项。

## 1. 模型特点

imajev-4b 是面向“照片对照业务记录”的决策模型，HF 仓库只发布 adapter，底座需另行下载：

| 项 | 内容 |
|---|---|
| 底座 | `Qwen/Qwen3.5-4B @ 851bf6e8`（32 层：24 层 Gated DeltaNet + 8 层全注意力，带视觉塔），冻结 |
| Adapter | PEFT LoRA，rank 64 / α 128（scale 2），只作用于语言模型的 `q/k/v/o`、`gate/up/down` 和 DeltaNet 的 `in_proj_qkv`、`in_proj_z`、`out_proj`；视觉塔无 LoRA |
| 读出头 | `decision_readout.safetensors`：`[256, 2560]` FP32 线性层（255 个选项码 + `unknown`）；`decision_readout.json` 记录每个码对应的 token id |
| Prompt | Qwen 非思考模板，user 内容依次为：图片、固定说明行、`State:`（排序后的 JSON）、`Question:`、每个答案一行 `码: 文本`，`unknown` 恒在最后；在 `</think>\n\n` 之后的位置读出 |
| 注意力 | 因果（与底座一致），不需要改 vLLM |
| 推荐用法 | 4 种循环选项顺序取平均（`--rotations 4`）+ 温度校准（`calibration-rot4.json`，T = 1.305） |
| 输出 | Jev 格式，额外带 `unknown_probability`、`abstained`；另有 `multi`（多选，展开为每个标签一道 noul） |

与 WeMM-JEV / pplx-decider 的主要区别：

| 项 | WeMM-JEV / pplx | imajev |
|---|---|---|
| 发布形式 | 完整权重 + readout | LoRA + readout，需下载底座并合并 |
| 全注意力层 | 双向 | 因果，可用前缀缓存 |
| 答案 | 只在给定选项中分配概率 | 每题都多一个 `unknown` 选项 |
| 每题前向次数 | 1 次 | 默认 4 种选项顺序各 1 次（选项少于 4 个时按选项数） |
| 校准 | 单一温度 | 按题型 × 选项数分桶的温度文件，可选“仅照片”温度和 unknown 偏置 |
| 图片 | 最多 8 张 | 最多 2 张（参考图 + 目标图），也可内嵌在 state 中 |

## 2. 实现方案

整体沿用 d3 的方案：**导出 checkpoint → vLLM pooling 返回最后位置的隐状态 → 服务层完成读出**。

| 文件 | 职责 |
|---|---|
| [vllm_jev/imajev.py](../vllm_jev/imajev.py) | 复刻官方 `vision_decision`（`jev_api` / `scoring` / `calibration` / `images`）：请求校验与 `multi` 展开、standard 布局 prompt、答案码、循环旋转与对数概率平均、校准、答案格式；`ImajevService` 负责组装 vLLM 请求 |
| [vllm_jev/imajev_export.py](../vllm_jev/imajev_export.py) | 按 `SHA256SUMS` 校验 release，逐 shard 把 LoRA 合并进底座（FP32 计算增量，只舍入一次到 bf16），硬链接未改动的 shard 和 readout，复制校准与 tokenizer/processor 文件，校验答案码绑定，生成 `imajev_manifest.json` |
| [vllm_jev/model.py](../vllm_jev/model.py) | `VllmImajevQwen35ForEmbedding`：标准 Qwen3.5 权重名，与 d3 一样基于当前平台的 Qwen3.5 实现（昆仑上用 `vllm_xpu` 的层） |
| `native_models.py` / `cli.py` / `endpoint.py` / `checkpoint.py` | Hub 和本地目录的自动识别（adapter + `decision_readout.*` 四个文件）、serve 默认参数、`/v1/systemone` 路由、checkpoint 校验 |

几项设计取舍：

- **合并 LoRA**：vLLM 的 pooling runner 不便挂 LoRA，且 DeltaNet 投影的 LoRA 支持不确定。合并方式与官方 `--merge-lora` 一致（Image JevBench 榜单即用此模式测得）；官方默认不合并，两者在 bf16 下可能让接近平局的答案翻转。
- **旋转按序列展开**：每道题的每种选项顺序是一条独立序列，并发提交；同一请求共用一个随机 `cache_salt`，依赖 vLLM 前缀缓存复用图片和 state 部分。是否真正命中需在 GPU 上确认（混合模型的前缀缓存按 block 对齐，block 约 500+ token）。
- **readout 在 API 进程里用 FP32 计算**，与官方 `nn.Linear(float32)` 一致；同一序列内 tie-break 规则也与官方一致（单次取最小 token id，多次旋转取靠前的答案）。
- **不执行官方代码**：只下载 adapter、readout、校准文件；MLX 副本和模型卡图片不下载。
- **不支持 think-if-unsure**：请求里 `thinking.mode` 不为 `off` 时返回 422。只实现 standard 布局（release 记录为 `compact` 时导出会拒绝）。
- **图片不做预缩放**：与官方服务一致，交给 processor 按默认范围（65,536 ~ 16,777,216 像素）处理，大图 token 很多，超过上限直接 422。

## 3. 使用方式

```bash
vllm-jev serve mohit67890/imajev-4b

# 单次前向（约 1/4 计算量），对应官方 --rotations 1
VLLM_JEV_IMAJEV_ROTATIONS=1 vllm-jev serve mohit67890/imajev-4b

# 校准：default（默认）/ modality（加“仅照片”温度）/ none / 自己拟合的 JSON 路径
VLLM_JEV_IMAJEV_CALIBRATION=modality vllm-jev serve mohit67890/imajev-4b

# 本地已有 release（仍会按 adapter_config.json 下载/复用固定版本的底座）
vllm-jev serve /path/to/imajev-4b --workspace /同一文件系统/.vllm-jev

# 本地已有合并 LoRA 后保存的完整模型
vllm-jev serve /path/to/merged-imajev
```

合并后的目录需要包含标准 Hugging Face Qwen3.5 视觉语言模型的配置、权重、tokenizer 和图片预处理配置，以及同一 imajev release 的 `decision_readout.json` 和 `decision_readout.safetensors`。权重可以是单个 `model.safetensors`，也可以是带索引的分片。保留 `calibration*.json` 可使用发布版校准。首次启动会在 workspace 生成对应的服务 checkpoint，直接复用本地权重，无需下载或再次合并。

请求示例见 [guide.md 的 imajev 一节](guide.md#imajev)。官方 multipart 上传图片的方式不支持，请用 data URL。

## 4. 验证情况

只在 CPU 上做了以下检查，**没有在 GPU 上加载或推理过**：

| 验证项 | 结果 |
|---|---|
| release 文件 | adapter、readout、4 个校准文件与 `SHA256SUMS` 一致，已固定到代码中（revision `27d4e54f`） |
| 答案码绑定 | 用真实 Qwen3.5-4B tokenizer 计算的 256 个码及 token id 与 `decision_readout.json` 完全一致 |
| 模板边界 | 真实模板 0/1/2 张图时均以 `<think>\n\n</think>\n\n` 结尾，与官方检查一致 |
| Prompt 与答案（`reference` 测试） | 3 组请求 × 旋转 1/4：每条 prompt 与官方 `compile_question` 逐字节一致；随机 logits 经旋转、校准后与官方 `to_response` 的结果一致（误差 < 1e-9） |
| 单元测试 | 新增 54 个（另有 6 个 `reference`），全套 360 个通过 |

`reference` 测试的运行方式（只导入官方纯 Python 模块）：

```bash
git clone https://github.com/mohit67890/imajev /path/to/imajev
IMAJEV_SOURCE=/path/to/imajev/src pytest tests/test_imajev.py -m reference
```

## 5. 待 GPU 确认与限制

1. **加载与推理**：确认导出后的 checkpoint 能被 `VllmImajevQwen35ForEmbedding` 完整加载（含 MTP 权重被跳过），图片占位展开与服务层预期一致。
2. **与官方对比**：用官方 `scripts/playground/server.py --backend torch --merge-lora --rotations 4 --calibration calibration-rot4.json` 作为参考，比较概率差和答案翻转率；不合并 LoRA 的官方默认模式差异会更大一些。
3. **前缀缓存**：观察 `metadata.cached_tokens`，确认同一请求的多个旋转/问题是否复用了前缀；若命中率低，可考虑先发一条再并发其余，或调小旋转数。
4. **2B / 9B**：同一格式（255 码 readout、rank 16）理论上可通过自动识别走同一路径，但未固定版本、未测试。
5. **本地 release 的哈希校验**：与 WeMM-JEV 一样，本地目录只检查结构，不与固定版本比对。
