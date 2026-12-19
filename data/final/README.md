# MIMIC-IV 3B Final Pipeline Archive (`s2-v2.2.2`)

本目录完整归档了 MIMIC-IV（Llama-3.2-3B-Instruct）端到端训练与评测流程（`pipeline_3b_v222`）的**全部核心代码、设计文档、配置文件、训练日志与全量评测报告**（不含 `.safetensors` 模型权重与逐样本生成的 `generations_*.jsonl`，原始权重仍保留在 `../runs/mimic-IV/pipeline_3b_v222/`）。

---

## 1. 目录结构

```text
final/
├── README.md                                  # 本说明文档
├── code/                                      # 独立可运行的最小完整代码快照
│   ├── scripts/
│   │   ├── vllm_lora_server.py                # 持久化 vLLM LoRA 推理服务（供 rollout / 评测复用）
│   │   ├── mimic4/
│   │   │   ├── run_mimic4_3b_pipeline.sh      # 端到端一键编排脚本（Stage 1 -> 2A -> 2B -> Eval）
│   │   │   ├── run_s1_mimic4_canon_set_opsd.py# Stage 1：Phase 1 Warmup (400步) + Phase 2 Canon-Set-OPSD
│   │   │   └── run_s2_mimic4_balanced_slot_rapo.py # Stage 2A (v2.2.0) 与 Stage 2B Polish (v2.2.2)
│   │   └── stage1/
│   │       └── eval_stage1_test.py            # 全量 val-7797 / test-7797 评测脚本（Raw/Trie/MBR@8/MBR@16）
│   └── src/                                   # 完整传递依赖模块
│       ├── __init__.py
│       ├── data/
│       │   ├── __init__.py
│       │   └── prompt_builder.py              # Student/Teacher Prompt 构建与模板渲染
│       ├── eval/
│       │   ├── __init__.py
│       │   ├── async_test_eval.py             # 异步评测调度
│       │   ├── metrics.py                     # Jaccard / F1 / DDI / Parse / OOV 等指标计算
│       │   └── ris.py                         # RIS 评测指标
│       ├── format/
│       │   ├── __init__.py
│       │   ├── drug_trie.py                   # 药名 Trie 约束与词表前缀索引
│       │   ├── parser.py                      # `<think>` / `<answer>` 解析与药表规范化
│       │   └── vllm_trie_logits.py            # Trie 约束解码与 MBR 轨迹选择
│       ├── opsd/
│       │   ├── __init__.py
│       │   ├── loss.py                        # Sequence OPSD Reverse-KL 损失
│       │   └── set_projection.py              # 最近置换投影 (`sigma_star`) 与字典序投影
│       └── stage2/
│           ├── __init__.py
│           ├── rapo_reward.py                 # 基础 RAPO 奖励与药物风险缓存
│           ├── rapo_reward_4.py               # MIMIC-IV 专用 RAPO 奖励（含 DDI hinge/soft）
│           ├── safety_calibrator.py           # 安全校准工具
│           └── slot_credit_rapo.py            # Balanced Slot-Credit 信用分配（FP/TP 细粒度归因）
├── docs/                                      # 算法设计文档
│   ├── pure_ar_set_opsd_rapo_design.md
│   └── s2-v2.2.2_balanced_slot_rapo.md
└── logs/                                      # 完整训练/评测日志、配置与指标报告
    ├── pipeline.log                           # 总流水线时间线日志
    ├── stage1_s1_v132_canon_set_opsd/         # Warmup + Stage 1 全部日志与审计报告
    ├── stage2a_s2_v220_slot_credit_rapo/      # Stage 2A 全部日志、配置与审计报告
    ├── stage2b_s2_v222_balanced_slot_rapo/    # Stage 2B 全部日志、配置与审计报告
    └── final_evals/                           # val-7797 & test-7797 全量评测日志与 ceiling_report
```

---

## 2. 端到端训练流水线总览（2026-12-06 ~ 2026-12-09）

硬件配置：GPU 0（vLLM LoRA 推理服务）+ GPU 1（PyTorch 训练器），基座模型 `models/Llama-3.2-3B-Instruct`，LoRA `r=64, alpha=128`。

| 阶段 | 版本标签 | 起止时间 | 步数 / 收敛 | 最优 Checkpoint（位于 `runs/mimic-IV/pipeline_3b_v222/`） | `val-1000` 关键指标 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Stage 1 - Phase 1 (Warmup)** | `s1-v1.3.2-mimic4` | 12-06 14:51（45m） | 400 steps（31,153 anchors） | `stage1_s1_v132_canon_set_opsd/warmup_200_ckpt` | Trie-J `21.17%`, F1 `31.72%`, DDI `14.08%` |
| **Stage 1 - Phase 2 (Canon-Set-OPSD)** | `s1-v1.3.2-mimic4` | 12-06 14:51 → 12-07 03:48 | 1600 / 4000（早停） | `stage1_s1_v132_canon_set_opsd/best_ckpt`（step 1600） | Trie-J `34.72%`, F1 `49.37%`, DDI `16.21%` |
| **Stage 2A (Slot-Credit Set-RAPO)** | `s2-v2.2.0-mimic4` | 12-07 03:48 → 12-08 05:53 | 1700 / 2000（早停） | `stage2a_s2_v220_slot_credit_rapo/best_overall_ckpt`（step 1200） | Trie-J `36.00%`, F1 `51.03%`, DDI `9.88%`（val audit） |
| **Stage 2B (Balanced Slot-RAPO Polish)** | `s2-v2.2.2-mimic4` | 12-08 05:53 → 12-09 00:02 | 1200 / 2500（早停） | `stage2b_s2_v222_balanced_slot_rapo/best_ckpt`（step 800） | Trie-J `35.92%`, F1 `50.84%`, DDI `8.38%` |
| **Full Eval (`val-7797` & `test-7797`)** | `s2-v2.2.2` / `s1-v1.3.2` | 12-09 00:02 → 12-09 05:57 | 3 份 7797 全量评测 | — | 见下表 |

### Stage 2A vs Stage 2B 核心超参差异
- **初始化与 KL 参考策略**：2A 以 Stage 1 `best_ckpt` 为起点和 KL 锚点；2B 切换为 Stage 2A `best_overall_ckpt` 重新锚定做精调。
- **步幅与稳定性**：`lr` 从 `5e-6 → 1e-6` 收紧到 `3e-6 → 8e-7`；`clip-eps` 从 `0.20` 收紧到 `0.15`。
- **思考链锁**：`beta-kl` `0.06 → 0.05`，但 `kl-w-think` 从 `1.20` 加强到 `1.50`。
- **DDI 惩罚塑形**：`ddi-target` `0.085 → 0.082`，`lambda-ddi-hinge` `2.50 → 2.80`，`lambda-ddi-soft` `0.05 → 0.0`（取消全局软惩罚，仅在超标时重罚）。
- **Slot 信用与 SIL**：`fp-ddi-mult` `2.80 → 3.00`，`tp-ddi-scale` `1.60 → 1.70`，`sil-ddi-cap` `0.095 → 0.092`，`sil-min-jaccard` `0.25 → 0.27`。

---

## 3. 全量 7797 评测结果

### Stage 2B Best（`step 800`）在 `val-7797` 与 `test-7797`

| Split | 解码方式 | Jaccard | F1 | Precision | Recall | DDI | Meds (Pred / Gold) | Parse |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **val-7797** | Raw-Greedy | 35.63% | 50.33% | 52.82% | 52.88% | 8.15% | 12.40 / 13.07 | 98.35% |
| | Trie-Greedy | 35.63% | 50.35% | 52.32% | 53.26% | 8.24% | 12.70 / 13.07 | 99.94% |
| | MBR@8 | 36.21% | 50.93% | 53.69% | 52.98% | 8.08% | 12.37 / 13.07 | — |
| | **MBR@16** | **36.34%** | **51.08%** | 53.98% | 52.98% | **8.09%** | 12.30 / 13.07 | — |
| **test-7797** | Raw-Greedy | 35.27% | 49.93% | 52.31% | 52.79% | 8.22% | 12.26 / 12.75 | 98.45% |
| | Trie-Greedy | 35.24% | 49.94% | 51.84% | 53.14% | 8.28% | 12.53 / 12.75 | 99.94% |
| | MBR@8 | 35.76% | 50.46% | 53.07% | 52.89% | 8.19% | 12.19 / 12.75 | — |
| | **MBR@16** | **35.92%** | **50.64%** | 53.44% | 52.92% | **8.16%** | 12.12 / 12.75 | — |

### `test-7797` 阶段对比（Stage 1 vs Stage 2B）

| 模型 | 解码方式 | Jaccard | F1 | DDI | Meds | Oracle Pass@16 (Safe) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Stage 1 (`s1-v1.3.2`) | Trie-Greedy | 35.37% | 49.94% | 16.07% | 14.92 | — |
| **Stage 2B (`s2-v2.2.2`)** | Trie-Greedy | 35.24% | 49.94% | **8.28%** (-7.79pt) | **12.53** | — |
| Stage 1 (`s1-v1.3.2`) | MBR@16 | 36.18% | 50.82% | 16.16% | 14.30 | 41.93% (37.12%) |
| **Stage 2B (`s2-v2.2.2`)** | MBR@16 | **35.92%** | **50.64%** | **8.16%** (-8.00pt) | **12.12** | **43.31% (40.74%)** |

---

## 4. 复现方式

在项目根目录 `/home/qluai/RORES-MR2_wc` 下（数据位于 `data/mimic4/`，基座模型位于 `models/Llama-3.2-3B-Instruct/`）：

```bash
# 运行完整端到端流程（Stage 1 -> Stage 2A -> Stage 2B -> val/test-7797 全量评测）
bash final/code/scripts/mimic4/run_mimic4_3b_pipeline.sh all

# 也可分阶段运行
bash final/code/scripts/mimic4/run_mimic4_3b_pipeline.sh stage1
bash final/code/scripts/mimic4/run_mimic4_3b_pipeline.sh stage2a
bash final/code/scripts/mimic4/run_mimic4_3b_pipeline.sh stage2b
bash final/code/scripts/mimic4/run_mimic4_3b_pipeline.sh eval_all
```

> 注：如果只基于 `final/code` 单独调用其中的 Python 脚本，请设置 `PYTHONPATH=/home/qluai/RORES-MR2_wc/final/code`，并通过 `--project-root /home/qluai/RORES-MR2_wc` 指向数据与基座模型目录。
