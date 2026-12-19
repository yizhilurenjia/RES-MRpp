# 纯单头自回归 RES-MR 期刊扩展方案：`Canon-Set-OPSD` + `Set-RAPO` + `Trajectory-MBR`

> **文档定位**：面向 **RES-MR 期刊扩展版（30%+ 实质技术创新）** 的完整方法设计与工程落地蓝图。  
> **核心铁律**：**100% 单模型（`Llama-3.2-3B-Instruct`）、单一原生 LM Head 纯自回归生成 `<think>...</think>\n\n<answer> ...</answer>`**。  
> **严格禁用项**：零额外多标签分类头、零手工 TF-IDF/核回归支持库、零测试期 DDI 查表换药/稀释后处理、零 `<think>` 模板覆写、零 RAG 与旧版 `input/output` 泄露；Stage 1 零 DDI 介入，仅在 Stage 2（`Set-RAPO`）进行策略级安全对齐。

---

## 1. 总体定位与对原版 RES-MR 的 30% 期刊扩展贡献

原会议版 **RES-MR** 采用 `KG/RAG 检索 + 15 步嵌套 XML 离线 SFT（Stage 1） → 风险感知策略优化 RAPO（Stage 2）`。本扩展方案保留其两阶段临床效用-安全解耦主干与 `RAPO` 个性化风险框架，针对多标签处方自回归生成的三大结构性瓶颈提出三项干净、可验证的核心创新：

| 模块 | 原版 RES-MR 痛点 | 本方案升级机制 | 预期收益与学术贡献 |
| :--- | :--- | :--- | :--- |
| **输入规整层**<br>*(EHR Canonicalization)* | 长文本截断丢药；MIMIC-III 跨年代（CareVue → MetaVision）美式商品名与 INN 词表断层；忽视多访视续方持久度 | 纯静态、无监督地从原始 6 字段提取纵向变化（`New / Persistent / Resolved`）与跨院频次，并用静态药典旁注 INN 通用名（如 `Lasix [Furosemide]`） | 零标签泄露、零额外参数，帮 3B 小模型直接对齐跨年代临床术语与慢性病续方先验 |
| **Stage 1：`<br>`**`Canon-Set-OPSD` | 依赖外部 KG/RAG 与昂贵离线 SFT；而直接做 Vanilla OPSD 会因序列失步引发 **`62.4%` 真阳性梯度反转**与 **`</answer>` 早停/死循环** | **全 3B 自教师药理锚点 + 读写非对称 Set-OPSD**：反向 KL 用最近邻排列投影 $\sigma^*$ + 593 药 BPE 前缀树前沿校准（防反转、除 OOV/复读）；前向蒸馏强锁唯一规范字母序 $\sigma_0(Y^*)$ 与停止词元权重校准（$w_{\text{stop}}=0.42$） | 消除排列概率碎片化与贪心早停悬崖，同时保持 `<think>` 高密度药理推理不退化 |
| **Stage 2：`<br>`**`Set-RAPO` | 原版 `RAPO` 对 `R_acc` 与 `C_ddi` 分别做组内 Z-score 导致安全组内卷删药（平均仅开 `5.0` 味药）；长序列样本梯度被长度偏置稀释 | 复用 `cond_vec`、个性化风险边界 $B_p$ 与动态门控 $\rho(\bar{J}_G, \tau_t)$，升级为**单标量合成优势 + 群体安全裕度铰链 + Dr. GRPO 无长度偏置跨度权重** | 保留个性化安全边界卖点，根治缩药套利，使策略真正学会“留核心药、剔冲突药” |
| **Inference：`<br>`**`Trie-MBR` | 单次贪心在低置信边界存在解码方差；OOV/重复药偶发残留 | **593 药 BPE 前缀树闭集约束** + **单头多轨迹最小贝叶斯风险自洽选择（`Trajectory-MBR`）** | 全程单头原生生成、`Format=100%, OOV=0%, Dup=0%`，推理-答案 100% 自洽，零 DDI 查表 |

---

## 2. 为什么之前纯自回归卡在 `23.58%`？（差距根因拆解）

结合前期全套实证（[opsd_empirical_playbook.md](file:///Users/litm/project/hsjbes/tmp/opsd_empirical_playbook.md)）与 `s2-v2.0.0` Step A 诊断，早期纯自回归 `s1-v0.4.0`（`23.58%`，`Best@8 = 27.48%`）与外挂核方法 `s1-v0.8.0`（`30.98%`）之间 **`+7.40%` Jaccard 差距**并非因为“自回归不行”，而是由 4 个可内部修复的原因造成：

1. **跨年代术语断层与长文截断（约 `~2.5%–3.5%`）**：
   - `train`（`subject_id <= 32805`，CareVue）与 `val`（`subject_id >= 69745`，MetaVision）的病历常写 `Aspirin / Albuterol / Tylenol / Lasix / D5W / Docusate Sodium`，而 593 药金标词表严格使用 INN 标准名（`Acetylsalicylic acid / Salbutamol / Acetaminophen / Furosemide / D-glucose / Docusate`）。
   - `>=2` 次既往住院持续出现的药物续方率达 **`45.5%`**（单次仅 `20.5%`），但原始拼接把入院带药、过敏史与长篇 `history_text` 混在一起，容易被 3072-token 窗口截断或稀释注意力。
2. **热身样本过少与 `<think>` 空心化（约 `~1.5%–2.0%`）**：
   - `s1-v0.4.0` 仅用 `309` 条样本热身、`alpha = 0.15` 过轻，导致学生 `<think>` 退化为泛泛的器官套话，无法稳定在推理段显式锚定具体适应症用药；而原版 `Llama-3.2-3B-Instruct` 特权自教师在 `s1-v0.1` 探针中实测格式合格率 **`98.0%`**、`<think>` 金标药提及率达 **`65.23%`**（远优于指令遵循仅 `10.0%` 的 `Aloe-Beta-8B`）。
3. **两段式排列碎片化与早停悬崖（约 `~1.5%–2.0%`）**：
   - `s1-v0.4.0` 前向项持续监督 `Y_hit ⊕ Y_miss`，使模型末尾 `alphabetical_order_rate` 跌至 `0.0%`，同一集合的概率质量被摊薄到多个排列分支；
   - 在每个 `;` 边界，多味边际概率 `~0.35` 的真阳性药各自占据不同词元分支，而全部停止概率集中在单一词元 `"</"`，导致贪心解码在 `Step 300` 平均仅开 `7.52` 味药即过早停止（金标均值 `13.02` 味）。
4. **单次贪心采样方差与原版 RL 缺陷（约 `~1.0%–2.0%`）**：
   - `s2-v2.0.0` 验证了单卡 `G=8` 采样上限明显高于贪心起点（`+4.5%`），但直接用传统 Z-score 或旧底座无法把采样优势转化为稳定的 `Jaccard >= 0.30` 与 `DDI <= 0.10`。

---

## 3. 详细技术方案设计

### 模块一：零泄露病历纵向分层与静态药典规整（Zero-Leakage EHR Canonicalization）

在 [prompt_builder.py](file:///Users/litm/project/hsjbes/src/data/prompt_builder.py) 中，严格仅读取原始 6 个病历字段（`curr_demographics`、`curr_diagnosis`、`curr_procedures`、`curr_note`、`history_text`、`history_drugs`），在送入 3B 模型前执行确定性文本规整：

1. **纵向就诊频次与状态分层**：
   - 解析 `history_text` 中的 `- Visit Date: ... | Diagnoses: [...] | Procedures: [...] | Drugs: [...]` 块：
     - 统计历史药物出现次数，分为 **`Recurrent Prior Medications (>=2 visits)`** 与 **`Single-Visit Prior Medications`**，同时单列 **`Most Recent Prior Visit`**；
     - 对比 `curr_diagnosis` / `curr_procedures` 与既往列表，标注 **`New Acute Diagnoses`** 与 **`Persistent Diagnoses`**。
2. **纯静态药典 INN 旁注与置顶安全栏**：
   - 从 `curr_note` 提取 `Allergies` 与 `Medications on Admission` 置顶展示（防长笔记截断）；
   - 复用仓库已有的静态临床同义词典 `US_TO_INN_SYNONYMS`（[e2e_query_set_model.py](file:///Users/litm/project/hsjbes/src/opsd/e2e_query_set_model.py)）、`EXTRA_INN_SYNONYMS` 及去盐词表 `SALT_MODIFIER_WORDS`（[rkhs_set_opsd.py](file:///Users/litm/project/hsjbes/src/opsd/rkhs_set_opsd.py)），对入院带药中的商品名/缩写/盐型做纯字符串旁注（如 `Lasix [Furosemide]`, `Docusate Sodium [Docusate]`）。
   - **合规性说明**：全部规则仅依赖静态公开药名词表，不读取任何 `train/val/test` 统计先验、标签共现或 DDI 矩阵。

---

### 模块二：Stage 1 — 规范锚定集合自蒸馏（`Canon-Set-OPSD`，零 DDI）

全程使用 **单一 `Llama-3.2-3B-Instruct` 基座 + `LoRA(r=64, alpha=128)`**，自教师即为关闭适配器（`disable_adapter()`）的原版 `3B-Instruct`：

#### 2.1 Step 1：全训练集 3B 特权自教师推理锚点库 + 轻量热身
- 用原版 `3B-Instruct`（通过 `vLLM` 在 ~2 分钟内完成）对全部 `3,158` 条 `train` 病历在特权提示 $(x, \sigma_0(Y^*))$ 下生成三段式药理推理 $(z_T, \sigma_0(Y^*))$，严格校验格式闭合、零特权词泄露（`check_privileged_leakage`）及 `<answer>` 与金标完全一致（不通过则以 `temperature=0.5` 重采，确保高覆盖干净轨迹库）。
- 先在干净自教师子集（或轻量 1~2 epoch）上做格式热身，把 OOV 从零样本 `27.7%` 压至 `< 1%`、格式解析率拉至 `> 96%`。

#### 2.2 Step 2：读写非对称三重自蒸馏目标（`600–800` 步，`batch_size=16`）
每步从当前学生策略 $\pi_\theta(\cdot \mid x)$ 在线采样 $\hat{y} = (\hat{z}, \hat{a})$，联合优化三项：

$$\mathcal{L}_{\text{Canon-Set-OPSD}} = \alpha\,\mathcal{L}_{\text{OnPolicy-SetKL}} + \beta\,\mathcal{L}_{\text{Canon-Comp}} + \gamma\,\mathcal{L}_{\text{Think-Anchor}}$$

1. **项 A — 在线轨迹集合对齐反向 KL（$\alpha = 0.25$，“读/纠错通道”）**：
   - 对学生在线生成的药序 $\hat{a}$ 构造最近邻排列投影 $\sigma^*(\hat{a}, Y^*) = Y_{\text{hit}}(\hat{a}) \oplus \operatorname{sort}_{\text{lex}}(Y^* \setminus Y_{\text{hit}}(\hat{a}))$；
   - 将 $(x, \sigma^*)$ 送入关闭 LoRA 的 3B 自教师，结合 **三态 593 药 BPE 前缀树**（`trie_spaced` / `trie_gt` / `trie_plain`）与 **污染后缀掩码**计算分块反向 KL，且强制设置 **`penalize_premature_stop = False`**（杜绝 `Zolpidem` 尾部复读死循环），保留已命中真阳性 `0%` 梯度反转并精准惩罚假阳性、重复与 OOV 分叉。
2. **项 B — 在线推理条件下的规范字母序补全（$\beta = 0.45$，“写/聚拢通道”）**：
   - 直接沿用学生自身在线生成的推理文本 $\hat{z}$，但在 `<answer>` 目标端**强制统一为唯一规范字母序 $\sigma_0(Y^*) = \operatorname{sort}_{\text{lex}}(Y^*)$**（消除 `Y_hit ⊕ Y_miss` 造成的排列碎片化，锁住 `alphabetical_order_rate ~ 99%`）；
   - **停止决策词元阈值校准**：仅对 `</answer>` 起始词元 `"</"` 施加校准权重 $w_{\text{stop}} = 0.42$（药物词元、分号 `;`、以及闭合后缀 `answer><|eot_id|>` 权重保持 `1.0`），在交叉熵稳态下将贪心停笔阈值由 `0.50` 平移至 Jaccard 理论最优边际概率 `~0.30`。
3. **项 C — 特权自教师推理锚定蒸馏（$\gamma = 0.30$，“防空心化与全集覆盖通道”）**：
   - 在同批病历上混入 3B 自教师无泄露完整轨迹 $(z_T, \sigma_0(Y^*))$（`<think>` 赋温和权重 `0.35`，`<answer>` 同带 $w_{\text{stop}} = 0.42$），防止 `<think>` 在强化或在线更新后空心化，并充分学习全部 `3,158` 例病历的临床→药理推理映射。

> **Stage 1 交接检查点选择准则**：不仅评估单次贪心 `val-790 Jaccard`，还同步校验 **`val-100 Best@8 >= 0.32`** 且平均预测药数在 `12–16` 味、格式合格率 `>= 98%`，确保 Stage 2 有充足的探索支撑。

---

### 模块三：Stage 2 — 集合风险感知策略优化（`Set-RAPO`）

以 Stage 1 最优检查点初始化 `default` LoRA，同时挂载冻结副本 `s1_ref` 作为 KL 锚点，**通过权重更新直接学会平衡疗效与安全性**（推理时零 DDI 查表）。分两个递进子阶段验证：

1. **阶段 2A（`RAPO-Core` 消融锚点）**：仅启用 `Jaccard + F1 + 群体铰链 DDI`，验证纯单头 RL 在强 Stage 1 起点上的净涨点与降 DDI 能力。
2. **阶段 2B（正式 `Set-RAPO` 完整版）**：启用原论文 RAPO 的患者特异性原型向量 `cond_vec`（256 维取后 128 维 $v_{\text{neg}}$）、个性化风险边界 $B_p$（`risk_boundary`）、离线风险嵌入 `drug_risk_cache.pt` 与步进退火精度阈值 $\tau_t$。

#### 3.1 统一单标量动态门控奖励（根治双 Z-score 内卷与缩药套利）
对每个训练患者采样 $G = 8$ 条完整轨迹 $\{\hat{y}_g\}_{g=1}^8$，设组内合法轨迹均值准确度为 $\bar{J}_G$，计算 RAPO 动态安全权重：
$$\rho_G = \operatorname{clip}\!\Big(\sigma\big(\gamma_\rho(\bar{J}_G - \tau_t)\big),\ \rho_{\min},\ \rho_{\max}\Big), \quad \tau_t = \tau_0 + (\tau_1 - \tau_0)\min(1, t / T_{\text{warm}})$$

对合法轨迹 $\hat{y}_g$，计算未标准化效用与安全代价，**先合成单标量总奖励，再做单次组内优势归一化**：
$$R_{\text{eff}}(\hat{y}_g) = 0.75\,\operatorname{Jaccard}(\hat{Y}_g, Y^*) + 0.25\,\operatorname{F1}(\hat{Y}_g, Y^*)$$
$$C_{\text{safe}}(\hat{y}_g) = \lambda_{\text{hinge}}\max\!\big(0,\ \operatorname{DDI}(\hat{Y}_g) - \tau_{\text{ddi}}\big) + \lambda_{\text{soft}}\,\operatorname{DDI}(\hat{Y}_g) + \lambda_{\text{risk}}\max_{d \in \hat{Y}_g}\operatorname{ReLU}\!\big(\cos(e_d, v_{\text{neg}}) - B_p\big)$$
$$R(\hat{y}_g) = 2\big[(1 - \rho_G)R_{\text{eff}}(\hat{y}_g) - \rho_G C_{\text{safe}}(\hat{y}_g)\big] - \lambda_{\text{oov}}\,r_{\text{oov}} - \lambda_{\text{dup}}\,r_{\text{dup}} - P_{\text{under}}(\hat{Y}_g, Y^*)$$

- **防缩药套利保护 $P_{\text{under}}$**：当 $|\hat{Y}_g| < \max(3, 0.35|Y^*|)$ 时扣减短处方罚分，杜绝模型通过“少开药降 DDI”套利。
- **群体裕度铰链 $\tau_{\text{ddi}} = 0.088$**：DDI 低于 `8.8%` 的处方不再因微弱 DDI 差异承受组内 Z-score 误罚，梯度聚焦于提升 `Jaccard`。

#### 3.2 稳定策略梯度更新（`ppo_epochs = 1` + 跨度解耦 Dr. GRPO）
$$\mathcal{L}_{\text{Set-RAPO}} = -\frac{1}{G}\sum_{g=1}^{G} \hat{A}_g \sum_{t=1}^{|\hat{y}_g|} w_{\text{span}}(t)\,\log \pi_\theta(\hat{y}_{g,t} \mid x, \hat{y}_{g,<t}) + \beta_{\text{KL}}\,\widehat{D}_{\text{KL}}\big(\pi_\theta \,\|\, \pi_{\text{S1}}\big)$$
- 采用 `ppo_epochs = 1` 严格 on-policy 更新（`lr = 5e-6`, `beta_kl = 0.04`）防止策略崩溃与格式掉点；
- **跨度权重 $w_{\text{span}}(t)$**：`<think>` 段设为固定极轻总权重（`0.05 / 200`）以防推理语言漂移，`<answer>` 段设为常数归一化（`1.0 / 64`），消除对短药单的 $1/L$ 梯度放大偏置。

---

### 模块四：纯单头自回归闭集推理与多轨迹自洽选择（Inference）

测试期**严禁读取 `ddi_A_final.pkl`**、**严禁任何后处理改写或模板回写 `<think>`**，支持两档原生单头自回归解码：

1. **Tier-1：单次前缀树约束贪心推理（`Greedy + 593-Trie`，`K = 1`）**
   - `<think>...</think>` 自由贪心生成；一旦输出 `<answer> `，立即在原生 `lm_head` logits 上施加三态 **593 药 BPE 前缀树掩码**（禁用词表外 token 与已输出药物分支），从结构上保证 `Format = 100%, OOV = 0.00%, Dup = 0.00%`。
2. **Tier-2：多轨迹最小贝叶斯风险自洽选择（`Trajectory-MBR`，`K = 8`）**
   - 同一个单头模型对当前病人并行采样 $K = 8$ 条完整原生轨迹 $\{(\hat{z}^{(k)}, \hat{Y}^{(k)})\}_{k=1}^8$（启用 593-Trie 掩码）；
   - 按集合自洽期望 Jaccard 选出共识中心轨迹：
     $$k^* = \arg\max_{k \in \{1..8\}} \frac{1}{K}\sum_{k'=1}^{K} \operatorname{Jaccard}\big(\hat{Y}^{(k)}, \hat{Y}^{(k')}\big)$$
   - **整条原封输出** $(\hat{z}^{(k^*)}, \hat{Y}^{(k^*)})$：保留大模型自己写出的推理与处方完全一致性，同时在理论上等价于自回归分布下的期望 Jaccard 贝叶斯近似解。

---

## 4. 期刊消融实验与验收门控矩阵

所有实验统一在 `val-790` 上按相同口径（[metrics.py](file:///Users/litm/project/hsjbes/src/eval/metrics.py)）验证，达标后**仅在封存 `test-789` 上跑一次**：

| 实验编号 | 方法配置 | 验证的核心科学问题 |
| :---: | :--- | :--- |
| **B1** | 原版 `RES-MR` 范式（`RAG + SFT` + 原版 `RAPO`） | 期刊基线对照 |
| **B2** | `Warmup + Vanilla OPSD`（`s1-v0.2.1`） | 静态序列自蒸馏的 `62.4%` 真阳性反转崩溃证据 |
| **A1** | `Warmup + Canon-Set-OPSD`（含纵向分层 + INN 旁注 + $w_{\text{stop}}$，无 Stage 2） | Stage 1 纯单头自回归能推高到何种 `Jaccard / Pass@8` 起点（观测 DDI） |
| **A2** | `A1 + RAPO-Core`（仅 `Jaccard + Hinged-DDI`） | 纯单头 RL 能否在稳住格式与 Jaccard 下压降 `DDI <= 10%` |
| **M1** | `A1 + Set-RAPO`（`Greedy + 593-Trie`，`K=1`） | 正式单头完整模型（含 `cond_vec` 与 $B_p$ 个性化风险边界）单次推理表现 |
| **M2** | **`A1 + Set-RAPO`（`Trajectory-MBR`，`K=8`）** | 最终单头多轨迹自洽推理表现（冲击 **`Jaccard >= 0.30` & `DDI <= 0.10`**） |
| **Abl** | 消融对比：`去掉 INN 旁注` / `去掉 w_stop 校准` / `去掉 Term C 锚定` / `双 Z-score vs 单标量` | 逐项定量拆解每项 30% 创新贡献 |

---

## 5. 分步执行计划（待确认后依次启动）

1. **Step 1（基础设施与数据校验，CPU，<5 分钟）**：
   - 在 [prompt_builder.py](file:///Users/litm/project/hsjbes/src/data/prompt_builder.py) 实现纵向分层 + 静态药典 INN 旁注（并写入单元测试验证零标签/DDI 泄露与 token 长度分布）；
   - 为 `vLLM` 挂载 `<answer>` 段 593 药 BPE 前缀树 `LogitsProcessor`（验证单条与 `n=8` 采样均 `0%` OOV、`0%` 重复）。
2. **Step 2（全 3B 自教师轨迹生成 + Stage 1 `Canon-Set-OPSD` 训练）**：
   - 离线用原版 `Llama-3.2-3B-Instruct` 生成 `3,158` 条无泄露自教师 `<think>/<answer>` 锚点库；
   - 跑通 `Canon-Set-OPSD`，检验 `val-790` 单次贪心、`Greedy + Trie` 与 `Pass@8 / MBR@8` 的阶段一基线。
3. **Step 3（Stage 2 `RAPO-Core` → 正式 `Set-RAPO`）**：
   - 先跑 `RAPO-Core` 确认纯自回归 `DDI <= 10%` 与 `Jaccard` 增益趋势，再开启完整 `Set-RAPO`（`cond_vec + risk_boundary + rho`）并最终评测 `val-790` 与封存 `test-789`。
