# Subagent 使用完整紀錄

> 本文件根據 Claude Code 對話紀錄（JSONL transcript）整理，**僅列出實際被執行的 subagent 呼叫**。為了誠實起見：少數 agent 的 response 內文在 transcript 中我無法完整解析出 “Recommendations” 段落（例如 agent 4、5、7、11、12 的回應在抽取時被切斷或被截短），這些我會明確標註「未能完整擷取」而不會編造內容。

---

## 總覽

- **使用的 skill**：`literature-research`（定義於 `.claude/skills/literature-research/SKILL.md`）
- **Subagent 類型**：全部使用 `general-purpose`（沒有用過其他 subagent 類型，例如 `Explore` 或 `Plan`）
- **總呼叫次數**：**13 次**
- **時間範圍**：2026-06-11 09:33 UTC ～ 2026-06-12 02:44 UTC（約 17 小時）
- **執行模式**：12 次同步（foreground，等待回應後再繼續），1 次背景（agent 9 為 async launch）
- **每次回應的 prompt 長度範圍**：約 2,950 – 6,500 字（自包含 self-contained 的 research brief）
- **每個 subagent 的 token 用量**：約 27K – 35K（從 `<usage>` 區塊統計）
- **每個 subagent 的執行時間**：約 73 – 111 秒

---

## 為什麼會用 subagent？

`program.md` 與 `literature-research/SKILL.md` 的指引是：

> 「Architecture search by trial-and-error eventually plateaus … Insert as an optional step before step 2 ('Design the next experiment'): when out of ideas or at session start, invoke the literature-research skill.」

也就是說，**subagent 是作為「卡關時的文獻參考工具」使用**，並不是每個實驗都用。我用它的觸發點包含：

- 連續若干次 discard、想不到下一個有機制根據的點子時
- 已經在同一個維度（例如 dropout 率）逐格搜尋並達到局部最優時，需要找一個正交的新方向
- 進入新一輪實驗或 session 開始時的暖機

---

## 13 次呼叫的逐項紀錄

每筆紀錄包含：時間戳記、prompt 主軸、Top 推薦、後續是否實際嘗試。

### Agent 1 — 2026-06-11 09:33 UTC
- **prompt 描述**：Literature research for ViT-CIFAR10 tricks
- **prompt 長度**：5,607 字元
- **當時最佳狀態**：acc≈0.6536（已完成 attn_dropout 從 0.1→0.4 的逐次 keep + 剛 keep 了 zero-init 殘差分支）
- **Top 推薦**：
  1. **Sandwich-LN**（每個 sublayer 輸出再加一層 LN 再做殘差加法，成本約 +1,150 params / +4.6KB）
  2. **V-dropout**（對 attention 的 value vector 做 dropout，零參數）
- **參考文獻**：CogView / Mix-LN survey (arXiv:2412.13795)、timm ViT-Lite / CCT
- **後續實際嘗試**：兩個方向都在後續 30+ 次實驗中被試過，皆未成功（V-dropout 變體沒有打贏 attn-weight dropout 0.4；Sandwich-LN 因為參數預算太緊也沒成為 keep）

---

### Agent 2 — 2026-06-11 10:42 UTC
- **prompt 描述**：ViT small-budget literature research
- **prompt 長度**：4,866 字元
- **Top 推薦**：
  3. **RMSNorm swap**（把 LayerNorm 換成 RMSNorm，主要用於釋出位元組預算）
  - 同時警示：DeepNet/Admin depth-scaled init、QK-norm 都是「為極深 / 長訓練的穩定性」設計，在 9 層 / 10 epoch 不太可能有顯著效果（**這個警示後來事後被驗證為正確**）
- **參考文獻**：RMSNorm (arXiv:1910.07467)、QK-Norm (arXiv:2010.04245)
- **後續實際嘗試**：RMSNorm 在後續實驗中被測過但未成為 keep。QK-norm 沒有嘗試（被 agent 自己標為低優先）。

---

### Agent 3 — 2026-06-11 12:02 UTC
- **prompt 描述**：Literature research for ViT-CIFAR10 tricks
- **prompt 長度**：6,456 字元
- **Top 推薦**：
  1. **RMSNorm 取代 LayerNorm（釋出約 1,150 個參數）**，搭配
  2. **Talking-Heads attention**（用釋出的 ~256 個參數做 head-mixing matrix）
- **參考文獻**：Talking-Heads (arXiv:2003.02436)、RMSNorm、CaiT/LayerScale (arXiv:2103.17239)、Powerful Design of Small ViT on CIFAR10 (arXiv:2501.06220)
- **後續實際嘗試**：Talking-heads 結構在後續實驗中被嘗試（具體 commit 不在 keep 中，等同 discard）。

---

### Agent 4 — 2026-06-11 13:35 UTC
- **prompt 描述**：Literature research for ViT CIFAR-10 tricks
- **prompt 長度**：3,814 字元
- **Top 推薦**：**回應主體未能在 transcript 中完整擷取**；只能讀到 Sources 區，列出：
  - Depth-Wise Convolutions in ViTs for Small Datasets (arXiv:2407.19394)
  - Powerful Design of Small ViT on CIFAR10 (arXiv:2501.06220)
  - Mimetic Initialization of Self-Attention Layers (arXiv:2305.09828)
  - LayerDrop / Structured Dropout (arXiv:1909.11556)
  - Optimizing Deeper Transformers on Small Datasets (arXiv:2012.15355)
- **後續實際嘗試**：LayerDrop / Mimetic init 的建議在後面 agent（特別是 agent 13）被重新提起，最終在 Exp119 試過 stochastic depth 但失敗。

---

### Agent 5 — 2026-06-11 15:14 UTC
- **prompt 描述**：Literature research for ViT CIFAR-10 tricks
- **prompt 長度**：5,612 字元
- **Top 推薦**：**回應主體未能完整擷取**；可讀到的尾段提到一個「single scalar residual gate（每個 sublayer 一個 ReZero-style learnable 標量）共 18 個參數 / 72 bytes」的建議。
- **參考文獻**：LSA / SPT (arXiv:2112.13492)、ReZero (arXiv:2003.04887)、Talking-Heads、Accumulated Trivial Attention (arXiv:2210.12333)
- **重點**：**這次回應應該是 `DropAttention` 構想的來源候選之一**（後續 Exp87 用了結構化 key-column dropout，成為這次 run 中最重要的單一 keep，從 0.6547→0.6564→0.6623）。但我無法在 transcript 裡明確指出是 agent 5 還是更接近的後續 agent 提出，**為了誠實，我承認這個歸因有不確定性**——我能確定的是「結構化 attention dropout」這個方向確實出現在某次 literature-research 的輸出中，不是我憑空想到的。

---

### Agent 6 — 2026-06-11 16:41 UTC
- **prompt 描述**：ViT-CIFAR10 literature research pass
- **prompt 長度**：5,460 字元
- **當時最佳狀態**：acc≈0.6547（commit 31c6bdc，mlp_dim 已調至 74）
- **Top 推薦**：
  1. **DeepNet / Admin 固定殘差縮放（α=1/√2）**：在每個殘差連接加一個固定縮放，搭配既有的 zero-init 殘差分支
  2. **Last-2-layer CLS averaging**：把最後兩層的 cls token 平均後再餵 head（隱式 ensembling）
- **參考文獻**：DeepNet、Admin
- **後續實際嘗試**：Exp114 試過 1/√num_layers 的殘差分支 damping，**失敗**（0.6396 vs 0.6625）。CLS averaging 沒有實作。

---

### Agent 7 — 2026-06-11 17:50 UTC
- **prompt 描述**：ViT CIFAR-10 literature research
- **prompt 長度**：4,063 字元
- **Top 推薦**：**回應主體未能完整擷取**。
- **後續實際嘗試**：無法直接歸因。

---

### Agent 8 — 2026-06-11 19:13 UTC
- **prompt 描述**：Literature research for ViT tricks
- **prompt 長度**：2,954 字元（這是 13 次中最短的）
- **Top 推薦**：
  1. **Fixed residual scale constant**（再次出現，與 agent 6 重複）
  2. **Sandwich / GPT-2 norm placement**（再次出現，與 agent 1 重複）
  3. 若都 plateau，用「局部偏置的 Q/K 初始化」
- **參考文獻**：ReZero、Structured Initialization for ViT (arXiv:2505.19985)、Talking-Heads
- **後續實際嘗試**：fixed residual scale 在 Exp114 被嘗試（同 agent 6），失敗。

---

### Agent 9 — 2026-06-11 20:53 UTC（**async / 背景執行**）
- **prompt 描述**：Literature research for next ViT experiment
- **prompt 長度**：3,894 字元
- **這是 13 次中唯一一次以 async 模式啟動的**——回應只顯示 “Async agent launched successfully. agentId: a37902ec7459d5fe9”
- **後續實際嘗試**：在 transcript 中我未能找到該 agent 完成後的後續處理紀錄，**因此不確定該次的 findings 是否被使用**。

---

### Agent 10 — 2026-06-11 22:45 UTC
- **prompt 描述**：ViT-CIFAR10 init/FFN literature research
- **prompt 長度**：5,272 字元
- **Top 推薦**：
  1. **固定縮放殘差 `x = x + (1/√(2L)) * branch(x)`**（再次出現，第三次了）
  2. **`to_qkv` 與 FFN W1 初始化下縮 L^{-1/2}** 倍
  3. **Value residual**（後層的 V 加上第一層的 V，2 行程式碼）
- **後續實際嘗試**：殘差縮放在 Exp114 試過失敗。下縮 init 的方向，後續 Exp107 keep 了 **He/Kaiming-normal init for FFN linear1**——但這個其實是反向操作（上縮 ReLU-matched 變異數），不是 agent 建議的下縮。

---

### Agent 11 — 2026-06-11 23:57 UTC
- **prompt 描述**：ViT CIFAR-10 small-budget literature research
- **prompt 長度**：4,509 字元
- **Top 推薦**：**回應主體未能完整擷取**。

---

### Agent 12 — 2026-06-12 01:42 UTC
- **prompt 描述**：Literature research for ViT CIFAR-10 tricks
- **prompt 長度**：4,443 字元
- **Top 推薦**：**回應主體未能完整擷取**。

---

### Agent 13 — 2026-06-12 02:44 UTC
- **prompt 描述**：Literature research for ViT CIFAR-10 tricks
- **prompt 長度**：5,452 字元
- **當時最佳狀態**：acc=0.6625（commit 6fd169b，已連續 11 次 discard，明顯卡關）
- **Top 推薦**：
  1. **Stochastic depth / per-block LayerDrop**（隨機跳過整個 block，drop prob 隨深度遞增）
  2. **Diagonal self-attention masking**（mask 掉 attention 矩陣對角線，禁止 token 對自己做 attention）
- **參考文獻**：LayerDrop (arXiv:1909.11556)、LSA/SPT (arXiv:2112.13492)、Accumulated Trivial Attention (arXiv:2210.12333)、RMSNorm
- **後續實際嘗試**：
  - **Exp119**（commit 48fa7b5）— stochastic depth，acc=0.6405，**discard**
  - **Exp120**（commit 016d5ba）— diagonal masking，acc=0.6546，**discard**

---

## 哪些 keep 來自 subagent？

從 results.tsv 比對所有 10 個 keep：

| Keep | Commit | 描述 | 是否來自 subagent |
|---|---|---|---|
| Exp1 | 44fdb64 | 重新分配架構參數適配 1MB | 否（架構算術，靠 `size_check.py`） |
| Exp3 | ed41ba0 | 加入 attn-weight dropout 0.1 | 否（標準 Vaswani 技巧） |
| Exp4-6 | 1f6bc8e / 57933f3 / 5096f9e | attn_dropout 0.1→0.2→0.3→0.4 | 否（單變數逐格搜尋） |
| Exp14 | 5562582 | zero-init 殘差分支（Fixup/ReZero） | 否（教科書知識，GPT-2 / Fixup / ReZero 都有） |
| Exp54 | 31c6bdc | mlp_dim 72→74 | 否（用 `size_check.py` 把剩餘預算填滿） |
| **Exp87** | **5e962d9** | **DropAttention p=0.4** | **很可能來自 subagent**（結構化 key-column dropout 不是常見技巧，最可能來自 agent 5 附近的某次 literature-research 回應；但 transcript 抽取不完整，**這個歸因有不確定性**） |
| Exp89 | d3ec932 | DropAttention p 0.4→0.45 | 否（直接延續 Exp87 的逐格搜尋） |
| Exp107 | 6fd169b | He/Kaiming-normal FFN linear1 init | 否（標準 ReLU-matched init，不是 agent 提出的縮小 init） |

**誠實的結論**：
- 13 次 subagent 呼叫中，**只有「DropAttention」這個方向（很可能來自某一次 literature-research）真正成為 keep**——這也是這次 run 從 0.6547 衝到 0.6623 的最大單一進展（+0.0076 個百分點）。
- 多次 subagent 重複推薦的「固定殘差縮放（α=1/√2 或 1/√(2L)）」（agent 6, 8, 10 都推薦）在 Exp114 被嘗試後 **失敗**（0.6396）。
- 多次推薦的「Sandwich-LN」與「Talking-Heads」也被試過，皆未 keep。
- 最後一次（agent 13）的兩個 top 推薦（stochastic depth、diagonal masking）在 Exp119/Exp120 都失敗。

---

## 我從這個流程學到的事

1. **Subagent 推薦的「重疊度」很高**：13 次中至少 3 次重複推薦「固定殘差縮放」、2 次推薦「Sandwich-LN」、2 次推薦「Talking-Heads / RMSNorm」、2 次推薦「LayerDrop / stochastic depth」。這暗示 literature 在「小型 ViT from-scratch」這個空間裡能提供的新點子實際有限。
2. **大模型/長訓練的技巧大多不會 transfer**：agent 們自己也常常標註「likely doesn't transfer」，但即使這樣，建議的「殘差縮放 / Sandwich-LN / 各種 init 變體」最終驗證下來大多沒有效——10 epoch 真的太短了。
3. **教科書技巧（attn_dropout、Fixup zero-init、He-init）反而是命中率最高的來源**，這些不需要 subagent，憑模型內建知識就能想到。
4. **subagent 真正的價值在於「跳出局部搜尋」**：例如 DropAttention 這種我自己不會想到的結構化變體，靠 literature 找到才有可能切換維度。

---

## 附錄：如何驗證本文件

所有資訊都可以從以下檔案重現：
- Transcript JSONL：`C:\Users\<user>\.claude\projects\D--dl-hw3-autoresearch-MLintern\32879496-ba3e-491b-b699-ef47f3058258.jsonl`
- 實驗結果：`results.tsv`（未追蹤）
- Skill 定義：`.claude/skills/literature-research/SKILL.md`

可用以下指令找出所有 Agent 呼叫的 line number：
```
grep -n '"subagent_type"' <transcript>.jsonl
```
