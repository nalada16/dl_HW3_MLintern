# Autoresearch 實驗報告 — HW3 Vision Transformer on CIFAR-10

**分支**: `autoresearch/MLintern`
**最終最佳 commit**: `6fd169b` (Exp107)
**最終測試準確率**: **0.6625** (66.25%)
**模型檔案大小**: 0.997 MB (1,044,946 bytes) — 低於 1 MB 上限
**實驗總數**: 119 次（44fdb64 → 016d5ba，含本次最後一個實驗 Exp120）
**Keep**: 10 次 ／ **Discard**: 109 次 ／ **Crash**: 0 次

---

## 1. 總結：起點 vs. 終點

| | 起點（assignment 原始模板） | 終點（本次 run 最終 keep） |
|---|---|---|
| 架構 | 6 層, heads=4, head_dim=64, mlp_dim=128 | 9 層, heads=16, head_dim=4, mlp_dim=74 |
| `.pt` 大小 | ~1.77 MB（**超過 1MB 上限**） | 0.997 MB（符合上限） |
| 測試準確率 | 0.6128 | **0.6625** |
| 準確率提升 | — | **+5.0 個百分點** |

最終架構在符合 1MB 限制的前提下，相較原始模板提升了約 5 個百分點的測試準確率。

---

## 2. 最終架構（test.py 現狀，commit 6fd169b）

### Part 9 超參數
```
hidden_dim = 64
heads      = 16
head_dim   = 4   (inner_dim = 64)
mlp_dim    = 74
num_layers = 9
```

### Part 5 — myFFN
- 標準 `FFN(x) = max(0, xW1+b1)W2+b2`（兩個 Linear + ReLU，符合規範）
- **第二個 Linear（輸出投影）做 zero-init**（Fixup/ReZero 風格）：每個 block 在訓練初期等效於 identity mapping，有助於深層 pre-LN transformer 從零訓練時的優化穩定性
- **第一個 Linear 使用 He/Kaiming-normal init（gain=√2, fan_in, ReLU 對應）**：取代 PyTorch 預設的 `kaiming_uniform_(a=√5)`，使其前向激活變異數與後續 ReLU 匹配，讓 zero-init 輸出投影層在 epoch 0 就能取得較有資訊量的隱藏表徵

### Part 6 — myAttention
- 標準 multi-head scaled dot-product attention `softmax(QKᵀ/√d)V`
- **`to_out`（輸出投影）做 zero-init**（同上 Fixup/ReZero 風格）
- **DropAttention（結構化 key-column dropout，p=0.45）**：
  - 不同於逐元素的 i.i.d. attention dropout，DropAttention 對每個 (batch, head) 隨機選擇整組 key 位置（同一組 mask 套用到所有 query），post-softmax 將其權重清零後重新正規化
  - 這個機制強迫每個 query 在每一步都重新分配注意力到不同的 token 子集，避免模型過度依賴少數「捷徑」patch
  - p=0.45 是在 0.35 / 0.4 / 0.45 / 0.5 網格中找到的局部最優值（0.4564 → 0.6564 → **0.6623** → 0.6583）

### Part 7 — myTransformer
- 9 層 Pre-LN transformer block：`x = drop1(attn(norm1(x))) + x; x = drop2(ffn(norm2(x))) + x`
- 殘差分支 dropout：attention 與 FFN 分支皆為 0.1（對稱）
- 最終仍保留 `self.norm`（最終 LayerNorm）

---

## 3. 關鍵 Keep 的時間線（按準確率遞增排序）

| Exp | Commit | 準確率 | 變更內容 | 機制說明 |
|---|---|---|---|---|
| 1 | 44fdb64 | 0.6241 | layers 6→9, heads 4→16, head_dim 64→4, mlp 128→72 | 在 1MB 預算內重新分配容量：更深、更窄的 attention head |
| 3 | ed41ba0 | 0.6382 | 加入 attention-weight dropout 0.1（零參數） | 基本的注意力正則化 |
| 4 | 1f6bc8e | 0.6431 | attn_dropout 0.1→0.2 | 更強的正則化持續有幫助 |
| 5 | 57933f3 | 0.6504 | attn_dropout 0.2→0.3 | 持續探測，仍在改善 |
| 6 | 5096f9e | 0.6526 | attn_dropout 0.3→0.4 | 邊際收益遞減但 spread 改善 |
| 14 | 5562582 | 0.6536 | to_out / FFN 最後一層 zero-init（Fixup/ReZero） | 每個 block 初始為 identity map，優化更穩定 |
| 54 | 31c6bdc | 0.6547 | mlp_dim 72→74（利用剩餘的位元組餘量） | 微量增加 FFN 容量 |
| 87 | 5e962d9 | 0.6564 | **DropAttention** 結構化 key-column dropout p=0.4 取代 i.i.d. dropout | 強迫更廣泛的 token mixing |
| 89 | d3ec932 | 0.6623 | DropAttention p 0.4→0.45 | 結構化 dropout 對更高的 p 容忍度更好 |
| **107** | **6fd169b** | **0.6625** | FFN linear1 He/Kaiming-normal init（ReLU 對應） | 配合 zero-init 輸出層，epoch 0 表徵更有資訊量 |

---

## 4. 已嘗試但失敗的方向（共 109 次 discard，精選代表性歸類）

### (a) 初始化策略變體
- to_qkv：orthogonal init、Kaiming-normal init、fan_out 模式 — 均劣於預設 `kaiming_uniform_`
- FFN linear1：正偏置初始化（避免 dead ReLU）、fan_out 模式 — 均劣於 Exp107 的 fan_in + He-normal

### (b) DropAttention 變體與微調
- p 值細格搜尋（0.35/0.4/0.43/0.45/0.5）→ 0.45 為局部最優
- pre-softmax `-inf` masking（取代 post-softmax zero+renormalize）→ 更劣，因為 pre-softmax 形成更尖銳的條件分布，post-softmax 的「軟」分布泛化更好

### (c) 殘差分支正則化
- 殘差 dropout 0.1→0.08（對稱）→ 接近但仍劣於最佳
- 殘差 dropout 不對稱（attn 0.1 / FFN 0.15）→ 劣化，FFN 分支（zero-init）需要完整殘差訊號才能發展
- 固定 1/√9 殘差分支縮放（Fixup 風格的持久 damping）→ 劣化，與 zero-init 已有效果重複且降低有效學習率

### (d) 結構性 / 拓撲變更
- heads × head_dim 重新分配（16×4 → 8×8，inner_dim 不變、檔案大小不變）→ 明顯劣化，16 個窄 head 更適合搭配 DropAttention
- Stochastic depth / LayerDrop（每層跳過機率 0→0.2，零參數）→ 劣化，9 層 × 10 epoch 訓練步數太少，模型來不及學會對缺失深度的魯棒性
- Diagonal self-attention masking（LSA 風格，禁止 token 對自己做 attention，零參數）→ 劣化，與 DropAttention p=0.45 疊加造成過度正則化，且 cls token 失去自我精煉的能力

### (e) Embedding 層級
- Embedding dropout（cls+patch+pos 加總後套用 dropout 0.1）→ 顯著劣化，過早丟棄 token 表徵中的資訊，9 層都要重建

---

## 5. 文獻研究摘要

執行過程中曾兩次呼叫 `literature-research` skill，尋找小型 ViT / CIFAR-10 from-scratch 的零參數技巧：

- 第一次研究後，DropAttention（結構化 key-column dropout）的構想被採納並成為目前最重要的 keep 之一（Exp87/89，貢獻 +0.0059 準確率）
- 第二次研究（在 11 次連續 discard 後）建議嘗試 (1) stochastic depth/LayerDrop 與 (2) diagonal self-attention masking（LSA 風格）—— 兩者皆已測試（Exp119, Exp120），結果皆劣於目前最佳，證實目前的 DropAttention 與殘差架構在此規模/epoch 預算下已接近局部最優

---

## 6. Top-5 Leaderboard（`submissions/leaderboard.tsv`，依測試準確率排序）

| 排名 | 準確率 | 大小 | Commit | 描述 |
|---|---|---|---|---|
| 1 | 0.6625 | 0.997 MB | 6fd169b | He/Kaiming-normal init for FFN linear1（最終 keep） |
| 2 | 0.6623 | 0.997 MB | d3ec932 | DropAttention p=0.45 |
| 3 | 0.6604 | 0.997 MB | a2e1a32 | 殘差 dropout 0.1→0.08 |
| 4 | 0.6583 | 0.997 MB | de2bae2 | DropAttention p=0.5 |
| 5 | 0.6576 | 0.997 MB | 5faa7a2 | orthogonal init for to_qkv |

所有 top-5 結果皆已存放於 `submissions/`（含對應 `.pt` 與 `.csv`），可直接用於 Kaggle 多次上傳測試。

---

## 7. 結論與後續建議

- 目前架構（9 層、16×4 head、mlp_dim=74、DropAttention p=0.45、Fixup-style zero-init + He-normal FFN 初始化）在 1MB 預算下已收斂到一個相當穩定的局部最優：最近 13 次實驗（Exp108–120）全數 discard，且多數在 0.64–0.66 之間窄幅震盪
- 個別模組（初始化方式、dropout 率、注意力結構）在此規模/10-epoch 限制下已被相當徹底地探索；若要進一步突破，可能需要：
  - 更大幅度的架構重組（例如不同的 patch/token 混合方式），但需嚴格通過 `size_check.py` 把關 1MB 上限
  - 探索尚未測試的正則化組合方式（例如 DropAttention 與殘差 dropout 的聯合網格搜尋，而非單變數逐一調整）
- 目前 `test.py`、`size_check.py`、`results.tsv`（未追蹤）、`submissions/` 均處於一致狀態，HEAD 停留在最佳 commit `6fd169b`，可直接用於最終提交
