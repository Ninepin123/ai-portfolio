# AI 作品集：大型模型微調 × 多模態資料分析

> Four end-to-end, reproducible ML projects — LLM fine-tuning (QLoRA SFT, GRPO reinforcement learning), vision-language model fine-tuning, and multimodal data analysis — all trained and evaluated on a single 4 GB laptop GPU, with Kaggle configs for scaling up.

這個 repo 是我的 AI 專案總覽。四個專案各自是獨立的 GitHub repo，都有完整的程式碼、測試、CI、可重現的設定檔，以及**實際跑出來的實驗數字**（沒有任何一個數字是估計或編造的）。

## 一眼看懂

| 專案 | 領域 | 專案內容 | 關鍵結果 |
|---|---|---|---|
| [**llm-text2sql-qlora**](https://github.com/Ninepin123/llm-text2sql-qlora) | 大模型微調 | 用 QLoRA 把 Qwen2.5-1.5B 微調成 Text-to-SQL 模型，並自建「合成資料庫執行比對」評估 | 執行準確率 **48.3% → 82.0%** |
| [**llm-grpo-math-reasoning**](https://github.com/Ninepin123/llm-grpo-math-reasoning) | 大模型強化學習 | 仿 DeepSeek-R1：SFT 冷啟動 → GRPO（可驗證獎勵的強化學習）提升數學推理 | 依指定格式作答正確率 **1.8% → 36.8%**、格式遵循 0% → 100% |
| [**vlm-chartqa-finetune**](https://github.com/Ninepin123/vlm-chartqa-finetune) | 多模態模型微調 | LoRA 微調 SmolVLM-500M 回答統計圖表問題，只訓練 1.68% 參數 | ChartQA relaxed accuracy **35.0% → 43.3%** |
| [**multimodal-fashion-analysis**](https://github.com/Ninepin123/multimodal-fashion-analysis) | 多模態資料分析 | 4.4 萬件商品的圖片／文字／表格三模態分析：CLIP 嵌入、模態消融、跨模態檢索、分群 | 融合模型 usage macro-F1 **0.914**（單看圖片 0.804） |

## 共同的工程做法

四個專案刻意用同一套架構，展示的不只是「跑出模型」，而是可以交給別人重現、維護的工程能力：

```mermaid
flowchart LR
    subgraph Local["本機 RTX 3050 Ti · 4 GB"]
        S["smoke.yaml<br/>幾分鐘的冒煙測試"] --> L["local.yaml<br/>正式實驗（30 分鐘～2 小時）"]
    end
    subgraph Cloud["Kaggle / Colab T4 · 16 GB"]
        K["kaggle.yaml<br/>放大模型與資料量"]
    end
    L --> R["reports/&lt;run&gt;/<br/>指標 JSON · 圖表 · results.md"]
    K --> R
    R --> G["GitHub README<br/>實驗結果"]
    CI["GitHub Actions<br/>ruff + pytest（CPU、離線）"] -.-> Local
```

- **設定檔驅動**：`smoke` / `local` / `kaggle` 三份 YAML，型別化 dataclass 載入，未知欄位直接報錯。
- **一行指令重現**：`python -m <pkg>.pipeline --config configs/local.yaml` 跑完資料 → 基準評估 → 訓練 → 評估 → 報告；已有產物的步驟會自動跳過。
- **公平比較**：每個專案都報告「微調前 vs 微調後」，評估集固定種子，不在測試集上挑模型。
- **硬體自適應**：自動選 bf16（Ampere）/ fp16（T4）/ fp32（CPU），所有正式實驗都在 4 GB 筆電顯卡上跑完（GRPO 訓練超出顯示記憶體的部分由系統共享記憶體補足）。
- **測試與 CI**：每個 repo 都有離線、CPU 可跑的 pytest（評估指標、獎勵函數、資料切分、label masking 等核心邏輯）與 GitHub Actions。
- **資料不用自己收集**：全部使用 Hugging Face 上的公開資料集。

## 各專案重點

### 1. Text-to-SQL QLoRA 微調 — [llm-text2sql-qlora](https://github.com/Ninepin123/llm-text2sql-qlora)

- **任務**：給資料表綱要與自然語言問題，產生 SQLite 查詢（`b-mc2/sql-create-context`）。
- **做法**：Qwen2.5-1.5B-Instruct + QLoRA（4-bit NF4、LoRA r=16、只訓練 2.04% 參數），TRL `SFTTrainer` 只對答案計算 loss。
- **評估**：自建 test-suite 式執行準確率——對每題建立多個隨機填值的 SQLite 資料庫，比較預測與標準答案的查詢結果，而不是只比對字串。
- **結果**：執行準確率 **48.3% → 82.0%（+33.7 個百分點）**、exact match 33.4% → 71.6%；4 GB 筆電上訓練 22.5 分鐘。
- **分析**：拆解 182 題被修正的題目，其中 45% 只是學會資料集慣例（字串大小寫、數字引號）；排除這部分後真正的語意進步約 +17 個百分點。

### 2. GRPO 數學推理強化學習 — [llm-grpo-math-reasoning](https://github.com/Ninepin123/llm-grpo-math-reasoning)

- **任務**：GSM8K 小學數學應用題，要求模型先在 `<think>` 內推理、再於 `<answer>` 內給出可自動驗證的數字。
- **做法**：仿 DeepSeek-R1 的三階段流程 base → SFT 冷啟動 → GRPO。GRPO 不需要獎勵模型，獎勵直接由三個純 Python 規則函式計算（答案是否正確、格式是否符合、答案是否為數字）；Qwen2.5-0.5B-Instruct + LoRA，從 merged SFT 模型接續強化學習。
- **結果**：依指定格式作答的正確率 **1.8% → 36.8%**，格式遵循率 0% → 100%，平均輸出長度 230 → 97 tokens。SFT 12.5 分鐘、GRPO 250 步 116 分鐘。
- **分析**：誠實拆解每個階段的貢獻——SFT 教會格式但讓純數學正確率掉了 3.2 個百分點，GRPO 再把它拉回來（逐題淨 +18 題，McNemar p = 0.07）；相對 base 的純數學能力則沒有顯著差異（p = 0.94）。也量化出約 43% 的取樣群組「全對或全錯」、不產生梯度，作為放大到 Kaggle 時的調整依據。

### 3. 視覺語言模型的圖表問答微調 — [vlm-chartqa-finetune](https://github.com/Ninepin123/vlm-chartqa-finetune)

- **任務**：看一張統計圖表（ChartQA），用一個詞或數字回答問題。
- **做法**：SmolVLM-500M-Instruct + LoRA，只對語言模型的投影層掛 adapter、凍結視覺編碼器；自寫多模態 collator，loss 只算在答案 token 上（同時相容 SmolVLM 與 Qwen2-VL 的 chat template）。
- **結果**：relaxed accuracy **35.0% → 43.3%（+8.3 個百分點）**；機器增強題 39.3% → 53.0%。訓練 62 分鐘、峰值記憶體 2.27 GiB。
- **分析**：逐題拆解證明進步不是只學會回答格式（136 題被修正中只有 10 題屬於格式問題），也誠實指出人工出題的推理題只進步 2.8 個百分點。

### 4. 多模態商品資料分析 — [multimodal-fashion-analysis](https://github.com/Ninepin123/multimodal-fashion-analysis)

- **資料**：44,072 件時尚商品，每件同時有圖片、文字標題、表格屬性。
- **做法**：EDA → CLIP 共用嵌入空間 → 零樣本分類 → 五種特徵組合的模態消融（羅吉斯回歸 + 自寫晚期融合 MLP）→ 跨模態檢索（FAISS）→ UMAP / HDBSCAN 分群 → Streamlit 互動儀表板。
- **結果**：CLIP 零樣本 20 類分類 **81.9%**；`usage` 任務融合模型 macro-F1 **0.914**（圖片 0.804、文字 0.864）。
- **分析**：量化出 **29.9%** 商品標題直接寫出類別名稱，說明文字模態在 articleType 任務上的高分有一部分是「讀答案」，而不是只報一個漂亮數字。

## 技術清單

`PyTorch` · `Hugging Face Transformers / PEFT / TRL / Datasets` · `QLoRA (bitsandbytes 4-bit NF4)` · `LoRA` · `SFT` · `GRPO` · `CLIP` · `SmolVLM` · `Qwen2.5` · `scikit-learn` · `UMAP` · `HDBSCAN` · `FAISS` · `sqlglot / SQLite` · `Gradio` · `Streamlit` · `pytest` · `ruff` · `GitHub Actions`

## 開發方式

這四個專案由我提出題目方向與限制條件（4 GB GPU、僅使用公開資料集、成果公開於 GitHub），並採用 AI 程式助手（Claude Code 與 GLM）協作完成架構規劃、程式實作與實驗執行。所有實驗都在我的筆電 GPU 上實際運行，並經單元測試、持續整合與誤差分析驗證。實測階段辨識並修正了多個只有實際執行才會出現的問題，例如：label masking 在左側 padding 時遮錯位置、SQL 正規化連字串常數的大小寫也忽略（會高估 exact match）、不同實驗之間誤用快取的資料切分、transformers 5 的 API 變更、只有 1 筆資料的類別讓分層抽樣當掉，以及直接從 base model 做 GRPO 幾乎拿不到獎勵（因而加入 SFT 冷啟動）。
