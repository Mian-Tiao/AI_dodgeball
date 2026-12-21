# AI Dodge Arena｜基於深度強化學習的躲避球生存挑戰

這個專案將躲避球拆成一系列短時間決策。角色只讀取正規化的場上狀態，每步用神經網路對九個動作估值。訓練資料由實際遊戲互動產生，展示可在同一種子下重播關卡、對照不同訓練階段並查看 AI 的 Q 值。

## 一鍵展示

在 Windows 筆電下載並解壓 GitHub 的原始碼 ZIP，或使用 `AI-Dodge-Arena-Algorithms-Demo.zip`。進入資料夾後雙擊 `start.bat`，啟動器會用預設瀏覽器開啟本機頁面。展示期間保持啟動視窗開啟，關閉視窗即可結束。

展示包內含八個 ONNX 模型、ONNX Runtime Web、WebAssembly、遊戲邏輯及實驗紀錄。Windows 內建的 Windows PowerShell 提供本機靜態頁面，支援 WebAssembly 的新版瀏覽器負責遊戲和推論。整個展示可以離線執行，筆電無需安裝 Python 或 Node.js。

| 模式 | 操作 |
|---|---|
| 人類遊玩 | 桌機用 WASD 或方向鍵，手機拖動搖桿；放開即停止 |
| AI 自動遊玩 | 從 DQN、Double DQN、PPO 或歷史 Checkpoint 選模型，觀看即時決策 |
| 人機對決 | 使用相同發球序列，同時起跑；手機橫放會放大人類場地，AI 小場地與雙方分數同時可見 |
| 模型比較 | 可用同一種子並排比較三種演算法，也可切換回歷史訓練階段 |
| 訓練分析 | 查看三種演算法的收斂曲線、耗時及獨立測試，也可瀏覽過去的實驗 |

設定 `0` 至 `4294967295` 的整數種子後開始回合。回合中可按空白鍵暫停或繼續，也可用面板按鈕操作。場上受擊即出局，標準回合存活 24 秒通關。回合設定可切換為 48 秒耐力回合，前 24 秒沿用同樣的難度曲線，之後維持最高難度。分數為每存活一秒 100 分，按步取整。

手機可直接開啟 [線上競技場](https://mian-tiao.github.io/AI_dodgeball/)。人機對決中轉回直向會暫停回合，橫放後可按「繼續」接著玩。

人類遊玩與人機對決可按「全螢幕」。橫放時，中央是玩家球場，左下是搖桿，右側顯示分數、生存時間及本局種子。人機對決的 AI 小球場在右上。按「退出全螢幕」可返回模式選單。瀏覽器若保留網址列，iPhone 可在 Safari 的分享選單選「加入主畫面」，開啟「打開為網頁 App」，再從主畫面啟動。

全螢幕可按「換種子」。開局前會直接更新本局種子。開局後會將新種子列為「下局」，按「重新開始」時套用。

## 遊戲環境

場地為 640 × 432 像素，模擬每秒前進 15 步。球從四邊沿固定速度向量穿過場地，生成器對中心區、角落及全場分配不同目標。球的大小、速度與方向都由種子決定。隨時間增加，兩次發球間隔從 9 步縮短到 3 步，發球速度上限也隨之提高。

訓練使用 [Python 場地核心](dodge/arena.py)，展示使用 [JavaScript 場地核心](web/arena.mjs)，兩者共用 [場地設定](web/arena.json)。每步以相對線段求球與角色的最短距離，以涵蓋單步內穿越角色的情形。種子、發球與難度只取決於時間步，與玩家位置或操作無關。對決中一方出局後，另一方繼續沿同一時間表打完回合。

### State、Action、Reward

| State | 正規化與維度 |
|---|---|
| 角色位置、速度 | 原點相對於場地中心，位置縮放至 −1 到 1。水平與垂直速度各除以玩家最高速，共 4 維 |
| 離牆距離 | 左、右各除以場寬，上、下各除以場高，共 4 維 |
| 進度 | 回合進度和距離下一次發球的步數比例，共 2 維 |
| 最近 6 顆球 | 每顆 9 維，包含存在遮罩、相對 x/y、速度向量 x/y、半徑、預計最近接時間、最近接時相對 x/y，共 54 維 |

球按目前歐氏距離排序。相對位置各除以場寬、高，速度向量除以所有可能球速的上限，半徑除以最大半徑。最近接時間取未來 0 至 1 秒內、假設角色靜止時球到角色最近的時刻。其相對位移除以 120 像素並截斷至 −1 到 1。缺球時把整組欄位補零，存在遮罩也為 0。最終輸入為 64 個 float32。

動作索引依序為停止、上、下、左、右、左上、右上、左下、右下。斜向的軸向分量乘上 1/√2，維持與直向相同的移動速率。受邊界限制時速度由實際位移計算。

每個安全步獎勵 +0.06。角色進入可活動範圍往內 47 像素的邊界帶時，該步按靠牆程度扣除最多 0.03。命中當步獎勵 −4，通關步額外 +3。以四種「走向角落後停留」策略實測獎勵，結果及停留指標列於 [實驗報告](experiment_report.md)。

## Double DQN

使用全連接網路 `64 → 128 → 128 → 9`，兩個隱藏層使用 ReLU，共 25,993 個可訓練參數。輸出 `Q(s,a)` 估計在當前狀態採取某個動作後的折扣總獎勵。專案直接採用 Double DQN，由 online 網路選出下一狀態的動作，再用 target 網路估值，以降低由同一估計器同時選擇和評估最大值造成的高估。 [Double Q-learning 原論文](https://arxiv.org/abs/1509.06461)

```text
若回合結束：target = reward
其他情況：target = reward + γ · Q_target(next_state, argmax Q_online(next_state))
```

每一步由 Gymnasium 環境回傳下一個狀態、獎勵與終止旗標，並存入可覆寫的 Experience Replay。前 2,048 次互動用於填充緩衝區。之後訓練器隨機抽樣 128 筆轉移，以 Huber loss 更新 online 網路。ε-greedy 使訓練初期多探索，ε 從 1.00 線性降至 0.06。測試和展示每步只採取模型 Q 值最高的動作。

| 訓練設定 | 數值 |
|---|---:|
| 折扣 γ | 0.99 |
| Adam 學習率 | 0.00045 |
| Replay 容量 | 65,536 |
| Target network 硬同步 | 每 300 次梯度更新 |
| ε 衰減區間 | 100,000 次環境互動 |
| 無畫面同步 Gymnasium 環境 | 16 |
| 訓練主種子 | 5070 |
| 初期與中期權重 | 20,000、110,000 次互動 |
| 每輪訓練總長 | 240,000 次互動 |

### 實驗結果

相同配置在桌機的 CPU 與 RTX 5070 上各訓練一輪。以 48 個固定驗證種子選權重，CPU 輪次在 180,000 步取得 18.75 秒，RTX 5070 輪次在 200,000 步取得 17.41 秒。展示及下列測試採用 CPU 輪次。兩輪的硬體、權重、訓練過程與驗證紀錄保留在 `runs/main` 和 `runs/rtx5070`。

| 160 個獨立測試種子 | 平均生存時間 |
|---|---:|
| 隨機移動 | 3.65 秒 |
| 原地不動 | 3.34 秒 |
| 未訓練神經網路 | 5.66 秒 |
| 初期 | 6.52 秒 |
| 中期 | 15.95 秒 |
| 最佳 | 18.16 秒 |

測試種子為 `830003 + 6271 × i`（i = 0…159），驗證種子為 `730001 + 7919 × i`（i = 0…47）。訓練種子皆不小於 10 億。兩個基準與四種網路權重在同一組測試條件各跑一次。完整統計、逐回合資料、圖表與失敗案例見 [實驗報告](experiment_report.md)。

模型的觀察上限為六顆球，可能漏掉較遠且高速接近的球。達到最長回合時成績會被 24 秒上限截頂。研究範圍是同一套環境規則下的新種子，調整物理參數與發球分布後應另行測試。

### 續訓實驗

原本 18 萬步的最佳檔案仍位於 `runs/main/best.pt` 和 `web/models/best.onnx`。續訓使用同一份權重初始化，逐組調整學習率、ε、觀察特徵及 target network 更新方式。球路淨距組以三個短時間跨度觀察可見球的最小淨距，提供 27 個額外輸入給模型。完整設定、原始紀錄和 256 個新種子的兩種回合結果見 [續訓實驗報告](optimization_report.md)。

### 三種演算法的固定步數比較

DQN、Double DQN 與 PPO 各以兩個訓練種子從頭跑 240,000 步。共用 48 秒耐力場地、91 維觀察、9 個離散動作和相同獎勵。每 10,000 步用 64 個共用種子驗證，再用另一組 192 個相同種子測試各輪的最佳權重。測試平均為 DQN 30.63 秒、Double DQN 30.87 秒、PPO 27.20 秒。 [三演算法實驗報告](algorithm_report.md)

在「模型比較」中選擇三種演算法並將回合上限設為 48 秒，可重播與這次比較相同的遊戲規則。決策面板的「觀察模型」可在 Q 值與 PPO 的動作機率、Value 之間切換。

重跑該輪比較時，使用對應的訓練主種子 50117 或 50831。兩種 Q 網路在下列指令中切換 `--algorithm` 即可，所有重跑使用新的路徑保存。

```powershell
.\.venv\Scripts\python.exe -m dodge.train --run runs/my-dqn --algorithm dqn --steps 240000 --seed 50117 --max-seconds 48 --validation-set comparison --device cpu --lr 0.0003 --epsilon-start 1 --epsilon-end 0.04 --epsilon-decay 130000 --clearance-features --target-tau 0.006
.\.venv\Scripts\python.exe -m dodge.train_ppo --run runs/my-ppo --steps 240000 --seed 50117 --device cpu
```

已完成的六輪訓練資料在 `runs/algorithm-comparison`，使用 `python -m dodge.algorithm_report` 可從這六輪的權重、驗證和耗時紀錄重製報告與模型。GitHub 提供這些紀錄、已保存的模型權重及推論驗證資料。使用 `--resume` 時，請在訓練電腦上以該輪的 `resume.pt` 繼續訓練。

## 重新訓練

以下指令在原始專案根目錄執行。桌機已建立專案專用的 `.venv`，新機才需要重新安裝。採用 Python 3.12 與 PyTorch 2.8.0。RTX 5070 可使用 CUDA 12.8 的 Windows wheel。 [PyTorch Blackwell 支援](https://pytorch.org/blog/pytorch-2-7/)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m dodge.train --run runs/new --steps 240000
```

裝 CPU 版時，把 PyTorch 安裝命令的索引改為 `https://download.pytorch.org/whl/cpu`。預設 `--device auto` 自動使用 CUDA 或 CPU，也可用 `--device cuda` 或 `--device cpu` 指定。

```powershell
# Ctrl+C 存檔後，從本機快照續訓
.\.venv\Scripts\python.exe -m dodge.train --run runs/new --steps 240000 --resume

# 視覺化訓練使用單一場地並播放模擬畫面
.\.venv\Scripts\python.exe -m dodge.train --run runs/visual --steps 4500 --early-at 300 --mid-at 2000 --render

# 匯出該輪次的四種 ONNX、測試紀錄與圖表，並更新本機展示資料
.\.venv\Scripts\python.exe -m dodge.publish --run runs/new

# 從原最佳權重另開一輪，使用半學習率與遞減 ε
.\.venv\Scripts\python.exe -m dodge.train --run runs/my-finetune --warm-start runs/main/best.pt --steps 200000 --lr 0.000225 --epsilon-start 0.10 --epsilon-end 0.025 --epsilon-decay 90000 --max-seconds 48 --validation-set followup

# 選取續訓實驗的最佳驗證結果並更新續訓展示資料
.\.venv\Scripts\python.exe -m dodge.optimization_report
```

訓練器按回合記錄 Reward、Loss、生存時間、Epsilon、實際移動步數與邊界停留。每次驗證更新 `latest.pt` 和 `resume.pt`，並依平均生存時間更新 `best.pt`。續訓快照含 replay、目標網路、優化器、亂數狀態和未完成回合。續訓時沿用相同主種子、里程碑與同步環境數。首次重製正式資料請先用新資料夾執行，保留原始實驗。

## 驗證

```powershell
.\.venv\Scripts\python.exe -m tests.check_arena
# 另一個終端先啟動 .\start.bat -NoBrowser
npm.cmd install --no-save --package-lock=false playwright-core@1.55.0
node tests/browser.mjs http://127.0.0.1:8765 runs/main runs/optimization runs/algorithm-comparison
```

環境測試需要 Node.js 及已安裝的 Python 訓練依賴。瀏覽器測試預設使用安裝在標準路徑的 Chrome，可設定 `ARENA_CHROME` 指定執行檔。測試會阻擋非本站請求，檢查 ONNX greedy 動作、PPO 機率及 Value、耐力回合重播和五種展示模式。 [ONNX Runtime Web 本機部署文件](https://onnxruntime.ai/docs/tutorials/web/deploy.html)
