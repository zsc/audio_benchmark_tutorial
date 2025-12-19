# 第 4 章：非语音与环境音数据集（声事件/声学场景/音乐与人声）

## 4.0 开篇导论

如果说语音识别（ASR）是在解决“听清内容”的问题（One-to-One mapping），那么环境音理解则是在解决“感知世界”的问题（Many-to-Many mapping）。

在这一领域，我们面临着比语音更复杂的挑战：

1. **无结构性（Unstructured）**：语音有语法和音素，环境音没有。鸟叫声没有“主谓宾”。
2. **多源重叠（Polyphony & Overlap）**：现实世界是嘈杂的。你几乎找不到纯净的“只有汽车声”的录音，它总是伴随着风声、脚步声或远处的人声。
3. **本体论复杂性（Ontology）**：如何定义“声音”？AudioSet 定义了 527 个类别，是一个深度的有向无环图（DAG）。

本章将深入剖析 **AudioSet, ESC-50, NonSpeech7k, TUT/DCASE, CochlScene** 等核心资产，并介绍处理 **Weak Labels（弱标签）** 与 **Strong Labels（强标签）** 的工程规范。

> **本章学习目标**
> * **辨析任务边界**：区分声事件分类（SEC）、声事件检测（SED）与声学场景分类（ASC）。
> * **数据集选型**：在预训练（Pre-training）与微调（Fine-tuning）阶段分别选择什么数据。
> * **工程实战**：掌握处理标签噪声、数据不平衡及跨域适应（Domain Adaptation）的核心策略。
> 
> 

---

## 4.1 声事件分类 (Sound Event Classification)

任务定义：给一段音频片段打上一个或多个标签（Multi-label Classification）。

### 4.1.1 核心基石：AudioSet

**地位**：音频领域的 ImageNet。没有 AudioSet 预训练的模型，很难在下游任务中达到 SOTA。

* **数据规格**：
* Google 发布，基于 YouTube。
* ~200 万个 10秒片段（分为 Balanced Train, Unbalanced Train, Eval）。
* **527 个层级类别**（Ontology），例如 `Human sounds -> Hands -> Clapping`。


* **关键痛点**：
1. **弱标签（Weakly Labeled）**：标注只表明“这10秒内出现了狗叫”，但不知道是第几秒。
2. **链接腐烂（Link Rot）**：由于 YouTube 视频被删除，随时间推移，可下载的数据量在不断减少（每年约损失 5-10%）。
3. **标签错误**：依靠众包和自动化打标，存在明显的 False Positives。


* **Rule of Thumb**：
> **预训练铁律**：永远使用 AudioSet 的 **Unbalanced Train** (约 200万) 进行预训练（Pre-training），哪怕它有噪声。
> **评测铁律**：在报告 AudioSet 结果时，必须注明你使用的版本（下载时间或 Snapshot版本），否则无法公平对比。



### 4.1.2 干净的小型数据集：ESC-50 & UrbanSound8K

这些数据集通常加载到内存中即可跑通，适合验证算法原型。

| 数据集 | 类别数 | 样本量 | 特点 | 适用场景 |
| --- | --- | --- | --- | --- |
| **ESC-50** | 50 | 2,000 | 极其平衡，每类40个，人工精选，高信噪比 | 算法验证、小样本学习 (Few-shot) |
| **UrbanSound8K** | 10 | 8,732 | 城市噪声（引擎、钻孔、叫卖），切片来源同一录音 | 智慧城市、噪音监测 |

* **陷阱提示**：UrbanSound8K 的样本被分为了 10 个 Fold。**严禁**打乱所有文件随机划分！必须严格按照官方的 Fold 划分（Fold 1-9 训练, Fold 10 测试），因为同一个原始长录音被切成了多个片段，随机划分会导致严重的数据泄漏。

### 4.1.3 开放版权与全监督：FSD50K

* **来源**：FreeSound.org，采用 Creative Commons 协议（部分可商用）。
* **优势**：AudioSet 的高质量替代品。包含了约 51k 音频，且全部由用户上传并验证，标签质量远高于 AudioSet。
* **价值**：如果你担心 YouTube 数据的版权风险，FSD50K 是最佳的开源替代方案。

---

## 4.2 声学场景分类 (Acoustic Scene Classification - ASC)

任务定义：通过背景纹理识别录制地点（如：机场、地铁、公园）。

### 4.2.1 工业级标准：TUT Urban Acoustic Scenes (DCASE 系列)

* **核心挑战——设备失配 (Device Mismatch)**：
DCASE 竞赛不仅考分类，更考泛化。数据通常由 **高保真录音设备（Device A）** 和 **各种低端手机/GoPro（Device B, C, D...）** 录制。
* 模型往往在 Device A 上准确率 99%，在 Device B 上掉到 60%。


* **特征工程**：
相比于声事件关注“瞬态特征”，ASC 更关注“统计特征”和“长时纹理”。

### 4.2.2 广义场景理解：CochlScene

* **背景**：为了解决特定城市过拟合问题（例如：模型记住了伦敦地铁的报站声，而不是地铁的声学特征）。
* **设计**：从众包平台收集，强调跨城市、跨国家的场景泛化能力。

### 4.2.3 概念辨析图解：Event vs. Scene

```text
       (时间轴 Time) ->
      |---------------------------------------------------------|
Layer 1 (Events):   [   鸟叫 (Bird)   ]         [   脚步声   ]
Layer 2 (Events):         [   风声 (Wind) ................... ]
Layer 3 (Events):   [ 远处人声 ]
      |---------------------------------------------------------|
                           || (聚合/推断)
                           \/
Label (Scene):      [       公园 (Park / Nature)                ]

```

> **Rule of Thumb**：
> 在训练 ASC 模型时，**不要**试图去除背景噪音，噪音本身就是特征。但在训练 SEC (声事件) 模型时，背景噪音是干扰。

---

## 4.3 视频驱动的大规模音频：VGGSound & Audio-Visual

随着多模态模型的兴起，纯音频数据往往不够用了。

### VGGSound

* **构建哲学**：Visual-driven。如果画面中有“马在跑”，那么音频大概率是“马蹄声”。
* **规模**：超过 20 万个视频片段，300+ 类别。
* **关键优势**：
1. **视觉强相关**：相比 AudioSet，VGGSound 的音频和标签的相关性更强，因为它过滤掉了画面与声音不匹配的样本。
2. **鲁棒性**：包含了大量的“现实世界噪声”（In-the-wild），非常适合训练鲁棒的音频编码器。



---

## 4.4 垂直领域：人声、音乐与增强数据

通用模型在特定领域往往表现不佳，需要垂类数据补充。

### 4.4.1 非语义人声：VocalSound

* **内容**：笑 (Laughter)、哭 (Crying)、叹气 (Sigh)、咳嗽 (Cough)、喷嚏 (Sneeze) 等。
* **应用**：
* **情感计算**：结合文本情感分析，判断用户是“苦笑”还是“开心的笑”。
* **健康监测**：识别病理性咳嗽或呼吸困难声。



### 4.4.2 负样本神器：NonSpeech7k

* **存在意义**：主要为了辅助语音相关任务。
* **用法**：在训练 ASR 或 TTS 系统时，需要让模型知道“什么是**不是**人声”。NonSpeech7k 提供了经过精选的、容易与人声混淆的噪声（如动物叫声、乐器声）。
* **Rule of Thumb**：
> 训练 VAD (Voice Activity Detection) 模型时，正样本是 LibriSpeech，负样本一定要包含 NonSpeech7k，否则模型很容易把猫叫误判为人声。



### 4.4.3 音乐结构：MAESTRO & MusicNet

* **MusicNet**：多轨古典音乐，带乐谱对齐。
* **MAESTRO**：从国际钢琴大赛录制，包含 MIDI 和 Audio 的精准对齐（<3ms 误差），是钢琴转录（Transcription）的黄金标准。

---

## 4.5 进阶任务：声事件检测 (SED) 与强标签

从“有什么”进化到“在哪里”。

### 强标签 (Strong Labels)

数据不仅包含类别，还包含时间戳 `(onset, offset, label)`。

* **代表数据集**：DESED (DCASE Task 4), FSD50K (部分), AudioSet (部分子集包含强标签)。

### 评估指标的坑

SED 的评测比分类复杂得多，主要有两种标准：

1. **Segment-based Metrics**：把音频切成 1秒的小段，按段算 F1-score。这种方式对时间边界不敏感，较宽松。
2. **Event-based Metrics**：必须检测到正确的 Onset 和 Offset（允许例如 200ms 的公差）。如果一个 5秒的事件你检测成了两个 2秒的事件，在 Segment-based 里算对，在 Event-based 里算错（Double counting / Fragmentation）。

* **Rule of Thumb**：
> 论文中必须同时报告 Segment-based 和 Event-based F1。



---

## 4.6 本章小结

1. **数据金字塔**：
* **底座（预训练）**：AudioSet (规模最大，弱标签)。
* **中层（多模态/增强）**：VGGSound, FSD50K。
* **顶层（评测/验证）**：ESC-50, UrbanSound8K, TUT2017。


2. **标签的二元性**：处理 **Weak Labels** 需要 MIL (Multiple Instance Learning) 或 Attention Pooling；处理 **Strong Labels** 则可以使用更精确的 Frame-level Cross Entropy。
3. **场景 vs 事件**：分清是识别“前景对象”（Event）还是“背景环境”（Scene），决定了数据增强策略（Mixup 是否适用）。

---

## 4.7 练习题

### 基础题 (旨在巩固概念)

**Q1: AudioSet 的类别不平衡**
AudioSet 中 "Speech" 和 "Music" 的样本量超过 100 万，而 "Toothbrush"（牙刷声）可能只有几百个。
在训练模型时，如果不做处理会发生什么？请列举至少两种解决方法。

<details>
<summary>点击展开答案/提示</summary>

**提示**：
机器学习中的长尾分布（Long-tail）问题。

**参考答案**：

* **后果**：模型会极度偏向头部类别（Speech/Music），对尾部类别（牙刷）的召回率几乎为 0。模型可能学会了“只要猜 Music 准确率就很高”的惰性策略。
* **解决方法**：
1. **重采样 (Weighted Sampling)**：在 DataLoader 中，增加尾部类别样本被采样的概率（Upsampling），或减少头部类别的采样（Downsampling）。
2. **损失函数调整 (Focal Loss / Class-balanced Loss)**：在计算 Loss 时，给样本少的类别更高的权重，让模型更关注难例。



</details>

**Q2: 弱标签的时间定位**
你只有一个弱标签数据集（标签：Bird），没有时间戳。你训练了一个分类模型。如何利用这个模型大概推断出鸟叫发生的时间段？

<details>
<summary>点击展开答案/提示</summary>

**提示**：
思考模型内部的 Attention 权重或 CAM (Class Activation Mapping)。

**参考答案**：
利用 **CAM (Class Activation Mapping)** 或 **Attention Weights**。
如果模型包含一个时间轴上的 Attention Pooling 层，可以提取 Attention 权重热力图。权重高的时间帧通常对应声音发生的时间。虽然不如强标签准确，但能提供粗略的定位。

</details>

**Q3: 交叉验证的陷阱**
小明使用 UrbanSound8K 训练模型，他将所有 8000 个文件打乱，随机抽取 80% 训练，20% 测试，得到了 99% 的准确率。但实际部署后效果很差。为什么？（请用“数据泄漏”解释）

<details>
<summary>点击展开答案/提示</summary>

**提示**：
UrbanSound8K 的文件命名通常包含来源 ID。

**参考答案**：
UrbanSound8K 的很多样本是**同一个长录音切分出来的片段**。
如果随机打乱，切片 A（0-4秒）进了训练集，切片 B（4-8秒）进了测试集。它们拥有完全相同的背景噪音和麦克风特征。模型实际上是在做“录音匹配”而不是“声音分类”。
**正确做法**：必须按官方提供的 Fold 划分，或根据 metadata 中的 `fsID` (FreeSound ID) 划分，确保同一来源的所有切片都在同一边。

</details>

### 挑战题 (开放性思考与工程设计)

**Q4: 设计“枪声检测”系统的抗干扰数据**
你需要为城市安防设计枪声检测系统。除了收集真的枪声（正样本），你需要收集什么类型的“强对抗”负样本（Hard Negatives）？请从频谱相似度角度分析。

<details>
<summary>点击展开答案/提示</summary>

**提示**：
枪声的声学特征是：短时、高能量、冲击力强。生活中还有什么声音也是这样的？

**参考思路**：
需要收集具有**脉冲（Impulsive）特征**的声音：

1. **摔门声** (Door slam)。
2. **建筑工地打桩声 / 气钉枪** (Jackhammer / Nail gun)。
3. **鞭炮 / 烟花** (Fireworks) —— 这是最难区分的。
4. **汽车回火** (Car backfire)。
5. **重物掉落**。
**工程策略**：在训练中，不仅要把这些标记为 Negative，最好使用 **Contrastive Learning (对比学习)** 专门拉大枪声与这些相似声音在特征空间的距离。

</details>

**Q5: 真实世界的数据漂移 (Data Drift)**
你用 2017 年的 TUT 数据集训练了一个地铁场景分类器。2024 年部署到某城市地铁，发现准确率很低。除了设备原因，还有什么“声景漂移”的因素？

<details>
<summary>点击展开答案/提示</summary>

**提示**：
地铁里的声音内容随时间变了吗？报站？车型？乘客行为？

**参考思路**：

1. **报站系统更新**：提示音、语音播报员变了（这是非常强的过拟合特征）。
2. **车型更替**：新列车的电机声、刹车声、风噪可能比旧列车小得多。
3. **乘客行为变化**：比如现在更多人戴耳机不说话，或者手机外放刷短视频的声音变多了（这在 2017 年的数据集里可能很少）。
**启示**：声学场景不是静态的，需要持续收集新数据进行 Continual Learning。

</details>

**Q6: 构建合成数据集 (Scaper)**
如果真实数据不够，你需要用 Scaper 工具合成声景。给定背景（公园风声）和前景（狗叫），你会如何设置 **SNR (信噪比)** 分布，以保证模型既能学到特征，又足够鲁棒？

<details>
<summary>点击展开答案/提示</summary>

**提示**：
不能全是清晰的，也不能全是听不见的。

**参考思路**：
应该采用 **动态范围的 SNR 分布**，通常服从高斯分布或均匀分布：

1. **范围**：设置 SNR 从 -5dB（声音被淹没）到 +20dB（声音极其清晰）。
2. **课程学习 (Curriculum Learning)**：在训练初期，多给高 SNR (+10dB ~ +20dB) 的样本，让模型先学会“狗叫长什么样”。在训练后期，增加低 SNR (-5dB ~ 0dB) 样本，强迫模型在噪声中提取特征。
3. **多样性**：不仅改变音量，还要给前景事件加随机的 Reverb (混响) 和 Pitch Shift (变调)。

</details>

---

## 4.8 常见陷阱与错误 (Gotchas)

### 1. 盲目对齐采样率

* **错误操作**：AudioSet 的数据是 44.1kHz 的，但你用的预训练模型（如 AST 或 PANNs）是基于 16kHz 或 32kHz 训练的。你没有做降采样直接喂进去，或者强行把 16kHz 数据插值成 44.1kHz。
* **后果**：频谱特征错位（频率轴压缩或拉伸），模型完全失效。
* **调试技巧**：永远检查你的 Pre-processing pipeline 中的 `target_sr` 与模型预训练时的设置是否一致。

### 2. 忽视静音 (Silence) 的破坏力

* **错误操作**：在训练 SED（检测）模型时，将长段录音中的静音部分全部剪掉，只拼接有事件的片段进行训练。
* **后果**：模型学会了“任何时候都有声音发生”，导致在真实场景中（大部分时间是静音）产生极高的 False Positive Rate（虚警率）。
* **Correct Way**：必须保留一定比例的纯静音或纯背景噪音片段作为“Null”类进行训练。

### 3. Log-Mel Spectrogram 的参数地狱

* **陷阱**：不同的论文使用的 STFT 参数不同（Window size, Hop length, Mel bins）。
* 例如：ASR 常用 25ms window, 10ms hop。
* 但在音乐或环境音中，为了捕捉低频细节，有时会用更长的 window (40ms+)。


* **建议**：如果你要复现某篇论文或使用某个预训练模型，**必须** 100% 复制它的声学特征提取参数。差一点点（比如 f_min 从 0 变成 20），结果可能天差地别。

### 4. 混淆“多标签”与“多分类”

* **错误**：对 AudioSet 使用 Softmax 激活函数和 CrossEntropy Loss。
* **原因**：AudioSet 是 **多标签 (Multi-label)** 的。一段音频可以同时是“Music”和“Speech”。
* **Correct Way**：输出层必须用 **Sigmoid** 激活，Loss 必须用 **Binary Cross Entropy (BCE)**（针对每个类别独立计算）。
