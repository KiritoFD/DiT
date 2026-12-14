# **书法专业先验：从 Writer ID 走向 Writer Knowledge**

可以，而且我认为这比单纯训练一个八分类 ResNet，再将分类 CE 接入生成器，更有研究价值。

查阅故宫博物院、台北故宫博物院的藏品说明、碑帖技法资料，以及书法生成相关论文后，我倾向于将原来的方案升级为 **Knowledge-Guided S4（KG-S4，书法知识引导生成）**。

传统书法中，至少存在五个不同层次的知识：

| 书法理论 | 研究对象             | 对当前项目的价值   |
| ---- | ---------------- | ---------- |
| 笔法   | 起笔、行笔、收笔、提按、转折   | 非常高        |
| 结体   | 字内空间、疏密、中宫、重心、欹正 | 非常高        |
| 笔势   | 笔画方向、曲直、呼应、牵丝连带  | 非常高        |
| 墨法   | 浓淡、枯润、飞白、墨色变化    | 中高，受数据清洗影响 |
| 章法   | 字间关系、行气、整体布局     | 当前单字生成暂不适用 |

故宫出版的名碑法帖技法系列，本身就是按照基本点画、偏旁部首、用笔及结体特征组织书法知识的。大都会艺术博物馆的书法研究也明确区分了楷书的独立点画结构，以及行、草书的简化和连带。

[image](https://www.google.com/s2/favicons?domain=https://www.dpm.org.cn\&sz=32)

故宫博物院+2



这实际上为我们提供了一种很自然的深度学习设计思路：**局部笔画特征学习 + 部件关系学习 + 全局结体学习。**

但我不建议直接规定颜真卿必须粗、苏轼必须扁、宋徽宗必须细。专业知识应该告诉模型**观察什么、在哪个尺度观察、哪些书家之间应该如何比较**；具体数值与变化范围则应该从十万张数据中学习。

## **一、八位书家的专业风格知识**

### **1. 楷书组：颜真卿、欧阳询、宋徽宗、王羲之**

这四位书家特别适合做同字、同书体的对比研究。因为他们都写楷书，但笔法和结体存在明显差异。

| 书家  | 代表作品                | 用笔特点              | 结体特点                  |
| --- | ------------------- | ----------------- | --------------------- |
| 颜真卿 | 《多宝塔碑》《颜勤礼碑》《麻姑仙坛记》 | 浑厚有力，提按明显，笔画较为饱满  | 端庄雄伟，成熟时期更加开张         |
| 欧阳询 | 《九成宫醴泉铭》《化度寺碑》      | 方整劲健，方圆兼备，转折严谨    | 中部紧凑，主笔伸展，稳中寓险        |
| 宋徽宗 | 《楷书千字文》《秾芳诗帖》       | 细劲挺拔，起收笔特征突出，撇捺锋利 | 疏朗舒展，骨架清晰             |
| 王羲之 | 《乐毅论》《黄庭经》等传本       | 晋人笔意，楷法中保有自然变化    | 不宜完全套用唐楷法度，具体特征需分传本统计 |

颜真卿的早期《多宝塔碑》和后期《麻姑仙坛记》存在明显的风格演变；欧阳询的笔法也不是简单的方折，《九成宫》的部分撇捺与弯钩具有圆转特征。徽宗瘦金体则特别强调细线与锋芒。

[image](https://www.google.com/s2/favicons?domain=https://www.dpm.org.cn\&sz=32)

故宫博物院+4



[多寶塔碑｜唐｜顏真卿｜二玄社中國法書選（三十八） - 每日頭條](https://images.openai.com/static-rsc-4/XHfTOrbp3fKdWJA0NtJlA-mF0yWvd3Vb83iMScPgYrPQzeXjsQHDrNfhAmcYjnA-1OeIFPkWEhJC3VsnXxGjHskma8KEYPpUiD2TKdc8SwGEtksHXBDFue9SmPqRUC7_zcxHmO8zRXYbYccFfSp8h8EDnYnAfvkJVub-WfQcxeQ?purpose=inline)

**颜真卿**

《多宝塔碑》

[唐歐陽詢九成宮醴泉銘宋拓本　冊 - 故宮](https://images.openai.com/static-rsc-4/vBxodpjn-jEG5obVB1jryJHirBt-ZppjmOKfDisDvap8pQKg8vpI2sffaKDUVwrg1yuwklaLts7CTacO3HBbiIqePGNHAUHfp8qLCvF7PK18QeMR8Ln4eZ5OQiEWrCRo1VIRanLqI0gFs39LX0TsfnTts3EulCVoBTZcZwQNZ0Y?purpose=inline)

**欧阳询**

《九成宫醴泉铭》宋拓本

[宋徽宗《瘦金书千字文》 - 书法作品高清大图下载 - 集古作网](https://images.openai.com/static-rsc-4/cDZocrm362BsUSBKGaSYj5FeW2CxQapt0o45iwCwsRM0Z2z3WXuhv6eNZWn6rJUtoV5aIVbJzJL_ffemgNito6E0j4krJBti72OzH8UACsTJK1WWKWmpDJOuPd-LRnLL_bNsUvq5prVqKv46Kw4zhUoLNw4e8RteJMJDXS6LkOI?purpose=inline)

**宋徽宗**

《楷书千字文》

对于生成器来说，颜真卿与宋徽宗之间的区别，并不只是笔画平均宽度，而是**笔画不同部位的宽度变化规律、端部形态和字内空间的组织方式**。

例如，瘦金体的主干很细，但收笔处可以明显增厚。如果简单使用 Ink Ratio Loss 让整个字变细，就可能恰好破坏瘦金体的典型用笔。

### **2. 行书组：王羲之、苏轼、黄庭坚、米芾**

[古代著名书法家《王羲之尺牍29帖》图片大全，值得收藏_行书](https://images.openai.com/static-rsc-4/MXvvQmchFXSNYyHoUpglIsK6BxGJbrPOxSrQnEfCinXomCbFOG4lX8mJ0DHuD5lq-9ofJeoJMrOloK9v-SCvNKa08HbXqtPwehA-1uAMdO1x_kF-Cp9WCM7nOQhhnj5ugG977LeiZJXBG1i2kLVZS_1iWp6sJ2apkm1zT-LG3Qw?purpose=inline)

**王羲之**

[苏轼最好的一幅行书，惊艳世间900多年，现成台北故宫镇馆重宝](https://images.openai.com/static-rsc-4/mspr4a7WNUkDiGDo9JEz0cyozCmoQZNo55KaWqDYUWZxKttvo5S3QuaMmsMFBZf6otrVZUrJMt4xdB1jvA7u4jVfi9om2Hu8MfpaIiXQJmUYns5BBHAh0e2iuK3QJW-UjJ5LXlRJh4-g9yri8liMKQ4D23paOeet9T72SgLXrww?purpose=inline)

**苏轼**

[清水雅集－故宮書畫新媒體藝術展](https://images.openai.com/static-rsc-4/lUVOKh-8ZjNo_A3BLVsqwLrE3dYDFZKmECHylv4XJFukNmFIXKy1vG-EYhJMqg6pmPi6W7vU0vFH01ispqtxDTxsC2_w3E0QRnv9cm8r4Dr6z5rwRHc2p2UED-MhjSL1poFBiimKtpDr4hA3fHW1k_BHzJbnZM9aaTZFk_jjtGI?purpose=inline)

**黄庭坚**

[米芾行书《苕溪诗》卷 - 书法作品高清大图下载 - 集古作网](https://images.openai.com/static-rsc-4/hU7HhAzqn_9c6riJ6uzY3qHbNQI_dgBMIK6Kw-MeyESvxzB3SQLfpEBjAfDHEcaybaD8ykwDqk_Y5pf0cNJ_osM5QKv_tzmMAdUWoBmX9s7zLtgaJzV4vSM-Q5iAQVXwMQbbi2Sh4CYCILbadWCV2xqv-Pm8g6W2t8UtOprny3M?purpose=inline)

**米芾**

| 书家  | 代表作品              | 专业风格特征                  | 优先建模方向          |
| --- | ----------------- | ----------------------- | --------------- |
| 王羲之 | 《快雪时晴帖》《平安帖》《奉橘帖》 | 圆润劲健，提按变化自然，牵丝灵巧，姿态协调   | 笔画过渡、曲率、连带      |
| 苏轼  | 《黄州寒食帖》《前赤壁赋》     | 线条厚实，墨色浓重，结体开阔，欹侧富于变化   | 线宽、重心、横纵比例      |
| 黄庭坚 | 《松风阁诗帖》《诸上座帖》     | 中部紧密、长笔外展，笔势有明显顿挫       | 中宫、长笔、放射状结构     |
| 米芾  | 《蜀素帖》《苕溪诗帖》       | 浓纤兼备，出锋方向丰富，提按变化灵活，结体欹侧 | 方向与线宽的联合分布、端部形态 |

上述描述可以从各自代表作品的馆藏研究中得到支持。尤其是《松风阁诗帖》的长撇大捺、米芾《苕溪诗帖》的正侧藏露变化，以及王羲之不同尺牍间的风格差异，都很适合转化为局部特征研究。

[image](https://www.google.com/s2/favicons?domain=https://digitalarchive.npm.gov.tw\&sz=32)

故宮+5



黄庭坚可能是目前八位书家中，最值得引入**结体空间先验**的书家；米芾则特别适合研究**方向与笔画形态的局部先验**。

### **3. 草书组：怀素**

[國立故宮博物院>精選賞析>自敘帖](https://images.openai.com/static-rsc-4/VEc90lvs0xCYlgmn4vciwi_mON9jxVHQPinG_YG59fNMZqoZ6HETPLoX2rhoDzLuEk1Y3V6hRIOgK4X911LYHQqoLovt2WZJWd1VcejQ9NyI44rybm2WF-WXYh0Z8OyF4sO5E5cNmdcvsAiVAsjjwmYTUH8b7j4OeUMXoGgnjJw?purpose=inline)

**怀素 · 《自叙帖》**

圆转流动，笔画细劲，笔势连绵，草法变化丰富。其书法中的省笔、合笔和连带，与楷书的逐笔完整是不同的结构规律。

台北故宫博物院藏《自叙帖》局部

怀素的特点在于使转、连绵和狂草结构，而不能简单理解为不规则书写。台北故宫对《自叙帖》的介绍尤其强调细劲线条、连续笔势和圆转变化。

[image](https://www.google.com/s2/favicons?domain=https://digitalarchive.npm.gov.tw\&sz=32)

故宮+1



这对当前 S4 有一个重要启示：

**不能用楷书标准骨架去严格约束怀素的草书笔画。**

草书中可能存在合法省笔、合并及异形，而你们此前使用的 Frag、Skeleton IoU、OCR 等指标，很容易把合法草法与生成错误混淆。

对于怀素，应加强草法结构、曲线连续性与合法异形学习，而不是简单要求每一笔都与 STD 对齐。

## **二、如何将书法理论转化为数学先验？**

我建议构建一套 **Calligraphy Attribute Space（书法属性空间）**，将书法家的专业风格知识落实为四组可以计算的属性。

\\[ A(x)= [A\_{\mathrm{brush}}, A\_{\mathrm{structure}}, A\_{\mathrm{flow}}, A\_{\mathrm{ink}}] \\]

不需要一开始就做几百维复杂特征。建议第一版控制在 32–64 维，并保留局部空间信息。

### **1. 笔法先验：笔画内部的宽度变化**

概念示意，非真实书家笔画。静态图片通常不能可靠判断两个端部中的哪个是真正的起笔。

定义墨迹区域 \\(M\\)，骨架 \\(S\\)，距离变换 \\(D_M\\)。

笔画在骨架位置 \\(p\\) 处的局部宽度近似为：

\\[ r(p)=2D_M(p) \\]

相比全图墨量，更有意义的是：

| 属性                | 所表达的书法特征  |
| ----------------- | --------- |
| Width P10/P50/P90 | 细笔与粗笔的分布  |
| Width CV          | 粗细变化程度    |
| 横向/纵向笔画宽度比        | 横竖用笔差异    |
| 端部/中段宽度比          | 顿笔、收束、锋芒  |
| 沿骨架宽度变化率          | 提按变化的视觉代理 |
| 端部尖锐度             | 尖锋与圆钝差异   |

例如对宋徽宗，不应该只使用 \\(r(p)\\) 的均值，而应该关注端部与主干宽度比：

\\[ R\_{\mathrm{terminal}} = \frac{\overline r\_{\mathrm{terminal}}} {\overline r\_{\mathrm{shaft}}+\epsilon} \\]

可以检验瘦金体是否存在稳定的细主干与特征性端部之间的对比。

### **2. 结体先验：中宫、外拓、欹正、疏密**

抽象结体示意，不代表三位书家实际书写的汉字。

可以将归一化后的字形划分为中心区域与外围区域。

例如：

\\[ R\_{\mathrm{center}} = \frac{\sum\_{p\in\Omega_c}M(p)} {\sum\_{p\in\Omega}M(p)+\epsilon} \\]

但这个指标只能作为中宫的粗略代理。更合理的做法是同时在骨架上测量中心密度、长笔伸展和部件之间的空间关系。

建议构造以下属性：

| 属性    | 数学表达或计算方法                 |
| ----- | ------------------------- |
| 字形宽高比 | Bounding box aspect ratio |
| 中宫收紧度 | 中心区域骨架密度                  |
| 外围伸展  | 骨架到中心的径向距离分布              |
| 长笔突出度 | 长骨架段长度分位数                 |
| 欹侧程度  | 墨迹二阶矩、主轴角度                |
| 布白分布  | 4×4 或 8×8 空间墨迹分布          |
| 部件疏密  | 部件内部密度及部件间距               |

黄庭坚与欧阳询都可能表现出某种中宫紧密，但黄庭坚的长笔外展、欹侧和行书笔势又明显不同。

因此，真正有意义的是**属性组合与局部空间关系**，而不是单个属性阈值。

### **3. 笔势先验：方向、曲率、连续性**

沿骨架弧长 \\(u\\) 定义切线方向 \\(\theta(u)\\)，曲率为：

\\[ \kappa(u)= \left|\frac{d\theta(u)}{du}\right| \\]

然后统计：

- 方向分布与方向熵。
- 曲率分布与高曲率位置。
- 长连续曲线比例。
- 端点和分叉点的空间分布。
- 局部方向与线宽联合直方图。

这些特别适用于怀素、王羲之与米芾。

需要明确：我们处理的是静态图片。由图片推断的是笔势的视觉代理，而不是真实的书写速度、笔压或书写顺序。后者需要动态笔迹数据才能可靠获得。

## **三、建立八书家的先验属性矩阵**

我建议建立如下知识矩阵，用于决定每位书家重点学习哪些属性。

### **八书家专业先验关注矩阵**

3 表示重点研究，2 表示重要，1 表示辅助。数值是研究优先级，不是实际书风强度或实验结果。

我不建议把上面这张表直接作为网络的输入数值。

八位书家的知识不应该被粗糙地编码成几个 one-hot 属性，而应当用于指导特征提取、样本配对和统计分布估计。

例如：

| 书家  | 最值得学习的先验组合          |
| --- | ------------------- |
| 颜真卿 | 笔画厚度 + 提按 + 开张程度    |
| 欧阳询 | 中宫 + 主笔伸展 + 方圆转折    |
| 宋徽宗 | 细主干 + 特征性端部 + 细笔完整性 |
| 王羲之 | 自然曲率 + 提按过渡 + 牵丝    |
| 苏轼  | 墨迹饱满度 + 横纵比例 + 欹侧   |
| 黄庭坚 | 中宫收紧 + 长笔外展 + 方向分布  |
| 米芾  | 多向出锋 + 局部粗细变化 + 欹侧  |
| 怀素  | 连续曲线 + 圆转 + 合法草书拓扑  |

## **四、你们仓库其实已经有部分先验实现**

我进一步检查了 GitHub，发现这些方向并不是完全从零开始。

| 已有模块                                                                                                                            | 已实现能力                      | 本次建议         |
| ------------------------------------------------------------------------------------------------------------------------------- | -------------------------- | ------------ |
| [brush/attributes.py](https://github.com/KiritoFD/DiT/blob/main/src/unet/brush/attributes.py?utm_source=chatgpt.com)            | 线宽 P20/P50/P80、墨色、边缘软度，共五维 | 扩展为书法属性库     |
| [brush/runtime.py](https://github.com/KiritoFD/DiT/blob/main/src/unet/brush/runtime.py?utm_source=chatgpt.com)                  | 书家属性分布与条件采样                | 后续复用         |
| [eval/style/brush.py](https://github.com/KiritoFD/DiT/blob/main/src/eval/style/brush.py?utm_source=chatgpt.com)                 | 笔法统计距离 BSD                 | 作为独立的解释性指标   |
| [writer_style_geometry.py](https://github.com/KiritoFD/DiT/blob/main/src/model/writer_style_geometry.py?utm_source=chatgpt.com) | Geometry、Brush 双分支编码       | 可作为新分类器的结构参考 |

其中 `writer_style_geometry.py` 已经将书法特征分为两部分：

- Geometry：保留 4×4 空间特征。
- Brush：聚合多尺度特征的均值和方差。

这个设计实际上与传统书法中的**结体与用笔分离**相当接近。

不过，旧模块中的一些计算需要修正：

1. 局部方向最好使用骨架切线拟合或局部 PCA，而不是直接使用骨架灰度梯度。
2. 曲率计算应正确处理角度的周期性，避免把 179° 到 0° 的变化误认为剧烈转折。
3. 方向×线宽直方图不能只按每张图片自身的 P95 归一化，否则会丢失书家间的绝对线宽差异。
4. 原飞白计算只在阈值筛选后的墨迹骨架上统计亮像素，不能完整反映真实飞白，应重新设计。

另外，你们历史 E-G 审计有一个非常重要的负结果：仅使用 20 维墨量、宽度和布局特征，书家验证 AUC 只有 49.35%，接近随机。

所以不能认为加入这些人工统计量，就一定可以准确识别书家。**先验应该辅助深度特征学习，而不应该替代深度特征。**

## **五、分类器如何引入书法先验？**

我建议把原先的 ResNet18 改成一个 **Brush–Structure WriterNet**。

### **5.1 三分支网络**

三个分支可以共享同一个 ResNet18 backbone，不需要真的训练三个 ResNet。

具体设计：

| 分支        | 使用的特征       | 提取方式                   |
| --------- | ----------- | ---------------------- |
| Global    | Stage 4     | Global Average Pooling |
| Brush     | Stage 1/2/3 | 墨迹区域内局部特征均值、方差         |
| Structure | Stage 2/3/4 | 4×4 Spatial Pooling    |
| Fusion    | 三者拼接        | MLP → 256D             |

Brush 分支负责学习起收笔、线宽和局部纹理；Structure 分支负责学习结体和空间布局；Global 分支保留普通深度分类器的自由表达能力。

计算量依然主要来自一个 ResNet18。

### **5.2 增加专业属性辅助监督**

对于十万张图像，我们完全可以先离线提取书法属性：

\\[ a_i=A(x_i) \\]

然后让分类器在识别书家的同时预测这些属性。

\\[ \hat a_i=H\_{\mathrm{attr}}(E\_\phi(x_i)) \\]

例如让 Brush 分支预测线宽分布、端部形态、局部曲率；Structure 分支预测中宫密度、外展程度、宽高比、重心与布白。

分类器损失修改为：

\\[ \boxed{ \mathcal L_C= \mathcal L\_{\mathrm{CE}} +0.2\mathcal L\_{\mathrm{rank}} +0.1\mathcal L\_{\mathrm{attr}} } \\]

其中：

\\[ \mathcal L\_{\mathrm{attr}} = \frac{ \sum\_{i,j}m\_{ij} \operatorname{Huber}(\hat a\_{ij}-a\_{ij}) }{ \sum\_{i,j}m\_{ij}+\epsilon } \\]

\\(m\_{ij}\\) 是有效性掩码。

例如，一个字只有极少量笔画，就可能无法可靠计算曲率分布，此时对应属性不参与 loss。

这些权重是初始建议，属性需要先标准化，再检查实际梯度。

### **5.3 为什么不直接拼接手工属性？**

有三种可能的引入方式：

| 方法            | 优点           | 缺点           |
| ------------- | ------------ | ------------ |
| 手工属性直接拼接给分类器  | 简单、可解释       | 容易依赖粗细、墨量等捷径 |
| 属性直接替代图像特征    | 计算便宜         | 表达能力明显不足     |
| **属性作为多任务监督** | 引导深度特征学习专业知识 | 需要离线属性标签     |

我最推荐第三种。

我们希望分类器不是直接根据“宋徽宗很细”这一条规则判断，而是在深度表征中保留和学习瘦金体的笔画主干、端部及结体之间的复杂关系。

这样训练完成后，整个分类器仍然只需要输入图像，便于接入 S4 的可微分训练链。

## **六、最重要的先验：去除汉字自身结构的影响**

这是整个方案中，我认为最有研究价值的部分。

假如我们直接统计颜真卿和宋徽宗所有字的平均宽高比，这个统计可能没有意义。

如果颜真卿的数据中“国、田、日”比较多，而宋徽宗的数据中“川、木、千”比较多，那么两位书家的宽高比差异可能主要来自字符内容。

你们此前的 DINO 特征分析已经发现，字符主效应占 93.9% 的特征平方能量，书家全局均值只占 0.5%。虽然该数字不是普适定律，但足以说明这里的内容干扰非常严重。

### **6.1 Character-Conditioned Style Residual**

设属性向量为：

\\[ a(x\_{w,c,s}) \\]

其中 \\(w\\) 表示书家，\\(c\\) 表示字符，\\(s\\) 表示书体。

我们希望分离：

\\[ a(x\_{w,c,s}) = \underbrace{\mu\_{c,s}}\_{\text{字符与书体}} + \underbrace{\delta\_{w,s}}\_{\text{书家总体风格}} + \underbrace{\eta\_{w,c,s}}\_{\text{书家特有写法}} + \epsilon \\]

先利用多书家共字数据估计字符基线：

\\[ \mu\_{c,s} = \frac{1}{|\mathcal W\_{c,s}|} \sum\_{w\in\mathcal W\_{c,s}} \overline a\_{w,c,s} \\]

这里应先计算每位书家的属性均值，再在书家间平均，避免图片多的书家主导基线。

然后计算：

\\[ \boxed{ r(x\_{w,c,s})=a(x\_{w,c,s})-\mu\_{c,s} } \\]

得到相对于同字同体平均形态的书家残差。

例如下面是一组完全假设的数据：

### **以同一个「山」字的线宽为例**

假设性归一化线宽，仅用于解释残差计算

颜真卿

+0.35

王羲之

+0.02

欧阳询

-0.02

宋徽宗

-0.35

中心线表示同字基线。正负值表示相对于该字基线的属性偏移。

如果我们对数千个共字都做这样的计算，就有机会获得真正具有解释力的八书家风格分布。

### **6.2 如何解决缺少共字的问题？**

对于共字不足的情况，可以使用三级回退机制：

| 数据支持            | 属性参考                |
| --------------- | ------------------- |
| 同字、同书家、同书体样本足够  | 精确字格分布              |
| 有同字同体，但目标书家数据稀少 | 书家残差与同字基线组合         |
| 未见字符            | 同书体、相似结构或笔画复杂度的属性分布 |
| 缺乏可靠参考          | 不启用该项先验 loss        |

不能对每个未见字都强制使用由书家全局均值得出的先验。

特别是你们之前已经有 Writer×STD 几何预测收益不明显的历史实验。因此，这次要先实测属性残差是否能够跨字符预测，而不是假设它一定成立。

## **七、生成器如何引入这些先验？**

可以从三个不同层次引入。

| 方式             | 修改程度      | 推荐优先级 |
| -------------- | --------- | ----- |
| 作为生成 loss      | 不修改 S4 结构 | 第一    |
| 作为 Writer 条件属性 | 增加少量参数    | 第二    |
| 作为笔画级空间控制图     | 增加结构条件    | 第三    |

对于目前3090、30K训练预算，我建议第一轮主要做第一种。

### **7.1 知识增强 Writer Classification Loss**

原先使用普通 ResNet18 分类器：

\\[ \mathcal L\_{\mathrm{writer}} = \operatorname{CE}(C(\hat x),w) \\]

现在换成包含笔法与结体监督的 WriterNet。

生成器训练方式不需要改变：

\\[ \hat z_0=z_t-tv\_\theta \\]

\\[ \hat x=D(\hat z_0) \\]

\\[ \mathcal L\_{\mathrm{writer}} = \operatorname{CE}(C\_{\mathrm{KG}}(\hat x),w) \\]

尽管形式还是 CE，但分类器的深度特征已经被书法专业属性约束过，因此其反向梯度可能更关注有意义的笔法和结体区别。

这是最简单、最值得优先验证的方案。

### **7.2 Attribute Distribution Loss**

进一步，可以直接监督生成图的专业属性。

但不要要求所有颜真卿的字都达到同一个线宽，也不要要求每个苏轼的字都具有相同的宽高比。

应当学习一个书家属性的合理分布区间。

### **分布区间约束，而非单点约束**

生成属性值

### **1.07**

处于合理区间，不施加额外惩罚

**Loss = 0.0000**

区间为演示值。实际属性范围由训练集估计，按字符和书体条件化。

例如从真迹中得到某个属性的 10% 和 90% 分位数：

\\[ [q\_{0.1}^{w,c,s},q\_{0.9}^{w,c,s}] \\]

生成属性超出合理范围时才施加惩罚：

\\[ \mathcal L\_{\mathrm{prior}} = \sum_j\omega_j \left( [l_j-\hat a_j]\_+^2 + [\hat a_j-u_j]\_+^2 \right) \\]

其中 \\(l_j,u_j\\) 分别为合理区间的下界和上界。

这比直接最小化属性与均值之间的 MSE 更适合书法生成，因为书家风格本身存在多样性。

### **7.3 哪些属性可以直接反向传播？**

注意，传统的二值化、骨架提取、EDT、连通域分析，大部分不能直接通过 PyTorch 反向传播。

因此分成两个系统：

| 属性   | 离线精确统计         | 生成训练可微代理                 |
| ---- | -------------- | ------------------------ |
| 线宽   | Skeleton + EDT | 多尺度软形态学响应                |
| 墨量   | 二值墨迹           | Soft Ink Mass            |
| 中宫   | 骨架中心密度         | Soft Spatial Pooling     |
| 重心   | 墨迹坐标均值         | 加权空间矩                    |
| 方向   | 骨架切线拟合         | Sobel / Structure Tensor |
| 曲率   | 骨架曲线拟合         | 冻结属性预测头                  |
| 端点形态 | 骨架端部局部测量       | 冻结 BrushNet              |
| 草书拓扑 | 骨架图与人工核验       | 后续独立研究                   |

第一轮推荐使用分类器的 Attribute Head 作为可微分属性预测器，同时保留少量直接可微的物理属性用于交叉验证。

不需要在每个 GPU step 中运行 `scipy` 或 `skimage`。

## **八、一个很适合你们 pair110 的新目标：Writer Attribute Delta Loss**

我认为这个方向甚至比直接的 Attribute Loss 更有潜力。

因为你们的 pair110 已经具备同字同体跨书家的配对训练机制。

假设有同样的“山”字：

\\[ x\_{\mathrm{颜}},\quad x\_{\mathrm{欧}} \\]

真实书法属性差异为：

\\[ \Delta a\_{\mathrm{real}} = A(x\_{\mathrm{颜}}) - A(x\_{\mathrm{欧}}) \\]

生成器预测的两张图像为：

\\[ \hat x\_{\mathrm{颜}}, \quad \hat x\_{\mathrm{欧}} \\]

那么：

\\[ \Delta a\_{\mathrm{gen}} = A(\hat x\_{\mathrm{颜}}) - A(\hat x\_{\mathrm{欧}}) \\]

直接监督：

\\[ \boxed{ \mathcal L\_{\Delta a} = \operatorname{Huber} ( \Delta a\_{\mathrm{gen}} - \Delta a\_{\mathrm{real}} ) } \\]

这种方式的好处是，不仅要求生成的字像目标书家，还要求生成器能复现不同书家之间真正存在的差异。

例如：

- 颜真卿与宋徽宗的线宽和端部差异。
- 黄庭坚与苏轼的中宫与长笔外展差异。
- 米芾与王羲之的提按和方向变化差异。

你们已有 Δv Loss，是在 latent velocity 空间监督书家差异。

这个新目标可以在**可解释书法属性空间中监督书家差异**。

两者相当互补：

\\[ \mathcal L\_{\Delta v} \longrightarrow \text{生成动力学差异} \\]

\\[ \mathcal L\_{\Delta a} \longrightarrow \text{书法专业属性差异} \\]

建议优先使用同字、同体、来源可靠的真实配对，并以多真迹平均差异作为参考，而不是要求所有生成图都严格复刻某一张真迹。

训练时可复用两个真实 latent 和共享噪声来构造单步预测；最终仍然必须使用同起始纯噪声的完整 Writer-Swap 实验来检验可控性。两种实验不能混为一谈。

## **九、能否把专业先验直接作为生成条件？**

也可以。

现在 S4 的 Writer 表示是可学习的 32 维参数。

可以将其扩展为：

\\[ e_w= \underbrace{e_w^{\mathrm{learned}}}\_{\text{自由风格表示}} + \underbrace{P(a\_{w,s})}\_{\text{专业先验}} \\]

其中 \\(a\_{w,s}\\) 是根据该书家和书体的训练图像统计出的属性向量，\\(P\\) 是可学习投影网络。

可以使用零初始化残差：

\\[ e_w'=e_w+\gamma P(a\_{w,s}) \\]

初始化 \\(\gamma=0\\)，使模型初始行为与原 S4 一致。

但我不建议本轮30K就启用这个模块。

因为对于固定的八位书家，网络原本就拥有可学习的 Writer ID。在给定 Writer 和 Script 后，再添加固定的属性向量，并没有引入新的样本级信息。

它可能提供有价值的归纳偏置，但未必真正增加模型能力。

如果以后希望用户控制颜体的厚重程度、黄庭坚的长笔伸展程度、米芾的欹侧程度，属性条件的价值就会更大。

### **未来可控书风条件示意**

黄庭坚

笔画厚度

45

端部锋利度

55

中宫紧密度

85

长笔伸展

95

欹侧程度

75

笔势连贯性

70

恢复示意预设以上数值是交互概念示意，并非八位书家的实测属性，也未连接生成模型。实际控制范围必须根据真实作品分布确定。

## **十、3090 上的最终实验方案如何调整？**

基于以上研究，我建议对上一轮的训练方案做如下修订。

### **Stage 0：书法先验属性库**

对现有全部图像进行离线属性提取。

| 属性组     | 建议维度 |
| ------- | ---- |
| 笔画宽度与提按 | 10   |
| 方向与曲率   | 8    |
| 端部与连续性  | 8    |
| 结体与空间布局 | 16   |
| 墨色与边缘   | 6    |
| 合计      | 48   |

48维只是第一版设计预算，不是必须达到的数量。无效、重复或不能稳定复现的属性直接删除。

对每张图保存：

```
{
  "img_id": 205267,
  "writer": "黄庭坚",
  "script": "行",
  "character": "山",
  "attributes": [],
  "attribute_valid_mask": [],
  "source_work_id": null,
  "domain": "clean"
}
```

输出数据包括属性原始值、标准化值、同字残差、有效性掩码及对应统计置信度。

整个阶段可以主要在 CPU 上执行。

### **Stage 1：训练自己的书家分类器**

建议比较三个网络。

| 分类器 | 结构                       | Loss                     |
| --- | ------------------------ | ------------------------ |
| C0  | 原始 ResNet18              | CE                       |
| C1  | Brush–Structure ResNet18 | CE + Ranking             |
| C2  | Brush–Structure ResNet18 | CE + Ranking + Attribute |

三者均训练约40 epochs，使用相同数据划分、采样和验证协议。

最重要的是 C1 与 C2 的对比，因为它能单独回答书法属性监督是否有效。

此外可以增加一个仅使用48维手工属性的轻量 MLP 探针。它的训练成本很低，可以提前判断我们新定义的属性是否比旧版低阶统计量更具书家辨识能力。

### **Stage 2：属性先验验收**

重点检查：

| 验收             | 问题                      |
| -------------- | ----------------------- |
| 跨作品            | 属性是否学习到了纸张和碑帖来源？        |
| 跨字符            | 属性是否只是汉字结构的另一种表示？       |
| 同书体共字          | 能否区分真正的个体书家差异？          |
| VAE round-trip | 细笔、端部等属性经过 VAE 后是否仍可识别？ |
| 真实与重绘对比        | Klein 是否改变了书家的属性分布？     |
| 人工盲评           | 属性分数是否与书法专业判断一致？        |

尤其应该做 VAE round-trip 对照。

如果某些宋徽宗的细笔属性在 VAE 编解码后已经无法保持，那么在生成器中强行增加相应的 loss，可能只会让 U-Net 学会补偿或利用 decoder 的伪影。

### **Stage 3：30K 生成器实验**

推荐三个实验臂：

| 实验 | 基础 S4 配方 | Writer CE | 专业属性 Loss  |
| -- | -------- | --------- | ---------- |
| G0 | 保留       | —         | —          |
| G1 | 保留       | 普通 C0     | —          |
| G2 | 保留       | 知识增强 C2   | Prior + Δa |

严格来说，G2 同时改变了分类器和属性损失。要拆解两者贡献，应再加入 G1-KG，即仅将 G1 的 C0 替换为 C2，不增加属性 loss。

考虑单张3090的计算资源，可以先以相同的5K训练预算筛选 G1、G1-KG、G2，再选择有效方案继续到30K，同时保留等预算 G0。

### **最终生成器损失**

我推荐的完整版本是：

\\[ \boxed{ \begin{aligned} \mathcal L\_{\mathrm{KG-S4}} ={}& \mathcal L\_{\mathrm{FM}}^{\mathrm{STD}} +\lambda\_{\Delta v}\mathcal L\_{\Delta v}\\\ &+\lambda_w\mathcal L\_{\mathrm{writer}}\\\ &+\lambda_a\mathcal L\_{\mathrm{prior}}\\\ &+\lambda_d\mathcal L\_{\Delta a} \end{aligned} } \\]

建议初始梯度预算：

### **辅助监督梯度分配**

Writer CE

**2%**

Attribute Prior

**0.5%**

Attribute Delta

**0.5%**

**总辅助梯度预算**

## **3%**

比例相对于原 S4 基础梯度，在辅助监督激活时测量；不是各 loss 的数值系数。合并后再次限制总梯度。

其他配方继续维持 S4：

| 参数                     | 配置                  |
| ---------------------- | ------------------- |
| S4 Backbone            | 不变                  |
| STD 条件                 | 不变                  |
| VAE                    | 冻结                  |
| 分类器                    | 冻结                  |
| Global batch           | 512                 |
| Microbatch             | 128，按显存调整           |
| Writer auxiliary batch | 8                   |
| Auxiliary microbatch   | 2–4                 |
| Auxiliary interval     | Every 4 steps       |
| 时间范围                   | \\(t\in[0.2,0.5]\\) |
| 正式训练                   | 30K                 |
| GPU                    | RTX3090             |

本轮属性监督与 Writer CE 可以共用同一次 VAE 解码和 WriterNet 前向，不需要分别进行三次图像网络计算。

## **十一、相关研究先例**

我查到几篇与你们这个方向比较接近的研究，值得仔细阅读。

| 论文                                                                                                                                                                                                      | 相关思路                           | 对本项目的参考价值         |
| ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------ | ----------------- |
| [SPFont: Stroke potential features embedded GAN for Chinese calligraphy font generation](https://www.sciencedirect.com/science/article/pii/S0141938224002403?utm_source=chatgpt.com)                    | 将书法笔势知识融入笔画特征学习                | 高，直接涉及书法先验        |
| [Chinese calligraphy character generation with component-level style learning and structure-aware guidance](https://www.sciencedirect.com/science/article/pii/S1568494625004703?utm_source=chatgpt.com) | 部件级风格学习与结构引导的 latent diffusion | 高，接近当前 S4 任务      |
| [CalliECD: An Error Correction Diffusion Model for Multi-Style Chinese Calligraphy Generation](https://www.sciencedirect.com/science/article/pii/S0031320326013385?utm_source=chatgpt.com)              | 高频风格信息、骨架、多尺度条件及错误修正           | 高，涉及缺笔和结构问题       |
| [Review of GAN-Based Research on Chinese Character Font Generation](https://www.sciopen.com/article/10.23919/cje.2022.00.402?utm_source=chatgpt.com)                                                    | 系统梳理骨架、偏旁和笔画先验                 | 适合梳理 Related Work |

SPFont 尤其值得关注，它已经尝试将笔画粗细、连贯关系和笔势信息引入书法生成过程。部件级书法扩散研究也说明，书法知识可以通过局部风格学习与结构条件发挥作用。

[image](https://www.google.com/s2/favicons?domain=https://www.sciencedirect.com\&sz=32)

sciencedirect.com+3



因此，仅仅宣称引入书法专业知识并不构成充分创新。

你们真正有机会做出区别的地方在于：

**利用十万级历史书家数据，构建字符条件化的个体书家先验，并以书家间的属性差异监督 Flow Matching。**

## **十二、我的最终推荐**

如果由我来安排接下来这一轮研究，我会把重点放在下面四个模块。

**Calligraphy Attribute Bank**

离线建立八书家、九书家书体槽的专业属性分布库，按字符条件进行残差分析。

**Brush–Structure WriterNet**

普通 CNN 主干，加上用笔与结体分支、多任务属性监督。

**Writer Attribute Delta**

在同字同体条件下学习不同书家的相对笔法、结体差异。

**Knowledge-Guided S4**

保留现有 S4 生成架构，将可靠的书家知识以弱梯度监督接入30K训练。

我尤其看好 **Character-Conditioned Style Residual + Writer Attribute Delta Loss** 这两个设计。它们直接针对你们之前观察到的两个问题：字符信息压过书家信息，以及生成模型的书家间风格差异幅度不足。

专业知识用于指导我们选择观察维度；十万张真实及衍生图像用于学习具体的统计分布；深度神经网络用于学习超出人工属性描述能力的复杂风格。这三者结合，比单纯添加八分类 CE 更值得研究。

需要说明的是，上面的书家风格描述有馆藏研究支持，但数学属性与具体书家之间的对应关系仍属于待验证的建模假设。我没有实际计算你们十万张图片的属性分布，也没有修改仓库。第一步应当是利用现有数据验证这些先验，而不是直接把人工设定的书家属性数值写进 loss。