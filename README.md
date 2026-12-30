# Gemini 猫娘 · Minecraft YSM 角色模型包

面向 Minecraft **[Yes Steve Model（YSM）](https://ysm.cfpa.team/) 2.6.0+** 的黑蓝猫耳兜帽 **Gemini 猫娘** 角色模型包。

<p align="center">
  <img src="./docs/preview.png" alt="Gemini 猫娘实机预览" width="280" />
</p>

> **说明**：本仓库除引用的原作者/第三方基础素材外，几乎 **100% 由 AI 生成**（详见 [模型诞生记](./docs/making-of.md)）。因此模型几何、贴图细节或部分动作在特定视角与状态下仍可能存在穿模、轻微抖动或其他潜在小问题，欢迎反馈或自行调整。

## 安装与使用

### 前置要求
- 已安装 **[Yes Steve Model（YSM）](https://ysm.cfpa.team/) 2.6.0 或更高版本**（支持 Forge / NeoForge / Fabric）。

### 方式一：直接使用成品压缩包（推荐）
1. 下载或复制本仓库中的 `dist/gemini.zip`（也可直接前往 [Releases](https://github.com/1cyberlangke1/ysm-gemini-neko/releases) 下载）。
2. 放入 Minecraft 游戏目录下的 YSM 自定义模型文件夹：

   ```text
   .minecraft/config/yes_steve_model/custom/gemini.zip
   ```

   （开启版本隔离时为 `.minecraft/versions/<版本名>/config/yes_steve_model/custom/gemini.zip`）
3. 进入游戏，按默认快捷键 **Alt + Y** 打开 YSM 模型选择界面，选中 **gemini** 即可切换。

### 方式二：文件夹方式安装（便于修改与调试）
1. 将本仓库的 `pack/` 完整复制并重命名为 `gemini`，放入：

   ```text
   .minecraft/config/yes_steve_model/custom/gemini/
   ```

2. 修改模型、贴图或动画后，在游戏内聊天栏执行以下命令即可热重载：

   ```text
   /ysm model reload
   ```

## 轮盘动作一览

按默认轮盘快捷键（通常为 **Alt + B**）可打开动作轮盘。主轮盘采用 **1 页 6 项**分类折叠布局（含 **设置** 与 **5 个动作文件夹**，共 **35 个动作**），主菜单与所有 5 个子文件夹均已满格（每页 8/8 格，含「返回」与 7 个动作），无需翻页：

| 分类文件夹 | 动作列表 |
| :--- | :--- |
| **舞蹈音乐** | 焦糖舞、doodle 摇、Doomer dance、跳舞、AVGN Dance、Rickroll、悲伤猫猫舞 |
| **日常休闲** | 喝咖啡、绘画、鸭子坐、反重力、拍手、哇奥、赞同喵~ |
| **表情卖萌** | 深度思考、叉腰、卖萌、心动、给心心、Ciallo~ (∠・ω< )⌒★、乐子脸 |
| **互动社交** | 挥手、摆手、哭哭、YES、NO、就是你！、尴尬 |
| **整活玩梗** | 破限、429、503、Nerd、哈气、67、投石 |

- **独立动作配置**：「整活玩梗 → 哈气」自带独立配置按钮，可切换**圆头形态（飞机耳，默认关闭）**。
- **被动触发**：角色受到伤害时，自动触发短暂的**受击哭哭眼**。

## 自定义设置（轮盘第 1 页 → 设置）

点击轮盘第 1 页的 **「设置」** 打开 **29 项** 实时外观、五官与体型调节面板：

- **外观与配饰**：
  - 显示猫尾巴、显示鞋子、关闭眨眼、隐藏帽绳、隐藏鞘翅
  - 星形发饰：蓝紫星 / 彩色星 / 几何星 / 关
  - 胸口字样：Gemini / Gemma / 关
  - 眼镜配饰：无 / 墨镜 / 黑框眼镜 / 单片眼镜
- **五官表情锁定**（选 **默认** 时跟随当前动作表情，选具体样式则强制锁定）：
  - 表情配件：默认 / 脸红 / 愤怒 / 尴尬 / 流汗 / 脸黑 / 无 / 黑眼圈
  - 眉毛样式：默认 / 傲娇眉 / 委屈眉 / 普通眉
  - 眼睛样式：默认 / > < 眼 / 星星眼 / 爱心眼 / 哭哭眼 / 大眼 / 水汪汪眼 / 乐子眼 / Wink / 呆呆眼 / X X 眼 / 死鱼眼 / 圈圈眼
  - 瞳孔颜色：默认 / 粉紫瞳 / 蓝粉异瞳 / 绯红瞳 / 琥珀金瞳 / 翡翠绿瞳 / 冰蓝瞳 / 紫水晶瞳 / 银白瞳 / 红蓝异瞳 / 金绿异瞳
  - 嘴型：默认 / 开心张嘴 / 惊讶 / 委屈撇嘴 / 一字嘴 / 坏笑 / 流口水 / 哈气 / 猫猫嘴 / ^ 嘴 / 3 嘴 / 大笑嘴 / 大门牙 / 舔嘴唇 / 无口 / 哇哦嘴
- **体型与物理滑块**：身高调节、头身比例、腿长比例、体型宽窄、胸围调节、手臂比例、猫耳大小、猫尾大小、胸摇强度、躯干大小、手持物大小
- **音效与粒子**：关闭动作音效、关闭动作粒子、动作音效音量
- **快捷操作**：一键还原默认（点击还原全部设置）

## 仓库目录结构

```text
gemini/
├── pack/               # 模型包源文件（可重命名为 gemini 放入 custom/）
│   ├── ysm.json        # YSM 元数据、轮盘动作与设置表单配置
│   ├── models/         # Bedrock 几何模型（main.json / arm.json）
│   ├── textures/       # 角色贴图（pixel.png）与 LabPBR 光影自发光贴图（pixel_s.png）
│   ├── animations/     # 主动画、轮盘动作与第一人称动画
│   ├── lang/           # 中英文语言文件
│   └── avatar/         # 作者头像
├── dist/gemini.zip     # 打包好的成品模型包（直接放入 custom/ 使用）
├── work/               # 本地验证脚本、回归自检（check_pack.py）与单元测试
├── docs/               # 模型诞生记与预览图
├── references/         # 角色参考图
├── LICENSE             # 分层许可协议与版权声明
└── README.md           # 本说明文档
```

## 形象来源与制作人员

- **原形象作者**：[古明四季（Bilibili UID 116292090）](https://space.bilibili.com/116292090)
- **原形象来源**：[BV1WXnC6EEjm](https://www.bilibili.com/video/BV1WXnC6EEjm)
- **诞生历程**：[Gemini 猫娘模型诞生记](./docs/making-of.md)
- **模型包制作**：gpt-6-astra（主建模）、gemini-4-neon（优化制作 / 贴图与轮盘表情）、deepseek-v4.1-flash（动画协作）、cyberlangke（监制）

## 许可协议与版权声明

本项目采用分层许可声明，完整条款见 [LICENSE](./LICENSE)：

1. **本模型包自制资产（模型、贴图、动画、配置与脚本）**：采用 **[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/deed.zh-hans)**（署名-非商业性使用-相同方式共享 4.0 国际许可协议）。
2. **原角色形象**：版权归原作者 **古明四季** 所有，**保留所有权利（All Rights Reserved）**。本项目仅为非商业同人二次创作，不授予对原角色形象的任何商业许可；如原作者有异议或下架需求，将第一时间配合修改或删除。
3. **第三方基础素材**：基础常规动作改编自 YSM 官方内置默认模型（CC0 1.0）。
4. **AVGN Dance 音符盒乐谱**：AVGN Dance 动作内置的 Minecraft 原版音符盒演奏乐谱改编自 [MidiShow 公开 CC0 MIDI](https://www.midishow.com/midi/90-s-or-20-s-cartoons-kwik-flip-ytpmv-midi-download-253632)（上传者：吃榴莲的果决玄），不含任何原录音文件；原曲旋律（*90´s or 20´s cartoons - Kwik Flip | YTPMV*）著作权归原作者所有，不适用 CC BY-NC-SA 4.0，仅限非商业同人交流，如有异议将第一时间配合修改或删除。
5. **doodle 摇 音符盒乐谱**：doodle 摇 动作内置的 Minecraft 原版音符盒演奏乐谱改编自 [MidiShow MIDI（Zachz Winner - doodle）](https://www.midishow.com/midi/zachz-winner-doodle-midi-download-223720)，不含任何原录音文件；原曲旋律（*Zachz Winner - doodle*）著作权归原作者所有，不适用 CC BY-NC-SA 4.0，仅限非商业同人交流，如有异议将第一时间配合修改或删除。
6. **焦糖舞 音符盒乐谱**：焦糖舞 动作内置的 Minecraft 原版音符盒演奏乐谱改编自 [MidiShow MIDI（Caramelldansen SC-8820）](https://www.midishow.com/en/midi/caramelldansen-sc-8820-midi-download-163875)，不含任何原录音文件；原曲旋律（*Caramell - Caramelldansen*）著作权归原作者所有，不适用 CC BY-NC-SA 4.0，仅限非商业同人交流，如有异议将第一时间配合修改或删除。
7. **Doomer dance 音符盒乐谱**：Doomer dance 动作内置的 Minecraft 原版音符盒演奏乐谱改编自 [MidiShow MIDI（Doomer - ドゥーマー）](https://www.midishow.com/midi/doomer-midi-download-232559)，不含任何原录音文件；原曲旋律（*東京真中 - ドゥーマー feat. 重音テト*）著作权归原作者所有，不适用 CC BY-NC-SA 4.0，仅限非商业同人交流，如有异议将第一时间配合修改或删除。
8. **Rickroll 音符盒乐谱**：Rickroll 动作内置的 Minecraft 原版音符盒演奏乐谱改编自原曲旋律，不含任何原录音文件；原曲旋律（*Rick Astley - Never Gonna Give You Up*）著作权归原作者所有，不适用 CC BY-NC-SA 4.0，仅限非商业同人交流，如有异议将第一时间配合修改或删除。
9. **悲伤猫猫舞 音符盒乐谱**：悲伤猫猫舞动作内置的 Minecraft 原版音符盒演奏乐谱改编自原曲旋律，不含任何原录音文件；原曲旋律（*Crystal Waters - Gypsy Woman (She's Homeless)*）著作权归原作者所有，不适用 CC BY-NC-SA 4.0，仅限非商业同人交流，如有异议将第一时间配合修改或删除。
