# YSM 官方内置默认动画模板喵

本目录保存用于 gemini 基础动作重定向的 YSM 官方内建 `default` 动画副本喵。
来源为用户提供的本地游戏目录 `D:\game\hmcl\.minecraft\versions\26.1.2 neoforge\config\yes_steve_model\builtin\default`，并与官方仓库 `YesSteveModel/YesSteveModel` 的 `9f11443f7262b5173316fcd84850b70ba7be7ff2` 版本核对喵。

官方默认模型清单标注许可证为 `CC0`，动画贡献者包括端木一动不动、甜粽子与星屑海螺喵。
gemini 仅复用官方基础动作、持物动作与第一人称空模板结构，角色几何、贴图和轮盘专属动作仍为项目自制喵。

## 文件校验喵

- `main.animation.json`：`47F07B6B0506E47A1B1963AE568CABB83FEA82AC33B0BA2671CA26A0C4005E02`
- `arm.animation.json`：`239E2DADCC57F8FA08E8087C9EB2E3DB9FAFEF289C787421CAA77F2DCE09538E`
- `fp.arm.animation.json`：`6030836FFFD11CC9883B495CC01E314C377DB9F428BD0D76578F3431898A3B9A`
- `ysm.json`：`02F080AACD5A52F4839F2154434C396DE5A63CD8F3A0B7011725C516BFD118FA`

重定向规则见 `gemini/work/default_animations.py` 喵。
官方 `fp.arm.animation.json` 只有空的并行动画槽位，因此 gemini 在该结构中补充了只作用于 `LeftArm` / `RightArm` 子树的待机、移动摆臂、转身惯性和下落滞后动画喵。
