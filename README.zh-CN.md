# ComfyUI-JointedDoll v0.3.4

[English](README.md) | 简体中文

把视频或图片里的人变成球关节人偶。放进一段视频，直接出成片，带原来的声音。

[![原片和人偶成片对比](docs/images/dance.webp)](docs/images/JointedDoll_dance.mp4)

*上面是原片，下面是成片：shell 款，每人标一个颜色。点图看带声音的完整片段。*

[![单人原片和人偶成片对比](docs/images/solo.webp)](docs/images/JointedDoll_solo.mp4)

*单人，shell 款，白色。点图看带声音的完整片段。*

![同一个姿势的两款人偶](docs/images/picture.jpg)

*图片也可以：原图、athletic 款、shell 款。*


| 节点 | 作用 |
|---|---|
| **Jointed Doll Motion** | 视频 → 动作。一段一段地找人、跟人、算姿势 |
| **Jointed Doll Video** | 动作 → 成片 |
| **Jointed Doll Render** | SAM 3D Body 的姿势 → 图片。可以替换任何 SAM 3D Body 工作流的最后一步（白模），用于图片和短片段 |

## 安装
1. 把本文件夹放进 `ComfyUI/custom_nodes/`：`git clone https://github.com/1113800942/ComfyUI-JointedDoll`，或把压缩包解压到那里。不需要额外的 Python 包。
2. 下载下面"示例工作流"表里两个必需的模型。
3. 重启 ComfyUI，打开 **模板 → ComfyUI-JointedDoll → JointedDoll_video**。

ComfyUI 需要自带 SAM 3D Body 节点；建议 0.47 或更新（0.45 以前会把整段视频放进内存）。**显存推荐 16 GB 及以上。** 在 Windows + NVIDIA 显卡、ComfyUI 0.49 上测试过。Mac 未测试。

## 外观（Jointed Doll Video 和 Jointed Doll Render）
| 选项 | 可选 |
|---|---|
| body | female 女、male 男、neutral 中性 |
| style | **athletic**（默认）：写实身材，哑光。**shell**：同样的身材，亮面外壳、银边、黑腰、金属关节；`clothes` 对它不起作用，`white` 是纯白壳，选别的颜色就是彩色壳。**classic**：0.3 以前的旧人偶 |
| clothes | clothed 穿衣服、unclothed 不穿 |
| skin color | 大家的颜色：0 white 白、1 pink 粉、2 yellow 黄、3 green 绿、4 blue 天蓝、5 orange 橙、6 purple 紫、7 gray 灰、8 silver 银（金属） |
| show | 0 **everybody** 全员；1 到 6 **某个颜色**（跟上面同一套号）：只留标了这个颜色的人；7 **lead** 主角，一遍自动认：看完整段，谁最大、最居中、出现最久就是谁，之后走到哪跟到哪 |
| background | studio（灰色影棚，带影子，可直接发布）、green、blue、black、white、gray |
| steady_motion | 去抖动，修正被挡住时乱跳的手脚 |
| people | 只给自己接文字窗口用（像 -RH 工作流那样），代替 person_1 那几栏：一行写完，从左到右，颜色写号码或名字，也可以写身材：`1, 2, 3` 或 `male blue, female pink, same` |
| person_1 ... person_6 body / color | 单独给某个人换身材，或者标一个颜色：粉、黄、绿、天蓝、橙、紫。按开头从左到右数（后来的人往后排，只闪过一下的排最后）；`same` 表示跟大家一样 |

![九种颜色](docs/images/colors.jpg)

**只要其中一个人。** 给这个人标一个颜色，再在 `show` 里选同一个颜色。开头能数清楚的，一遍就出。开头扎堆的，先把每个人都标上颜色跑一遍，看清要的人是什么颜色，再在 `show` 里选它跑第二遍；第二遍不用重新算动作。留下来的人保持标的颜色。两个人标同一个颜色，就两个都留。

**跟 skin color 一样的颜色不能用来标人。** 下拉框里不会出现这个颜色，`show` 也只列出已经有人标了的颜色。填数字的地方（RunningHub）填重了，会在开始计算之前就停下来提示。要抠像的话，绿幕不要用绿色人偶，蓝幕不要用蓝色人偶。

短暂丢失（12 帧以内）会补上；如果一直有别人挡在前面，最多补 60 帧（2.5 秒），画成从那个人身后走过。只露出一只手或一只鞋的残影不会变成多余的人。影棚里墙和地面的分界线跟着原片镜头走。跪着、坐在地上、躺着的人，整个身体都贴着地面；坐在椅子上的人保持坐姿，椅子不画。

**每个人从头到尾一个编号、一个颜色**，走出画面、被挡住、切镜头以后也不变。穿一样衣服的人只能靠脸分辨：本机已装 InsightFace 和它的模型时会自动使用，没有就只看颜色。本包不会安装或下载任何东西。

## 动作（Jointed Doll Motion）
| 选项 | 含义 |
|---|---|
| fov | MoGe 算出的镜头角度；0 表示普通镜头 |
| megapixels | 处理和出片的大小，比例跟着原片：1.0 约 768 × 1368，2.0 是 1080p |
| max_seconds | 最多处理多长，后面的不算；0 表示不限 |
| detection_threshold | 把握多大才算新来了一个人 |
| max_objects | 跟踪名额，要比同时出现的人数多不少，因为走出去再回来的人可能占一个新名额。只想要一个人请用 `show`，不要改这里 |
| hand_refinement | 手指更准，时间约两倍 |

**不重复计算。** 算好的动作会存着：换颜色、换人偶、换背景都不用重算，中断后也能接着算。默认存在 ComfyUI 自己的临时文件夹，ComfyUI 启动时会清空。想长期保留或换地方，在 ComfyUI 的 user 文件夹里建 `jointed_doll_cache.txt`，写一行完整的文件夹路径。

**内存不随长度增加。** 一段最多 600 帧，一段一段处理。

## 示例工作流
- `JointedDoll_video.json`：本地用，设置都在节点上。
- `JointedDoll_image.json`：图片。
- `JointedDoll_video-RH.json`：给 RunningHub 用。用户要选的都接成标准 ComfyUI 节点，排在第一列，因为 RunningHub 发布应用时只显示标准节点。窗口里可以填名字，也可以填编号。颜色到处是同一套号（1 粉到 6 紫）；body、style、background 从 1 数。时长填 0 就是跑全部；视频太长时建议分段跑，不要一次跑完。
- `JointedDoll_image-RH.json`：图片的 RunningHub 版，窗口跟视频版一样。

只用 ComfyUI 自带的节点和本包的节点，不需要别的插件。

| 文件 | 文件夹 | 下载 | 大小 | 是否必需 |
|---|---|---|---|---|
| sam3.1_multiplex_fp16.safetensors | models/checkpoints | https://huggingface.co/Comfy-Org/sam3.1 | 1.6 GB | 必需（找人、跟人） |
| sam_3d_body_dinov3_bf16.safetensors | models/detection | https://huggingface.co/Comfy-Org/sam-3d-body | 2.6 GB | 必需（三维姿势） |
| moge_2_vitl_normal_fp16.safetensors | models/geometry_estimation | https://huggingface.co/Comfy-Org/MoGe | 0.6 GB | 可选（镜头角度）；没有就删掉 MoGe 节点，fov 留 0 |

这些文件的其他版本也能用，在加载节点里选就行。

## 人偶参考图
`reference_images/` 里有两款人偶的三视图，正面、侧面、背面拼在一张图里：`JointedDoll_reference_athletic.png` 和 `JointedDoll_reference_shell.png`。可以拿去当 MiniMax H3 这类视频模型的参考图，让模型照着原片用这个人偶复刻。这是做人偶视频的另一种方法：更吃硬件，更花时间，还要写提示词，动作也没有本节点跟得准。

## 许可证和署名
代码：AGPL-3.0-or-later，附加署名条款，Copyright (C) 2026 YJ。人偶模型沿用原作者的许可（CC BY 4.0）：

- athletic 和 shell："Rigged Characters"，作者 **MotionStreamStudios**（Sketchfab）
- classic："Ball Joint Doll Basemesh" 和 "Ball Joint Doll Rigged Basemesh - Male ver"，作者 **ChamberSu**（Sketchfab）
- 手：Meta 的 MHR 人体模型，Apache License 2.0

改动内容和详细说明见 [NOTICE.md](NOTICE.md)，版本记录见 [CHANGELOG.md](CHANGELOG.md)。
