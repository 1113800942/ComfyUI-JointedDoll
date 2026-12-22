# NOTICE / 第三方说明

Jointed Doll (ComfyUI-JointedDoll) — Copyright (C) 2026 YJ

SPDX-License-Identifier: AGPL-3.0-or-later (with the attribution term below)

## 1. License / 许可证
The program code is free software under the GNU **Affero** General Public License, version 3 or (at your option) any later version, **with the
additional attribution term below** (AGPL-3.0 section 7(b)). WITHOUT ANY WARRANTY. Full text: [LICENSE](LICENSE).
程序代码按 GNU **Affero** 通用公共许可证第 3 版或（由你选择）更新的版本发布，**并附加下面的署名条款**（AGPL-3.0 第 7(b) 条），**不提供任何担保**。全文见 [LICENSE](LICENSE)。

**Additional term — attribution.** Anyone who distributes this package or a work based on it, or offers it (modified or not) to others as an online
service, must keep a reasonable, visible attribution: "Based on Jointed Doll (ComfyUI-JointedDoll) by YJ" with a link to
<https://github.com/1113800942/ComfyUI-JointedDoll>, shown in the user interface or documentation where the feature is offered. It may not be presented
as the provider's own work. Videos and pictures made with it need no attribution to this package.
**附加条款——署名。** 分发本包或基于它的作品，或把它（无论是否修改）作为在线服务提供给他人，必须在提供该功能的界面或文档中保留合理、可见的署名：
"Based on Jointed Doll (ComfyUI-JointedDoll) by YJ"，并附上面的仓库链接；不得当作自己的作品。用它做出来的视频和图片不需要为本包署名。

## 2. Doll models in `assets/` / 人偶模型
These files are **not** under the AGPL. They keep the license of their authors, Creative Commons Attribution 4.0
([text](LICENSES/CC-BY-4.0.txt), <https://creativecommons.org/licenses/by/4.0/>).
这些文件**不属于** AGPL，沿用原作者的许可：知识共享 署名 4.0。

| Files | Source | Author | Changed |
|---|---|---|---|
| `athletic_*.npz` | "Rigged Characters", Sketchfab, CC BY 4.0 | MotionStreamStudios | taken apart into jointed parts and driven by SAM 3D Body joints; shoe-shaped feet; hands replaced; moulded clothes added; neutral body derived; own materials |
| `doll_*.npz` | "Ball Joint Doll Basemesh" and "Ball Joint Doll Rigged Basemesh - Male ver", Sketchfab, CC BY 4.0 | ChamberSu | re-proportioned; face relief; hands replaced; moulded clothes added; neutral body derived |

**Hands** of all dolls: from the MHR body model (Momentum Human Rig) by Meta, Apache License 2.0 ([text](LICENSES/Apache-2.0_MHR.txt)), cut out, refined and fitted.
所有人偶的**手**取自 Meta 的 MHR 人体模型（Apache 2.0 许可），经过裁取、细化和适配。

## 3. AI models / AI 模型
SAM 3.1, SAM 3D Body and MoGe are **not included**. They are loaded by ComfyUI's own nodes; each has its own license, read it before you download or use it.
InsightFace is not included and not required; if it is already installed it is used to tell people in the same costume apart. Its models have their own license.
本包**不包含** SAM 3.1、SAM 3D Body、MoGe，由 ComfyUI 自带节点加载，各有自己的许可证，下载或使用前请先阅读。InsightFace 不包含也不是必需的；本机已装时会用来区分穿同样衣服的人，它的模型另有许可证。
