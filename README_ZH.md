# 🎧 EchoTaste v4.4

**不依赖流派标签、纯基于音频波形物理的个人声音偏好地图 · 小众佳作挖掘 · 原创 Demo 混音/编曲教练**

[한국어](README.md) | [English](README_EN.md) | [日本語](README_JA.md) | [中文](README_ZH.md)

---

## ✨ v4.4 核心更新
- **分离双头 Engine B（Decoupled Dual-Head，v4.4 核心）:** 解决了原先单一分类器中 6 种合成劣化负样本（占约 85%）稀释真实偏好对比曲（占约 15%）的问题。当对比排除（👎）达到 3 首以上时，**偏好专用头**（用于挖掘排序）与**混音劣化专用头**（用于原创教练）独立训练。*(按曲目分组 5-Fold Group CV 实测：真实偏好 Track AUC **+7.5%p**、混音劣化 AUC **+3.3%p** 同步提升，100% 兼容现有 `v34_final` 缓存)*
- **无偏自相关 BPM 与自由拍判定（v4.3）:** 通过 1.5 秒高通基线校正、无偏自相关、`find_peaks` 局部峰检验及倍速八度消歧，避免慢速氛围曲误报高 BPM，无明确节拍曲目自动标注为 `自由拍 (Free)`。
- **零密钥免费场景图谱挖掘:** 在 Deezer + Apple iTunes 30 秒试听补全基础上，接入免 API Key 的 **ListenBrainz + MusicBrainz** 关联音乐人图谱，并支持 4 线程并行预取与 `-16 LUFS` 自动响度均衡播放。
- **标签 4（`📚 我的收藏与偏好列表`）与 YouTube 直达:** 集中管理收藏、对比排除与跳过列表，支持 TXT 导出与一键跳转 YouTube 听原曲。

---

## 🧠 双引擎架构（100% 纯波形评分）

外部接口（ListenBrainz、MusicBrainz、Deezer、iTunes）仅用于采集候选曲目与 30 秒音频，所有最终匹配度与排序 **100% 由音频波形物理** 计算。

- **Engine A（37 维心理声学特征）:** 6 频段（`20Hz–16kHz`）音量、声场宽度、相位相关性、噪感与动态落差 + 7 项全局指标，按偏好簇 IQR 甜点区间（P25–P75）评分。
- **Engine B（非对称多时间尺度 TD-RC，288 维）:** 14 通道 AC 耦合包络（`dt ≈ 11.61 ms`）→ 3 组物理时间尺度储层（`Fast 5–25 ms`、`Mid 30–200 ms`、`Slow 0.15–2 s`，每组 24 节点）→ 8 秒窗口 `[Q10, Q50, Q90, Std]` 池化 → **v4.4 分离双头线性读出**。

---

## 🚀 快速开始

```bash
git clone https://github.com/echo-dynamics/echotaste.git
cd echotaste
python -m venv .venv
# Windows: .venv\Scripts\activate  |  macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```
- 云端网页模式支持地址栏（`?p=...`）自动同步防 F5 丢失与 JSON 备份恢复。
- **REAPER DAW 联动（`EchoSketch`）:** 可按声音 DNA 直接生成 4 轨 × 4 Take MIDI 草图并一键输出混音问题时间轴区段。

---

## 📚 引用（Citation）
如在研究或创作流程中使用 EchoTaste，请参阅 `CITATION.cff`。
