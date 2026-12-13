# 🎧 EchoTaste v4.5

**不依赖流派标签、纯基于音频波形物理的个人声音偏好地图 · 小众佳作挖掘 · 原创 Demo 混音/编曲教练**

[한국어](README.md) | [English](README_EN.md) | [日本語](README_JA.md) | [中文](README_ZH.md)

---

## ✨ v4.5 核心更新
- **正交后期融合 + Soft OOD 门控（v4.5 核心）:** 将 37 维静态声学偏好头（`Engine A`，弱 L2 正则）与 288 维时间动态偏好头（`Engine B`，强 L2 正则）各自独立训练后按 `40:60` 后期融合，并将原 IQR 区间升级为 `Soft OOD Gate (1.8σ)`。*(严格嵌套 5-Fold Track-Group CV 实测：真实偏好 Track AUC **54.4% → 70.5% (+16.1%p)**、Top-20 命中率 **60% → 80%**，100% 兼容现有 `v34_final` 缓存)*
- **分离双头读出（v4.4）:** 当对比排除（👎）达到 3 首以上时，挖掘用的**偏好专用头**与原创教练用的**混音劣化专用头**独立训练，消除合成劣化样本的稀释效应。
- **无偏自相关 BPM 与自由拍判定（v4.3）:** 通过 1.5 秒高通基线校正、无偏自相关、`find_peaks` 局部峰检验及倍速八度消歧，避免慢速氛围曲误报高 BPM，无明确节拍曲目自动标注为 `自由拍 (Free)`。
- **零密钥免费场景图谱挖掘:** 在 Deezer + Apple iTunes 30 秒试听补全基础上，接入免 API Key 的 **ListenBrainz + MusicBrainz** 关联音乐人图谱，并支持 4 线程并行预取与 `-16 LUFS` 自动响度均衡播放。
- **标签 4（`📚 我的收藏与偏好列表`）与 YouTube 直达:** 集中管理收藏、对比排除与跳过列表，支持 TXT 导出与一键跳转 YouTube 听原曲。

---

## 🧠 双引擎架构（100% 纯波形评分）

外部接口（ListenBrainz、MusicBrainz、Deezer、iTunes）仅用于采集候选曲目与 30 秒音频，所有最终匹配度与排序 **100% 由音频波形物理** 计算。

- **Engine A（37 维心理声学特征）:** 6 频段（`20Hz–16kHz`）音量、声场宽度、相位相关性、噪感与动态落差 + 7 项全局指标。挖掘模式使用 37 维偏好头 + `Soft OOD Gate (1.8σ)`，原创教练保留 IQR 甜点区间（P25–P75）。
- **Engine B（非对称多时间尺度 TD-RC，288 维）:** 14 通道 AC 耦合包络（`dt ≈ 11.61 ms`）→ 3 组物理时间尺度储层（`Fast 5–25 ms`、`Mid 30–200 ms`、`Slow 0.15–2 s`，每组 24 节点）→ 8 秒窗口 `[Q10, Q50, Q90, Std]` 池化 → **分离双头线性读出**。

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
- Windows 用户可直接双击 `run_windows.bat` 启动。
- 云端网页模式支持地址栏（`?p=...`）自动同步防 F5 丢失与 JSON 备份恢复。

---

## 📚 引用（Citation）
如在研究或创作流程中使用 EchoTaste，请参阅 `CITATION.cff`。