# 🎧 EchoTaste v4.7

**不依赖流派标签、纯基于音频波形物理的个人声音偏好地图 · 小众佳作挖掘 · 原创 Demo 混音/编曲教练**

[한국어](README.md) | [English](README_EN.md) | [日本語](README_JA.md) | [中文](README_ZH.md) · [📐 Architecture Decisions (EN)](DECISIONS_EN.md)

---

## ✨ v4.7 核心更新
- **纯线性 + Deadzone 自适应正交后期融合（v4.7 核心）:** 静态 37 维偏好头（`Engine A`，弱 L2）与 288 维时间动态偏好头（`Engine B`，强 L2）均采用 100% 可解释的纯线性模型独立训练。两引擎验证差距小于 `8%p` 时默认锁定 `40:60` 防止过拟合波动，差距 `≥ 8%p` 时自动在 `25:75–65:35` 内向优势物理轴平滑倾斜。*(6 组真实曲库按音乐人分组嵌套 CV 平均 **61.5% → 69.4% (+7.96%p)**，100% 兼容现有 `v34_final` 缓存)*
- **按音乐人分组的嵌套 5-Fold CV（v4.6–4.7）:** 将同一音乐人/专辑的曲目严格分入同一折，并在内层折完成超参选择，杜绝母带指纹泄露与单循环乐观偏差，如实反映对未知音乐人的泛化能力。
- **物理阈值统一（`PHYSICS_CONFIG`）与多版本去重（v4.7）:** 将静音/淡出过滤统一为相对曲目中位 RMS 的 dB 门限，并升级 `track_fingerprint` 自动识别并合并 Vinyl、CD、Deluxe、Remaster 及黑胶面号（`A1–B1`）重复曲目。
- **轻量化加速与教练劣化增强（v4.6）:** 移除未使用的第 4 组 `Beat(Gated)` 储层循环使 TD-RC 提取提速约 **25%**，并为 `Reverb_Wash` 合成引入基于曲目波形哈希的确定性混响脉冲。
- **零密钥免费场景图谱挖掘与标签 4 曲库:** 整合 Deezer + Apple iTunes（自动匹配日/韩/中/美商店）30 秒试听、免密钥 **ListenBrainz + MusicBrainz** 关联音乐人图谱、4 线程并行预取、`-16 LUFS` 自动响度均衡、无偏自相关 BPM/`自由拍 (Free)` 判定、一键 YouTube 直达与两步安全重置。

---

## 🧠 双引擎架构（100% 纯波形评分）

外部接口（ListenBrainz、MusicBrainz、Deezer、iTunes）仅用于采集候选曲目与 30 秒音频，所有最终匹配度与排序 **100% 由音频波形物理** 计算。

- **Engine A（37 维心理声学特征）:** 6 频段（20Hz–16kHz）音量、声场宽度、相位相关性、噪感与动态落差 + 7 项全局指标；挖掘端使用 37 维纯线性偏好头 + `Soft OOD Gate (1.8σ)`，原创教练使用偏好簇 IQR 甜点区间（P25–P75）。
- **Engine B（非对称多时间尺度 TD-RC，288 维）:** 14 通道 AC 耦合包络（`dt ≈ 11.61 ms`）→ 3 组物理时间尺度储层（`Fast 5–25 ms`、`Mid 30–200 ms`、`Slow 0.15–2 s`，每组 24 节点）→ 8 秒窗口 `[Q10, Q50, Q90, Std]` 池化 → **分离双头（纯线性偏好头 + 6 种劣化检测头）**。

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
- Windows 用户可直接双击 `run_windows.bat` 一键创建环境并启动。
- 云端网页模式支持地址栏（`?p=...`）自动同步防 F5 丢失与 JSON 备份恢复。

---

## 📚 架构记录与引用（Architecture & Citation）
- 完整的架构决策、已否决方案（Negative Results）与超参数权衡见 [DECISIONS_EN.md](DECISIONS_EN.md)（[한국어](DECISIONS.md)）。
- 如在研究或创作流程中使用 EchoTaste，请参阅 `CITATION.cff`。
