# 🎧 EchoTaste v4.7

**不依赖流派标签、纯基于音频波形物理的个人声音偏好地图 · 小众佳作挖掘 · 原创 Demo 混音/编曲教练**

[한국어](README.md) | [English](README_EN.md) | [日本語](README_JA.md) | [中文](README_ZH.md)

---

## ✨ v4.7 核心更新
- **自适应 `Linear + WinRBF` 偏好头（v4.7 核心）:** 在按音乐人分组的嵌套 5-Fold CV 内部自动对比线性（`LogisticRegression`）与窗口级非线性（`RBF-SVM`）边界。单一氛围曲库保持稳健线性边界，多风格混合曲库在内层验证提升 ≥ `+2.5%p` 时自动启用 `WinRBF` 或 `50:50` 融合。*(100% 兼容现有 `v34_final` 缓存 · 零额外依赖)*
- **按音乐人分组的嵌套 5-Fold CV（v4.6–4.7）:** 将同一音乐人的全部曲目划入同一折，且仅在内层折选择超参数，彻底杜绝同专辑母带特征泄露与单循环乐观偏差。
- **轻量化提速与劣化合成改进（v4.6）:** 移除未使用的第 4 储层（`Beat(Gated)`）冗余计算，TD-RC 提取提速约 **25%**；`Reverb_Wash` 改为基于曲目波形哈希的确定性 IR 随机种子。
- **正交后期融合 + Soft OOD 门控（v4.5）:** 37 维静态声学偏好头（`Engine A`）与 288 维时间动态偏好头（`Engine B`）各自独立正则化训练后按 `40:60` 后期融合，并配合 `Soft OOD Gate (1.8σ)`。
- **零密钥免费场景图谱与标签 4 曲库:** 集成 Deezer + Apple iTunes 30 秒试听、**ListenBrainz + MusicBrainz** 免费关联音乐人图谱、4 线程并行预取、`-16 LUFS` 自动响度均衡、无偏自相关 BPM/`自由拍 (Free)` 判定及一键 YouTube 直达。

---

## 🧠 双引擎架构（100% 纯波形评分）

外部接口（ListenBrainz、MusicBrainz、Deezer、iTunes）仅用于采集候选曲目与 30 秒音频，所有最终匹配度与排序 **100% 由音频波形物理** 计算。

- **Engine A（37 维心理声学特征）:** 6 频段（`20Hz–16kHz`）音量、声场宽度、相位相关性、噪感与动态落差 + 7 项全局指标。挖掘模式使用 37 维自适应（`Linear`/`RBF`）偏好头 + `Soft OOD Gate (1.8σ)`，原创教练保留 IQR 甜点区间（P25–P75）。
- **Engine B（非对称多时间尺度 TD-RC，288 维）:** 14 通道 AC 耦合包络（`dt ≈ 11.61 ms`）→ 3 组物理时间尺度储层（`Fast 5–25 ms`、`Mid 30–200 ms`、`Slow 0.15–2 s`，每组 24 节点）→ 8 秒窗口 `[Q10, Q50, Q90, Std]` 池化 → **分离双头读出（自适应偏好头 + 6 种劣化检测头）**。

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
