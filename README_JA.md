# 🎧 EchoTaste v4.7

**ジャンルタグ不使用・純粋な音声波形物理だけで解析する、自分だけの音の好みマップ・隠れた名曲発掘・自作曲ミキシングコーチ**

[한국어](README.md) | [English](README_EN.md) | [日本語](README_JA.md) | [中文](README_ZH.md) · [📐 Architecture Decisions (EN)](DECISIONS_EN.md)

---

## ✨ v4.7 主なアップデート
- **純粋線形 + Deadzone 適応型後期融合（v4.7 コア）:** 静的37指標の好みヘッド（`Engine A`、弱L2）と288次元時間動態ヘッド（`Engine B`、強L2）を100%解釈可能な純粋線形モデルで独立学習します。両者の検証精度差が `8%p` 未満のときは `40:60` に固定して分散を抑え、`8%p` 以上開いた場合のみ優勢側（`25:75〜65:35`）へ自動調整します。*(実測6プロフィール・未知アーティスト Nested CV 平均 **61.5% → 69.4% (+7.96%p)**、既存 `v34_final` キャッシュと100%互換)*
- **アーティスト単位ネスト 5-Fold CV（v4.6–4.7）:** 同一アーティスト・アルバムの曲を同じフォールドにまとめ、内部フォールドのみで正則化強度を選定することで、アルバムのマスタリング特徴の暗記を防いだ厳密な検証を実現しました。
- **物理定数統合（`PHYSICS_CONFIG`）＆多版重複排除（v4.7）:** 無音・フェード除外をトラック中央RMS基準の相対 dB ゲートへ整理し、Vinyl / CD / Deluxe / Remaster・サイド表記（`A1–B1`）を跨いだ重複登録・重複推薦を自動ブロックします。
- **軽量化・高速化（v4.6）:** 未使用の第4バンク（`Beat(Gated)`）計算を省略して TD-RC 解析を約 **25% 高速化** し、`Reverb_Wash` 劣化合成も曲固有の決定論的シードへ改善しました。
- **完全無料・キー不要シーングラフ発掘 & タブ4:** Deezer + Apple iTunes（日・韓・中ストア自動切替）30秒音源、キー不要の **ListenBrainz + MusicBrainz** 関連アーティスト探索、4スレッド並列プリフェッチ、`-16 LUFS` 自動音量揃え再生、自由拍（`Free`）BPM判定、ワンクリックYouTubeリンクに対応。

---

## 🧠 デュアルエンジン構成（100%純粋波形採点）

外部API（ListenBrainz・MusicBrainz・Deezer・iTunes）は候補アーティストと30秒試聴音源の収集にのみ使用し、最終スコアとランキングは **100%音声波形の物理特徴** のみで計算します。

- **Engine A（37項目 音響物理指標）:** 6帯域（20Hz–16kHz）の音量・ステレオ幅・位相相関・ノイズ密度・強弱落差＋全体7指標。発掘では37次元線形好みヘッド＋`Soft OOD Gate (1.8σ)`、自作曲コーチでは好みタイプ別 IQR コリドー（25–75%）で採点。
- **Engine B（非対称多時定数 TD-RC, 288次元）:** 14ch AC結合エンベロープ（`dt ≈ 11.61ms`）→ 3つの物理時定数バンク（`Fast 5–25ms` / `Mid 30–200ms` / `Slow 0.15–2s`、各24ノード）→ 8秒窓 `[Q10, Q50, Q90, Std]` プーリング → **分離デュアルヘッド（純粋線形好みヘッド＋6種劣化検知ヘッド）**。

---

## 🚀 クイックスタート

```bash
git clone https://github.com/echo-dynamics/echotaste.git
cd echotaste
python -m venv .venv
# Windows: .venv\Scripts\activate  |  macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```
- Windowsでは `run_windows.bat` をダブルクリックするだけで起動できます。
- クラウド版ではURL自動同期（`?p=...`）によるリロード復元・ブックマークとJSONバックアップに対応。

---

## 📚 設計記録・引用（Architecture & Citation）
- 設計判断・却下された検証案・ハイパーパラメータの詳細は [DECISIONS_EN.md](DECISIONS_EN.md)（[한국어](DECISIONS.md)）をご参照ください。
- 研究や制作ワークフローでご利用の際は `CITATION.cff` をご参照ください。
