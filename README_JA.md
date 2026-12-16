# 🎧 EchoTaste v4.7

**ジャンルタグ不使用・純粋な音声波形物理だけで解析する、自分だけの音の好みマップ・隠れた名曲発掘・自作曲ミキシングコーチ**

[한국어](README.md) | [English](README_EN.md) | [日本語](README_JA.md) | [中文](README_ZH.md)

---

## ✨ v4.7 主なアップデート
- **適応型 `Linear + WinRBF` 好みヘッド（v4.7 コア）:** アーティスト単位のネスト5-Fold CV内部で線形（`LogisticRegression`）と窓単位の非線形（`RBF-SVM`）境界を自動比較。単一ムードでは安定した線形ヘッドを維持し、多ジャンル混在ライブラリで `+2.5%p` 以上の改善がある時のみ `WinRBF` または `50:50` ブレンドを自動有効化します。*(既存 `v34_final` キャッシュ100%互換・追加依存なし)*
- **アーティストグループ・ネスト 5-Fold CV（v4.6–4.7）:** 同一アーティストの曲を同じフォールドにまとめて内部フォールドのみで正則化を選択することで、同一アルバムのマスタリング記憶や単一ループ過大評価を排除しました。
- **軽量高速化 & 劣化合成の改善（v4.6）:** 未使用だった第4バンク（`Beat(Gated)`）の演算を省き TD-RC を約 **25% 高速化**。`Reverb_Wash` のインパルス応答も曲波形ハッシュ由来の決定論的シードへ改善しました。
- **Orthogonal Late-Fusion + Soft OOD Gate（v4.5）:** 静的37音響指標（`Engine A`）と288次元時間動態（`Engine B`）を独立学習・後期融合（`40:60`）し、`Soft OOD Gate (1.8σ)` を適用します。
- **完全無料・キー不要シーングラフ発掘 & タブ4:** Deezer + Apple iTunes 30秒音源、**ListenBrainz + MusicBrainz** 関連探索、4スレッド並列プリフェッチ、`-16 LUFS` 自動音量揃え、不偏自己相関 BPM/`自由拍 (Free)` 判定、ワンクリックYouTube検索リンクに対応。

---

## 🧠 デュアルエンジン構成（100%純粋波形採点）

外部API（ListenBrainz・MusicBrainz・Deezer・iTunes）は候補アーティストと30秒試聴音源の収集にのみ使用し、最終スコアとランキングは **100%音声波形の物理特徴** のみで計算します。

- **Engine A（37項目 音響物理指標）:** 6帯域（`20Hz–16kHz`）の音量・ステレオ幅・位相相関・ノイズ密度・強弱落差＋全体7指標。発掘では37次元適応型（`Linear`/`RBF`）好みヘッド＋`Soft OOD Gate (1.8σ)`、自作曲コーチでは好みタイプ別 IQR コリドー（25–75%）で採点。
- **Engine B（非対称多時定数 TD-RC, 288次元）:** 14ch AC結合エンベロープ（`dt ≈ 11.61ms`）→ 3つの物理時定数バンク（`Fast 5–25ms` / `Mid 30–200ms` / `Slow 0.15–2s`、各24ノード）→ 8秒窓 `[Q10, Q50, Q90, Std]` プーリング → **分離デュアルヘッド（適応型好みヘッド＋6種劣化検知ヘッド）**。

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
- Windows環境では `run_windows.bat` をダブルクリックして起動することもできます。
- クラウド版ではURL自動同期（`?p=...`）によるリロード復元・ブックマークとJSONバックアップに対応。

---

## 📚 引用（Citation）
研究や制作ワークフローでご利用の際は `CITATION.cff` をご参照ください。
