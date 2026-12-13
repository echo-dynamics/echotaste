# 🎧 EchoTaste v4.5

**ジャンルタグ不使用・純粋な音声波形物理だけで解析する、自分だけの音の好みマップ・隠れた名曲発掘・自作曲ミキシングコーチ**

[한국어](README.md) | [English](README_EN.md) | [日本語](README_JA.md) | [中文](README_ZH.md)

---

## ✨ v4.5 主なアップデート
- **Orthogonal Late-Fusion + Soft OOD Gate（v4.5 コア）:** 静的37音響指標の好みヘッド（`Engine A`、弱L2正則化）と288次元時間動態の好みヘッド（`Engine B`、強L2正則化）をそれぞれ最適な正則化で独立学習し、発掘時に後期融合（`40:60`）＋`Soft OOD Gate (1.8σ)`を適用します。*(厳密なネスト5-Fold Track-Group CVにて実好み Track AUC **54.4% → 70.5% (+16.1%p)**、Top-20的中率 **60% → 80%** を達成／既存 `v34_final` キャッシュと100%互換)*
- **分離デュアルヘッド構成（v4.4）:** 比較曲（👎）が3曲以上になると、発掘用の**好み専用ヘッド**と自作曲コーチ用の**劣化検知専用ヘッド**を完全分離して学習します。
- **不偏自己相関 BPM・自由拍判定（v4.3）:** 1.5秒ハイパス補正・不偏自己相関・`find_peaks` ピーク検証・倍テンポ補正により、スローなアンビエント曲での誤った高BPM検出を防ぎ、拍のない曲は `自由拍 (Free)` と表示します。
- **完全無料・APIキー不要シーングラフ発掘:** Deezer + Apple iTunes 30秒音源に加え、キー不要の **ListenBrainz + MusicBrainz** 関連アーティスト探索、4スレッド並列プリフェッチ、`-16 LUFS` 自動音量揃え再生に対応。
- **タブ4（`📚 マイ保存・好み一覧`）& YouTube直行リンク:** お気に入り・比較用・スキップ一覧の管理、TXT書き出し、ワンクリックYouTube検索リンクを提供します。

---

## 🧠 デュアルエンジン構成（100%純粋波形採点）

外部API（ListenBrainz・MusicBrainz・Deezer・iTunes）は候補アーティストと30秒試聴音源の収集にのみ使用し、最終スコアとランキングは **100%音声波形の物理特徴** のみで計算します。

- **Engine A（37項目 音響物理指標）:** 6帯域（`20Hz–16kHz`）の音量・ステレオ幅・位相相関・ノイズ密度・強弱落差＋全体7指標。発掘では37次元好みヘッド＋`Soft OOD Gate (1.8σ)`、自作曲コーチでは好みタイプ別 IQR コリドー（25–75%）で採点。
- **Engine B（非対称多時定数 TD-RC, 288次元）:** 14ch AC結合エンベロープ（`dt ≈ 11.61ms`）→ 3つの物理時定数バンク（`Fast 5–25ms` / `Mid 30–200ms` / `Slow 0.15–2s`、各24ノード）→ 8秒窓 `[Q10, Q50, Q90, Std]` プーリング → **分離デュアルヘッド線形リードアウト**。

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