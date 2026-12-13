# 🎧 EchoTaste v4.4

**ジャンルタグ不使用・純粋な音声波形物理だけで解析する、自分だけの音の好みマップ・隠れた名曲発掘・自作曲ミキシングコーチ**

[한국어](README.md) | [English](README_EN.md) | [日本語](README_JA.md) | [中文](README_ZH.md)

---

## ✨ v4.4 主なアップデート
- **分離デュアルヘッド Engine B（v4.4 コア）:** 従来の単一分類器で合成劣化サンプル（約85%）が実際の好み境界（比較曲約15%）を希釈していた課題を解消しました。比較曲（👎）が3曲以上になると、**好み専用ヘッド**（発掘で優先使用）と**劣化検知専用ヘッド**（自作曲コーチで優先使用）を独立学習します。*(曲単位 5-Fold Group CV にて実好み Track AUC **+7.5%p**・劣化検知 AUC **+3.3%p** 同時向上／既存 `v34_final` キャッシュと100%互換)*
- **不偏自己相関 BPM・自由拍判定（v4.3）:** 1.5秒ハイパス補正・不偏自己相関・`find_peaks` ピーク検証・倍テンポ補正により、スローなアンビエント曲での誤った高BPM検出を防ぎ、拍のない曲は `自由拍 (Free)` と表示します。
- **完全無料・APIキー不要シーングラフ発掘:** Deezer + Apple iTunes 30秒音源に加え、キー不要の **ListenBrainz + MusicBrainz** 関連アーティスト探索、4スレッド並列プリフェッチ、`-16 LUFS` 自動音量揃え再生に対応。
- **タブ4（`📚 マイ保存・好み一覧`）& YouTube直行リンク:** お気に入り・比較用・スキップ一覧の管理、TXT書き出し、ワンクリックYouTube検索リンクを提供します。

---

## 🧠 デュアルエンジン構成（100%純粋波形採点）

外部API（ListenBrainz・MusicBrainz・Deezer・iTunes）は候補アーティストと30秒試聴音源の収集にのみ使用し、最終スコアとランキングは **100%音声波形の物理特徴** のみで計算します。

- **Engine A（37項目 音響物理指標）:** 6帯域（`20Hz–16kHz`）の音量・ステレオ幅・位相相関・ノイズ密度・強弱落差＋全体7指標を、好みタイプ別 IQR コリドー（25–75%）で採点。
- **Engine B（非対称多時定数 TD-RC, 288次元）:** 14ch AC結合エンベロープ（`dt ≈ 11.61ms`）→ 3つの物理時定数バンク（`Fast 5–25ms` / `Mid 30–200ms` / `Slow 0.15–2s`、各24ノード）→ 8秒窓 `[Q10, Q50, Q90, Std]` プーリング → **v4.4 分離デュアルヘッド線形リードアウト**。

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
- クラウド版ではURL自動同期（`?p=...`）によるリロード復元・ブックマークとJSONバックアップに対応。
- **REAPER DAW連携（`EchoSketch`）:** 好みDNAから4トラック×4TakeのMIDIスケッチ生成および1クリック診断リジョン出力が可能です。

---

## 📚 引用（Citation）
研究や制作ワークフローでご利用の際は `CITATION.cff` をご参照ください。
