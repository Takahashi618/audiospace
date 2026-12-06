# 外部のデータの出典と表示（ATTRIBUTION）

このリポジトリに含まれるデータのうち、外部から提供されたものの出典と表示を示します。**これらを組み込んだソフトウェアを配布・販売する場合は、この表示を製品側（About 画面、README、説明書など）にも載せる必要があります。**（English: [ATTRIBUTION.en.md](ATTRIBUTION.en.md)）

---

## 材質の吸音率の表（pyroomacoustics）

`audiospace/data/materials.json` にある材質ごとの吸音率（7帯域、125Hz〜8kHz）は、pyroomacoustics の材質データベースから書き出したものです（書き出しは `tools/build_materials.py`）。データベースで帯域が6つしか無い材質は、最後の値を延ばして7つにそろえました（`padded` に印があります）。材質「open」（吸音率1）は audiospace で足したもので、出典の表にはありません。`materials_ja.json` と `materials_en.json` にある短い読みやすい名前は、audiospace で付けたものです。

`assets/space_ir/` にある焼き込み済みの残響の尾は、この表の材質を使って pyroomacoustics で計算した、audiospace 自身の出力です。`assets/reverb/` の IR と同じく、外部の制約はありません。

pyroomacoustics のライセンス（MIT）:

```
Copyright (c) 2014-2017 EPFL-LCAV

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

## Viking HRTF Dataset v2

- **場所**: `assets/hrtf/viking/subj_*.sofa`（無改変）。そこから作った既定 HRTF として、水平面の `audiospace/data/default_horizontal.npz`（改変あり）と、全天球の `audiospace/data/default_sphere.npz`（測定値は変えず、npz に変換）
- **ライセンス**: Creative Commons Attribution 4.0 International (CC BY 4.0) https://creativecommons.org/licenses/by/4.0/
- **v2 の作者**: Simone Spagnol, Riccardo Miccini, Rúnar Unnthórsson — The Viking HRTF dataset v2 (2020), https://doi.org/10.5281/zenodo.4160401
- **初版の作者**: Simone Spagnol, Kristján Bjarki Purkhús, Sverrir Karl Björnsson, Rúnar Unnthórsson — The Viking HRTF dataset, Proceedings of the 16th Sound & Music Computing Conference (SMC 2019), pp. 55-60, Málaga, Spain
- **入手元**: https://sofacoustics.org/data/database/viking/

v2 と初版では著者が異なります。データセットに付属する `documentation.pdf` は、利用するときに両方を引用するよう求めています。そのため、表示文にも両方を入れています。

### 表示文（製品に記載する文言）

使うデータに合わせて、次の文面を載せます。

#### 水平面の既定 HRTF を使う場合

`audiospace.attribution()` も同じ英文を返します。

```
This software includes HRTF data from the Viking HRTF Dataset v2
by Spagnol, Miccini and Unnthorsson (2020,
https://doi.org/10.5281/zenodo.4160401), based on The Viking HRTF
dataset by Spagnol, Purkhus, Bjornsson and Unnthorsson (SMC 2019),
used under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/).
Modified: restricted to the horizontal plane, converted from SOFA to the
NumPy npz format.
```

日本語版:

```
本ソフトウェアは Viking HRTF Dataset v2（Spagnol, Miccini,
Unnthorsson 作、2020年、https://doi.org/10.5281/zenodo.4160401）の
HRTF データを含みます。元は The Viking HRTF dataset（Spagnol, Purkhus,
Bjornsson, Unnthorsson 作、SMC 2019）です。CC BY 4.0
（https://creativecommons.org/licenses/by/4.0/）のもとで使用しています。
改変: 水平面のみに限定・SOFA から NumPy の npz 形式に変換。
```

#### 全天球の既定 HRTF を使う場合

`default_hrir(full_sphere=True)` や `SpatialPlayer.open(full_sphere=True)` で使う HRTF の文面です。`audiospace.attribution(full_sphere=True)` も同じ英文を返します。

```
This software includes HRTF data from the Viking HRTF Dataset v2 by
Spagnol, Miccini and Unnthorsson (2020,
https://doi.org/10.5281/zenodo.4160401), based on The Viking HRTF
dataset by Spagnol, Purkhus, Bjornsson and Unnthorsson (SMC 2019), used
under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/).
Modified: converted from SOFA to the NumPy npz format (the measured
values are unchanged).
```

日本語版:

```
本ソフトウェアは Viking HRTF Dataset v2（Spagnol, Miccini,
Unnthorsson 作、2020年、https://doi.org/10.5281/zenodo.4160401）の
HRTF データを含みます。元は The Viking HRTF dataset（Spagnol, Purkhus,
Bjornsson, Unnthorsson 作、SMC 2019）です。CC BY 4.0
（https://creativecommons.org/licenses/by/4.0/）のもとで使用しています。
改変: SOFA から NumPy の npz 形式に変換（測定値は変えていない）。
```

#### 両方を使う場合

水平面の文面と全天球の文面を並べて載せれば確実です。

#### SOFA を無改変のまま使う場合

上の文面から、最後の改変の文（英文は「Modified」以降、日本語版は「改変:」以降）を除きます。水平面と全天球のどちらの文面から除いても、同じ文になります。

#### 別の条件で焼いた npz を使う場合

`tools/bake_hrtf_asset.py` を別の条件で焼いた場合は、npz に入る文面もその条件に合わせて変わります。既定の場所に焼き直したなら、`attribution()` の出力を使います。`--out` で別の場所に書き出した npz は `attribution()` では読めないので、`HrirSet.read_npz_meta(そのファイル)["attribution"]` で文面を取り出します。

### 研究で使う場合の引用

- Simone Spagnol, Kristján Bjarki Purkhús, Sverrir Karl Björnsson, and Rúnar Unnthórsson (2019). The Viking HRTF dataset. In: Proceedings of the 16th Sound & Music Computing Conference (SMC 2019), pages 55-60, Málaga, Spain.
- Simone Spagnol, Riccardo Miccini and Rúnar Unnthórsson (2020). The Viking HRTF dataset v2. DOI: 10.5281/zenodo.4160401

### CC BY 4.0 で許可されること・必要なこと

- **商用利用ができます。** 有償のソフトウェアに組み込んで販売できます
- **改変ができます。** リサンプリング、間引き、形式の変換をしてかまいません
- **必要な表示**: 作者名、出典、ライセンス名とそのリンク、改変した場合はその旨
- コピーレフトではないため、**組み込んだ側のソースコードを開示する義務はありません**

### データの内容

KEMAR ダミーヘッドに、20種類の人工シリコン耳介を付け替えて測定したものです。

- `subj_A.sofa` 〜 `subj_T.sofa`: 20種類の耳介それぞれの測定
- `subj_Z.sofa`: 耳介なし（pinna-less）の条件
- 各ファイルは1513方向（方位0〜355度、仰角−45〜+90度）、128タップ、48000Hzです
- ダミーヘッドで測ったものなので、個人の生体データは含まれません

耳介の形は人によって大きく違い、前後の聞き分けや仰角の知覚に直結します。20種類あるので、複数の耳介を聞き比べて、自分に合うものを選べます。

---

## 改変の記録

`audiospace` は、HRTF のデータを読み込むときに次の変換をすることがあります。これらは CC BY の「改変した場合はその旨を示す」に当たるので、ここに記録しておきます。

- サンプルレートの変換（`HrirSet.resampled()`。既定では出力デバイスのサンプルレートに合わせます）
- 受信点（receiver）を先頭の2チャンネルに切り詰めます
- 音源の座標が直交座標（Cartesian）なら、球面座標へ変換します

元のデータそのものは、`assets/hrtf/viking/` に無改変で保存してあります。
