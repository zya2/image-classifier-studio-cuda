# 画像分類スタジオ（CUDA対応 .exe 版）

ブラウザ版「画像分類スタジオ｜画像判定AI」（単一HTML）を、Windows ネイティブアプリ化し、学習・判定を **CUDA** で高速化したものです。

見本画像から多層ニューラルネット（MLP）を学習し、新しい画像を分類します。モデル・学習アルゴリズム・JSON形式はHTML版と互換です。

## ダウンロード

[Releases](../../releases) から `ImageClassifierStudio.exe`（単体で動作）または zip をダウンロードしてください。インストール不要です。

## CUDAについて

- NVIDIA GPU + CUDA対応ドライバがある環境では、学習・判定をGPU（CUDA、倍精度演算）で実行します。画面右にGPU名が表示されます。
- GPUが無い環境では自動的にCPUへフォールバックします（画面表示で確認できます）。
- CUDAランタイムはexeに静的リンクされているため、別途CUDA Toolkitのインストールは不要です（ドライバのみ必要）。

> 補足: GitHub ActionsのビルドマシンにはGPUが無いため、CIではCUDAコードのコンパイルとCPUパスのテストを行っています。GPUパスの実機確認はNVIDIA GPU搭載PCで行ってください。

## 使い方（HTML版と同じ流れ）

1. 分類ラベル（1行に1つ、2〜20件）とモデル構造を設定し「モデルを作成」
2. 「画像を開く」で画像を選択（複数可、最大200枚、ドラッグ&ドロップ可）
3. 正解ラベルのボタンで学習（学習済みサンプルは復習用に保存されます）
4. 「画像を判定」で新しい画像を分類
5. モデルは「JSONを保存」で書き出し、HTML版とも相互に読み込めます

## HTML版との違い

- UIはWin32ネイティブ（設定項目・学習パラメータは同一）
- JSONの全文表示テキストエリアの代わりに、保存／開く／コピー／貼り付けボタンで受け渡します
- 画像の読み込みはWindows Imaging Component（JPG/PNG）を使用

## ビルド方法（開発者向け）

必要なもの: Visual Studio 2022（C++）、CMake 3.24+、CUDA Toolkit 12.x（GPU版の場合）

```powershell
cmake -S . -B build -A x64 -DENABLE_CUDA=ON
cmake --build build --config Release
ctest --test-dir build -C Release
```

`build\Release\ImageClassifierStudio.exe` が生成されます。CUDAなしでビルドする場合は `-DENABLE_CUDA=OFF`（CPU専用になります）。

## 構成

| ファイル | 内容 |
|---|---|
| `src/main.cpp` | Win32 GUI、WICによる画像読み込み |
| `src/model.cpp` | MLP（学習・判定・サンプル管理・画像前処理）— HTML版と同一アルゴリズム |
| `src/cuda_engine.cu` | CUDAカーネル（順伝播・誤差逆伝播・重み更新） |
| `src/json.cpp` | モデルJSON（HTML版互換）の読み書き |
| `tests/core_tests.cpp` | コアの単体テスト |

## ライセンス

MIT
