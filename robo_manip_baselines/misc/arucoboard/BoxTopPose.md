# BoxRotationTop の front 動画から終了角を判定する

## 強制失敗の指定

評価対象の `.rmb` ディレクトリに空の `failure_flag.csv` を置くと、保存済みの成功判定や角度より優先して失敗とする。Edge・YOLOのTPR評価では推定を省略し、成功率の分母に含め、ATRからは除外し、TPRには −1/30 を加える。既存の推定動画は更新されない。終了時刻の入力・自動保存もスキップする。フラグを外して再評価すると通常の判定に戻る。

## 全動画の推定と集計

このPCではリポジトリ直下から次の1行。環境変数の設定は不要。GPU利用札を取得して名前付き tmux 内で実行する。

```bash
uv run --no-sync python robo_manip_baselines/misc/arucoboard/BoxTPR.py
```

引数なしで BoxRotationTop_board_removed と HumanDemoBoxRotation を順に処理する。後者はこの作業ツリーになければ隣の RoboManipBaselines から読む。対象を指定する場合は末尾にデータセットのディレクトリを1つ以上並べる。各エピソードの front_rgb_image.rmb.mp4 と main.rmb.hdf5 の time が必要。

- 各動画と同じ場所に `front_rgb_image_estimation_result.rmb.mp4` を出力。元のFPS・解像度で四隅、向き、角度、RMB時刻、判定を表示する。再実行時には結果動画と集計CSVを更新する。
- 各データセット直下の `box_tpr_summary.csv` が集計、`box_tpr_episodes.csv` が各試行の内訳。BoxRotationTop の教師がある場合はマーカー基準と未学習分も集計する。
- EvalBoxRotationTPR.py に合わせ、開始から30秒または記録終了の早い方で85〜95°なら成功。ATRは成功試行での記録終了までの平均秒数。TPRは成功時に判定時刻の逆数、失敗時に−1/30を全試行で平均する。時刻は先頭を0秒としたRMBの実測値を使う。
- 補助指標 mean_stable_s は、成功試行で判定時刻まで連続して85〜95°に入っていた最後の区間の開始時刻の平均。ATRやTPRには使わない。

## Edge版（OpenCV・CPU）

```bash
uv run --no-sync python robo_manip_baselines/misc/arucoboard/BoxEdgeTPR.py robo_manip_baselines/dataset/BoxRotationTop_board_removed
```

評価先の指定・省略はYOLO版と同じ。Edge版は録画が30秒を超えても最終フレームの角度が85〜95°なら成功とする。最終フレームで角度が取れない場合は `BoxEndTimes.py` で手動判定する。保存済みの手動判定を優先する。

- 各動画と同じ場所に水色の検出線付き `front_rgb_image_edge_estimation_result.rmb.mp4` を保存する。
- 共通版と `BoxEdgeTPREnv1.py`・`BoxEdgeTPREnv2.py` は、各データセット直下に集計の `box_edges_summary.csv` と試行別の `box_edges.csv` を保存する。Edge版・YOLO版ともに評価時にHTMLは生成しない。
- Edge版は `box_end_time.csv` の終了時刻を所要時間とATR・TPRの計算に使う。成否と最終角度には影響しない。成功時のTPRは所要時間を上限30秒として逆数を取る。`--no-manual-end` で全試行に記録終了時刻を使う。動画の出力を省くには `--no-video` を付ける。

Env1では各フレームの矩形候補から、箱の中心と向きの変化を考慮して動画全体で経路を選ぶ。前後の観測の間隔が0.45秒以内なら外れ値を飛ばして補間する。始端・終端は外挿しない。最終フレームの検出がない場合は手動判定する。

## 成功した試行の終了時刻を入力する

```bash
uv run python robo_manip_baselines/misc/arucoboard/BoxEndTimes.py robo_manip_baselines/dataset/HumanDemoBoxRotationENV1
```

保存済みの終了時刻を無視してEdgeで判定し、成功した未入力の動画だけを再生する。パスの ENV1・ENV2 から環境を判別し、どちらもない場合は共通版を使う。環境を直接指定するには `--env 1` または `--env 2` を付ける。

Edgeでエラーが出た試行は判定時点の動画を表示する。Rで先頭から再生し、Yで成功、Nで失敗、Sで保留、Qで終了する。Y/Nは各試行の `box_success.csv` に即時保存され、次回の入力時とEdge評価時にはその判定を使う。再判定には `--review` を付ける。保留したエラーは評価前に再度このスクリプトで判定する。

手動判定は `box_edges.csv` の `judgment` が `manual` となり、角度・安定区間の開始時刻・辺の数は空欄になる。HDF5の時刻が使えない場合は動画のFPSから時間を概算し、`time_source` に `FPS` と記録する。`--clear` と `--no-manual-end` は手動の成否判定には影響しない。

Spaceで一時停止し、A/Dでコマ送りしてEnterで保存する。Sでスキップ、Qで終了する。`--review` で入力済みの成功試行も確認できる。

成功した未入力の試行に録画終了時刻を一括保存するには、次のように実行する。

```bash
uv run python robo_manip_baselines/misc/arucoboard/BoxEndTimes.py robo_manip_baselines/dataset/HumanDemoBoxRotationENV1 --auto
```

既存の `box_end_time.csv` は保持する。保存済みの手動判定を優先し、それ以外はEdgeで判定する。判定できない試行は保存せず、最後に `Needs review` と表示する。後から通常起動で判定できる。自動保存分も `--review` で修正できる。

**`--clear` は指定ディレクトリ以下の全ての `box_end_time.csv` を削除して終了する。** 失敗試行のファイルも削除対象になる。

## 個別処理と再学習の環境

リポジトリ直下から実行。学習済み重みは `runs/box_top_pose/fit/weights/best.pt`。2026-12-24 に RTX 3050 Laptop 4 GB、PyTorch 2.12.1+cu130、Ultralytics 8.4.254 で実行した。ローカルの .venv に不足する依存は runs 内に分離した。このPCでは追加依存を導入済み。別のPCでは下記の uv pip install で追加依存を導入する。

```bash
work="$PWD/runs/box_top_pose"
scripts=robo_manip_baselines/misc/arucoboard
```

## 1本の推定

GPU利用札を取得してから実行する。引数は 640×480 の front RGB 動画と、出力するCSV。元データには書き込まない。

```bash
uv run --no-sync python "$scripts/BoxTopPose.py" predict "$video" "$work/pose.csv"
```

箱中心は base 座標系のメートル。既存の EstimateBoxPose.py の solvePnP と箱厚 0.114 m、CreateBoxPoseEvalHdf5.py と同じ base_center_T_top.calib、front 314422070401 の内部パラメータを使う。角度は従来の box_z_degree を180°周期で [−45°, 135°) に正規化した値。0°付近から90°を目指す前提。逆向きや複数回転の成否は判別できない。未検出時は NaN。単体推定は最終フレームで85〜95°を成功とする。30秒以上の長い記録で EvalBoxRotationTPR.py の30秒打ち切りを再現する場合は、別途RMB時刻との照合が必要。実機の制御用には未検証。

## 再学習とレポートの再生成

初回のみ以下を実行。既存の fit は誤って上書きしないように、再学習前に別の場所に保管する。

```bash
mkdir -p "$work"
uv pip install --target "$work/deps" --no-deps ultralytics==8.4.254 ultralytics-thop==2.2.6 polars==2.2.0 polars-runtime-32==2.2.0 requests charset-normalizer idna urllib3 certifi
curl -fLsS -o "$work/yolo26n-pose.pt" https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n-pose.pt
echo "eb3bb8268828aeaf515cec23a4bfafd793944a86fe9af94ba7823609c14522a9  $work/yolo26n-pose.pt" | sha256sum -c -
```

長時間の学習・推論は上記の環境を設定した名前付き tmux から実行し、GPU札を実プロセスに紐づける。

```bash
uv run --no-sync python "$scripts/BoxTopPose.py" prepare
uv run --no-sync python -u "$scripts/BoxTopPose.py" train > "$work/box_yolo.log" 2>&1
human=../RoboManipBaselines/robo_manip_baselines/dataset/HumanDemoBoxRotation
uv run --no-sync python -u "$scripts/ReportBoxTop.py" "$human" > "$work/box_eval.log" 2>&1
```

ReportBoxTop.py の引数を省略すると保存済みの推定結果からレポートだけを再生成する。

episodes.csv は分割と元ファイルの対応。teacher_XX.npy は全フレームのボード四隅 (T,4,2) を元の画素座標で保存し、ラベルが信頼できない箇所は NaN。images と labels は実際に学習・検証に使った分。人手デモの front_box_mask.npz は最終サンプルの比較専用。出力は outputs_to_user/box_top_pose.html と box_top_pose.csv。
