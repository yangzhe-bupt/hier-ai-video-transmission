# PING-III 6-bit 双机有声联调

[测试与验收手册（Word）](PING-III_6bit双机有声测试与验收手册.docx)包含准备、两端运行、验收、回传数据和可选受控丢包用例。

| 文件 | 用途 |
|---|---|
| [lan6_audio.py](lan6_audio.py) | 使用正式 Common32 6-bit 宽版传输画面。A 提取 AAC，B 收到音频后合成有声 MP4。 |
| [lan6_controlled_acceptance.ps1](lan6_controlled_acceptance.ps1) | 对同一片段分别运行无注入和 5% 应用层丢弃，核对补发与量化特征一致性。 |

两端使用组内分发的 `PING_6bit_有声双机测试包.zip`，或将此目录中的两个脚本复制到已验证的 `PING_6bit双机测试包_20261201.zip` 解压后的 `PING_6BIT_LAN` 根目录。该目录应包含 `adaptive/`、`assets/` 与 `bundle_manifest.json`。

有声用例用 UDP 19527 传视频特征、TCP 19528 传 AAC，视频接收完成后生成 `reconstructed_with_audio.mp4`。两端使用相同 `run-id` 和相同模型包，FFmpeg 可由系统提供或从本机 Python 环境的 `imageio-ffmpeg` 调用。示例使用 2 秒带声原片，B 先启动，A 后发送。

~~~powershell
# B 端
python -B .\lan6_audio.py receive --run-id audio01 --seconds 2

# A 端
$B = Read-Host 'B端 WLAN IPv4'
$clip = Read-Host '带原声 MP4 完整路径'
python -B .\lan6_audio.py send --run-id audio01 --host $B --video $clip --seconds 2
~~~

归档 A、B 对应的运行目录及两端 `audio_result.json`。第一个验收用例使用无人工丢包、固定宽版的文件传输。实时预览和音画流同步单独验证。
