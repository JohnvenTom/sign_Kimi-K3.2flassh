# Blender Cycles 版本说明（与 GLSL 版并存）

应需求，本工程另外提供了一套完整的 **Blender 4.2 LTS + Cycles 路径追踪** 渲染管线。两套版本并存、互不覆盖：

| 版本 | 3D 渲染技术 | 成片路径 | 分辨率 |
|---|---|---|---|
| GLSL 光线步进版（第一版） | ModernGL / GLSL Raymarching（GPU） | `output/视焦_90s.mp4` | 1920×1080 |
| **Blender Cycles 版（新增）** | **Blender 4.2 `bpy` + Cycles CPU 路径追踪 + GPU OIDN 降噪** | **`output/视焦_BlenderCycles_90s.mp4`** | **1280×720** |

Cycles 版已完成全片实测验收（分镜图 `output/storyboard_blender.jpg`，GLSL 版分镜图保留为 `output/storyboard_glsl.jpg`）：

- 视频：H.264 High / `yuv420p` / `1280×720` / **24 fps** / **精确解码 2160 帧** / 时长 **00:01:30.00**，文件约 61.9 MB（原生 2160 个 Cycles 渲染帧，无插帧）。
- 音频：AAC 立体声 / 48 kHz / 192 kbps（与 GLSL 版共用同步程序化声轨），实测平均 `-19.4 dB`、峰值 `-1.1 dB`。
- 场景工程：`output/视焦_Cycles_Scene.blend`（约 108 MB，可在 Blender 4.2 直接打开）。
- 本机全片后台总耗时约 **71 分钟**（i7-14700F CPU 路径追踪 + GT 1030 GPU OIDN 降噪）。

两版共用同一个时间轴调度器 `src/timeline.py`、同一套 Sony EVF OSD 联动器 `src/ui_link.py`、同一套手机翻拍目镜物理后处理 `src/shaders/phone.frag`，以及同一条程序化同步音轨 `output/audio.wav`，因此分镜节奏、OSD 参数、水滴挂点与音画同步完全一致，方便直接对比渲染画质。

## 1. 临时便携 Blender 的位置

- 下载的是官方便携压缩包 `blender-4.2.23-windows-x64.zip`（约 365 MB），解压在工作区内：
  `tools/blender/blender-4.2.23-windows-x64/blender.exe`
- 不写注册表、不需要管理员安装；如需清理临时文件，直接删除 `tools/` 目录即可卸载。
- 保存好的真实 `.blend` 场景工程：`output/视焦_Cycles_Scene.blend`（可用 Blender 直接打开检查网格、材质节点、灯光与相机）。

## 2. 为什么用 Cycles CPU 而不是 GPU / EEVEE

本机 GPU 为 NVIDIA GT 1030（2 GB），实测基准：

- Cycles CUDA (GT 1030)：约 `79 s/帧`（960×540 简单测试场景）——极慢，不可用。
- EEVEE Next：熬过首次约 52 s 的着色器编译后约 `2.4 s/帧`（1280×720 开光线追踪），且玻璃水滴依赖屏幕空间折射，水滴边缘外侧的广角倒置黄花与海平面会采样缺失。
- **Cycles CPU（i7-14700F 28 线程）+ GPU OpenImageDenoise + 静态 BVH 缓存 + Burley SSS**：速度最快且折射为真实路径追踪，故选用此组合。

## 3. 为 Cycles 速度做的工程优化（不牺牲真实光学）

1. **真实光路水滴折射**：水滴网格为光滑泪滴回转体，`Principled BSDF` 的 `Transmission Weight = 1.0`、`IOR = 1.333`、`Roughness = 0.008`。水滴内部影像是 Cycles 光线穿过水滴两次折射面真实追踪外部三维黄花田、花茎、海平面、海蚀柱与天空形成的倒立实像，再用拉普拉斯清晰度扫描标定 `focus_distance` 合焦面。
2. **真实 55mm 光学 DoF**：相机 `lens = 55 mm`、9 叶片光圈（`aperture_blades = 9`）、`aperture_fstop` 按分镜曲线驱动；对焦放大 `x5.9 / x11.7` 通过缩小 `sensor_width`（数码裁切，保持 55mm 镜头透视与物理入瞳）并用 `shift_x / shift_y` 将水滴对准画面中心实现，因此放大后弥散圆自然按比例放大。
3. **花瓣与黄花材质**：Principled（含少量 SSS + Coat 湿光）与 Translucent BSDF 按权重混合 + 程序化褶皱 Noise / 放射 Wave 叶脉 Bump 法线贴图 + UV 径向渐变（虞美人基部深红斑到亮橙边缘）。边缘锯齿为网格真实几何轮廓顶点（97 阶正弦锯齿与波瓣）。
4. **静态几何 BVH 缓存（`use_persistent_data = True`）**：3072 朵黄花带 3D 倾侧与细花茎，合并为约数十个空间分块静态网格；地形、海面、海蚀柱为静态网格；花头、花茎与水滴只做刚体矩阵/缩放变换。全部 BVH 在首帧构建一次后全程缓存，逐帧 BVH 更新时间约 0.04 s。
5. **世界光重要性图只建一次**：风暴与雨后的明暗变化只调整相机 `scene.view_settings.exposure`（后曝光，不触发世界光重算）和外部影调分级；海浪动态通过 `Texture Coordinate → Object` 引用空物体 `WaveMover` 的位移驱动波法线与泡沫噪声（符合“Gerstner 波或噪声法线模拟海浪”要求），移动空物体矩阵不触碰材质节点树，避免每帧重算世界灯光重要性图。
6. **分章自适应采样 + OIDN 降噪**：合焦水滴特写段 `samples = 10`、远景段 `8`、失焦风暴散景段 `6`，`adaptive_min_samples = 4`、`adaptive_threshold = 0.14`，开启 `denoising_input_passes = RGB_ALBEDO_NORMAL` 保留边缘细节。外层手机翻拍颗粒与目镜光学进一步柔化微量残余噪点。

## 4. 模块文件

- `blender_src/build_and_render.py`（在 Blender 自带 Python 中运行）：
  - `bpy` 构建地形、海面、海蚀柱、分块黄花田、9 株虞美人（花茎 Empty 枢轴 + 多材质花头合并网格）、双水滴、Sun 灯、Nishita 天空 + 多层 FBM 云 World 节点。
  - 直接导入工作区 `src/timeline.py` 的 `Timeline`，逐帧更新相机、光圈、焦点、放大器传感器裁切、花茎风摆、水滴世界挂点与坠落矩阵。
  - 输出 16-bit PNG（AgX 视图变换）与每帧 JSON（包含由 Blender `world_to_camera_view` 计算的水滴屏幕投影 `af_ndc`，保证 OSD 对焦框像素级锁定 3D 水滴）。
- `blender_src/post_wrap.py`（在系统 Python 中运行）：
  - 读取 16-bit PNG 并线性化，GPU 计算 5 级高光 Bloom，经 `src/shaders/compose_blender.frag` 做低饱和分级、OSD 合成、MF 峰值线与 9 叶虹膜收束，再送入原有 `src/shaders/phone.frag` 完成 `tremor / grain / moire / eyepiece / CA` 目镜翻拍物理层，输出原生 1280×720 RGB 帧。
- `blender_src/pipeline_driver.py`（系统 Python 总控）：
  - 将全片分为 **12 段 × 180 帧**，逐段调用 Blender 后台渲染 → GPU 封装 → FFmpeg `libx264`（CRF 18）编码 → 写入 `.done.json` 断点标记并清理该段临时 PNG。
  - 中断后重跑同一命令会**自动跳过已完成分段**继续渲染。
  - 12 段全部完成后自动无损拼接（`-c:v copy`）并混入 `output/audio.wav`（AAC 192 kbps）。

## 5. 可重复运行命令

在工作区根目录 `D:\created\sign_Kimi-K3.2flassh` 下（系统 Python 需已装 `moderngl`、`Pillow`、`numpy`、`opencv-python`、`imageio-ffmpeg`）：

```bash
# 1. 渲染 6 张跨章节端到端预览帧（含 Blender Cycles 渲染与 EVF 封装）
python blender_src/pipeline_driver.py --preview

# 2. 渲染全片 2160 原生 Cycles 帧（支持断点续渲）并自动拼接混流
python blender_src/pipeline_driver.py --render

# 3. 单独调用 Blender 构建并保存 .blend 工程（也可在后台渲染时用 build_and_render.py 直接渲染指定帧区间）
./tools/blender/blender-4.2.23-windows-x64/blender.exe -b --factory-startup \
  -P blender_src/build_and_render.py -- --start 0 --end 24 --width 960 --height 540 \
  --save-blend "D:/created/sign_Kimi-K3.2flassh/output/视焦_Cycles_Scene.blend"
```
