# brayer

纯 Rust PDF 引擎与文档翻译工具链：从底层 PDF 读写、字形级提取/擦除、全功能光栅化（`tiny-skia`）、ONNX 版面分析与 PP-OCRv6，到单语/双语重排与 LLM 翻译调度、NDJSON 桥服务端和独立命令行工具 `brayer`（Windows 为 `brayer.exe`）。

## 构建

```bash
# 运行全部单元与集成测试
cargo test
# 构建当前平台的原生引擎/CLI（LTO release）
cargo build --release --bin brayer
# 在 macOS 上交叉编译 Windows x64（静态链接 MSVC CRT）
cargo xwin build --release --bin brayer --target x86_64-pc-windows-msvc
```

- `rust-toolchain.toml` 固定 Rust 工具链与目标三元组（macOS arm64 / x64、Windows x64）。
- `.cargo/config.toml` 为 `x86_64-pc-windows-msvc` 启用 `-C target-feature=+crt-static`，确保 `brayer.exe` 在无 VC++ 运行库的干净 Windows 上直接启动。
- 资产缓存目录为 `~/.cache/brayer`（首次运行时自动从旧版 `~/.cache/babeldoc` 迁移）。
- `SKILL.md` 提供 CLI / agent 调用契约；本仓库以 `MIT OR Apache-2.0` 双许可发布（见 `LICENSE-MIT`、`LICENSE-APACHE` 与 `NOTICE`）。

## 成员

- `src/lib.rs`：库入口。`traces`（每页的字形轨迹）、`rawdict_pages`（每页的 rawdict JSON）、`page_bundle`（单遍提取块/墨迹框/轨迹/矢量/bboxlog/图片/表格），并导出 `engine` 模块。
- `src/bin/brayer.rs`：独立原生 `brayer` 可执行程序入口（统一承载 CLI 子命令 `translate | check | inspect | paragraphs | revise | doctor | schema` 与 `--server` NDJSON 桥）。
- `src/engine/`：纯 Rust 翻译引擎、质量门、NDJSON 桥服务端与 CLI（Phase B4，18 个子模块，彻底替换 `engine-bridge`）：
  - `mod.rs` / `errors.rs` / `pyjson.rs` / `shared.rs`：错误体系、Python 兼容 JSON 序列化（`ensure_ascii=False` / 银行家舍入）与跨引擎共享状态（`ChunkDriver` 状态机、`BoundedPrefetcher` 有界保序预取池、`Progress`、`ort_dylib_path`、`layout_model`）。
  - `upstream_data.rs` / `engines.rs` / `config.rs` / `glossary.rs` / `assets.rs` / `protocol.rs`：16 个翻译服务定义、63 种语言、`config.v3.toml` 读写与 `output_key`（解析错误不回显原始密钥行）、CSV/TSV 术语表（UTF-8 / UTF-8-SIG / ISO-8859-1）、资产校验落位与 fd 级 NDJSON 协议。
  - `translator.rs` / `review.rs` / `typeset.rs` / `pdf_ops.rs`：OpenAI 兼容 HTTP 翻译客户端（`reqwest` 禁用自动重定向、`tcp_nodelay`/128 连接池、预序列化请求体 + Condvar 动态 QPS 限流器与过闸发包计时回调 `with_dispatch_observer` + 50ms 取消中断 + `system`/`user` 前缀缓存拆分 + `synchronous=NORMAL`/节流写回 WAL SQLite 缓存 `translations.v1.db`）、模型质量复核、UAX #14 折行排版（`icu_segmenter` + `ttf.rs`）与单遍并行预扫（`upright_copy_or_load_with_prescan`）、4 文档+跨页 `RenderFontCache` 预览缓存、内存直通合并/质检（`merge_pages_returning_doc` / `judge_doc`）。
  - `own_engine/`（`mod` / `scheduler` / `orchestrator` / `prompt` / `brief`）：自适应 QPS/并发调度器（最高 64 QPS / 128 并发、8s/3× 慢尾对冲、4s Brief 超时、按需惰性 `HelloProbe`、跨重启持久化学习 QPS `~/.cache/pdf2zh/qps-pace.json` 与纯网络延迟 p50/p95/KV 缓存命中率遥测）、按页即发 Wave-1 缩短重译与 800 token / 20 段合批校验、固定 `system` 前缀 KV 缓存与文档 Brief/术语提取。
  - `ocr_engine.rs`：扫描页有界预取 + 并行 GPU 版面 + CPU PP-OCRv6 管线（正立页默认跳过 `cls`、`PDF2ZH_OCR_CLS=1` 可开启；平坦渐变图预筛与 `PDF2ZH_NO_IMAGE_OCR=1` 开关；含版心/栏间行号列过滤与跨栏粘连行裁剪重识）与多图裁剪并行光栅。
  - `text_engine/`（`mod` / `extract` / `layout` / `mutate` / `driver`）：原生文字页有界预取提取（含同基线乱序内联片段与空洞关键词回插、跨 block 无竖线表格列间隙见证、TeX 数学重音与分数横线上下块合并、下标基线与脚注尾标点分段、Dingbats 图标原位盖章、控制/零宽字符过滤、空白 span 空格保留与多级无点目录分段）、公式识别/图片 OCR 并发、空间布局/回流（含 2 行居中/右对齐识别与 1×1 `/ImageMask` 公式横线捕获擦除）与共享 `Arc<Document>` 的 2-wave 双语绘回引擎。
  - `document.rs` / `server.rs` / `cli.rs`：单次源 PDF 加载共享跨分块与补翻、质量门/单页改译编排、NDJSON 桥事件循环（终态事件前清空 active 槽位）与 `clap` CLI（含 `onnxruntime` 体检与顶层 `catch_unwind`）。
- `src/main.rs`：内部调试命令行 `brayer-debug trace | compare | lines | fonts | rawdict | erase`。
- `src/render/`：纯 Rust PDF 页面光栅化器（Phase B2，基于 `tiny-skia` + `png` + `zune-jpeg` + `hayro-{jpeg2000,ccitt,jbig2}`，彻底消除 PyMuPDF `get_pixmap`）：
  - `mod.rs`：`RenderError`、`RenderedImage`、`RenderedPng`、`render_page_rgb`、`render_page_png`、`encode_rgb_png` 与像素/递归/指令数安全上限。
  - `color.rs`：完整 PDF 色彩空间（Device/Cal/Lab/ICCBased/Indexed/Separation/DeviceN/Pattern）与 Type 0/2/3/4 PDF 函数求值器。
  - `shade.rs`：Type 1（65×65 网格 LUT 双线性插值）、Type 2 轴向、Type 3 双圆解析径向与 Type 4–7 网格渐变（自由/晶格 Gouraud 三角网格与 Coons/Tensor-Product 曲面细分），支持 `paint_shading_in_bounds` 局部裁剪框与全 PDF 混合模式。
  - `image.rs`：图像 XObject 与内联图像解码器（Flate/LZW/RL/A85/AHx/DCT/JPX/CCITT/JBIG2、1/2/4/8/16-bpc、`/ImageMask`、`/SMask`+`/Matte`、色键/显式 `/Mask`、超大扫描图受控降采样与解包前像素炸弹拦截）。
  - `glyph.rs`：TrueType/OpenType（含缺 `hhea` 子集补全）、原始 CFF/Type 2、Type 1（PFB/eexec/flex/seac）、Type 3 CharProc 轮廓提取与未嵌入 Standard 14/CJK 回退字体缓存（支持 `.ttc` 粗斜体选面、Windows `%WINDIR%` 与 `/Widths` 水平对齐缩放）。
  - `canvas.rs`：PDF 内容流 `tiny-skia` 光栅化器（`/Rotate`/`/CropBox`/`clip`、轴对齐矩形裁剪快路径 + CoW 遮罩栈、ExtGState `/SMask` 软遮罩、`/Group /Transparency` 预算化透明组、局部包围盒渐变填充、页内图像解码缓存、竖排 `*-V`/`/W2`/`/DW2`、单图失败容错跳过与操作数上限平滑截断、`/OCProperties` 与可见 `/Annots` 外观流）。
- `src/vision/`：原生 ONNX 视觉层（Phase B3，基于 `ort` `load-dynamic` + `api-30` + `coreml` + `directml`，零编译期 C++ 链接）：
  - `mod.rs`：动态加载 `libonnxruntime`/`onnxruntime.dll`、`ImageView`/`ImageBuf` 与 CoreML 缓存目录/版本失效清理。
  - `img.rs`：纯 Rust 图像与几何算子（OpenCV 11 位定点 `resize_linear`、`copy_make_border_constant`、`rot90_ccw`/`rot180`、双三次 `warp_perspective_cubic`、`dilate_2x2`、8-连通边界与旋转卡壳 `extract_min_area_rects`、Clipper 风格 `unclip_min_area_rect`、`box_score_fast`）。
  - `doclayout.rs`：DocLayout-YOLO（`with_dimension_override` 静态 `[1,3,1024,1024]`、融合 letterbox+BGR CHW 单次张量预处理 + macOS CoreML `MLProgram` v2 缓存自动回退 NeuralNetwork/CPU + Windows DirectML 失败回退 CPU + `scale_boxes`）。
  - `ocr.rs`：PP-OCRv6 det + cls + rec 完整管线（三模型并行加载、内嵌 `character` 词典、竖向补边、DBNet 后处理与预计算边界重叠框合并、密集行并行透视裁剪、查表归一化、纯推理期细粒度锁、`rec` 启用 CPU arena 与自适应 `ceil(cores/2)` 线程配额、16 批方向分类与 CTC 贪心解码）。
- `src/ttf.rs`：TrueType（`glyf`）度量、`FontRegistry` 方案 B（CID=原 GID、Flate `/CIDToGIDMap`、排序确定性 `subsetter` 子集、频次 `/ToUnicode` 修复「力」→`U+F98A`、合成缺失 CID 与 Standard 14 `/Helvetica`）。
- `src/canvas.rs`：顶原点矢量/透明度/文字画布 `PageCanvas`（支持非零 CropBox 偏移、`q/Q` 平衡包裹、`/ExtGState` 去重与碰撞重映射、NaN/inf 拒绝与 PDF 1.4 提升）。
- `src/pdf/`：自研 PDF 文件解析、编辑、改写与写出层（已替换 `lopdf`，纯 Rust + `flate2` / `aes` / `cbc` / `md-5` / `sha2` / `ttf-parser` / `subsetter`）：
  - `mod.rs`：`Document` 门面、7 步加载流程、空白创建、mutation `epoch`、全局 Form 序号、最近祖先 `get_inheritable` 与可达性 GC + Flate 压缩原子写出 `save_compact`。
  - `object.rs`：`ObjectId`、`PdfError`、`Object`、`Dictionary`、`Stream`（`Arc<[u8]>` 零拷贝）与 MuPDF 同口径浮点解析 `parse_pdf_float`。
  - `lexer.rs`：词法与递归下降对象解析（支持间接 `/Length` 与流边界容错扫描）。
  - `filter.rs`：流解压管线（Flate 截断容错、LZW EarlyChange 1/0、ASCII85/Hex、RunLength、TIFF/PNG Predictor、`Crypt` 透传）。
  - `xref.rs`：经典 xref 表、xref 流、hybrid `/XRefStm`、`/Prev` 增量链、偏移校验、损坏文件修复扫描与 `/ObjStm` 解包。
  - `crypt.rs`：标准加密处理器（V1/V2 RC4-40/128、V4 RC4/AES-128-CBC、V5 R5/R6 AES-256-CBC 与 Algorithm 2.B）。
  - `writer.rs`：经典 xref PDF 序列化（支持零克隆可达集过滤与流覆盖，写回前清理 `/Encrypt`、`/Crypt` 滤镜、`/Linearized` 与 XRef 流键）。
  - `edit.rs`：严格白名单 `Grafter`（`/Type /Page` 引用转 `null`、源 `epoch` 校验）、`new_page`、`merge_pages`、`remove_rotation`/`rotate_and_bake`、Form XObject 缓存与等比裁剪盖章 `stamp_page`、`save_dual`。
  - `redact.rs`：统一内容流改写器 `RewritePlan`（精确字形序号擦除、10% 内缩文字盒判定、图像删除、首个相交矩形线艺覆盖删除并替换为 `n` 保留裁剪、页级写时复制 `/Resources` 与全局唯一 Form 副本名）。
- `src/device.rs`：绘制与文字事件契约（`PathCmd`、`StrokeState`、`TextEventKind`、`MetaTextSpan`、`DeviceEvent`、`decode_pdf_text`），统一 8 类 MuPDF 回调的 `seqno`。
- `src/interp.rs`：内容流解释器。按绘制顺序产出字形、规则线、内联 `BI` 图像头解析（`/W`/`/H`/`/IM`）、`/OCProperties` 可选内容过滤、`/MCID` 与 `/ActualText`、`/Pattern` 平铺/渐变、可见 `/Annots` 外观流与统一 `DeviceEvent` 流（带递归与总执行次数上限）。
- `src/outline.rs`：内嵌字体轮廓解析与 GID 映射（TrueType `glyf`/`loca`/`cmap`/`post`、CFF/Type2、Type 1 PFB/eexec、Type 3 `/CharProcs` 惰性解压），按 `FT_Outline_Get_CBox` 算字形纵界。
- `src/draw.rs`：矢量路径（含相邻 `f+s` 合并为 `fs` 与 4 线矩形/四边形折叠）、`bboxlog`（与 `texttrace` `seqno` 严格对齐，单段直线与轴对齐矩形不触发虚假斜接膨胀）及图片/渐变块提取。
- `src/table.rs`：框线表格单元格检测器（对齐 PyMuPDF `table.py`，支持图形聚类边框注入、锚定有界坐标吸附防链式漂移、共享角点连通分组与 ≥2 行 ≥2 列含字过滤）。
- `src/structure.rs`：标签 PDF `/StructTreeRoot` + `/RoleMap` + `/K` 遍历与 `shown == read` 信任校验（银行家舍入对齐 Python `round(x, 1)`）。
- `src/content.rs`：内容流分词（含内联 `BDC` 字典），保留每个操作符的字节范围，改写时只动要改的字节。
- `src/stext.rs`：基于基线投影的字形几何分行与分段聚类。
- `src/rawdict.rs`：块、行、段、字（含 `/ActualText` 与精准墨迹框纵界）及 `texttrace` JSON 序列化。
- `src/rule.rs`：下划线和删除线（矩形路径，共用 `device::PathCmd`）。
- `src/font.rs`：字体的码长、字宽（含完整 Standard 14 字体宽度表）、字符。
- `src/encoding.rs`：简单字体的编码与字形名到字符。
- `src/metrics.rs`：字体的 ascender / descender。
- `src/program.rs`、`src/cff.rs`：嵌入的字体程序（sfnt 表、CFF、Type 1 头）。
- `src/color.rs`：文字与绘制颜色转 ARGB / RGB。
- `src/geom.rs`：单精度 PDF 矩形与仿射变换几何运算。
- `src/tables.rs`：静态字形名表、ISO 32000-1 Annex D 标准编码表与 CFF 标准字符串表（生成自 Adobe AGL BSD-3-Clause、pdf.js Apache-2.0 与 fontTools MIT）。
- `tests/pdf_integration.rs`：端到端与回归集成测试（OOM 防护、加密/修复、递归 pattern/Form 扇出、Widget 外观流、往返写回）。

[PROTOCOL]: 变更时同步更新本文件与对应模块头注释
