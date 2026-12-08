# brayer

[![CI](https://github.com/Snowyyyyyy1/brayer/actions/workflows/ci.yml/badge.svg)](https://github.com/Snowyyyyyy1/brayer/actions/workflows/ci.yml)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#许可证)

[English](README.md) | 简体中文

`brayer` 是一个纯 Rust 编写的 PDF 引擎与文档翻译工具链。它在单个原生二进制里完成 PDF 解析、编辑、光栅化、版面分析、OCR、字形级重排与翻译，不依赖 MuPDF、Poppler 或 Python 运行时。

仓库同时提供 Rust 库（`brayer`）、独立命令行与 NDJSON 桥服务端（`brayer`），以及底层字形/版面调试工具（`brayer-debug`）。

## 核心能力

- **PDF 解析、改写与擦除（`src/pdf/`）**：纯 Rust 实现经典 xref 表、xref 流、混合 `/XRefStm`、增量更新、损坏文件修复、RC4 / AES-128 / AES-256 加密（V1 至 V5 R6）、跨文档页面嫁接、旋转烘焙、按字形序号的内容流精确擦除、可达性 GC 与并行 Flate 压缩。
- **软件光栅化器（`src/render/`）**：基于 `tiny-skia`、`zune-jpeg` 与 `hayro-{jpeg2000,ccitt,jbig2}`。支持全部 PDF 色彩空间、Type 0/2/3/4 函数、Type 1 至 7 渐变、软遮罩、透明组、可见批注外观流，以及跨页复用的 `RenderFontCache`，内置像素、递归深度与操作符上限防护。
- **文字、表格与字体分析（`src/interp.rs`、`src/stext.rs`、`src/table.rs`、`src/ttf.rs`）**：内容流解释与字形轨迹提取、基于基线投影的几何分行分段、框线表格检测、标签 PDF `/StructTreeRoot` 遍历、TrueType/CFF/Type 1/Type 3 轮廓提取，以及确定性字体子集嵌入。
- **版面分析与 OCR（`src/vision/`）**：通过 `ort`（`load-dynamic`）在运行期动态加载 `libonnxruntime` / `onnxruntime.dll`，macOS 自动走 CoreML、Windows 自动走 DirectML，不可用时回退 CPU。内置版面检测与三阶段 PP-OCRv6（`det` / `cls` / `rec`）管线。
- **字形级重排与翻译（`src/engine/`）**：支持原生文字页与扫描页双通道，精确擦除原文字形并保留公式与矢量图形，通过 UAX #14（`icu_segmenter`）折行重排，输出单语或左右双语 PDF。内置自适应 QPS/并发调度器（最高 64 QPS / 128 并发）、SQLite 译文缓存、按页即发 Wave-1 缩短重译、漏翻质量门自动补翻与单页/单段改译。

在 Apple Silicon（macOS arm64，release 构建）上，100 页纯文字 PDF 的纯本地处理耗时 0.28 秒（2.8 ms/页），120 dpi 预览渲染配合跨页字体缓存为 7.9 ms/页。

## 安装

### 从源码编译

```bash
git clone https://github.com/Snowyyyyyy1/brayer.git
cd brayer
cargo build --release --bin brayer
```

编译产物位于 `target/release/brayer`（Windows 为 `target\release\brayer.exe`）。

### 作为 Cargo 依赖引入

```toml
[dependencies]
brayer = { git = "https://github.com/Snowyyyyyy1/brayer.git", tag = "v0.1.0" }
```

## 命令行用法

所有子命令都会在 stdout 末尾输出一行结构化 JSON（`{"command", "ok", "exit_code", ...}`），人类可读进度输出到 stderr（`-q` 可静默）。

```bash
# 将第 1-3 页以 150 DPI 离线渲染为 PNG（无需模型或 API Key）
brayer render paper.pdf --pages 1-3 --dpi 150 --out ./pages

# 离线提取标题、段落与表格为 Markdown 或 JSON
brayer extract paper.pdf --format markdown --out paper.md
brayer extract paper.pdf --format markdown --raw
brayer extract paper.pdf --format json

# 分析页数与每页路由（原生文字 vs 扫描 OCR），不调用翻译
brayer inspect paper.pdf

# 检查配置、ONNX Runtime、模型与字体是否齐备（OCR / 翻译时使用）
brayer doctor

# 翻译第 1-5 页并输出双语 PDF
brayer translate paper.pdf --pages 1-5 --out ./out

# 翻译时实时向 stdout 输出 NDJSON 进度事件
brayer translate paper.pdf --out ./out --events

# 检查已有双语 PDF 是否存在漏翻页或可疑行
brayer check out/paper.dual.pdf

# 仅重译某一页或某一段并拼回原文件
brayer paragraphs paper.pdf 3
brayer revise paper.pdf --deliverable out/paper.dual.pdf --page 3 --paragraph 2 --note "保留英文专业术语"

# 输出完整命令、参数与退出码的 JSON 描述
brayer schema

# 以 stdio NDJSON 桥服务模式启动（供桌面端前端调用）
brayer --server --config ~/.config/pdf2zh/config.v3.toml
```

退出码：`0` 成功，`1` 环境或配置不可用（先跑 `brayer doctor`），`2` 任务或质量门失败，`3` 已取消，`64` 参数错误。自动化与 Agent 调用契约见 [SKILL.md](SKILL.md)。

## 作为 Rust 库调用

```rust
use brayer::extract;
use brayer::pdf::Document;
use brayer::render;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let doc = Document::load("paper.pdf")?;

    // 以 150 DPI 将第 1 页（0-based）光栅化为 PNG
    let page = render::render_page_png(&doc, 0, 150.0)?;
    std::fs::write("page-1.png", &page.png)?;

    // 提取标题、段落与表格为 Markdown
    let extracted = extract::extract_document(&doc, None);
    println!("{}", extracted.to_markdown());
    Ok(())
}
```

连续渲染同一份 PDF 的多页时，建议复用同一个 `render::glyph::RenderFontCache` 调用 `render::render_page_png_with_cache` 或 `render::render_page_rgb_with_cache`，避免重复解析内嵌字体。

## 运行时资产

本源码仓库不包含 ONNX Runtime 动态库、模型权重或字体文件。

- **缓存目录**：`~/.cache/brayer`（首次运行时若存在旧版 `~/.cache/babeldoc`，会自动迁移）。
- **ONNX Runtime**：将 `libonnxruntime.1.30.0.dylib`（macOS）或 `onnxruntime.dll` + `DirectML.dll`（Windows）放在 `brayer` 同目录，或通过 `PDF2ZH_ORT_DYLIB` 指定路径。仅版面检测与 OCR 需要；纯 PDF 解析、光栅化与文字提取不依赖它。
- **模型与字体**：ONNX 模型位于 `~/.cache/brayer/models/`，排版与回退字体位于 `~/.cache/brayer/fonts/`。
- **配置文件**：翻译命令默认读取 `~/.config/pdf2zh/config.v3.toml`（可用 `--config` 或 `PDF2ZH_CONFIG` 覆盖）。

## 目录结构

```text
src/
├── pdf/           PDF 解析、xref 修复、RC4/AES 加解密、写出、嫁接与内容流擦除
├── render/        tiny-skia 光栅化器（色彩空间、函数、渐变、JPX/JBIG2/CCITT、字形渲染）
├── vision/        ONNX Runtime 动态加载、纯 Rust 图像算子、版面检测与 PP-OCRv6 管线
├── engine/        翻译编排、自适应 QPS 调度器、原生/OCR 重排、质量门与 CLI/桥服务
├── extract.rs     结构化 PDF 转 Markdown / 纯文本 / JSON 提取器（阅读顺序、标题与表格）
├── interp.rs      内容流解释器与字形轨迹提取
├── stext.rs       基于基线投影的几何分行与分段聚类
├── rawdict.rs     结构化块/行/段/字提取与 texttrace JSON 序列化
├── table.rs       框线表格单元格检测
├── ttf.rs         TrueType 度量、Type0 嵌入与确定性子集化
├── tables.rs      Adobe AGL（BSD-3-Clause）、ISO 32000-1 Annex D 编码与 CFF 标准字符串
├── bin/brayer.rs  主 CLI 与 --server 入口
└── main.rs        底层调试 CLI（brayer-debug）
```

## 构建与测试

Rust 工具链版本固定在 [rust-toolchain.toml](rust-toolchain.toml)。

```bash
# 运行全部单元与集成测试（完全离线，无需模型或 API Key）
cargo test --locked

# 检查所有二进制与测试目标
cargo check --all-targets

# 在 macOS 上交叉编译 Windows x64（静态链接 MSVC CRT）
cargo xwin build --release --bin brayer --target x86_64-pc-windows-msvc
```

`.cargo/config.toml` 已为 `x86_64-pc-windows-msvc` 开启 `-C target-feature=+crt-static`，产出的 `brayer.exe` 可在未安装 VC++ 运行库的干净 Windows 上直接启动。

## 许可证

本项目采用双许可，你可任选其一使用：

- MIT License（[LICENSE-MIT](LICENSE-MIT)）
- Apache License, Version 2.0（[LICENSE-APACHE](LICENSE-APACHE)）

内置标准数据表归属（Adobe Glyph List BSD-3-Clause、经 Mozilla `pdf.js` 提取的 ISO 32000-1 Annex D 编码表 Apache-2.0、经 `fontTools` 提取的 CFF 标准字符串 MIT）以及外部可选运行时资产的许可说明见 [NOTICE](NOTICE)。

<!-- [PROTOCOL]: 模块边界或对外接口变更时同步更新本文件。 -->
