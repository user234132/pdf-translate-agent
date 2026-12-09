[README.md](https://github.com/user-attachments/files/36077032/README.md)
# PDF Translate Agent

把中文 PDF 翻译成可搜索、可复制的英文 PDF。支持简体、繁体和中英混排；扫描件可选用本地 OCR。

Translate Chinese PDFs into searchable English PDFs. Use OpenAI or a local OpenAI-compatible model such as Ollama.

[中文示例](examples/sample.zh.pdf) · [英文输出示例](examples/sample.en.pdf)（预置译文，仅用于展示排版）

中文示例嵌入了 [Noto Sans SC](https://github.com/google/fonts/tree/main/ofl/notosanssc) 字体的子集。

## 快速开始

需要 Python 3.10 或更新版本。以下命令从项目目录运行。

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install .
$env:OPENAI_API_KEY = "替换为你的 API Key"
.\.venv\Scripts\pdf-translate.exe .\examples\sample.zh.pdf -o .\sample.en.pdf
```

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
export OPENAI_API_KEY="替换为你的 API Key"
pdf-translate examples/sample.zh.pdf -o sample.en.pdf
```

默认模型为 `gpt-4.1-mini`，需要有 API 额度的密钥。可以用 `--model` 或 `PDF_TRANSLATE_MODEL` 更换。未指定 `-o` 时，在源 PDF 旁生成 `<文件名>.en.pdf`。默认不覆盖已有文件；确认要覆盖时可加 `--force`。运行 `pdf-translate --help` 查看全部参数，也可以用 `python -m pdf_translate_agent` 启动。

## 用本地模型，无需 OpenAI 密钥

安装并启动 [Ollama](https://ollama.com/)，下载示例模型，再指定本地地址和模型名称：

```bash
ollama pull qwen2.5:7b
pdf-translate input.pdf --base-url http://127.0.0.1:11434/v1 --model qwen2.5:7b
```

也支持其他 OpenAI 兼容的 Chat Completions 接口。`--base-url` 可用 `OPENAI_BASE_URL` 设置；非本机的自定义服务必须使用 HTTPS，并使用单独的 `PDF_TRANSLATE_API_KEY`。程序不会把 `OPENAI_API_KEY` 发给自定义服务。

## 扫描件 / OCR

在安装项目的同一个 Python 环境中执行 `python -m pip install ".[ocr]"`。另外安装 [Tesseract](https://tesseract-ocr.github.io/tessdoc/Installation.html)，将它加入 `PATH`，并用 `tesseract --list-langs` 确认所需语言已安装。默认需要 `chi_sim`、`chi_tra` 和 `eng` 三项；如果只装了简体中文和英文，可以指定：

```bash
pdf-translate scanned.pdf --ocr --ocr-lang chi_sim+eng
```

OCR 只处理没有可提取文字的页面，不会识别文字页里单独的图片区域。没有提取到文字的页面会在输出中标记；如果整份 PDF 都没有文字，程序会提示检查 OCR 设置并停止，不会生成空白译文。

## 工作方式与限制

- 按原页提取文字，按段落或句子切成小块，再把含汉字的块送去翻译。没有汉字的内容直接保留。译文重新分页，并标注对应的原文页码。
- 不复刻原 PDF 的版面，也不会保留图片、表格网格或表单。多栏、复杂表格、低清晰度扫描和特殊字体的读序或识别结果需要人工复核。暂不支持加密 PDF。
- 云端模式会把待翻译的文字发给所选 API，不上传原始 PDF。含有敏感内容的文件请使用可信的本地模型。模型译文也需要复核，尤其是姓名、数字和专业术语。

## 测试与发布

```bash
python -m unittest discover -s tests -v
```

测试使用模拟翻译接口，不消耗 API 额度。GitHub Actions 会在 Linux 和 Windows 上自动跑测试。

发布到 GitHub：先创建空仓库，然后在解压后的项目目录运行下列命令，把远程地址换成你自己的仓库地址。`.gitignore` 默认排除本地环境、密钥配置和项目示例以外的 PDF；提交前仍请确认暂存区没有私人文件或密钥。

```bash
git init -b main
git add .
git diff --cached --stat
git commit -m "Initial release"
git remote add origin https://github.com/YOUR-USER/pdf-translate-agent.git
git push -u origin main
```

项目使用 [MIT 许可证](LICENSE)。
