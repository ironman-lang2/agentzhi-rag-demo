#!/bin/bash
# AgentZhi RAG Demo 一键启动脚本
# 域名：agentzhi.tishen.de5.net

set -e

BACKEND_DIR="$(dirname "$0")/backend"
VENV_DIR="$BACKEND_DIR/.venv"
ENV_FILE="$BACKEND_DIR/.env"

echo ""
echo "╔══════════════════════════════════════╗"
echo "║     AgentZhi RAG Demo  v1.0         ║"
echo "║     agentzhi.tishen.de5.net         ║"
echo "╚══════════════════════════════════════╝"
echo ""

# 检查 .env
if [ ! -f "$ENV_FILE" ]; then
  echo "⚠️  未找到 .env 文件，正在使用示例配置..."
  cp "$BACKEND_DIR/.env.example" "$ENV_FILE"
  echo "✅  请编辑 $ENV_FILE 填写你的 API Key"
fi

# 创建虚拟环境
if [ ! -d "$VENV_DIR" ]; then
  echo "📦  创建 Python 虚拟环境..."
  /opt/homebrew/bin/python3.12 -m venv "$VENV_DIR"
fi

# 安装依赖
echo "📦  安装依赖（首次需要几分钟）..."
"$VENV_DIR/bin/pip" install -q -i https://pypi.tuna.tsinghua.edu.cn/simple \
  fastapi uvicorn python-dotenv python-multipart pypdf chromadb \
  langchain langchain-openai langchain-community langchain-text-splitters \
  langchain-classic sentence-transformers 2>&1 | tail -3

# 启动
echo ""
echo "🚀  启动后端服务..."
echo "    本地访问：http://localhost:8765"
echo "    线上访问：https://agentzhi.tishen.de5.net"
echo ""
echo "    按 Ctrl+C 停止"
echo ""

cd "$BACKEND_DIR" && "$VENV_DIR/bin/python" main.py
