#!/bin/bash
# 不使用 set -e，避免健康检查等非关键步骤导致脚本退出

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
BACKEND_DIR="$PROJECT_DIR/backend"
VENV_DIR="$BACKEND_DIR/.venv"
CF_DIR="$PROJECT_DIR/.cloudflared"
CF_CONFIG="$CF_DIR/config.yml"
CF_CREDENTIALS_DIR="$HOME/.cloudflared"

# 使用 Homebrew Python 3.12（避免 macOS 代码签名问题）
PYTHON_BIN="/opt/homebrew/bin/python3.12"

echo "=========================================="
echo "  AgentZhi RAG Demo · 一键部署"
echo "  🌐 https://agentzhi.tishen.de5.net"
echo "=========================================="
echo ""

# ─── Step 1: 检查 Python ───
if [ ! -f "$PYTHON_BIN" ]; then
  echo "❌ 未找到 Homebrew Python 3.12，请先安装：brew install python@3.12"
  exit 1
fi
echo "✅ [1/5] Python: $($PYTHON_BIN --version)"

# ─── Step 2: 安装依赖 ───
if [ ! -d "$VENV_DIR" ]; then
  echo "📦 [2/5] 首次运行，创建虚拟环境..."
  $PYTHON_BIN -m venv "$VENV_DIR"
fi

if ! "$VENV_DIR/bin/pip" show fastapi >/dev/null 2>&1; then
  echo "📦 [2/5] 安装 Python 依赖（首次需要几分钟）..."
  "$VENV_DIR/bin/pip" install -i https://pypi.tuna.tsinghua.edu.cn/simple \
    fastapi uvicorn python-dotenv python-multipart pypdf chromadb \
    langchain langchain-openai langchain-community langchain-text-splitters \
    langchain-classic sentence-transformers -q 2>&1 | tail -3
else
  echo "✅ [2/5] 依赖已安装"
fi

# ─── Step 3: 检查 .env ───
if [ ! -f "$BACKEND_DIR/.env" ]; then
  echo "⚠️  [3/5] 未找到 .env 文件，请先配置："
  echo "   cp $BACKEND_DIR/.env.example $BACKEND_DIR/.env"
  echo "   然后填入你的 API Key"
  exit 1
fi
echo "✅ [3/5] .env 配置已就绪"

# ─── Step 4: 启动后端 ───
echo "🚀 [4/5] 启动后端服务 (端口 8766)..."
cd "$BACKEND_DIR"
"$VENV_DIR/bin/uvicorn" main:app --host 0.0.0.0 --port 8766 --reload &
BACKEND_PID=$!

# 等待后端就绪（最多 15 秒，每秒重试）
BACKEND_READY=false
for i in $(seq 1 15); do
  if curl -s http://127.0.0.1:8766/api/health >/dev/null 2>&1; then
    BACKEND_READY=true
    break
  fi
  sleep 1
done

if $BACKEND_READY; then
  echo "✅ 后端启动成功 (PID: $BACKEND_PID)"
else
  echo "⚠️  后端可能仍在初始化，继续部署..."
  echo "   可稍后访问 http://localhost:8766/api/health 确认"
fi

# ─── Step 5: Cloudflare Tunnel ───
echo "🚇 [5/5] 启动 Cloudflare Tunnel..."

if [ ! -f "$CF_CREDENTIALS_DIR/cert.pem" ]; then
  echo ""
  echo "🔐 首次使用 Cloudflare Tunnel，需要授权。"
  echo "   浏览器会自动打开，请选择 de5.net 域名授权。"
  echo ""
  cloudflared tunnel login
fi

TUNNEL_NAME="agentzhi"
TUNNEL_ID=""

# 检查是否已有 tunnel
if cloudflared tunnel list 2>/dev/null | grep -q "$TUNNEL_NAME"; then
  TUNNEL_ID=$(cloudflared tunnel list 2>/dev/null | grep "$TUNNEL_NAME" | awk '{print $1}')
  echo "   Tunnel '$TUNNEL_NAME' 已存在，ID: $TUNNEL_ID"
else
  echo "   创建新 Tunnel: $TUNNEL_NAME ..."
  CREATE_OUTPUT=$(cloudflared tunnel create "$TUNNEL_NAME" 2>&1)
  TUNNEL_ID=$(echo "$CREATE_OUTPUT" | grep -oE '[a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12}' | head -1)
  
  if [ -z "$TUNNEL_ID" ]; then
    echo "❌ 创建 Tunnel 失败: $CREATE_OUTPUT"
    kill $BACKEND_PID 2>/dev/null
    exit 1
  fi
  echo "   Tunnel 创建成功，ID: $TUNNEL_ID"

  # 更新配置文件
  cat > "$CF_CONFIG" << EOF
tunnel: $TUNNEL_ID
credentials-file: $CF_CREDENTIALS_DIR/$TUNNEL_ID.json

ingress:
  - hostname: agentzhi.tishen.de5.net
    service: http://localhost:8766
  - service: http_status:404
EOF

  # 配置 DNS
  echo "   配置 DNS 路由..."
  cloudflared tunnel route dns "$TUNNEL_NAME" agentzhi.tishen.de5.net 2>/dev/null || true
fi

# 启动 Tunnel
if [ -f "$CF_CONFIG" ]; then
  cloudflared tunnel --config "$CF_CONFIG" run &
  TUNNEL_PID=$!
  echo "✅ Tunnel 启动成功 (PID: $TUNNEL_PID)"
else
  echo "⚠️  配置文件不存在，跳过 Tunnel"
  TUNNEL_PID=""
fi

# 保存 PID
echo "$BACKEND_PID" > "$PROJECT_DIR/.pids"
[ -n "$TUNNEL_PID" ] && echo "$TUNNEL_PID" >> "$PROJECT_DIR/.pids"

echo ""
echo "=========================================="
echo "  ✅ 部署完成！"
echo ""
echo "  💻 本地访问: http://localhost:8766"
echo "  🌐 线上地址: https://agentzhi.tishen.de5.net"
echo "  🛑 停止服务: ./stop.sh"
echo "=========================================="

# 保持运行
wait
