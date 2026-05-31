#!/bin/bash
# AgentTing 线上部署脚本（Caddy + FastAPI）
# 域名：tishen.de5.net
# 使用方式：./deploy.sh

set -e

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
BACKEND_DIR="$PROJECT_DIR/backend"
VENV_DIR="$BACKEND_DIR/.venv"
CADDYFILE="$PROJECT_DIR/Caddyfile"
LOG_DIR="$PROJECT_DIR/logs"

mkdir -p "$LOG_DIR"

echo ""
echo "╔══════════════════════════════════════════╗"
echo "║    AgentTing · 线上部署                  ║"
echo "║    https://tishen.de5.net                ║"
echo "╚══════════════════════════════════════════╝"
echo ""

# ── 1. 安装 Python 依赖 ──────────────────────────────────
echo "📦 [1/3] 检查 Python 依赖..."
if [ ! -d "$VENV_DIR" ]; then
  python3 -m venv "$VENV_DIR"
fi
"$VENV_DIR/bin/pip" install -q --upgrade pip
"$VENV_DIR/bin/pip" install -q -r "$BACKEND_DIR/requirements.txt"
echo "    ✅ 依赖就绪"

# ── 2. 启动后端（后台） ──────────────────────────────────
echo "🤖 [2/3] 启动 FastAPI 后端..."
# 停止旧进程
pkill -f "uvicorn.*8765" 2>/dev/null || true
sleep 1
cd "$BACKEND_DIR"
nohup "$VENV_DIR/bin/python" main.py > "$LOG_DIR/backend.log" 2>&1 &
BACKEND_PID=$!
echo "    ✅ 后端已启动 (PID: $BACKEND_PID)"
echo "    📋 日志：$LOG_DIR/backend.log"
sleep 2

# 验证后端是否正常
if curl -sf http://localhost:8765/api/health > /dev/null 2>&1; then
  echo "    ✅ 后端健康检查通过"
else
  echo "    ⚠️  后端可能还在启动中（模型加载需要约 30s），继续部署..."
fi

# ── 3. 启动 Caddy（前端 + 反代 + 自动 HTTPS）──────────────
echo "🌐 [3/3] 启动 Caddy..."
pkill -f "caddy run" 2>/dev/null || true
sleep 1
nohup caddy run --config "$CADDYFILE" > "$LOG_DIR/caddy.log" 2>&1 &
CADDY_PID=$!
echo "    ✅ Caddy 已启动 (PID: $CADDY_PID)"
echo "    📋 日志：$LOG_DIR/caddy.log"

echo ""
echo "═══════════════════════════════════════════"
echo "🎉 部署完成！"
echo ""
echo "   本地访问：http://localhost:8765"
echo "   线上访问：https://tishen.de5.net"
echo ""
echo "   ⚠️  注意：请确保："
echo "   1. tishen.de5.net 的 DNS 已指向本机公网 IP"
echo "   2. 路由器已开放 80/443 端口并指向本机"
echo "   3. 防火墙已放行 80/443 端口"
echo "═══════════════════════════════════════════"
echo ""
echo "查看日志："
echo "  后端：tail -f $LOG_DIR/backend.log"
echo "  Caddy：tail -f $LOG_DIR/caddy.log"
echo ""
echo "停止服务：./stop.sh"
