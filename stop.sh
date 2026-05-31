#!/bin/bash
echo "🛑 停止 AgentZhi 服务..."

# 停止 uvicorn
lsof -i :8766 -t 2>/dev/null | xargs kill 2>/dev/null && echo "   后端已停止" || echo "   后端未在运行"

# 停止 cloudflared
pkill -f "cloudflared.*agentting" 2>/dev/null && echo "   Tunnel 已停止" || echo "   Tunnel 未在运行"

echo "✅ 所有服务已停止"
