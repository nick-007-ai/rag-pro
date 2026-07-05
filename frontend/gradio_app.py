"""
Enterprise RAG System - Gradio Frontend

功能模块：
  1. 📄 文档上传：支持 PDF/MD/TXT，自动检测大小和格式
  2. 💬 智能问答：在线查询，支持混合检索 + Corrective RAG
  3. 📊 系统状态：实时健康检查、统计信息
  4. 🔍 检索追踪：查看每次查询的完整链路

启动方式：
    python frontend/gradio_app.py
    或指定端口: python frontend/gradio_app.py --port 7860
"""

import os
import sys
import time
import json
import argparse
from pathlib import Path
from typing import List, Optional, Dict, Any

# 确保项目根路径在 sys.path 中
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import gradio as gr
import requests
from loguru import logger

from config.settings import get_settings
from utils.logger import setup_logging, get_logger

setup_logging()
_log = get_logger(__name__)

# ═══════════════════════════════════════════════════════════════
# Configuration
# ═══════════════════════════════════════════════════════════════

settings = get_settings()
API_BASE = f"http://{settings.API_HOST}:{settings.API_PORT}"
MAX_SIZE_MB = settings.MAX_UPLOAD_SIZE_MB
MAX_SIZE_BYTES = MAX_SIZE_MB * 1024 * 1024
ALLOWED_EXTS = [e.strip() for e in settings.ALLOWED_UPLOAD_EXTENSIONS.split(",")]

# 前端静态资源
CUSTOM_CSS = """
/* ── 全局样式 ── */
.gradio-container {
    max-width: 1400px !important;
    margin: 0 auto !important;
}
.main-header {
    text-align: center;
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    padding: 24px;
    border-radius: 12px;
    color: white;
    margin-bottom: 20px;
}
.main-header h1 {
    margin: 0;
    font-size: 2em;
    font-weight: 700;
}
.main-header p {
    margin: 8px 0 0;
    opacity: 0.9;
    font-size: 1.1em;
}
/* ── 状态徽章 ── */
.status-badge {
    display: inline-block;
    padding: 4px 12px;
    border-radius: 20px;
    font-weight: 600;
    font-size: 0.85em;
}
.status-healthy { background: #d4edda; color: #155724; }
.status-degraded { background: #fff3cd; color: #856404; }
.status-down { background: #f8d7da; color: #721c24; }
/* ── 卡片 ── */
.result-card {
    border: 1px solid #e0e0e0;
    border-radius: 10px;
    padding: 16px;
    margin: 8px 0;
    background: #fafafa;
}
.source-tag {
    display: inline-block;
    background: #e3f2fd;
    color: #1565c0;
    padding: 3px 10px;
    border-radius: 12px;
    font-size: 0.8em;
    margin: 2px;
}
.confidence-bar {
    height: 6px;
    border-radius: 3px;
    background: linear-gradient(90deg, #4caf50, #ff9800, #f44336);
}
"""

# ═══════════════════════════════════════════════════════════════
# Helper Functions
# ═══════════════════════════════════════════════════════════════

def _check_api_health() -> dict:
    """检查 API 健康状态"""
    try:
        resp = requests.get(f"{API_BASE}/health", timeout=5)
        return resp.json()
    except Exception as e:
        return {"status": "down", "error": str(e)}


def _format_file_size(size_bytes: int) -> str:
    """格式化文件大小"""
    if size_bytes < 1024:
        return f"{size_bytes} B"
    elif size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KB"
    else:
        return f"{size_bytes / (1024 * 1024):.1f} MB"


# ═══════════════════════════════════════════════════════════════
# Tab 1: Document Upload
# ═══════════════════════════════════════════════════════════════

def validate_upload(file) -> tuple:
    """
    验证上传文件的大小和格式

    Returns:
        (status_html, file_info_str, can_upload: bool)
    """
    if file is None:
        return (
            '<div style="color:#999;padding:20px;text-align:center;">⏳ 等待上传文件...</div>',
            "",
            gr.update(interactive=False),
        )

    filename = os.path.basename(file.name) if hasattr(file, 'name') else str(file)
    file_path = file.name if hasattr(file, 'name') else str(file)
    file_size = os.path.getsize(file_path) if os.path.exists(file_path) else 0
    ext = Path(filename).suffix.lower()

    # 格式检查
    if ext not in ALLOWED_EXTS:
        return (
            f'<div style="color:#f44336;padding:20px;text-align:center;font-size:1.2em;">'
            f'❌ 不支持的格式: <b>{ext}</b><br>'
            f'<small>允许: {", ".join(ALLOWED_EXTS)}</small></div>',
            f"格式错误: {ext}",
            gr.update(interactive=False),
        )

    # 大小检查
    if file_size > MAX_SIZE_BYTES:
        return (
            f'<div style="color:#f44336;padding:20px;text-align:center;font-size:1.2em;">'
            f'❌ 文件过大: <b>{_format_file_size(file_size)}</b><br>'
            f'<small>限制: {MAX_SIZE_MB} MB</small></div>',
            f"大小超限: {_format_file_size(file_size)} > {MAX_SIZE_MB} MB",
            gr.update(interactive=False),
        )

    # 通过验证
    file_type_map = {".pdf": "📕 PDF", ".md": "📝 Markdown", ".markdown": "📝 Markdown", ".txt": "📄 TXT"}
    file_type_label = file_type_map.get(ext, "📎 文件")

    return (
        f'<div style="color:#4caf50;padding:20px;text-align:center;font-size:1.2em;">'
        f'✅ 文件验证通过<br>'
        f'<small>{file_type_label} | {_format_file_size(file_size)} | {filename}</small></div>',
        f"{file_type_label} | {_format_file_size(file_size)} | {filename}",
        gr.update(interactive=True),
    )


def upload_document(file, category: str) -> str:
    """
    上传文档到 RAG API，返回 HTML 格式结果
    """
    if file is None:
        return '<div style="color:#999;">请先选择文件</div>'

    file_path = file.name if hasattr(file, 'name') else str(file)
    filename = os.path.basename(file_path)

    try:
        with open(file_path, "rb") as f:
            resp = requests.post(
                f"{API_BASE}/upload",
                files={"file": (filename, f)},
                data={"category": category},
                timeout=120,
            )

        if resp.status_code == 200:
            data = resp.json()
            if data.get("success"):
                return f"""<div style="color:#4caf50;padding:12px;">
<h3>✅ 上传成功</h3>
<table style="width:100%;border-collapse:collapse;">
<tr><td style="padding:6px;border-bottom:1px solid #eee;">📁 文件</td><td style="padding:6px;border-bottom:1px solid #eee;"><b>{data['filename']}</b></td></tr>
<tr><td style="padding:6px;border-bottom:1px solid #eee;">📋 类型</td><td style="padding:6px;border-bottom:1px solid #eee;">{data['file_type']}</td></tr>
<tr><td style="padding:6px;border-bottom:1px solid #eee;">🔢 Chunks</td><td style="padding:6px;border-bottom:1px solid #eee;"><b>{data['chunk_count']}</b></td></tr>
<tr><td style="padding:6px;border-bottom:1px solid #eee;">🆔 Doc ID</td><td style="padding:6px;border-bottom:1px solid #eee;"><code>{data['doc_id']}</code></td></tr>
<tr><td style="padding:6px;">💬 状态</td><td style="padding:6px;">{data.get('message', 'OK')}</td></tr>
</table>
</div>"""
            else:
                return f'<div style="color:#f44336;">❌ 上传失败: {data.get("message", "Unknown")}</div>'
        else:
            return f'<div style="color:#f44336;">❌ API 错误 ({resp.status_code}): {resp.text[:300]}</div>'
    except requests.exceptions.ConnectionError:
        return f'<div style="color:#f44336;">❌ 无法连接 API 服务 ({API_BASE})<br>请先启动: <code>uvicorn api.main:app</code></div>'
    except Exception as e:
        return f'<div style="color:#f44336;">❌ 上传异常: {str(e)}</div>'


# ═══════════════════════════════════════════════════════════════
# Tab 2: Chat / Query
# ═══════════════════════════════════════════════════════════════

def chat_query(
    query: str,
    top_k: int,
    use_hybrid: bool,
    use_rerank: bool,
    use_corrective: bool,
    use_cache: bool,
    filter_category: str,
    history: list,
) -> tuple:
    """
    发送查询到 /chat API，返回答案 + 来源 + 追踪信息
    """
    if not query or not query.strip():
        history.append({"role": "user", "content": query})
        history.append({"role": "assistant", "content": "⚠️ 请输入问题"})
        return "", history, "", "", "", ""

    # 调用 API
    payload = {
        "query": query.strip(),
        "top_k": int(top_k),
        "use_hybrid": use_hybrid,
        "use_rerank": use_rerank,
        "use_corrective_rag": use_corrective,
        "use_cache": use_cache,
    }
    if filter_category and filter_category.strip():
        payload["filter_category"] = filter_category.strip()

    try:
        resp = requests.post(
            f"{API_BASE}/chat",
            json=payload,
            timeout=180,
        )

        if resp.status_code != 200:
            error_msg = f"❌ API 错误 ({resp.status_code}): {resp.text[:200]}"
            history.append({"role": "user", "content": query})
            history.append({"role": "assistant", "content": error_msg})
            return "", history, error_msg, "", "", ""

        data = resp.json()

        # 格式化回答
        answer = data.get("answer", "")
        confidence = data.get("confidence", 0.0)
        trace_id = data.get("trace_id", "")
        retries = data.get("retry_count", 0)
        cache_hit = data.get("cache_hit", False)
        sources = data.get("sources", [])

        # 构建置信度颜色
        if confidence >= 0.7:
            conf_color = "#4caf50"
            conf_label = "高"
        elif confidence >= 0.4:
            conf_color = "#ff9800"
            conf_label = "中"
        else:
            conf_color = "#f44336"
            conf_label = "低"

        # 格式化来源为 HTML
        sources_html = ""
        if sources:
            sources_html += '<div style="margin-top:10px;">'
            for i, src in enumerate(sources[:10], 1):
                score = src.get("score", 0)
                sources_html += f"""
<div class="result-card">
  <b>📎 来源 {i}</b>
  <span class="source-tag">得分: {score:.4f}</span><br>
  <small>📁 {src.get('file', 'N/A')}</small><br>
  <small>📖 {src.get('title', 'N/A')}</small><br>
  <small style="color:#666;">{src.get('text_preview', '')[:150]}...</small>
</div>"""
            sources_html += '</div>'
        else:
            sources_html = '<div style="color:#999;padding:10px;">未找到相关来源</div>'

        # 追踪信息
        trace_html = f"""
<div style="font-size:0.9em;padding:10px;background:#f5f5f5;border-radius:8px;">
  <b>🔍 追踪信息</b><br>
  <table style="font-size:0.85em;">
    <tr><td>Trace ID</td><td><code>{trace_id}</code></td></tr>
    <tr><td>置信度</td><td style="color:{conf_color};"><b>{confidence:.3f}</b> ({conf_label})</td></tr>
    <tr><td>重试次数</td><td>{retries}</td></tr>
    <tr><td>缓存</td><td>{'✅ 命中' if cache_hit else '❌ 未命中'}</td></tr>
    <tr><td>来源数</td><td>{len(sources)}</td></tr>
  </table>
</div>"""

        # 统计概览
        stats_html = f"""
<div style="display:flex;gap:10px;flex-wrap:wrap;margin:10px 0;">
  <div style="flex:1;min-width:80px;background:#e3f2fd;padding:10px;border-radius:8px;text-align:center;">
    <div style="font-size:0.8em;color:#666;">置信度</div>
    <div style="font-size:1.5em;font-weight:700;color:{conf_color};">{confidence:.1%}</div>
  </div>
  <div style="flex:1;min-width:80px;background:#e8f5e9;padding:10px;border-radius:8px;text-align:center;">
    <div style="font-size:0.8em;color:#666;">来源</div>
    <div style="font-size:1.5em;font-weight:700;">{len(sources)}</div>
  </div>
  <div style="flex:1;min-width:80px;background:#fff3e0;padding:10px;border-radius:8px;text-align:center;">
    <div style="font-size:0.8em;color:#666;">重试</div>
    <div style="font-size:1.5em;font-weight:700;">{retries}</div>
  </div>
</div>"""

        # 更新聊天历史
        history.append({"role": "user", "content": query})
        history.append({"role": "assistant", "content": answer})

        return "", history, answer, sources_html, trace_html, stats_html

    except requests.exceptions.ConnectionError:
        error_msg = f"❌ 无法连接 API ({API_BASE})，请确保服务已启动"
        history.append({"role": "user", "content": query})
        history.append({"role": "assistant", "content": error_msg})
        return "", history, error_msg, "", "", ""
    except Exception as e:
        error_msg = f"❌ 查询异常: {str(e)}"
        history.append({"role": "user", "content": query})
        history.append({"role": "assistant", "content": error_msg})
        return "", history, error_msg, "", "", ""


# ═══════════════════════════════════════════════════════════════
# Tab 3: System Status
# ═══════════════════════════════════════════════════════════════

def refresh_status() -> tuple:
    """刷新系统状态"""
    try:
        health = _check_api_health()
        stats_resp = requests.get(f"{API_BASE}/stats", timeout=5)
        stats = stats_resp.json() if stats_resp.status_code == 200 else {}
    except Exception:
        health = {"status": "down"}
        stats = {}

    # 状态徽章
    status_map = {
        "healthy": ('<span class="status-badge status-healthy">✅ Healthy</span>', "#4caf50"),
        "degraded": ('<span class="status-badge status-degraded">⚠️ Degraded</span>', "#ff9800"),
        "down": ('<span class="status-badge status-down">❌ Down</span>', "#f44336"),
    }
    badge, color = status_map.get(health.get("status", "down"), status_map["down"])

    # Milvus 信息
    milvus_info = stats.get("milvus", {})
    trace_info = stats.get("traces", {})
    uptime = stats.get("uptime_seconds", 0)

    status_html = f"""
<div style="padding:20px;">
  <h2>{badge}</h2>
  <hr>

  <h3>🖥️ 服务信息</h3>
  <table style="width:100%;">
    <tr><td>版本</td><td><b>{health.get('version', 'N/A')}</b></td></tr>
    <tr><td>运行时间</td><td><b>{uptime:.0f}s</b></td></tr>
    <tr><td>Milvus</td><td>{'✅' if health.get('milvus_connected') else '❌'}</td></tr>
    <tr><td>Redis</td><td>{'✅' if health.get('redis_connected') else '❌'}</td></tr>
    <tr><td>Collection</td><td>{'✅' if health.get('collection_exists') else '❌'}</td></tr>
  </table>

  <h3>📊 Milvus 统计</h3>
  <table style="width:100%;">
    <tr><td>Collection</td><td><b>{milvus_info.get('collection_name', 'N/A')}</b></td></tr>
    <tr><td>文档数</td><td><b>{milvus_info.get('row_count', 0):,}</b></td></tr>
    <tr><td>已加载</td><td>{'✅' if milvus_info.get('loaded') else '❌'}</td></tr>
  </table>

  <h3>🔍 检索统计</h3>
  <table style="width:100%;">
    <tr><td>总追踪</td><td><b>{trace_info.get('total_traces', 0):,}</b></td></tr>
    <tr><td>平均耗时</td><td><b>{trace_info.get('avg_duration_ms', 0):.1f} ms</b></td></tr>
    <tr><td>平均置信度</td><td><b>{trace_info.get('avg_confidence', 0):.3f}</b></td></tr>
    <tr><td>缓存命中率</td><td><b>{trace_info.get('cache_hit_rate', 0):.1%}</b></td></tr>
    <tr><td>重试率</td><td><b>{trace_info.get('retry_rate', 0):.1%}</b></td></tr>
  </table>
</div>"""

    # 状态 JSON
    status_json = json.dumps({
        "health": health,
        "milvus": milvus_info,
        "traces": trace_info,
        "uptime": uptime,
    }, ensure_ascii=False, indent=2)

    return status_html, status_json


# ═══════════════════════════════════════════════════════════════
# Tab 4: Trace Viewer
# ═══════════════════════════════════════════════════════════════

def list_traces(limit: int = 20) -> tuple:
    """获取追踪列表"""
    try:
        resp = requests.get(f"{API_BASE}/traces", params={"limit": limit}, timeout=10)
        if resp.status_code == 200:
            data = resp.json()
            traces = data.get("traces", [])
            return _format_trace_list(traces), json.dumps(traces, ensure_ascii=False, indent=2)
        else:
            return f'<div style="color:#f44336;">API 错误: {resp.status_code}</div>', "[]"
    except Exception as e:
        return f'<div style="color:#f44336;">获取失败: {e}</div>', "[]"


def get_trace_detail(trace_id: str) -> tuple:
    """获取单条追踪详情"""
    if not trace_id or not trace_id.strip():
        return '<div style="color:#999;">请输入 Trace ID</div>', "{}"

    try:
        resp = requests.get(f"{API_BASE}/trace/{trace_id.strip()}", timeout=10)
        if resp.status_code == 200:
            data = resp.json()
            return _format_trace_detail(data), json.dumps(data, ensure_ascii=False, indent=2)
        elif resp.status_code == 404:
            return f'<div style="color:#f44336;">追踪 {trace_id} 不存在</div>', "{}"
        else:
            return f'<div style="color:#f44336;">API 错误: {resp.status_code}</div>', "{}"
    except Exception as e:
        return f'<div style="color:#f44336;">查询失败: {e}</div>', "{}"


def _format_trace_list(traces: list) -> str:
    """格式化追踪列表为 HTML"""
    if not traces:
        return '<div style="color:#999;padding:20px;text-align:center;">暂无追踪记录</div>'

    rows = ""
    for t in traces[:50]:
        conf = t.get("confidence", 0)
        conf_color = "#4caf50" if conf >= 0.7 else ("#ff9800" if conf >= 0.4 else "#f44336")
        rows += f"""
<tr style="border-bottom:1px solid #eee;">
  <td style="padding:6px;"><code>{t.get('trace_id', '')}</code></td>
  <td style="padding:6px;max-width:200px;overflow:hidden;">{t.get('query', '')[:60]}</td>
  <td style="padding:6px;">{t.get('total_duration_ms', 0):.0f}ms</td>
  <td style="padding:6px;color:{conf_color};font-weight:700;">{conf:.3f}</td>
  <td style="padding:6px;">{t.get('retry_count', 0)}</td>
  <td style="padding:6px;">{'✅' if t.get('cache_hit') else '❌'}</td>
</tr>"""

    return f"""
<table style="width:100%;border-collapse:collapse;font-size:0.9em;">
<tr style="background:#f5f5f5;">
  <th style="padding:8px;text-align:left;">Trace ID</th>
  <th style="padding:8px;text-align:left;">查询</th>
  <th style="padding:8px;text-align:left;">耗时</th>
  <th style="padding:8px;text-align:left;">置信度</th>
  <th style="padding:8px;text-align:left;">重试</th>
  <th style="padding:8px;text-align:left;">缓存</th>
</tr>
{rows}
</table>
"""


def _format_trace_detail(data: dict) -> str:
    """格式化单条追踪详情"""
    nodes_html = ""
    for node in data.get("nodes", []):
        step = node.get("step", "")
        duration = node.get("duration_ms", 0)
        error = node.get("error")
        meta = node.get("metadata", {})

        icon_map = {
            "dense_search": "🔍", "sparse_search": "📝", "hybrid_search": "🔀",
            "rerank": "🎯", "llm_generation": "🤖", "query_rewrite": "✏️",
            "retrieve_attempt": "🔄",
        }
        icon = icon_map.get(step, "📌")

        error_html = f'<span style="color:#f44336;">❌ {error}</span>' if error else ""
        nodes_html += f"""
<div style="border-left:3px solid #667eea;margin:8px 0;padding:8px 12px;background:#fafafa;">
  <b>{icon} {step}</b>
  <span style="color:#666;float:right;">{duration:.1f}ms</span>
  {error_html}
  <br><small style="color:#999;">{json.dumps(meta, ensure_ascii=False)[:200]}</small>
</div>"""

    sources = data.get("sources", [])
    sources_html = ""
    for src in sources[:5]:
        sources_html += f"""
<div style="font-size:0.85em;margin:4px 0;padding:6px;background:#f9f9f9;border-radius:4px;">
  📁 {src.get('file', '')} | 📖 {src.get('title', '')} | 得分: {src.get('score', 0):.3f}
</div>"""

    return f"""
<div style="padding:10px;">
  <h3>📋 追踪: <code>{data.get('trace_id', '')}</code></h3>
  <p>查询: <b>{data.get('query', '')}</b></p>
  <p>总耗时: <b>{data.get('total_duration_ms', 0):.1f}ms</b> | 置信度: <b>{data.get('confidence', 0):.3f}</b></p>

  <h4>🔗 检索链路</h4>
  {nodes_html}

  <h4>📎 来源 ({len(sources)})</h4>
  {sources_html}

  <h4>💬 回答</h4>
  <div style="background:#f5f5f5;padding:12px;border-radius:8px;max-height:300px;overflow-y:auto;">
    {data.get('final_answer', 'N/A')[:2000]}
  </div>
</div>"""


# ═══════════════════════════════════════════════════════════════
# Gradio App Builder
# ═══════════════════════════════════════════════════════════════

def create_app() -> gr.Blocks:
    """创建 Gradio 应用"""

    with gr.Blocks(
        title="Enterprise RAG System",
        analytics_enabled=False,
    ) as app:

        # ── Header ──────────────────────────────────────────
        gr.HTML("""
        <div class="main-header">
            <h1>🏢 Enterprise RAG System</h1>
            <p>企业级混合检索 RAG 知识库 | Dense + Sparse BM25 | Corrective RAG</p>
        </div>
        """)

        # ── Tabs ────────────────────────────────────────────
        with gr.Tabs():

            # ═══════════════════════════════════════════════════
            # Tab 1: 文档上传
            # ═══════════════════════════════════════════════════
            with gr.TabItem("📄 文档上传", id="upload"):
                with gr.Row():
                    with gr.Column(scale=1):
                        gr.Markdown(f"""
                        ### 📋 上传规范
                        - **格式**: PDF / Markdown / TXT
                        - **大小限制**: ≤ **{MAX_SIZE_MB} MB**
                        - **编码**: UTF-8（TXT/MD）

                        > 💡 上传后自动触发 Ingestion Pipeline：
                        > Load → Parse → Chunk → Embed → Milvus
                        """)

                    with gr.Column(scale=2):
                        file_input = gr.File(
                            label="选择文档",
                            file_types=[".pdf", ".md", ".markdown", ".txt"],
                            type="filepath",
                        )
                        with gr.Row():
                            category_input = gr.Textbox(
                                label="分类标签（可选）",
                                placeholder="如: technical, manual, legal, finance...",
                                value="general",
                            )

                # 文件验证状态
                validation_html = gr.HTML(
                    '<div style="color:#999;padding:20px;text-align:center;">⏳ 等待上传文件...</div>'
                )
                file_info_state = gr.State("")

                # 上传按钮
                with gr.Row():
                    upload_btn = gr.Button("🚀 上传并索引", variant="primary", size="lg", interactive=False)

                # 上传结果
                upload_result = gr.HTML()

                # 事件绑定
                file_input.change(
                    fn=validate_upload,
                    inputs=[file_input],
                    outputs=[validation_html, file_info_state, upload_btn],
                )
                upload_btn.click(
                    fn=upload_document,
                    inputs=[file_input, category_input],
                    outputs=[upload_result],
                )

            # ═══════════════════════════════════════════════════
            # Tab 2: 智能问答
            # ═══════════════════════════════════════════════════
            with gr.TabItem("💬 智能问答", id="chat"):
                with gr.Row():
                    # 左侧：对话区
                    with gr.Column(scale=3):
                        chatbot = gr.Chatbot(
                            label="对话历史",
                            height=400,
                        )
                        with gr.Row():
                            query_input = gr.Textbox(
                                label="输入问题",
                                placeholder="例如: Milvus 如何配置 HNSW 索引参数？...",
                                scale=8,
                                lines=2,
                            )
                            send_btn = gr.Button("发送 ▶️", variant="primary", scale=1)

                        with gr.Accordion("⚙️ 检索设置", open=False):
                            with gr.Row():
                                top_k_slider = gr.Slider(
                                    1, 50, value=10, step=1, label="Top-K 检索数量"
                                )
                                filter_input = gr.Textbox(
                                    label="分类过滤", placeholder="留空 = 全部"
                                )
                            with gr.Row():
                                hybrid_cb = gr.Checkbox(True, label="混合检索 (Hybrid)")
                                rerank_cb = gr.Checkbox(False, label="Cross-encoder 精排")
                                corrective_cb = gr.Checkbox(True, label="Corrective RAG")
                                cache_cb = gr.Checkbox(True, label="使用缓存")

                    # 右侧：结果详情
                    with gr.Column(scale=2):
                        stats_html = gr.HTML("<div style='color:#999;padding:20px;text-align:center;'>等待查询...</div>")
                        sources_html = gr.HTML()
                        trace_html = gr.HTML()

                # 事件绑定
                chat_state = gr.State([])
                send_event = send_btn.click(
                    fn=chat_query,
                    inputs=[
                        query_input, top_k_slider, hybrid_cb, rerank_cb,
                        corrective_cb, cache_cb, filter_input, chat_state,
                    ],
                    outputs=[
                        query_input, chatbot, chatbot, sources_html, trace_html, stats_html,
                    ],
                )
                query_input.submit(
                    fn=chat_query,
                    inputs=[
                        query_input, top_k_slider, hybrid_cb, rerank_cb,
                        corrective_cb, cache_cb, filter_input, chat_state,
                    ],
                    outputs=[
                        query_input, chatbot, chatbot, sources_html, trace_html, stats_html,
                    ],
                )

                # Clear chat
                def clear_chat():
                    return [], "", "", "", "", None
                clear_btn = gr.Button("🗑️ 清空对话", size="sm")
                clear_btn.click(
                    fn=clear_chat,
                    outputs=[chatbot, sources_html, trace_html, stats_html, query_input, chat_state],
                )

            # ═══════════════════════════════════════════════════
            # Tab 3: 系统状态
            # ═══════════════════════════════════════════════════
            with gr.TabItem("📊 系统状态", id="status"):
                with gr.Row():
                    refresh_btn = gr.Button("🔄 刷新状态", variant="secondary", size="lg")
                with gr.Row():
                    status_html = gr.HTML("<div style='color:#999;padding:40px;text-align:center;'>点击刷新获取系统状态</div>")
                with gr.Accordion("📋 原始 JSON", open=False):
                    status_json = gr.Code(language="json", label="Raw JSON")

                refresh_btn.click(fn=refresh_status, outputs=[status_html, status_json])

            # ═══════════════════════════════════════════════════
            # Tab 4: 检索追踪
            # ═══════════════════════════════════════════════════
            with gr.TabItem("🔍 检索追踪", id="trace"):
                with gr.Row():
                    with gr.Column(scale=1):
                        gr.Markdown("### 最近追踪列表")
                        trace_limit = gr.Slider(5, 100, value=20, step=5, label="数量")
                        refresh_traces_btn = gr.Button("🔄 刷新列表", variant="secondary")
                        trace_list_html = gr.HTML()

                    with gr.Column(scale=2):
                        gr.Markdown("### 追踪详情")
                        with gr.Row():
                            trace_id_input = gr.Textbox(
                                label="Trace ID", placeholder="输入 Trace ID 查看详情..."
                            )
                            trace_detail_btn = gr.Button("🔍 查询", variant="primary")
                        trace_detail_html = gr.HTML()

                with gr.Accordion("📋 原始 JSON", open=False):
                    trace_json = gr.Code(language="json", label="Raw JSON")

                refresh_traces_btn.click(
                    fn=list_traces,
                    inputs=[trace_limit],
                    outputs=[trace_list_html, trace_json],
                )
                trace_detail_btn.click(
                    fn=get_trace_detail,
                    inputs=[trace_id_input],
                    outputs=[trace_detail_html, trace_json],
                )
                trace_id_input.submit(
                    fn=get_trace_detail,
                    inputs=[trace_id_input],
                    outputs=[trace_detail_html, trace_json],
                )

        # ── Footer ──────────────────────────────────────────
        gr.HTML("""
        <div style="text-align:center;color:#999;padding:20px;margin-top:20px;border-top:1px solid #eee;">
            <small>
                🏢 Enterprise RAG System v1.0 |
                Milvus 2.5+ HNSW + BM25BuiltInFunction |
                BGE Embedding + DeepSeek LLM |
                Corrective RAG
            </small>
        </div>
        """)

    return app


# ═══════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════

def main():
    global API_BASE
    parser = argparse.ArgumentParser(description="Enterprise RAG System - Gradio Frontend")
    parser.add_argument("--port", type=int, default=settings.GRADIO_PORT, help="Gradio 端口")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="绑定地址")
    parser.add_argument("--api-base", type=str, default=API_BASE, help="RAG API 地址")
    parser.add_argument("--share", action="store_true", help="创建 Gradio 公共链接")
    args = parser.parse_args()

    API_BASE = args.api_base

    _log.info(f"Starting Gradio frontend on http://{args.host}:{args.port}")
    _log.info(f"Backend API: {API_BASE}")

    app = create_app()
    app.queue(max_size=50).launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
        show_error=True,
    )


if __name__ == "__main__":
    main()
