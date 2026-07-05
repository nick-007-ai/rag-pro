# 一键启动 RAG 系统所有服务
$env:MILVUS_URI = ""

Write-Host "=== 启动 FastAPI 后端 (port 8000) ===" -ForegroundColor Green
$backend = Start-Process -FilePath "py" -ArgumentList "-m uvicorn api.main:app --host 0.0.0.0 --port 8000" -PassThru -WindowStyle Minimized

Write-Host "等待后端就绪..." -ForegroundColor Yellow
do {
    Start-Sleep -Seconds 3
    try {
        $r = Invoke-WebRequest -Uri "http://localhost:8000/health" -TimeoutSec 5 -UseBasicParsing
        Write-Host "后端已就绪!" -ForegroundColor Green
        break
    } catch {}
} while ($true)

Write-Host "=== 启动 Gradio 前端 (port 7860) ===" -ForegroundColor Green
$frontend = Start-Process -FilePath "py" -ArgumentList "frontend/gradio_app.py --port 7860" -PassThru -WindowStyle Minimized

Write-Host ""
Write-Host "====================================" -ForegroundColor Cyan
Write-Host "  服务已启动:" -ForegroundColor Cyan
Write-Host "  后端 API: http://localhost:8000" -ForegroundColor Cyan
Write-Host "  前端界面: http://localhost:7860" -ForegroundColor Cyan
Write-Host "====================================" -ForegroundColor Cyan
Write-Host ""
Write-Host "按任意键停止所有服务..." -ForegroundColor Yellow
$null = $Host.UI.RawUI.ReadKey("NoEcho,IncludeKeyDown")
Stop-Process -Id $backend.Id, $frontend.Id -Force -ErrorAction SilentlyContinue
Write-Host "服务已停止" -ForegroundColor Red
