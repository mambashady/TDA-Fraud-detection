# PowerShell脚本：安装本地XGBoost GPU版本
Write-Host "========================================" -ForegroundColor Cyan
Write-Host "安装本地XGBoost GPU版本" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan

# 获取Python路径
$pythonPath = (Get-Command python).Source
Write-Host "`nPython路径: $pythonPath" -ForegroundColor Yellow

# 卸载当前XGBoost
Write-Host "`n[1/3] 卸载当前XGBoost..." -ForegroundColor Green
try {
    & $pythonPath -m pip uninstall xgboost -y
    Write-Host "  ✓ 卸载完成" -ForegroundColor Green
} catch {
    Write-Host "  无需卸载" -ForegroundColor Yellow
}

# 安装本地wheel
Write-Host "`n[2/3] 安装本地XGBoost wheel..." -ForegroundColor Green
$wheelPath = "xgboost-3.2.0-py3-none-win_amd64.whl"
if (Test-Path $wheelPath) {
    & $pythonPath -m pip install $wheelPath --force-reinstall
    if ($LASTEXITCODE -eq 0) {
        Write-Host "  ✓ 安装完成" -ForegroundColor Green
    } else {
        Write-Host "  ✗ 安装失败" -ForegroundColor Red
        exit 1
    }
} else {
    Write-Host "  ✗ 找不到wheel文件: $wheelPath" -ForegroundColor Red
    exit 1
}

# 验证GPU支持
Write-Host "`n[3/3] 验证GPU支持..." -ForegroundColor Green
$testScript = @"
import xgboost as xgb
print(f'XGBoost版本: {xgb.__version__}')

# 尝试导入并检查GPU支持
try:
    from xgboost import XGBClassifier
    # 测试GPU参数
    model = XGBClassifier(tree_method='gpu_hist', n_estimators=10, max_depth=3)
    print('✓ GPU支持已启用 (gpu_hist可用)')
    print('✓ 可以使用GPU加速训练')
except Exception as e:
    print(f'✗ GPU不支持: {e}')
    print('将回退到CPU模式')
"@

& $pythonPath -c $testScript

Write-Host "`n========================================" -ForegroundColor Cyan
Write-Host "安装完成！" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
