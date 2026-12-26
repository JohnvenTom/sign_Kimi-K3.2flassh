@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo [1/4] 生成程序化音轨...
python render.py --audio || goto :err
echo [2/4] 渲染全片 2160 帧并自动拼接混流（支持断点续渲）...
python render.py --render || goto :err
echo [3/4] 输出关键分镜预览与分镜拼图...
python render.py --preview || goto :err
echo [4/4] 完成！成片位于 output\视焦_90s.mp4
pause
exit /b 0
:err
echo 运行出错，请查看上方日志。
pause
exit /b 1
