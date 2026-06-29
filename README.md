# 2026 暑期培训

清华大学具身智能暑期培训代码与文档。

## Installation
```sh
git clone https://github.com/lijin686686/thuei-3.git /root/thuei-3
```

## Notice
1. 推荐把本仓库克隆到香橙派 `/root/thuei-3`，培训文档中的命令也默认使用这个目录。
2. 代码中的 SDK 路径已经改为根据当前文件位置自动推导，不再依赖固定目录名。
3. 由于 OPi.GPIO 与扩展板不适配，GPIO 相关操作在本版本中已做兼容处理。
4. 如果报错显示 `cv2` 不存在或者 `cv2.aruco` 不存在，请检查 `masterpi` 环境中的 OpenCV 安装。
