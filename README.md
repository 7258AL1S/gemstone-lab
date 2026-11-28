# GEMSTONE LAB · 宝石图像识别

Windows 本地识别工具。打开页面就能 **上传自己的图片**（点击或拖拽），也能 **选用 20 张真实示例**。两种入口都执行同一套辅助判图和原模型推理：选图 → 预览 → 点击「开始识别」→ 查看原图、Top 1、Top 5、模型置信度与推理耗时。页面每次加载随机展示四张示例，第五格「更多实例图片」可打开其余 16 张。点击图片只更新预览，不自动识别；再次点击同一张则取消选择。示例图片不会预填预测结果。

## 源码发布说明

本仓库公开 Web 源码、类别定义、示例清单和运行说明，**不包含模型权重、示例照片、辅助判图模型文件、离线依赖包或研究数据**。克隆后可以构建前端，但不能直接启动完整识别服务。自部署时请从有权使用的来源取得与清单匹配的资产，并按以下位置放置：

| 位置 | 需要补充的资产 |
|---|---|
| `CNN_Model/best_model.pdparams` | 25 类 ResNeXt 权重；核对下方 SHA-256。 |
| `examples/` | `examples/manifest.json` 列出的 20 张 JPG；文件名须与 `name` 字段一致。 |
| `warning_assets/` | `mobilenet_v3_small_x1.0.pdparams`、`logistic.npz`、`scope_bank.npy`；哈希见 `warning_assets/manifest.json`。这些资产只用于辅助提醒，缺失时仍可运行主分类，但提醒行为与线上版不同。 |

## 一键启动

此电脑已验证的推理环境是 `E:\conda\envs\pytorch\python.exe`（Python 3.12，PaddlePaddle GPU 3.0.0）。双击根目录的 `start.bat`，或者在 PowerShell 运行：

```powershell
.\start.bat
```

等待终端显示 `Application startup complete`，浏览器访问 **http://127.0.0.1:8000/**。关闭终端或按 `Ctrl+C` 停止。脚本第一次运行时会在缺少前端依赖的情况下执行 `npm ci`，然后构建前端，由 FastAPI 在同一地址提供网页与 API。无需另外启动 Vite，也没有公网访问。

## 同 Wi‑Fi 手机访问（可选）

默认启动仍只监听本机。确认电脑与手机在同一个可信的 Wi‑Fi 后，先关闭已运行的后端，再从项目根目录启动局域网模式：

```powershell
Get-NetIPAddress -InterfaceAlias WLAN -AddressFamily IPv4 | Select-Object IPAddress, PrefixLength
$env:GEMSTONE_LAN_CIDR = '192.168.1.100/24'  # 用上面查到的 Wi‑Fi 地址和前缀长度
.\start.bat
```

手机访问 `http://192.168.1.100:8000/`（替换为实际地址），电脑仍可用 `http://127.0.0.1:8000/`。同一个进程负责两个地址上的 GPU 推理。服务只接受本机和所配置 Wi‑Fi 子网的来源，不信任 `X-Forwarded-For`。这是无登录的 HTTP 演示，请勿设置路由器端口转发或在不可信网络上处理敏感照片。

若启用了 Windows 防火墙，入站规则应仅允许 **专用 (Private) 配置文件**、Wi‑Fi 接口、对应本地 IPv4、来源 Wi‑Fi 子网和 **TCP 8000**。Wi‑Fi 地址变动后，在重新启动前更新 `GEMSTONE_LAN_CIDR` 和对应的防火墙规则。停止服务并执行 `Remove-Item Env:GEMSTONE_LAN_CIDR` 后重启即可恢复仅本机访问。

## 环境与手动启动

使用 **已能运行 PaddlePaddle GPU 的 Python 3.12 x64 环境**，以及 Node.js 22.18+（已测试 Node.js 24.15.0）。本项目的 `.venv` 是原始 CPU 包，**不是 GPU 后端环境**。不要在同一个环境混装 `paddlepaddle` 和 `paddlepaddle-gpu`；若 GPU 已经正常，不要重装 Paddle / CUDA。

在项目根目录执行：

```powershell
$env:GEMSTONE_PYTHON = 'E:\conda\envs\pytorch\python.exe'  # 其他电脑改为实际路径
& $env:GEMSTONE_PYTHON -m pip install -r .\backend\requirements.txt
& $env:GEMSTONE_PYTHON -m pip check
& $env:GEMSTONE_PYTHON -c "import paddle; print(paddle.__version__, paddle.is_compiled_with_cuda(), paddle.device.cuda.device_count()); paddle.set_device('gpu:0'); print(paddle.ones([2]).numpy())"
.\start.bat
```

脚本默认 `GEMSTONE_DEVICE=gpu:0`。GPU 不可用或第一次模型前向失败时，后端会停止启动，不会静默用 CPU。仅在调试时可显式切换：`$env:GEMSTONE_DEVICE='cpu'`；切回默认用 `Remove-Item Env:GEMSTONE_DEVICE`。如果设置了 `GEMSTONE_PYTHON`，该路径始终优先；未设置时，脚本优先选用这台电脑验证过的 GPU Conda 环境。CPU 包的离线安装见 [CNN_Model/README.md](CNN_Model/README.md)。

### 前后端分开开发

后端终端（从项目根目录启动；保持单 worker）：

```powershell
& 'E:\conda\envs\pytorch\python.exe' -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --workers 1
```

另开前端终端：

```powershell
cd frontend
npm.cmd ci
npm.cmd run dev
```

访问 **http://127.0.0.1:5173/**；Vite 把 `/api` 代理给本地 8000 端口。更新依赖锁后请重新运行 `npm.cmd ci`。如果只想构建前端，执行 `npm.cmd run build`；后端需在构建完成后启动或重启以挂载产物。

## API 和限制

接口文档：http://127.0.0.1:8000/docs

| 接口 | 用途 |
|---|---|
| `GET /api/health` | 真实模型是否已加载、运行设备、类别数。 |
| `GET /api/model` | 模型架构、输入尺寸和上传限制。 |
| `GET /api/classes` | 来自原模型 `labels.json` 的 25 类与 ID；原包没有权威的中文类名映射，保留英文。 |
| `GET /api/examples` | 20 张真实示例和各自的图片地址。 |
| `POST /api/predict` | 单张图片，`multipart/form-data` 的 `file` 字段；返回 Top 1、Top 5、Softmax 分数、设备与毫秒耗时；有提醒时附加 `warning`。 |

```powershell
curl.exe -F "file=@examples/emerald.jpg" http://127.0.0.1:8000/api/predict
```

- 网页在点「开始识别」后先在浏览器内等比例压缩用户图片，长边最多 512 px；大图转换为 JPEG，小图不放大。预览保持原图，内置示例及直接调用 API 的行为不变。网页选取的原图仍须不超过 8 MiB。
- 支持静态 JPEG/JPG、PNG、WEBP；单文件最多 8 MiB、长边不超过 6000 px、总像素不超过 2000 万。后端按实际图片内容校验，不信任文件名或浏览器 MIME。上传在内存处理，不会保存原图。
- 一个进程加载原分类器和可用的辅助检查，读取真实示例预热一次；单线程运行推理，并发识别请求忙时返回 `503`，不会并行占用 GPU。
- `inference_time_ms` 计量原分类器的预处理、前向、Softmax 与 Top 5 提取，不含网络上传、图片安全校验、辅助判图和初始化。
- 模型名 **ResNeXt50-32×4d**，类别映射、预处理、模型构建与权重未改；原入口仅新增可选设备参数，CLI 缺省仍是 CPU。展示的是模型分数，不是模型准确率，也不构成宝石鉴定。原历史评估结果不是独立测试成绩。
- 部署版使用从原研究项目 `dataset/` 选取的 20 张演示图片。来源及文件名见 `examples/manifest.json`；它们不是独立验证样本。补齐资产后，Web 运行不依赖原项目路径，也不会在线下载示例。

## 非宝石与支持范围提醒

- 所有通过上传校验的图片先进行辅助判图，再运行一次原 ResNeXt，并返回原 Top-5、顺序与分数；判图失败也不拦截。辅助判图不使用 Top 1 Softmax。绝不会因为提醒而修改排名或伪造分数。
- 有提醒时，页面在候选前显示醒目提示，分数标为「模型分数」。当前试用配置启用加入宝石正样本的新版辅助二分类头，分数严格低于 `-1.22` 时显示「暂无法确认图片是否适合识别」，不拦截主分类推理；仍禁用「很可能不包含宝石」的强提示。中间分数段不触发该提醒，也不当作已确认宝石；进入范围检查后，特征相似度严格低于 `0.885` 才提示可能不在 25 类之内；这是辅助提示，不能鉴定新品种。没有提醒也不代表识别正确。
- 第一候选的原始置信度低于 50% 时，页面另外提示「识别置信度较低」；恰好 50% 不触发。它可以与辅助判图提示同时出现，不用于判断图片是不是宝石，不改变 API 或 Top-5。
- 部署时保留根目录的 `warning_assets/`（固定编码器、独立拟合二分类头、参考特征及校验清单），更新后需重启后端，无需在线下载。缺少或无法加载资产时，仍能分类并显示保守提示。离线验证报告、逐图结果和阈值复核记录保存在本地 `research_artifacts/`，不随源码发布。离线复核未达到正式发布的预设门槛；当前上线仅供试用。

## 测试

```powershell
$py = 'E:\conda\envs\pytorch\python.exe'
& $py -m unittest discover -s tests -v
# 下列命令要在服务运行后执行；如没有原 CPU .venv，可省略 --cpu-python 及其参数。
& $py .\tests\compare_cli.py --cpu-python .\.venv\Scripts\python.exe
cd frontend
npm.cmd test
npm.cmd run build
npm.cmd run test:e2e # Windows Edge；测试前保持 http://127.0.0.1:8000/ 的 GPU 服务运行
```

`compare_cli.py` 对每张真实示例比较 Web API 和 GPU CLI 的 Top 5，并可与原 CPU CLI 比较。端到端测试以 Edge 的桌面窗口和手机尺寸运行，覆盖真实示例、文件选择、拖拽、预览、更换/清除、错误反馈及结果展示。

## 常见问题

- **`gpu:0 unavailable`**：检查脚本显示的 `CUDA: True`，以及 `paddle.device.cuda.device_count()`。在当前电脑上请指向 `E:\conda\envs\pytorch\python.exe`，不要使用根目录 `.venv`。如找不到显卡，先检查 `nvidia-smi` 和原 CUDA 环境。
- **`No module named fastapi` / `python_multipart`**：用启动脚本选择的同一个 Python 安装 `backend/requirements.txt`。
- **8000 端口被占用**：不要同时启动两份后端。关闭原实例后再启动；开发端口和 Vite 代理地址应当匹配。
- **网页能开但未连接**：访问 `/api/health`，检查终端是否完成 GPU 预热。开发时确认 Vite 代理对应正确端口。
- **模型包校验**：`Get-FileHash -Algorithm SHA256 .\CNN_Model\best_model.pdparams` 应返回 `809A0352A83396B0E259857590097F0C0D8180EE50933EDA9227E3B848223BE5`。原包 `SHA256SUMS.txt` 是引入设备参数之前的快照，因此其中 `predict_example.py` 和包内 `README.md` 的旧哈希不适用于当前 Web 工作区；权重哈希不变。
