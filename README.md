# vllm-p800

昆仑芯 P800（KL3）XPU 上开箱即用的 vLLM 运行栈安装包。

本项目基于 [vLLM-Kunlun](https://github.com/baidu/vLLM-Kunlun) 插件构建的社区版本（非官方发布）。它把厂商闭源组件、vLLM、vLLM-Kunlun 插件的安装、依赖解析与运行环境配置封装进一个 Python 包，通过 `pip` 完成一键部署。

```bash
pip install vllm-p800
vllm-p800 serve --model /models/Qwen2.5-0.5B-Instruct --port 8356
```

## 快速开始

### 环境要求

- Linux x86_64，Python 3.10（厂商 wheel 仅提供 cp310）
- 昆仑 XPU 设备（`/dev/xpu*`、`/dev/xpuctrl`）及对应驱动
- 可访问 PyPI、GitHub 与厂商 BOS 站点；经代理时设置 `HTTPS_PROXY`
- root 权限：xpytorch 安装过程调用 `dpkg`，厂商运行库需链接至系统库目录

### 安装

```bash
pip install vllm-p800
```

安装后首次启动解释器时完成整个运行栈的部署，之后每次启动仅应用 XPU 环境变量（实测开销约 0.07 秒）。下载缓存位于 `~/.cache/vllm-p800`。

> 本包尚未发布至 PyPI，当前可从 wheel 安装：
> ```bash
> pip install vllm_p800-0.1.0-py3-none-any.whl
> ```

### 验证

```bash
vllm-p800 doctor
```

```
OK   python                 3.10.12
OK   torch                  2.9.0
OK   vllm                   0.25.1
OK   vllm-kunlun            0.25.1.dev0
OK   kunlun_ops             0.1.227+2b100f96
OK   xspeedgate_ops        1.5.1+87067b3.torch29
OK   hyperparameter         0.5.6
OK   torch_xmlir            .../site-packages/torch_xmlir
OK   quantization override  applied
OK   xspeedgate gate patch  applied
OK   libpython3.so          resolvable
OK   xpu devices            0,1,2,3,4,5,6,7
OK   install state          {...}

14/14 checks passed
```

### 运行服务

```bash
vllm-p800 serve \
  --model /models/Qwen2.5-0.5B-Instruct \
  --host 0.0.0.0 --port 8356 \
  --served-model-name qwen-test
```

`serve` 之后的参数原样传给 `vllm.entrypoints.openai.api_server`。环境变量由本包在进程启动前设置，无需手工执行 `setup_env.sh` 或导出 `LD_LIBRARY_PATH`。

### 发送请求

```bash
curl http://127.0.0.1:8356/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen-test","messages":[{"role":"user","content":"用一句话介绍你自己"}],"max_tokens":48}'
```

已在全新 venv（Python 3.10.12）中完成端到端验证：平台插件 `kunlun` 激活，Qwen2.5-0.5B-Instruct 推理正常。

## 安装内容

| 步骤 | 组件 | 来源 |
| --- | --- | --- |
| 1 | `torch==2.9.0`、torchvision、torchaudio | PyPI |
| 2 | xpytorch（KL3 定制构建，提供 `torch_xmlir`） | 厂商 `.run` 安装包 |
| 3 | `kunlun_ops`、`xspeedgate_ops` | 厂商 wheel |
| 4 | `vllm==0.25.1`（`--no-deps`） | PyPI |
| 5 | vLLM 声明的依赖（仅安装缺失项） | PyPI |
| 6 | `hyperparameter==0.5.6`（提供 `param_scope`） | PyPI |
| 7 | `vllm-kunlun` 插件 `v0.25.1-dev` | GitHub sdist |
| 8 | 插件 `requirements.txt` | PyPI |
| 9 | 安装期文件覆盖与 xspeedgate 门禁补丁 | 本包 |

闭源组件无法在 PyPI 分发，因此按 vLLM-Kunlun 官方安装文档给出的 URL 下载。所有步骤幂等，已完成的步骤会被跳过。

## 工作方式

**启动钩子。** wheel 无法执行安装脚本，本包在 wheel 根目录注入 `vllm_p800_autostart.pth`，由 `site` 在解释器启动时执行。这一时机早于任何用户代码，满足 `torch_xmlir` 要求的环境变量必须在 `import torch` 之前就位的约束。钩子内的异常全部捕获，不会影响解释器。

**依赖解析。** vLLM 以 `--no-deps` 安装：其元数据固定 `torch==2.11.0`，而 xpytorch 基于 torch 2.9.0 构建。缺失依赖随后单独补齐，并且跳过已安装的发行版，以保留插件 `requirements.txt` 中的版本约束。NVIDIA 专用依赖（`torchcodec`、`flashinfer`、`tilelang`、`nvidia-*`、`cuda-*` 等）不安装：其中 `torchcodec` 在 XPU 上加载失败，其余在 XPU 平台不会被调用。

**冲突处理。** vLLM 元数据与插件 `requirements.txt` 存在有意的版本冲突（`numba`、`opencv`、`apache-tvm-ffi` 等），这一组合是厂商参考环境使用的组合，保持不变。`pip check` 报告的、由其他包声明的冲突（如 `xgrammar` 要求 `apache-tvm-ffi>=0.1.11`）会被逐条修复。

**原生库。** 厂商库通过 `dlopen` 按文件名加载，存在两处无法由 `ldconfig` 解决的问题：`libpython3.so` 在非 conda 环境下不存在；`libcuda.so.1` 是指向 `libxpucuda.so` 的链接，SONAME 不同，因此 `ldconfig` 不会以该名称建立索引。`LD_LIBRARY_PATH` 在 `.pth` 钩子中设置也无效，因为 glibc 在进程启动时就缓存了搜索路径。本包将这些库链接进系统默认库目录（glibc 对默认目录按文件名查找），并更新 loader 缓存。

**文件覆盖与补丁。** 按官方安装文档覆盖 `vllm/model_executor/layers/quantization/__init__.py`。`torch/_dynamo/eval_frame.py` 的覆盖仅在当前 torch 仍从 `torch._C._dynamo.eval_frame` 导入 `skip_code` 时应用：官方提供的覆盖文件面向 torch 2.5.x，在 torch 2.9.0 上应用会导致 `import torch` 失败。此外附带一处补丁，使插件在 `xspeedgate_ops` 缺少其 Model Runner V2 路径所需的算子时保持上游的 V2 否决，回退到 V1 模型运行器。

## 命令参考

```bash
vllm-p800 install [--force]   # 安装或刷新运行栈
vllm-p800 doctor              # 检查各组件状态
vllm-p800 env                 # 打印将应用的环境变量
vllm-p800 serve [vllm 参数]    # 启动 OpenAI 兼容 API 服务
vllm-p800 bench [bench 参数]   # 对运行中的服务测 TTFT / TPOT / 吞吐
```

| 环境变量 | 作用 |
| --- | --- |
| `VLLM_P800_DISABLE_AUTOSTART=1` | 禁用 `.pth` 钩子，不安装也不设置环境变量 |
| `VLLM_P800_CACHE_DIR` | 下载缓存目录 |
| `VLLM_P800_PROXY` | 厂商与 GitHub 下载使用的代理 |

从源码构建 wheel 时需禁用钩子，否则构建进程会触发安装：

```bash
VLLM_P800_DISABLE_AUTOSTART=1 python -m build --wheel --no-isolation
```

## 性能参考

以下数据由 `vllm-p800 bench` 采集，原始结果见 [`benchmarks/`](benchmarks)。

测试条件：昆仑芯 P800 OAM（96 GiB，驱动 515.58 / XPU-RT 10.2）、Python 3.10.12、torch 2.9.0、vLLM 0.25.1、vllm-kunlun 0.25.1.dev0、bfloat16、TP=1、`--max-model-len 8192`、`--gpu-memory-utilization 0.4`、V1 模型运行器。

Qwen3-8B，输入 1024 / 输出 256，每档 24 个请求：

| 并发 | 输出吞吐 (tok/s) | TTFT p50 (s) | TTFT p99 (s) | TPOT p50 (s) | E2E p50 (s) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 28.2 | 0.064 | 0.066 | 0.0353 | 9.07 |
| 2 | 54.4 | 0.091 | 0.111 | 0.0365 | 9.41 |
| 4 | 105.3 | 0.107 | 0.117 | 0.0377 | 9.71 |
| 8 | 195.3 | 0.120 | 0.132 | 0.0406 | 10.49 |
| 16 | 275.1 | 0.160 | 0.161 | 0.0459 | 11.86 |

Qwen3-8B，输入 4096 / 输出 128，每档 16 个请求：

| 并发 | 输出吞吐 (tok/s) | TTFT p50 (s) | TTFT p99 (s) | TPOT p50 (s) | E2E p50 (s) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 26.3 | 0.078 | 0.084 | 0.0377 | 4.87 |
| 4 | 87.9 | 0.139 | 0.155 | 0.0448 | 5.82 |
| 8 | 142.5 | 0.191 | 0.246 | 0.0550 | 7.18 |

复现方式：

```bash
vllm-p800 serve --model /models/Qwen3-8B --served-model-name qwen3-8b \
  --dtype bfloat16 --max-model-len 8192 --gpu-memory-utilization 0.4

vllm-p800 bench --model qwen3-8b --tokenizer /models/Qwen3-8B \
  --input-len 1024 --output-len 256 --concurrency 1,2,4,8,16 --num-requests 24
```

`bench` 使用模型自身的 tokenizer 构造精确长度的 prompt，并以流式请求测量首 token 延迟、逐 token 间隔与端到端延迟。

## 已知限制

- 需要 root 权限。非 root 环境下 `vllm-p800 serve` 可用（它会携带 `LD_LIBRARY_PATH` 重新 exec），但直接执行 `python -m vllm` 无法解析厂商库。
- vLLM 固定为 0.25.1，这是仍支持 Python 3.10 的最新版本；厂商 SDK 未提供 cp311 wheel。
- 不支持 Qwen4。`qwen4_moe` 的支持位于 vLLM main（PR #71659，2026-12-04 合入），尚未进入任何 release，且需要 Python ≥3.11 的厂商 SDK。
- 首次安装完成后会重新 exec 一次解释器，以获得未受安装过程影响的 import hook 状态。

## 与上游的关系

- [vLLM-Kunlun](https://github.com/baidu/vLLM-Kunlun)（Apache-2.0）：本项目基于其插件与安装文档构建，属于社区版本，非官方发布。插件源码在安装期从官方仓库获取，本仓库不包含其代码。
- [vLLM](https://github.com/vllm-project/vllm)（Apache-2.0）：上游推理引擎。
- 昆仑芯：xpytorch、`kunlun_ops`、`xspeedgate_ops` 等闭源组件归厂商所有，本项目仅按官方文档给出的 URL 下载，不做再分发。

## 许可证

Apache-2.0，详见 [LICENSE](LICENSE)。
