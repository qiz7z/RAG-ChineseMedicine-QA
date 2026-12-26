# 中国药典智能问答 · 微信小程序

原生小程序前端，对接仓库里现有 FastAPI（`/api/v1/chat`、`/search`、`/drugs`）。第一版问答走同步接口，不依赖 SSE。

## 准备

1. 启动后端（当前开发端口是 **8002**，因为 8000 可能被占用）：

```bash
conda activate lzq_cm
cd /path/to/RAG-ChineseMedicine-QA
API_PORT=8002 UI_PORT=8501 python scripts/run/run_all.py
```

只需要 API 时：

```bash
python scripts/run/run_api.py --host 0.0.0.0 --port 8002
```

2. 用[微信开发者工具](https://developers.weixin.qq.com/miniprogram/dev/devtools/download.html)导入本目录：`miniprogram/`。
3. AppID 可先选「测试号 / 游客模式」。`project.config.json` 里是 `touristappid`。
4. 详情 → 本地设置 → **不校验合法域名、web-view、TLS 证书**。

## 改后端地址

编辑 `utils/config.js`：

| 场景 | `apiBase` |
|---|---|
| 开发者工具，本机 | `http://127.0.0.1:8002` |
| 真机预览 | `http://<电脑局域网IP>:8002` |
| 正式发布 | `https://你的备案域名` |

真机还要保证手机和电脑同一局域网，后端监听 `0.0.0.0`。

## 页面

- **问答**：多轮对话、药典来源、新会话；用药安全提醒固定展示。按住「语音」说话，识别结果进输入框，核对后再发送（后端 `POST /api/v1/asr`，交大 X-ASR）。首次需下载模型：`python scripts/run/download_xasr.py`，并 `pip install sherpa-onnx`。开发者工具麦克风不稳定，建议真机。
- **检索**：直连混合检索，不经过 LLM
- **药典**：点药名打开知识图谱（药品↔病证主治关系），也可搜病证看哪些药可用

启动先到 **游客进入** 页，点一下才生成本地 `guest_xxxxxxxx`，请求头 `X-User-Id` 带上，和网页版同一套会话隔离。档案页可退出游客（清掉本机身份）。旧版已经自动写过 `userId` 的会当成已进入，不重复拦。这不是微信登录；正式环境可再换成 `openid`。
