# JobFlowAgent 便携版使用说明

这个文件夹是便携发行包。把整个 `JobFlowAgent` 文件夹拷贝到其他 Windows 电脑后，双击 `JobFlowAgent.exe` 即可启动。

## 怎么启动

双击：

```text
JobFlowAgent.exe
```

启动后浏览器打开：

```text
http://127.0.0.1:7860
```

如果 7860 被其他程序占用，应用会自动尝试使用后续端口。此时以启动窗口里显示的地址为准。

也可以双击：

```text
Start-Local.bat
```

## 局域网访问

如果想让同一 Wi-Fi 下的手机或其他电脑访问，先以本机模式启动程序，在网页“模型配置”页设置页面登录用户名和密码，再把访问模式改成“局域网访问”。保存后关闭程序并重新双击启动。

然后用运行电脑的局域网 IP 打开，例如：

```text
http://192.168.1.23:7860
```

局域网模式强制要求页面登录用户名和密码；未配置时应用会拒绝监听局域网地址。

## API Key

首次运行不需要 API Key，系统会使用本地规则兜底，可以完整演示流程。

如需调用真实大模型，在网页“模型配置”页填写：

- OpenAI 兼容 API Key
- 服务商预设或 API 根地址
- 模型名称

当前使用 Chat Completions 协议。火山方舟（北京）的 Base URL 是
`https://ark.cn-beijing.volces.com/api/v3`，不要在末尾添加 `/responses` 或
`/chat/completions`。配置页会自动修正误填的完整接口地址，保存后模型配置立即生效。

## 数据保存在哪里

所有数据都保存在这个文件夹内部：

- `.env`：模型配置和页面配置
- `data/chroma/`：长期记忆
- `data/checkpoints.sqlite3`：可恢复工作流检查点
- `outputs/`：Markdown 求职报告
- `logs/agent.log`：本地滚动日志
- `examples/`：示例简历和 JD

拷贝整个文件夹时，历史记忆和报告会一起带走。

如果要在演示前清空隐私数据，进入网页“长期记忆”页，展开“隐私与演示数据管理”，可以清空长期记忆，也可以同时删除历史 Markdown 报告。

## 注意

- 目标电脑不需要安装 Python。
- 不要只拷贝 `JobFlowAgent.exe`，要拷贝整个 `JobFlowAgent` 文件夹。
- 发行包面向 Windows 64 位电脑。
- 如果杀毒软件首次拦截，请选择允许本地程序运行；本程序只在本机启动 Web 页面并读写本文件夹内的数据。
