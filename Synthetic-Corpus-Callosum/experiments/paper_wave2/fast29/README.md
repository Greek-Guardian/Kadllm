# 冻结双端的双秩 KL 训练

单节点八进程，每四个进程独立训练 r64 或 r256。两组使用相同窗口，配对进程分别计算相邻窗口的冻结供体和教师，再把两份结果按原顺序送给各自的学生。参数、梯度归约、裁剪和 AdamW 矩各自独立。禁止两个秩使用不同父配方或不同数据游标。

## 目录和入口

在已有的训练工作区部署。外部提供权重、已验证输入、uv30run/r64 和 r256 下的 cfg.json 与 latest.pt。将对应方向的 train.py 以及公共 objective.py 放置在工作区根目录，保留 uv30run/uv.py 路径。将本目录其他 Python 模块复制到工作区 fast29/。从工作区根目录设置 PYTHONPATH=$PWD 和 CUBLAS_WORKSPACE_CONFIG=:4096:8。启动前取得原训练锁并备份两臂断点和日志。禁止与原任务同时运行。

- answer/train.py 用于 4B→27B。先核验 train.bin、val.bin、模型和 p26answer 清单。设置 BASELINE_SEC 为历史稳定步时，以 python -m torch.distributed.run --standalone --nproc-per-node=8 fast29/answer_fast.py 启动。前 10000 步直传共享 ID，最后 1000 步按原 mask 和 boundary 使用回答轨迹，双窗口异长时独立计算。该入口内置真实批次验收，成功后会写生产断点。失败时先核查两秩最新共同步和原始日志。
- gem/train.py 用于 Gemma→27B。tilebench.py 为固定 384 步复现入口，读取 fast29/s384/r{64,256}/latest.pt 和 formal 下的原始逐片对齐数据。用同样八进程运行。通过后核查 tile-verdict.json 的输入哈希、时间、方法和两步日志。只在方法确实加速且获准切换严格参考后，将验收通过的 tile-verdict.json 复制为 approved.json 并设置 prefix 字段为 tile-，保留八份 tile-restart 文件，使用 tilerunner.py 接续。若 legacy 为 false，必须保留实现变更记录。

## 数值验收

grouped 只合并完整块的词表矩阵乘。16 行归一化、KL 和尾块保留原顺序。无偏置、无 softcap、冻结词头为前提。具体形状和运行时决定能否逐位通过。先运行 python test_tiles.py 做 CPU 形状检查，再按真实批次比较有效位、损失、梯度、裁剪、参数和优化器状态。严禁把 CPU 测试替代 CUDA 回放。严格参考与旧默认实现分列，独立运行程序不应并发修改同一进程的 matmul 标志。
