# Test2：多阶段独立训练参考实现

Test2 演示以下工作方式：先独立训练 Stage1，再从 Stage1 工程读取配置和权重，
将其作为冻结子网络接入 Stage2；Stage2 使用自己的损失、优化器、学习率和工程目录训练。
后续出现类似需求时，可以复用这里的职责划分和工程读写约定，并替换具体网络。

本例中的 CNN 是接口与连接方式的示范，多阶段架构不依赖这一种网络结构。
当前已实现 Stage1 → Stage2；自动递归重建任意层数的组合来源不在现有加载器的能力范围内。

## 1. 基本原则

1. 每个阶段都是独立训练任务，拥有自己的 `Model(System)`、纯网络、配置和优化器。
2. 每个工程保存自己的 `obj_config.json`、自身参数和缓冲区，以及本工程的训练状态。
3. 来源配置和来源权重始终从来源工程重新读取，不复制进后阶段工程。
4. 后阶段复用来源的纯网络类，不实例化来源训练框架，也不恢复来源优化器。
5. 来源模块参数冻结、保持 `eval`；需要时梯度仍可通过其输入传回更前面的可训练网络。
6. 来源类型由当前阶段声明，来源工程名由默认表及 `prework` 确认。Instrument 只做一级模型索引。
7. 纯网络负责前向计算，工程选择和文件读取放在训练框架与加载器中。

“独立”包含两层含义：训练设置相互独立，工程文件归属也相互独立。
把冻结来源注册成当前网络的子模块是正常的内存组织方式，不表示其权重应保存到当前工程。

## 2. 文件结构与职责

```text
models/test2/
├── __init__.py
├── Config.py
├── Model.py
├── Model_Loader.py
├── Configs/
│   ├── Model_default.json
│   ├── Stage1/config_1.json
│   └── Stage2/config_1.json
├── Stage1/
│   ├── __init__.py
│   ├── Model.py
│   └── Stage1_model.py
└── Stage2/
    ├── __init__.py
    ├── Model.py
    └── Stage2_model.py
```

| 文件 | 职责 |
| --- | --- |
| `Config.py` | 规范阶段名、读取阶段 JSON 模板、读写默认工程名表所需的 JSON。 |
| 顶层 `Model.py` | 根据 `train_stage` 返回当前阶段的训练类；不处理来源工程。 |
| `Model_Loader.py` | 已知工程目录及纯网络类后，读取来源配置、恢复权重并冻结。 |
| `Stage1/Model.py` | Stage1 的网络构建、损失、训练/验证步骤及优化器。 |
| `Stage2/Model.py` | Stage2 的独立训练实现，以及来源确认、加载和 checkpoint 归属处理。 |
| `<阶段>_model.py` | 纯 `nn.Module` 网络结构、前向连接和直接运行的网络调试入口。 |
| `Configs/<阶段>/config_1.json` | 当前阶段的网络超参数、优化器参数，以及需要的来源名称。 |
| `Configs/Model_default.json` | 项目级的“来源名称 → 工程名”默认值表。 |

`Model.py` 与 `<阶段>_model.py` 的区别必须保持清楚：前者决定怎样训练，后者决定怎样计算。
各阶段直接继承公共 `System`，不通过额外的多阶段训练基类间接共享训练实现。

## 3. 阶段名、工程名、配置名与来源名称

- **阶段名**：如 `Stage1`、`Stage2`，通过 `train_stage` 选择当前阶段训练框架。
- **工程名**：一次实际训练的名称，如 `test2_stage1_20261102_01`，对应 `work_dirs` 下的目录。
- **配置名**：如 `config_1`，对应当前阶段的 JSON 模板。
- **来源名称**：当前阶段用于索引某个来源模块的键，本例是 `Stage1`，扩展时也可以使用唯一别名。

当前 `stage_name()` 接受 Stage1/Stage2 或 1/2。配置名省略或设为 `default` 时选 `config_1`。

Stage2 的配置示例：

```json
{
  "hidden_channels": 12,
  "kernel_size": 3,
  "optimizer": "adamw",
  "learning_rate": 0.0005,
  "weight_decay": 0.0001,
  "source_projects": ["Stage1"]
}
```

这里的 `source_projects` 虽沿用该名称，内容实际是**所需来源名称列表**，不是工程名列表。
工程名只从 `Model_default.json` 确认。加载后得到的 `sources` 则是模块字典：

```python
sources = {"Stage1": 已加载并冻结的模块}
```

来源名称应唯一；字典中相同的键会覆盖原值。多来源的顺序也应固定：
当前网络按列表建立字典并按字典顺序拼接预测，调整顺序可能改变特征通道的语义。

## 4. 训练入口与构建顺序

以正常 `main.py --train` 流程为例：

```text
main.py 解析命令参数
  → Dataset_Instrument 准备数据及标准化配置
  → Model_Instrument 一级索引到 Test2
  → Test2_Config 读取本阶段模板并合并运行配置
  → resolve_model 返回本阶段 Model 类
  → main.py 保存当前工程自己的 obj_config.json
  → 公共 Trainer 实例化 Model(configs)
  → System.__init__ 调用本阶段 get_model()
  → 构建网络与来源依赖
  → Lightning 开始本阶段训练
```

`resolve_model()` 返回的是训练类本身，公共 Trainer/Tester 再用完整运行配置构造它。
顶层 `Model(configs)` 保留为直接构造实例的便捷入口。

`System.__init__` 会先保存 `self.configs`，再调用子类的 `get_model()`。
因此应在 `get_model()` 中完成依赖与网络构建，而不是假定子类 `super().__init__()`
之后才会第一次构建网络。

Stage1 的 `get_model()` 直接返回 `Stage1Net(self.configs)`。
Stage2 则先加载来源，再返回 `Stage2Net(self.configs, sources=sources)`。

## 5. 来源类型由当前阶段明确声明

Stage2 的 `get_model()` 使用如下结构：

```python
networks = {"Stage1": Stage1Net}
sources = {}
for stage in self.configs.source_projects:
    self.load_model(sources, stage, networks[stage])
return Stage2Net(self.configs, sources=sources)
```

实际代码还会检查来源名称是否已配置网络类。
`load_model(sources, stage, network)` 成功后执行 `sources[stage] = source`，通过传入字典累积结果。

这样的分工使依赖关系直接体现在当前阶段代码中：当前阶段决定调用哪个纯网络类，
默认表只决定使用该类型的哪一次工程。Instrument 无须理解预训练、冻结或多层依赖。

`StageModelLoader` 继承公共 `ModelLoader`，只实现单输入的 `forward(self, x)`。
若来源返回元组/字典、当前阶段需要其中某个结果，可以在专用加载子类中明确选择输出，
同时让当前网络的后续算子匹配该接口。当前 Stage1 示例直接返回预测张量。

## 6. 默认工程名与 prework

实际文件名是 `Configs/Model_default.json`，注意 Linux 路径大小写：

```json
{
  "Stage1": "test2_stage1_20261102_01",
  "Stage2": ""
}
```

该文件只保存工程名，不保存完整路径、网络参数或来源配置。
加载路径由 `work_dirs / 工程名` 得到。拒绝包含 `/` 或 `\\` 的名称，以及独立的 `.`、`..`。

`prework` 只有 `manual`、`default` 两个值，仅控制确认方式，不选择当前训练阶段或网络类型。
普通 Stage1 不需要来源，因此不读取这个参数。

**manual 模式：**

1. 每次按来源列表依次询问。
2. 某项默认值为空时，要求输入有效工程名；空白输入会报错。
3. 已有默认值时，显示默认名；输入空格后回车或直接回车接受，也可输入新工程名。
4. 来源配置及权重成功加载后，把对应工程名写回默认表。
5. 加载失败直接抛错，该项默认值不更新。

这里的“成功”指本来源构造和权重恢复成功，不等待 Stage2 的一次前向或整场训练结束。
更新以单个来源为单位；若后续来源失败，前面已成功更新的条目仍保留。

**default 模式：**

1. 在开始加载前检查所有需要的来源名称。
2. 任一必需值为空或不是字符串时立即报错，不转成交互，也不自动搜索其他工程。
   名称格式与来源文件是否有效，在逐项加载时继续检查。
3. 必需项齐全后逐项打印所采用的工程名并加载；加载失败直接报错。
4. 默认模式不改写默认表。未使用的空项不影响本阶段，例如 Stage2 当前只需要 Stage1。

普通 Lightning 启动方式由父进程确认默认值，带 `LOCAL_RANK`/`RANK` 的 DDP 子进程只读复用。
直接用 `torchrun` 启动时，各进程已经带 rank 环境变量，必须提前准备好全部默认工程名。

默认表是项目级共享文件。原子替换可以防止半份 JSON，但不提供多个手动任务之间的合并锁。
同时修改同一默认表的任务需要由调用方协调。

## 7. 配置隔离与工程复现

Stage2 构建自己的网络时使用自己的 `configs`；加载 Stage1 时重新读取
Stage1 工程的 `obj_config.json`，形成新的 `obj_configs`，并调用 `Stage1Net(obj_configs)`。

来源配置不会与 Stage2 配置合并，也不会被另存到 Stage2 工程。
例如 Stage1 的隐藏通道数为 8、Stage2 为 12，两者都按各自配置构建。
来源配置中虽然保存了优化器、batch size 或设备等历史字段，纯网络只应读取其结构所需字段。

默认表是可变的选择记录，并非每个实验的不可变依赖清单。
当前 Stage2 的工程配置记录所需来源名称，实际工程名仍由默认表及手动确认决定。
复现实验时应确认来源工程及其 `epoch*.ckpt` 与训练时一致，不能把同形状的任意工程视为等价。
若后续需要更严格的溯源，可另外记录工程名、checkpoint 文件名等引用；仍不复制来源配置或权重。

## 8. 公共 ModelLoader 的具体职责

调用形式：

```python
source = StageModelLoader(obj_dir, Stage1Net)
```

加载过程依次为：

1. 读取 `obj_dir/obj_config.json`，转换为顶层 `Namespace`。
2. 通过 `network(obj_configs)` 构造新的纯网络。
3. 在 `obj_dir/model` 中查找唯一的 `epoch*.ckpt`。
4. 读取 Lightning checkpoint 的 `state_dict`，只提取 `model.*` 并去掉这层前缀。
5. 用 `strict=True` 恢复纯网络参数及缓冲区。
6. 冻结参数、固定 `eval`，等待调用方注入后阶段网络。

零个或多个 `epoch*.ckpt` 都会报错。当前 Trainer 使用 `save_top_k=1`，正常工程保留
一个最佳 epoch 文件和 `last.ckpt`；加载器忽略 `last.ckpt`，不根据文件时间猜测选择。

上述唯一性检查属于来源 ModelLoader。当前公共 Tester 另行选择本工程 checkpoint，
其实现按 epoch 前缀取首个条目；正常保存策略下也只有一个匹配。若手工放入多个文件，
公共 Tester 没有同样的唯一性检查，需要先明确本工程应采用的文件。

例如 Stage1 训练框架保存的键为 `model.encoder.0.weight`，纯网络所需键为
`encoder.0.weight`，因此只剥掉一次 `model.`。公共 System 的指标/标准化状态不属于纯网络。

`map_location="cpu"` 先把保存的张量读到 CPU，解除对保存时 GPU 编号的依赖。
它不决定最终推理设备；外层 `.to(device)` 或 Lightning 随后统一迁移所有已注册子模块。
`weights_only=False` 用于读取完整 checkpoint 字典；本加载器只使用其中的网络状态，
不恢复来源的优化器、epoch 或训练循环。

基类的 `forward(*args, **kwargs)` 留给子类实现。它支持不同输入接口的扩展，
单输入模型使用 `forward(self, x): return self.model(x)` 即可。

## 9. sources 字典与 ModuleDict

训练框架先用普通局部字典组织来源；纯网络再执行：

```python
self.sources = nn.ModuleDict(sources)
```

ModuleDict 会把字典中的网络注册成子模块，使设备迁移、参数遍历和状态保存都能识别它们。
可以按名称调用 `self.sources["Stage1"](x)`，也可以遍历 `self.sources.values()`。
容器本身不安排前向顺序，也不负责参数冻结。

注册的另一面是：来源也会进入整网 `state_dict()`。因此必须同时实现第 12 节的保存过滤，
不能认为“冻结了参数”就不会被保存。也应避免在训练框架的另一属性下重复注册同一个来源，
否则可能出现没有被当前前缀规则覆盖的状态路径。

## 10. Stage2 怎样使用 Stage1 的输出

来源网络都接收同一份历史输入 `x`，输出最终预测 `p_i`。当前网络把这些预测同时用于
特征构建和基础预测，学习一个修正量：

```mermaid
flowchart TD
    X[历史输入 x] --> S[冻结的来源网络]
    S --> P[各来源预测]
    X --> RX[合并输入的时间与变量维]
    P --> RP[合并预测的时间与变量维]
    RX --> C[沿通道维拼接]
    RP --> C
    C --> R[本阶段可训练的 refiner]
    R --> D[恢复时间与变量维得到 delta]
    P --> M[来源预测逐元素平均]
    D --> A[相加]
    M --> A
    A --> Y[最终预测]
```

设来源数量为 K：

- 输入 `x`：`[B, Tin, Cin, H, W]`。
- 每个来源预测：`[B, Tout, Cout, H, W]`。
- 拼接特征：`[B, Tin*Cin + K*Tout*Cout, H, W]`。
- refiner 输出再 reshape：`[B, Tout, Cout, H, W]`。
- 最终预测：`mean(p_1, ..., p_K) + delta`。

单个 Stage1 时就是 `Stage1(x) + delta`。refiner 为 `Conv2d → BatchNorm2d → GELU → Conv2d`。
损失监督最终预测与标签，不单独要求 delta 等于某个固定目标。
后续模型可以替换这个融合规则，冻结加载机制与残差结构相互独立。

## 11. 冻结、运行模式与梯度

这三件事分别控制不同机制：

- `requires_grad_(False)`：来源参数不求梯度，不进入本阶段优化器。
- `eval()`：固定标准 BatchNorm 的运行统计量，关闭 Dropout 随机丢弃。
- 保留正常前向计算图：需要时仍可对来源输入求导。

外层 `.train()` 会递归通知已注册子模块，并不会自动修改 `requires_grad`。
加载器重写 `train()`，始终执行 `super().train(False)`，使来源不被外层切回训练模式。
Stage2Net 的 `train()` 也保持来源 eval，以兼容调试时直接注入的原始冻结网络。

对于 `A(训练) → F(冻结) → B(训练)`，F 的权重固定，但对输入的导数仍会参与链式求导。
例如 F 为 `z = W h`，传回 h 的梯度为 `W.T × 下游梯度`，不因 W 冻结就成为固定常数。
因此来源前向中不使用 `torch.no_grad()` 或 `.detach()` 截断路径。
完整测试则由 Lightning 的无梯度推理上下文执行，不需要反向传播。

自定义网络如有显式修改参数或 buffer 的前向代码，也必须保证 eval 时停止这些更新。
`requires_grad` 和 eval 不能阻止任意手工赋值。

## 12. checkpoint 的保存归属

纯网络通过 `external_state_prefixes` 声明哪些模块由其他工程拥有：

```python
external_state_prefixes = ("sources.",)
```

训练框架中对应前缀为 `model.sources.`。Stage2 的 `on_save_checkpoint()` 排除其下全部参数和 buffer，
例如 `model.sources.Stage1.model.encoder.0.weight` 以及 BatchNorm 的均值、方差、计数器。

归属不能按 `requires_grad` 判断：本工程自己的参数即使暂时冻结，也仍须保存；
来源的 buffer 即使不属于 Parameter，也仍须排除。
当前阶段自身的网络状态与 System 自身状态正常保留。Lightning checkpoint 还可包含
本阶段的优化器和训练循环状态，来源优化器不在当前训练实例中。

Stage1 没有外部子模块，使用普通完整保存即可。每个工程的 JSON 由现有 `main.py` 保存，
checkpoint 由现有 Trainer 保存；来源加载器不向来源工程写入任何文件。

若新增一个属于其他工程的 `teacher` 属性，可以声明 `("sources.", "teacher.")`。
前缀必须与实际注册路径一致，并保留结尾的点，避免错误匹配其他同名前缀属性。

## 13. Stage2 的严格恢复与测试冻结

完整测试顺序为：

1. `main.py` 读取 Stage2 工程配置，设置 `train=False`、`test=True`。
2. 实例化 Stage2 的训练类；`get_model()` 先从来源工程恢复 Stage1，再构建 Stage2Net。
3. 构造结束时对整网执行 `requires_grad_(False)` 与 `eval()`。
4. Tester 选择 Stage2 的 epoch checkpoint，交给 Lightning 恢复。
5. `on_load_checkpoint()` 把当前已恢复的来源状态补进内存字典。
6. Lightning 按默认严格规则加载整网，再执行测试前向与指标累计。

需要恢复钩子的原因是：运行中的完整网络包含 Stage1 和 Stage2，但磁盘上的 Stage2
checkpoint 只含本工程状态。默认整网恢复会要求来源键，从而报 `Missing key(s): model.sources.*`。

恢复钩子只填充来源前缀，值来自已经从来源工程加载的真实模块；不为 Stage2 自身补默认值。
Stage2 自身缺键、多键或形状错误仍会报错。这里修改的是内存中的字典，不会改写磁盘文件。
随后保存时，来源状态仍会由保存钩子排除。

`state_dict` 不负责恢复 `requires_grad` 和 train/eval 选择，因此这些状态由代码显式设置。
复制 checkpoint 张量不会自动解除参数冻结。
Stage1 的纯网络权重直接完整恢复，无须使用 Stage2 的外部状态补齐规则。

测试实例的显式冻结不会自动撤销。若在同一实例上测试后继续训练，单独调用 `.train()`
不会重新启用参数梯度；需要单独恢复本阶段自有参数的可训练状态及优化器，来源仍保持冻结。
当前常规入口分别创建训练和测试实例，示例命令也分别执行训练与测试。

## 14. 损失、指标与独立优化器

每阶段在自己的 `Model.py` 中定义 `criterion`、训练/验证步骤和 `configure_optimizers()`。
Stage1 的 Adam/学习率与 Stage2 的 AdamW/学习率各自由本阶段 JSON 控制。
加载来源 checkpoint 不会把来源优化器参数组或动量带入当前训练。
当前示例未设置学习率调度器；需要自定义损失或调度器时，应在本阶段实现相应逻辑。
仅向 JSON 增加一个字段不会自动改变没有读取该字段的训练代码。

`training_step()` 返回有计算图的 `loss`，同时返回分离的 `train_loss` 和实际 `batch_size`。
公共 System 用后两者累计按样本数加权的日志。
`validation_step()` 返回分离的损失、预测和标签，System 进行指标反标准化并汇总验证结果。

`_last_configured_optimizer` 是公共 System.current_lr() 读取实际学习率的引用，属于正常训练接口，
不能作为调试缓存删除。当前优化器只接收 `requires_grad=True` 的参数，来源因此不会进入参数组。

## 15. 数据、变量与 batch 接口

纯网络不执行额外标准化。输入标准化沿用数据加载器，指标反标准化沿用公共 System。
读取来源 config 的目的首先是重建网络；把来源 `std_params` 读入 Namespace，
并不表示该纯网络会自动复现来源的数据预处理。

示例要求各来源接受相同的历史输入，且输出可按当前 Tout、Cout、H、W 解释。
变量名称、顺序、空间网格和标准化尺度也必须兼容；仅张量形状一致不能证明语义一致。
接口不同时应明确设计数据侧处理或网络连接，加载器不自动修改配置、重排变量或插值对齐。

预训练、后阶段训练、验证和测试可以使用不同 batch size。前向中的 B 来自 `x.shape`，
不应使用来源配置中历史保存的 `batch_size` 固定 reshape。
时间和变量维由构造配置决定，H、W 在示例卷积中沿用实际输入。

一次输出 Tout 步；`forward()` 在 test_seq 较短时裁剪，较长时滚动预测。
滚动反馈要求输入输出变量及顺序完全一致，当前代码会对此检查。

## 16. 日常训练、测试与调试

在 OpenSTL 环境、项目根目录执行，工程名需替换为本次新的名称：

```bash
python main.py --train -mod test2 --train_stage Stage1 -mc config_1 -ex stage1_new -ds weatherbench -dc test -e 5 -b 1 --gpus 1 --device 1 --num_workers 0
python main.py --train -mod test2 --train_stage Stage2 -mc config_1 -ex stage2_new -ds weatherbench -dc test -e 5 -b 1 --gpus 1 --device 1 --num_workers 0 --prework manual
python main.py --test -ex stage2_new -b 1 --gpus 1 --device 1 --num_workers 0 --prework default
```

第二条命令出现来源提示时输入 `stage1_new`，或输入已经训练完成的其他匹配工程名。
`--gpus 1` 选择物理 GPU 1；`--device 1` 表示一个设备/进程，不是物理 GPU 编号。
CLI 默认数据目录为 `/scratch/mingze/data`，需要更换时使用 `--data_dir`。
本示例分别使用 `--train` 和 `--test`，不在同一条命令同时传入两者。

直接运行纯网络调试：

```bash
python models/test2/Stage1/Stage1_model.py
python models/test2/Stage2/Stage2_model.py
python models/test2/Model_Loader.py
```

前两个入口使用小配置和随机输入，检查形状、有限数值及反向梯度，不需要数据集或真实权重。
Stage2 的入口还比较冻结来源的全部参数和 buffer。
加载器入口读取真实 Stage1 工程，检查加载、冻结与一次前向；可在入口中修改工程路径。

这些代码都位于 `if __name__ == "__main__":` 中，普通导入不会执行。
`manual_seed(7)` 用于重复比较调试输入，不改变 checkpoint 恢复的权重。
调试前向只能证明接口和计算图可运行，不代表模型预测精度或完整数据流程已经验收。

## 17. 新增阶段的适配步骤

以新增 Stage3 为例：

1. 新建 `Stage3/Stage3_model.py` 及对应 `__init__.py`，定义接收本阶段 configs 的纯网络。
   有来源时显式接收 sources 并注册 ModuleDict；声明所有外部状态前缀。
2. 新建 `Stage3/Model.py`，直接继承 System，定义本阶段损失、训练/验证、优化器和推理逻辑。
   不通过继承 Stage2 的训练类来混用两个阶段的训练设置。
3. 在 Stage3 的 `get_model()` 中声明来源类型，按所需名称加载并注入网络。
   可参考现有 `load_model()` 的工程确认流程及加载器子类的前向接口。
4. 新建 `Configs/Stage3/config_1.json`；来源名称列表、默认表键和代码中的网络映射保持一致。
5. 扩充 `Config.py` 的阶段别名映射，并在顶层 `Model.py` 为 Stage3 增加明确路由。
   现有 Stage2 的兜底 else 必须改为明确分支，不能只增加别名后让 Stage3 错落到 Stage2。
6. 若有外部模块，保留匹配其路径的保存过滤及严格恢复时的内存补齐。
   若没有外部模块，参考 Stage1 使用完整保存/恢复即可。
7. 如需测试时整网显式冻结，参考 Stage2 的 test 标志分支；不要因此冻结训练阶段的自身参数。
8. 在纯网络文件末尾提供小配置前向/反向检查，再验证真实来源加载和本阶段 checkpoint 恢复。

新增阶段后应至少确认：输出形状、来源参数及 buffer 不变、当前参数能反向、优化器不含来源参数，
保存文件不含来源状态，以及自身 checkpoint 可以通过实际 Lightning 测试恢复。

## 18. 多来源和组合来源的区别

**多个可独立构建的来源**可以沿用当前加载器。例如同一个 Stage1Net 的两次不同训练，
使用唯一别名分别声明：

```python
networks = {"encoder_a": Stage1Net, "encoder_b": Stage1Net}
```

本阶段配置的 `source_projects` 对应 `["encoder_a", "encoder_b"]`，默认表分别记录两个工程名。
每次加载会创建独立网络实例，后续纯网络按名称决定怎样使用各输出。
这是扩展示例，当前 config_1 只声明了一个 Stage1。

**来源本身是组合网络**则还需要额外适配。例如 Stage3 复用已训练 Stage2，而 Stage2 内部又包含 Stage1：

- Stage2Net 的构造需要其 configs 和已经加载好的 sources，单独传 config 无法构建完整网络。
- Stage2 checkpoint 按约定只有自身权重，不能对包含 Stage1 的完整 Stage2Net 直接严格加载它。
- 需要由调用方先从各自工程恢复更早的依赖，用 Stage2 工程的配置构建组合纯网络，
  再准确恢复 Stage2 自身状态，并冻结这个组合来源。
- 仅把 Stage2Net 包装为接收一个 config 的构造函数，只解决构造参数，不解决自身权重恢复范围。

当前通用 ModelLoader 没有自动递归重建与组合来源的局部恢复功能，新增这类需求时必须显式适配。
适配仍遵守每个工程只拥有自身配置/权重的原则，不通过嵌套来源训练框架或复制依赖权重实现。

本例处理的是冻结复用。如果需要联合训练、解冻微调或共享可更新权重，应重新明确状态归属与保存规则。
不能只打开来源 requires_grad，同时继续把它的所有状态按外部来源过滤，否则训练后的变化无法由当前工程保存。

## 19. 常见问题与定位顺序

- **默认工程名为空**：确认当前 source_projects 中需要哪些名称，再填对应默认表项或使用 manual。
- **工程存在但不能恢复**：检查来源 obj_config.json、网络代码、唯一 epoch 文件和状态键是否匹配。
- **多个 epoch 文件**：当前约定不猜选。确认要采用的唯一文件，再重试加载。
- **Missing keys 指向 model.sources**：检查当前网络的 external_state_prefixes 与 Stage2 恢复钩子是否配套。
- **缺失的是当前阶段自身参数**：应修正工程/网络对应关系，不用全局 strict=False 掩盖错误。
- **外层 train 后来源统计量改变**：检查是否通过冻结加载器接入，以及自定义模块是否遵守 eval 的状态约定。
- **上游没有梯度**：检查来源 forward 是否误用了 no_grad/detach，也检查运算本身是否产生零导数。
- **设备不一致**：检查来源是否注册在 ModuleDict/其他正式子模块中，设备迁移是否由外层统一执行。
- **形状匹配但结果明显变化**：核对来源工程、网络版本、来源顺序、变量顺序和标准化尺度。
- **torch.load 的 weights_only 提醒**：这属于加载方式提示，不能与权重缺失异常混为一谈。
- **DataLoader worker 提醒**：这是性能建议，num_workers=0 可以正常测试，不需要直接照抄建议的 CPU 核数。

这里的参考价值在于职责、状态归属与训练边界清楚。替换具体网络时应保留这些边界，
并用新任务自己的输入输出契约与真实 checkpoint 验证连接。
