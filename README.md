# D2STA

## 项目结构

```txt
D2STA---KIMORE
    |    |
    |    |---ablation
    |    |---train.py
    |
    |---UI-PRMD
         |
         |---Data and Scores csv
         |---ex1
         |   ...
         |---ex10
```

## 训练和评估

- 环境安装
  1. 创建Conda环境
    > conda create --name D2STA python=3.10
    > conda activate D2STA
  2. 下载依赖的包 
    > pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
  3. 检查torch版本CUDA版本
    > nvcc -V / nvidia-smi
  4. 按照CUDA版本下载torch(替换成你的CUDA版本)
    > pip install torch-scatter -f https://data.pyg.org/whl/torch-2.9.1+cu128.html

    > pip install torch-sparse -f https://data.pyg.org/whl/torch-2.9.1+cu128.html

    > pip install torch-geometric

- 训练
  > 更改你的实际数据集位置目录(train.py, line 32)
  > python train.py

- 评估
  > 更改你的实际数据集位置目录(train.py, line 32)
  > python train.py

## 使用示例

- 安装完环境后直接运行

```cmd
cd UI-PRMD
cd ex1
python train.py 
```

- 我们提供了示例日志(train_log_ex1.txt)

## Cite

