# mtk_pipeline

目标：从 4 张主表构建 `x, y, z, Au, lithology` 数据集。

## 使用方式

1. 安装依赖：

```bash
pip install pandas pyyaml numpy
```

2. 运行：

```bash
python /root/autodl-tmp/ai4mine/mt_kare/mtk_pipeline/run_pipeline.py
```

3. 输出：

- `outputs/final/xyz_au_lithology.csv`
- `outputs/final/qa_report.json`

## 模块说明

- `src/io.py`：读取配置、加载表、字段标准化
- `src/validate.py`：基础数据质量检查
- `src/survey.py`：根据 collar + survey 计算 3D 轨迹（minimum curvature）
- `src/interval_map.py`：assay/lithology 深度区间映射
- `src/merge.py`：生成最终训练/建模输入表
- `src/qa_report.py`：输出 QA 报告

