"""
make_file_guide.py — 生成《项目文件说明（什么是什么）.docx》（纯标准库）。

用法:
    cd PandemicLLM-claude/src/scripts
    /root/miniconda3/envs/PLLM-C/bin/python make_file_guide.py
"""
import os
import zipfile
import html

root_path = os.path.abspath(os.path.dirname(__file__)).split('src')[0]
OUT_DOCX = f'{root_path}项目文件说明.docx'


def esc(s):
    return html.escape(str(s), quote=False)


def _para(text, bold=False, size=None, space_after=60, mono=False):
    rpr = ''
    if bold:
        rpr += '<w:b/>'
    if size:
        rpr += f'<w:sz w:val="{size}"/><w:szCs w:val="{size}"/>'
    if mono:
        rpr += '<w:rFonts w:ascii="Consolas" w:hAnsi="Consolas"/>'
    runs = f'<w:r><w:rPr>{rpr}</w:rPr><w:t xml:space="preserve">{esc(text)}</w:t></w:r>'
    return f'<w:p><w:pPr><w:spacing w:after="{space_after}"/></w:pPr>{runs}</w:p>'


def _table(rows):
    border = ('<w:tblBorders>'
              + ''.join(f'<w:{e} w:val="single" w:sz="4" w:space="0" w:color="999999"/>'
                        for e in ['top', 'left', 'bottom', 'right', 'insideH', 'insideV'])
              + '</w:tblBorders>')
    xml = [f'<w:tbl><w:tblPr><w:tblW w:w="0" w:type="auto"/>{border}</w:tblPr>']
    for row in rows:
        xml.append('<w:tr>')
        for c_i, cell in enumerate(row):
            width = 2600 if c_i == 0 else 6800
            xml.append(f'<w:tc><w:tcPr><w:tcW w:w="{width}" w:type="dxa"/></w:tcPr>')
            xml.append(_para(cell, bold=(c_i == 0), space_after=20))
            xml.append('</w:tc>')
        xml.append('</w:tr>')
    xml.append('</w:tbl>')
    return ''.join(xml)


def build_document():
    body = []
    body.append(_para('PandemicLLM-claude 项目文件说明（什么是什么）', bold=True, size=32, space_after=120))
    body.append(_para('项目路径：/root/autodl-tmp/PandemicLLM-claude ｜ 更新：2026-08-15'))

    body.append(_para('一、项目根目录：每个文件夹是什么', bold=True, size=24))
    body.append(_table([
        ['路径', '是什么 / 干什么'],
        ['src/', '全部代码。训练、评估、分析、文档生成脚本都在这里'],
        ['src/scripts/run_covid_llm_sft.py', '训练主脚本——你每次跑实验的入口（快速开始指南里的命令就是调它）'],
        ['src/scripts/analyze_results.py', '结果分析脚本——把训练输出转成 10 个画图数据文件'],
        ['src/scripts/make_*.py', 'Word 文档生成脚本（make_quickstart.py / make_issue_log.py 等）'],
        ['src/covid_llm/', '模型、训练循环、评估、指标计算的核心代码（一般不用动）'],
        ['src/utils/', '工具库：数据读取、日志、DeepSpeed 初始化等（一般不用动）'],
        ['configs/', '全部配置。换模型/换数据/换训练参数都在这里'],
        ['configs/main.yaml', '总配置：路径、输出目录、模型权重位置'],
        ['configs/data/covid19_china.yaml', '中国数据配置：动态列、标签列、prompt 文案'],
        ['configs/llm/llm_meta_data.yaml', '模型注册表：每个模型键对应的 HF 仓库、维度、显存参数'],
        ['configs/model/covid_llm.yaml', '训练参数：步数、lr、LoRA、评估频率、指标开关'],
        ['configs/user/env.yaml', '密钥与网络：HF token、wandb key、hf-mirror 镜像端点'],
        ['data/', '数据目录'],
        ['data/covid19_合并.xlsx', '原始数据（34 省 × 150 周）'],
        ['data/preprocess_covid19.py', '预处理脚本：xlsx → covid19_processed.pkl（切分、标签、prompt）'],
        ['data/covid19_processed.pkl', '训练实际读取的数据（时间切分 3570/714/714）'],
        ['output/local/CovidLLM/', '每次训练的结果目录（每个 run 一个时间戳文件夹）'],
        ['docs/', '数据卡（data_card.md）'],
        ['*.docx（七份）', '快速开始指南 / 项目部署启动说明 / 输出画图数据文件说明 / 项目文件说明 / 训练问题记录 / 模型测试状态记录 / 实验待办清单'],
        ['requirements_PLLM-C*clean.txt', '复现环境依赖清单（换机器照装，见 INSTALL_PLLM-C.md）'],
    ]))

    body.append(_para('二、每次训练的 run 目录：每个文件是什么', bold=True, size=24))
    body.append(_para('例：output/local/CovidLLM/Aug15-0:24-62415f82-t1-base_splits-1e-05/（你跑的 qwen2-7b）'))
    body.append(_table([
        ['文件', '是什么'],
        ['t1-base_splits-1e-05.csv', '测试集每样本预测：714 行，含省份、周、真实标签、预测类别、五类概率——自定义画图的原料'],
        ['metrics_history.jsonl', '训练过程记录：每步 train/loss；每 50 步 val 全套指标；结尾 final_test——画训练曲线用'],
        ['hydra_cfg.yaml', '本次运行的完整配置快照（论文复现声明）'],
        ['checkpoints/final_model/', 'val 最优模型 checkpoint（save_model=True 时保存）'],
        ['analysis/', '由 analyze_results.py 生成的画图数据文件夹（见第三节）'],
    ]))

    body.append(_para('三、analysis/ 里的 10 个文件：各画什么图', bold=True, size=24))
    body.append(_table([
        ['文件', '用来画什么'],
        ['metrics_summary.json', '全套指标数值（acc/mse/wmse/brier/macro_f1/balanced_acc/rps/ece/ordinal_mae/严重错误率/每类召回）——对比表、柱状图'],
        ['confusion_matrix.csv', '混淆矩阵热图（with_variant 版）'],
        ['confusion_matrix_without_variant.csv', '混淆矩阵热图（without_variant 版）'],
        ['per_class_metrics.csv', '每类 precision/recall/f1 条形图'],
        ['per_week_metrics.csv', '每周 acc/mse 时间趋势折线图'],
        ['per_province_metrics.csv', '34 省性能热力图'],
        ['calibration.csv', '校准曲线（10 箱）'],
        ['coverage_curve.csv', '置信度-覆盖率曲线'],
        ['prediction_distribution.csv', '预测类别分布'],
    ]))

    body.append(_para('四、项目外的关键位置', bold=True, size=24))
    body.append(_table([
        ['路径', '是什么'],
        ['/root/autodl-fs/models/', '模型权重（qwen2-7b / qwen2-7b-instruct / mistral-7b / tinygpt）'],
        ['/root/miniconda3/envs/PLLM-C', '训练用的 conda 环境'],
        ['训练日志', '看快速开始指南第 4 步怎么重定向；通常放在项目根目录，如 train_<模型>_<目标>_<步数>.log'],
    ]))

    body.append(_para('五、把"训练结果"变成"图表数据"的最小路径', bold=True, size=24))
    body.append(_para('1. 跑训练（run_covid_llm_sft.py）→ 得到 run 目录', space_after=20))
    body.append(_para('2. python analyze_results.py <run目录> → 得到 analysis/ 十个文件', space_after=20))
    body.append(_para('3. 打开 analysis/ 的 CSV 用 Excel/Python 画图', space_after=20))
    return ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            '<w:body>' + ''.join(body) +
            '<w:sectPr><w:pgSz w:w="11906" w:h="16838"/><w:pgMar w:top="1134" w:right="1134" w:bottom="1134" w:left="1134"/></w:sectPr>'
            '</w:body></w:document>')


def main():
    content_types = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                     '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
                     '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
                     '<Default Extension="xml" ContentType="application/xml"/>'
                     '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
                     '</Types>')
    rels = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>'
            '</Relationships>')
    with zipfile.ZipFile(OUT_DOCX, 'w', zipfile.ZIP_DEFLATED) as z:
        z.writestr('[Content_Types].xml', content_types)
        z.writestr('_rels/.rels', rels)
        z.writestr('word/document.xml', build_document())
    print(f'✅ 已生成: {OUT_DOCX}')


if __name__ == '__main__':
    main()
