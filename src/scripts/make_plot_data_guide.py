"""
make_plot_data_guide.py — 生成《输出画图数据文件说明.docx》（纯标准库）。

用法:
    cd PandemicLLM-claude/src/scripts
    /root/miniconda3/envs/PLLM-C/bin/python make_plot_data_guide.py
"""
import os
import zipfile
import html

root_path = os.path.abspath(os.path.dirname(__file__)).split('src')[0]
OUT_DOCX = f'{root_path}输出画图数据文件说明.docx'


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
            width = 2300 if c_i == 0 else 7100
            xml.append(f'<w:tc><w:tcPr><w:tcW w:w="{width}" w:type="dxa"/></w:tcPr>')
            xml.append(_para(cell, bold=(c_i == 0), space_after=20))
            xml.append('</w:tc>')
        xml.append('</w:tr>')
    xml.append('</w:tbl>')
    return ''.join(xml)


def build_document():
    body = []
    body.append(_para('输出画图数据文件说明（什么是什么）', bold=True, size=32, space_after=120))
    body.append(_para('数据来源：每次训练的 run 目录（output/local/CovidLLM/<时间戳>-t1-base_splits-1e-05/）'))
    body.append(_para('获取方式：跑完训练后执行 python analyze_results.py <run目录>，自动生成 analysis/ 文件夹。'))

    body.append(_para('一、原料文件（2 个，训练自动产出）', bold=True, size=24))
    body.append(_para('1. <alias>.csv —— 测试集每样本预测（例：t1-base_splits-1e-05.csv，714 行 × 55 列）', bold=True))
    body.append(_para('画图会用到的列：'))
    body.append(_table([
        ['列名', '含义'],
        ['省份 / 周起始日期 / 周数', '样本的省、输入周日期、第几周（按周/按省分析的分组键）'],
        ['t1 / t3', '真实标签（五类趋势之一）'],
        ['pred', '模型预测类别（with_variant 版）'],
        ['confidence', '五类概率 dict，如 {\'STABLE\': 0.207, \'SUBSTANTIAL DECREASING\': 0.449, ...}（字符串格式，Python 用 ast.literal_eval 解析）'],
        ['pred_without_variant / confidence_without_variant', '不注入变异株文本时的预测与概率'],
        ['新增确诊人数 / 防控严格程度指数（主要是防控政策）等', '原始特征列（画"预测 vs 疫情走势"叠加图用）'],
    ]))
    body.append(_para('2. metrics_history.jsonl —— 训练过程记录（每行一个 JSON）', bold=True))
    body.append(_para('三种记录类型：'))
    body.append(_table([
        ['记录类型', '字段与含义'],
        ['训练步（每步一行）', 'train/step、train/loss（训练损失）、train/token_acc、step——画训练损失曲线'],
        ['val 评估（每 eval_freq 步一行）', 'train/step + val_acc / val_mse / val_wmse / val_bs / val_macro_f1 / val_balanced_acc / val_rps / val_ece——画验证曲线'],
        ['final_test（最后一行）', 'stage=final_test + test_with_variant_* / test_without_variant_* 全套指标——最终测试结果'],
    ]))

    body.append(_para('二、analysis/ 画图数据文件（10 个，逐列说明）', bold=True, size=24))
    body.append(_para('真实表头（取自你跑的 qwen2-7b 结果）：'))
    body.append(_table([
        ['文件', '列结构 → 含义 → 画什么图'],
        ['metrics_summary.json', '顶层键 target/csv/variants；每 variant 下 acc、mse、wmse、brier、macro_f1、balanced_acc、rps、ece、ordinal_mae、severe_error_rate、per_class_recall —— 全套指标数值，做对比表格/柱状图'],
        ['confusion_matrix.csv', '行=真实标签，列=预测标签（五类×五类计数，第一列无表头）——混淆矩阵热图'],
        ['confusion_matrix_without_variant.csv', '同上（without_variant 版）'],
        ['per_class_metrics.csv', 'class（类别名）、support（样本数）、precision、recall、f1——每类指标条形图'],
        ['per_week_metrics.csv', 'group（周日期）、n/acc/mse_with_variant、n/acc/mse_without_variant——按周性能折线图'],
        ['per_province_metrics.csv', 'group（省份）、同上结构——34 省性能热力图'],
        ['calibration.csv', 'variant、bin（0-9 箱）、lo/hi（置信区间）、n、avg_confidence、accuracy、gap——校准曲线（x=avg_confidence, y=accuracy，对比对角线）'],
        ['coverage_curve.csv', 'variant、threshold（0.3~0.9）、n_total、n_kept、coverage（保留比例）、accuracy——置信度-覆盖率曲线（x=coverage, y=accuracy）'],
        ['prediction_distribution.csv', 'variant、class、count——预测类别分布柱状图'],
    ]))

    body.append(_para('三、五类论文图的取数对照', bold=True, size=24))
    body.append(_table([
        ['论文图', '取哪个文件'],
        ['图1 时间外推曲线', 'per_week_metrics.csv（叠加新增确诊走势列）'],
        ['图2 34 省热力图', 'per_province_metrics.csv'],
        ['图3 置信度-准确率与覆盖率曲线', 'coverage_curve.csv'],
        ['图4 混淆矩阵', 'confusion_matrix*.csv'],
        ['图5 消融性能变化', '各消融 run 的 metrics_summary.json 汇总后对比'],
        ['训练/验证曲线', 'metrics_history.jsonl'],
    ]))

    body.append(_para('四、使用提示', bold=True, size=24))
    body.append(_para('· 所有 CSV 均为 UTF-8 编码，Excel 直接打开、JupyterLab 可在线预览、右键下载。', space_after=20))
    body.append(_para('· confidence 列是 Python dict 字符串，用 Excel 画概率相关图前需先拆列；最简单的方式是用 Python：import ast; ast.literal_eval(单元格)。', space_after=20))
    body.append(_para('· with_variant 与 without_variant 是两次预测（差在是否注入变异株文本），主结果用 with_variant。', space_after=20))
    body.append(_para('· 多模型对比：各模型 run 目录结构完全相同，把各 run 的 metrics_summary.json 数值抄到一张表即可（或等 aggregate_results.py 工具完成）。', space_after=20))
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
