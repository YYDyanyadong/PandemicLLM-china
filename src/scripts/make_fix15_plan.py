"""
make_fix15_plan.py — 生成《配方修复实验方案.docx》（纯标准库，无需 python-docx）。

问题 #15：全部 6 个模型完整训练后坍缩到多数类（balanced_acc≈0.20 随机水平）。
本文档记录诊断结论、三步修复路线、第 1 步实验卡与判定标准。

用法:
    cd PandemicLLM-claude/src/scripts
    /root/miniconda3/envs/PLLM-C/bin/python make_fix15_plan.py

维护方式:
    每步实验跑完，把结果填进下方 RECORD 表并更新状态，重跑本脚本重新生成。
"""
import os
import zipfile
import html

root_path = os.path.abspath(os.path.dirname(__file__)).split('src')[0]
OUT_DOCX = f'{root_path}配方修复实验方案.docx'

STEP1_CMD = (
    'cd /root/autodl-tmp/PandemicLLM-claude/src/scripts\n'
    'export PATH=/root/miniconda3/envs/PLLM/bin:$PATH   # ninja\n'
    '/root/miniconda3/envs/PLLM-C-tf43/bin/python run_covid_llm_sft.py \\\n'
    '    data=covid19_china data_file=covid19_processed.pkl data.split=by_time \\\n'
    '    splits_type=base_splits cont_fields=china_core target=t1 \\\n'
    '    llm_base_model=qwen2-7b \\\n'
    '    lora.r=16 lr=1e-4 \\\n'
    '    total_steps=1001 eval_freq=50 eq_batch_size=4 \\\n'
    '    save_model=False use_deepspeed=True use_int4=False use_wandb=False seed=2024 \\\n'
    '    \'hydra.run.dir=temp/hydra/${now:%Y.%m.%d}/${now:%H.%M.%S}\'\n'
    '# 一键脚本：bash run_fix15_lora_qwen2_1001.sh（nohup + 日志 src/fix15_lora_qwen2-7b_1001.log）')

# 结果记录表：随实验推进填写（保留基线对照）
RECORD = [
    ['指标（test）', '冻结×1001步', 'LoRA×1001步', 'LoRA+加权×1001步', '判定'],
    ['acc', '56.4%（=多数类占比）', '51.0%', '49.6%', ''],
    ['balanced_acc', '0.203（随机水平）', '0.231', '0.238', ''],
    ['macro_f1', '0.155', '0.207', '0.216', ''],
    ['预测分布（714 测试样本）', '100% 预测 DEC', 'DEC 70.3% + INC 29.7%，其余 3 类为 0', 'DEC 44.8% + INC 55.2%，其余 3 类为 0', ''],
    ['结论', '坍缩，配方无效', '部分有效：INC 学出来了，长尾 3 类仍完全忽略', '加权扭转了 DEC/INC 比例（甚至过冲偏 INC），但 bal 原地踏步、长尾 3 类仍为 0', '未达 ≥0.30 门槛'],
]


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


def _cmd_para(cmd, space_after=100):
    """多行命令：每行一个 <w:br/> 分隔，等宽字体。"""
    rpr = '<w:rFonts w:ascii="Consolas" w:hAnsi="Consolas"/>'
    runs = []
    lines = cmd.split('\n')
    for i, line in enumerate(lines):
        if i > 0:
            runs.append('<w:br/>')
        runs.append(f'<w:r><w:rPr>{rpr}</w:rPr><w:t xml:space="preserve">{esc(line)}</w:t></w:r>')
    return f'<w:p><w:pPr><w:spacing w:after="{space_after}"/></w:pPr>{"".join(runs)}</w:p>'


def _table(rows, widths=None):
    """通用表格：widths 为每列宽度列表（dxa），缺省平分 9100。"""
    border = ('<w:tblBorders>'
              + ''.join(f'<w:{e} w:val="single" w:sz="4" w:space="0" w:color="999999"/>'
                        for e in ['top', 'left', 'bottom', 'right', 'insideH', 'insideV'])
              + '</w:tblBorders>')
    if widths is None:
        n = max(len(r) for r in rows)
        widths = [9100 // n] * n
    xml = [f'<w:tbl><w:tblPr><w:tblW w:w="0" w:type="auto"/>{border}</w:tblPr>']
    for row in rows:
        xml.append('<w:tr>')
        for c_i, cell in enumerate(row):
            w = widths[c_i] if c_i < len(widths) else widths[-1]
            xml.append(f'<w:tc><w:tcPr><w:tcW w:w="{w}" w:type="dxa"/></w:tcPr>')
            xml.append(_para(cell, bold=(c_i == 0), space_after=20))
            xml.append('</w:tc>')
        xml.append('</w:tr>')
    xml.append('</w:tbl>')
    return ''.join(xml)


def build_document():
    body = []
    body.append(_para('配方修复实验方案（训练问题 #15）', bold=True, size=32, space_after=120))
    body.append(_para('项目：PandemicLLM-claude ｜ 更新：2026-08-21 ｜ 配套：《训练问题记录.docx》#15'))

    body.append(_para('一、背景与现象', bold=True, size=24))
    body.append(_para('6 个模型（qwen2-7b / qwen2-7b-instruct / mistral-7b / openllama-7b / yi-6b / gemma2-9b-it）× t1 × 1001 步全部跑通，但全部坍缩到多数类：'))
    body.append(_table([
        ['现象', '数值'],
        ['val acc', '56.4%（≈ 多数类占比，无学习意义）'],
        ['balanced_acc', '0.20（随机水平）'],
        ['macro_f1', '0.13 - 0.17'],
        ['预测分布', '714 个测试样本几乎 100% 预测 SUBSTANTIAL DECREASING'],
    ]))
    body.append(_para('结论：这不是模型特定问题，是训练配方问题（#15）。配方修复前不宜铺开 E1。'))

    body.append(_para('二、诊断（两条根因）', bold=True, size=24))
    body.append(_para('① 学不动：骨干冻结 + lr=1e-5 + 1001 步≈1.1 epoch（3570 样本 ÷ batch 4）。'
                      '可训练的只有 GRU 编码器与分类头，分类头初始偏多数类，1 epoch 的更新量不足以把它拉出来。', space_after=40))
    body.append(_para('② 学不全：标签长尾——测试分布 DEC 336 / INC 264（合计 84%），STABLE 69，MOD-DEC 26，MOD-INC 19（合计 6%）。'
                      '即使模型学得动，梯度也被两大主导类淹没，少数类永远学不到。', space_after=40))

    body.append(_para('三、修复路线总览', bold=True, size=24))
    body.append(_table([
        ['步骤', '改什么', '解决什么 / 判定标准'],
        ['1. LoRA 对照', '骨干加 LoRA r=16，lr 1e-5→1e-4，301 步快速摸底', '「学不动」。若 balanced_acc 明显 >0.2 且预测不再 100% 单类 → 有效，拉长步数后铺 E1'],
        ['2. 类别加权', 'loss 对少数类样本加权（需小改代码，现不支持）', '「学不全」。若模型学得动但只学两类 → 加权提升 balanced_acc/macro_f1'],
        ['3. 重定义标签', '5 类→3 类（MOD 并入主类），或换回归目标（预测变化百分比）', '任务本身太细，样本不足。前两步无效才做'],
    ]))

    body.append(_para('四、第 1 步：LoRA 对照实验卡（进行中）', bold=True, size=24))
    body.append(_para('参数对照（其余全部相同：data/target/eq_batch_size/seed/DeepSpeed）：'))
    body.append(_table([
        ['参数', '当前（6 模型已跑）', '第 1 步'],
        ['llm_base_model', '各模型', 'qwen2-7b（先单模型验证）'],
        ['骨干', '冻结', 'LoRA r=16（alpha 自动=16，dropout 0.1，q/k/v/o）'],
        ['lr', '1e-5', '1e-4'],
        ['total_steps', '1001', '301 → 1001'],
        ['eval_freq', '50', '30 → 50'],
    ]))
    body.append(_para('已发生：① 301 步对照（2026-08-21 13:34 用户自跑，含 checkpoint）——仍 100% 坍缩，'
                      '但 301 步仅见过 0.34 epoch，不能定论；② 1001 步公平对照（2026-08-22 00:00 启动，'
                      'save_model=False，日志 src/fix15_lora_qwen2-7b_1001.log）——与冻结基线同步数，'
                      '02:37 正常跑完（2.63h）。结论：部分有效（INC 29.7% 学出来了，balanced_acc 0.203→0.231，'
                      'macro_f1 0.155→0.207，ece 0.40→0.14），但长尾 3 类仍完全忽略，未达 ≥0.30 门槛 → '
                      '进入第 2 步：LoRA + class_weight=inverse 组合（加权代码已就绪）。'))
    body.append(_para('运行命令（1001 步版，约 2 小时）：'))
    body.append(_cmd_para(STEP1_CMD))
    body.append(_para('完成标志：日志出现 Saved results ... .csv 与 Finished train_covid_llm；'
                      '结束后运行 python analyze_results.py <run目录> 拿到指标。', space_after=100))
    body.append(_para('判定（跑完填表）：'))
    body.append(_table(RECORD, widths=[1800, 2200, 2000, 2200, 900]))
    body.append(_para('判定规则：balanced_acc ≥ 0.30 且预测分布至少覆盖 3 类 → 有效（进入 LoRA 配方铺 E1）；'
                      '否则进入第 2 步类别加权。', space_after=100))

    body.append(_para('五、第 2 步：类别加权（已实现并跑完 6 模型，2026-08-24）', bold=True, size=24))
    body.append(_para('· 已实现：configs/model/covid_llm.yaml 新增 class_weight 开关（none | inverse），'
                      '默认 none 行为不变；model.py 按训练集金标签反频加权 LM loss（均值归一化，'
                      '不加权与加权损失量级一致）。', space_after=20))
    body.append(_para('· 训练集分布（3570）与反频权重：DEC 2377→0.05 / INC 713→0.17 / STABLE 371→0.32 / '
                      'MOD-DEC 61→1.96 / MOD-INC 48→2.50。', space_after=20))
    body.append(_para('· 6 模型加权版 2026-08-24 04:16 全部跑完（exit=0，脚本 run_fix15_lora_cw_6.sh）。'
                      '结果：预测分布被大幅扭转（LoRA 版偏 DEC 70-93%，加权版偏 INC 55-87%，过冲），'
                      '但 bal_acc 平均 0.224→0.229 原地踏步，长尾 3 类仍 0 预测——未过判定线。'
                      '原因：样本级权重被答案模板 token 稀释（模板占 loss 大头），杠杆太弱。', space_after=20))
    body.append(_para('· 第 3 步方向：A. 答案位加权（权重只集中在标签 token，验证杠杆假设）→ '
                      'B. 5 类→3 类（MOD 并入主类）→ C. 换回归目标。', space_after=40))

    body.append(_para('六、第 3 步预案：重定义标签（前两步无效时启用）', bold=True, size=24))
    body.append(_para('· 5 类→3 类：MOD-DEC/MOD-INC 并入 DEC/INC（标签文件重切），或只做 3 主类二分类预测。', space_after=20))
    body.append(_para('· 换回归：预测 ±10/20% 相对变化改为预测数值变化百分比（MSE 训练），再做阈值转类别报告。', space_after=40))

    body.append(_para('七、后续衔接', bold=True, size=24))
    body.append(_para('配方修复验证通过 → 回《实验待办清单.docx》第 4 项，用新配方铺 E1 全量（模型 × t1/t3 × 3 seeds）。'))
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
