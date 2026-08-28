"""
make_todo_list.py — 生成《实验待办清单.docx》（纯标准库，无需 python-docx）。

用法:
    cd PandemicLLM-claude/src/scripts
    /root/miniconda3/envs/PLLM-C/bin/python make_todo_list.py

维护方式:
    每次完成/新增待办后更新下方 TODOS 与 PROGRESS 列表，重跑本脚本重新生成。
"""
import os
import zipfile
import html

root_path = os.path.abspath(os.path.dirname(__file__)).split('src')[0]
OUT_DOCX = f'{root_path}实验待办清单.docx'

# ============================================================================
# 当前进度
# ============================================================================
PROGRESS = [
    dict(item='E1 实验矩阵（6模型 × t1/t3 × 3 seeds = 36 格）', done='6/36',
         detail='已完成：6 模型 × t1 × seed2024（冻结/LoRA/加权 3 配方各跑 1 套，共 18 个 run）。'
                '其余 t3 / 3 seeds 待配方修复通过后铺开'),
    dict(item='run 完整性（18 个 run）', done='100%',
         detail='每个 run：1001 步训练记录、20 次 val 评估、final_test、714 行测试 CSV、hydra_cfg、'
                'analysis/ 10 个画图数据文件——全部齐全（save_model=False 无 checkpoint）'),
    dict(item='框架与数据修复（问题文档 #1-#8）', done='已完成',
         detail='时间切分、val选模/test单测、指标、LoRA、prompt、数据卡等'),
    dict(item='模型权重与许可（6 模型）', done='已完成',
         detail='qwen2-7b / qwen2-7b-instruct / mistral-7b / openllama-7b / yi-6b / gemma2-9b-it '
                '全部下载并通过训练（gemma2 许可已接受，OOM 已修复）'),
    dict(item='画图数据包导出', done='3/3',
         detail='plot_data_6models.zip（冻结）/ _lora.zip（LoRA）/ _cw.zip（加权），每包 6 模型 × '
                '(predictions + metrics_history + hydra_cfg + analysis/)'),
    dict(item='核心问题：模型坍缩到多数类（问题文档 #15）', done='修复中（第 3 步）',
         detail='3 配方对照已跑完：冻结 bal 0.203（坍缩）→ LoRA r16 bal 0.224 → LoRA+加权 bal 0.229。'
                '长尾 3 类（STABLE/MOD）始终 0 预测，未过判定线（bal ≥0.30 且预测 ≥3 类）'),
]

# ============================================================================
# 待办清单
# ============================================================================
# status: 阻塞中(等用户) | 待执行 | 待开发
TODOS = [
    dict(no=1, priority='高', status='已完成', item='gemma2-9b 许可',
         detail='许可已接受、权重已下载，3 配方全部跑通（含 PYTORCH_CUDA_ALLOC_CONF 防碎片化 OOM 修复）'),
    dict(no=2, priority='高', status='待执行', item='补充模型权重',
         detail='deepseek-llm-7b-base（公开仓库，随时可下）；llama3-8b（需 Llama 许可，4.40 兼容，论文推荐国际基线）'),
    dict(no=3, priority='高', status='进行中', item='训练配方修复（核心前提）',
         detail='问题#15：① LoRA 对照（r=16, lr=1e-4）✅ ② 类别加权（class_weight=inverse）✅ 均未过判定线'
                '（bal 0.224→0.229，长尾 3 类仍 0）。③ 待选方向：A. 答案位加权（权重集中到标签 token，验证'
                '杠杆稀释假设，推荐先做）/ B. 5类→3类 / C. 换回归目标。修复验证通过后才做 E1 全量'),
    dict(no=4, priority='高', status='待执行', item='E1 全量矩阵',
         detail='6 模型 × t1/t3 × 3 seeds（剩余 30 格，现有 t1×seed2024 的 6 格也需按新配方重跑），报告 mean±SD'),
    dict(no=5, priority='高', status='待决策', item='base/instruct 与 chat template 策略',
         detail='问题#11：全 base 或全 instruct（后者需补 chat template 支持）'),
    dict(no=6, priority='中', status='待开发', item='aggregate_results.py',
         detail='多 run 汇总成 模型×目标×seed 大表 CSV（E1/E2/E3 论文主表直接来源）'),
    dict(no=7, priority='中', status='待开发', item='E4 长期外推切分',
         detail='preprocess 加多训练截止点模式，生成 3 个训练窗口 pkl 变体'),
    dict(no=8, priority='中', status='待开发', item='E5 消融列屏蔽',
         detail='preprocess 加屏蔽列表，生成去政策/去疫苗/去地区静态的 pkl 变体（变异株已确认不做）'),
    dict(no=9, priority='中', status='待执行', item='E6 时序表示消融',
         detail='纯配置开关 4 组：无编码器/纯文本/GRU 注入/完整（use_cont_fields/use_dynamic_text），'
                '开关已就绪，配方通过后直接跑'),
    dict(no=10, priority='低', status='待开发', item='perturb_dataset.py（E9/E10）',
         detail='匿名化（省名/日期/病名遮蔽）+ 缺失 10/20% + 延迟 1/2 周 + 噪声'),
    dict(no=11, priority='低', status='待开发', item='E2 参数规模',
         detail='Qwen2.5 14B/32B：需升级 transformers（回归验证）+ 32B 必须 use_int4'),
]

NOTES = [
    '执行顺序建议：① 配方修复第 3 步（第 3 项，当前卡点：A 答案位加权 → B 三类 → C 回归）→ ② E1 全量 → '
    '③ E4/E5/E6 → ④ E9/E10、E2；补充模型权重（第 2 项）与 base/instruct 决策（第 5 项）可随时穿插。',
    '画图数据包已导出 3 份（冻结/LoRA/加权），源 run 目录见 output/local/CovidLLM/。',
    '本清单与《训练问题记录.docx》《模型测试状态记录.docx》《配方修复实验方案.docx》配套使用。',
]


def esc(s):
    return html.escape(str(s), quote=False)


def _para(text, bold=False, size=None, space_after=60):
    rpr = ''
    if bold:
        rpr += '<w:b/>'
    if size:
        rpr += f'<w:sz w:val="{size}"/><w:szCs w:val="{size}"/>'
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
            width = 1700 if c_i == 0 else 7700
            xml.append(f'<w:tc><w:tcPr><w:tcW w:w="{width}" w:type="dxa"/></w:tcPr>')
            xml.append(_para(cell, bold=(c_i == 0), space_after=20))
            xml.append('</w:tc>')
        xml.append('</w:tr>')
    xml.append('</w:tbl>')
    return ''.join(xml)


def build_document():
    body = []
    body.append(_para('PandemicLLM-claude 实验待办清单', bold=True, size=32, space_after=120))
    body.append(_para('更新：2026-08-25 ｜ 依据：GPT-5.6 实验方案（E1-E10）与问题记录'))
    body.append(_para(''))
    body.append(_para('一、当前进度', bold=True))
    body.append(_table([['项目', '状态', '说明']] +
                       [[p['item'], p['done'], p['detail']] for p in PROGRESS]))
    body.append(_para(''))
    body.append(_para('二、待办事项', bold=True))
    body.append(_table([['编号', '优先级', '状态', '事项', '说明']] +
                       [[str(t['no']), t['priority'], t['status'], t['item'], t['detail']] for t in TODOS]))
    body.append(_para(''))
    body.append(_para('三、备注', bold=True))
    for n in NOTES:
        body.append(_para('· ' + n, space_after=40))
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
    print(f'✅ 已生成: {OUT_DOCX}（{len(TODOS)} 条待办）')


if __name__ == '__main__':
    main()
