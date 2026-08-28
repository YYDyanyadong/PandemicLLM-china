"""
make_model_status.py — 生成《模型测试状态记录.docx》（纯标准库，无需 python-docx）。

用法:
    cd PandemicLLM-claude/src/scripts
    /root/miniconda3/envs/PLLM-C/bin/python make_model_status.py

维护方式:
    每次模型状态变化（新下载/新测试/许可处理）后，更新下方 MODELS 与 NOTES 列表，
    重跑本脚本重新生成整个 Word 文档。
"""
import os
import zipfile
import html

root_path = os.path.abspath(os.path.dirname(__file__)).split('src')[0]
OUT_DOCX = f'{root_path}模型测试状态记录.docx'

# ============================================================================
# 模型状态表：key = llm_base_model 配置键
# ============================================================================
# status: 已完整训练 | 已冒烟验证 | 权重就绪未测 | 可下载(公开) | 需许可+下载 | 需许可+升级
MODELS = [
    dict(key='qwen2-7b', family='Qwen2', params='7B', hidden=3584, status='已完整训练',
         note='t1×1001步×seed2024 完整跑通；产出 CSV/jsonl/checkpoint/analysis 齐全。'
              '结果：val_acc 56.4%（=多数类占比）、balanced_acc 20%（随机水平）、100% 预测多数类——配方问题见《训练问题记录》#15'),
    dict(key='mistral-7b', family='Mistral', params='7B', hidden=4096, status='已冒烟验证',
         note='2 步冒烟通过（加载/训练/评估正常）。301 步训练已启动后被叫停，随时可跑'),
    dict(key='qwen2-7b-instruct', family='Qwen2', params='7B', hidden=3584, status='已冒烟验证',
         note='2 步冒烟通过。注意：instruct 模型 + conv_template=no_conv 的公平性问题待决策（问题文档#11）'),
    dict(key='tinygpt', family='debug', params='~', hidden=16, status='仅调试用',
         note='HuggingFaceM4 随机小模型，仅用于无 GPU 调试，不进实验'),
    dict(key='deepseek-llm-7b-base', family='DeepSeek', params='7B', hidden=4096, status='可下载(公开)',
         note='公开仓库无需许可，镜像下载约 15-20 分钟，下载后即可冒烟验证'),
    dict(key='openllama-7b', family='OpenLlama', params='7B', hidden=4096, status='已冒烟验证',
         note='2026-08-18 镜像下载 13G 完整 + 2 步冒烟通过（加载/训练/评估/CSV 全通，6.15 分钟）。'
              '完全开源 Llama 复刻，公开仓库'),
    dict(key='llama3-8b', family='Llama-3', params='8B', hidden=4096, status='需许可+下载',
         note='transformers 4.40 原生支持；论文最标准国际基线（推荐）。需在 HF 网页接受 Llama 许可'),
    dict(key='llama2-7b', family='Llama-2', params='7B', hidden=4096, status='需许可+下载',
         note='原论文同款，4.40 支持；需接受 Llama 许可'),
    dict(key='yi-6b', family='Yi', params='6B', hidden=4096, status='已冒烟验证',
         note='2026-08-19 镜像下载 23G 完整 + 2 步冒烟通过（5.62 分钟）。Yi 为 Llama 架构，4.40 兼容'),
    dict(key='gemma2-9b-it', family='Gemma2', params='9B', hidden=3584, status='已冒烟验证',
         note='2026-08-19 许可生效、下载 18G；冒烟通过（8.58 分钟）。'
              '条件：需用新环境 PLLM-C-tf43（transformers 4.46.3，PLLM-C 4.40 无 Gemma2 架构）；'
              '代码已修 decode 兼容（model.py:339）。instruct 模型 conv_template 公平性问题仍见问题文档#11'),
    dict(key='qwen25-7b-instruct', family='Qwen2.5', params='7B', hidden=3584, status='需许可+升级',
         note='建议 transformers≥4.43'),
    dict(key='qwen25-14b-instruct', family='Qwen2.5', params='14B', hidden=5120, status='需许可+升级',
         note='14B bf16≈28G，48G 卡可用但需注意显存'),
    dict(key='qwen25-32b-instruct', family='Qwen2.5', params='32B', hidden=5120, status='需许可+升级',
         note='48G 卡必须 use_int4=True'),
    dict(key='llama31-8b-instruct', family='Llama-3.1', params='8B', hidden=4096, status='需许可+升级',
         note='需 transformers≥4.43'),
    dict(key='internlm25-7b-chat', family='InternLM2.5', params='7B', hidden=4096, status='需许可+升级',
         note='需 transformers≥4.42'),
]

NOTES = [
    '权重目录：/root/autodl-fs/models/（AutoDL 持久存储；已就位：qwen2-7b / qwen2-7b-instruct / mistral-7b / openllama-7b / yi-6b / gemma2-9b-it / tinygpt）',
    '下载通道：项目已配置 HF_ENDPOINT=https://hf-mirror.com，按需下载自动走镜像；gated 模型必须先用对应账号在 HF 网页接受许可。',
    '环境：PLLM-C（transformers 4.40.0）与 PLLM-C-tf43（4.46.3，克隆自 PLLM-C）均可用。2026-08-19 回归验证：qwen2-7b / qwen2-7b-instruct / mistral-7b / openllama-7b / yi-6b 在 tf43 下全部冒烟通过，loss 量级与 4.40 一致——可统一用 tf43（额外解锁 qwen25/llama31/internlm25/gemma2）。',
    'qwen2-7b 完整训练结论：流程全通但模型坍缩到多数类（见《训练问题记录》#15），E1 铺开前需先修训练配方。',
]


# ============================================================================
# 以下为 docx 生成逻辑（与 make_issue_log.py 相同模式）
# ============================================================================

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
    body.append(_para('PandemicLLM-claude 模型测试状态记录', bold=True, size=32, space_after=120))
    body.append(_para('项目：/root/autodl-tmp/PandemicLLM-claude ｜ 更新：2026-08-15'))
    body.append(_para('本表登记实验计划涉及的全部大模型及其下载/测试状态，随进展持续更新。'))
    body.append(_para(''))
    # 状态表
    header = ['模型键', '家族', '参数', 'hidden', '状态', '说明']
    rows = [header]
    for m in MODELS:
        rows.append([m['key'], m['family'], m['params'], str(m['hidden']), m['status'], m['note']])
    body.append(_table(rows))
    body.append(_para(''))
    body.append(_para('备注', bold=True))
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
    print(f'✅ 已生成: {OUT_DOCX}（共 {len(MODELS)} 个模型）')


if __name__ == '__main__':
    main()
