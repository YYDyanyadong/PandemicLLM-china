"""
make_quickstart.py — 生成《快速开始指南.docx》（纯标准库）。

用法:
    cd PandemicLLM-claude/src/scripts
    /root/miniconda3/envs/PLLM-C/bin/python make_quickstart.py

维护方式:
    流程或命令变化时更新下方内容，重跑本脚本重新生成。
"""
import os
import zipfile
import html

root_path = os.path.abspath(os.path.dirname(__file__)).split('src')[0]
OUT_DOCX = f'{root_path}快速开始指南.docx'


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
            width = [2300, 3400, 3700][c_i] if c_i < 3 else 3700
            xml.append(f'<w:tc><w:tcPr><w:tcW w:w="{width}" w:type="dxa"/></w:tcPr>')
            xml.append(_para(cell, bold=(c_i == 0), space_after=20))
            xml.append('</w:tc>')
        xml.append('</w:tr>')
    xml.append('</w:tbl>')
    return ''.join(xml)


CMD_TEMPLATE = ('python run_covid_llm_sft.py \\\n'
                '    data=covid19_china \\\n'
                '    data_file=covid19_processed.pkl \\\n'
                '    data.split=by_time \\\n'
                '    splits_type=base_splits \\\n'
                '    cont_fields=china_core \\\n'
                '    target=t1 \\\n'
                '    llm_base_model=<模型键> \\\n'
                '    lr=1e-5 \\\n'
                '    total_steps=1001 \\\n'
                '    eval_freq=50 \\\n'
                '    eq_batch_size=4 \\\n'
                '    save_model=True \\\n'
                '    use_deepspeed=True \\\n'
                '    use_int4=False \\\n'
                '    use_wandb=False \\\n'
                '    seed=2024 \\\n'
                "    'hydra.run.dir=temp/hydra/${now:%Y.%m.%d}/${now:%H.%M.%S}'")


def build_document():
    body = []
    body.append(_para('PandemicLLM-claude 快速开始指南', bold=True, size=32, space_after=120))
    body.append(_para('目标：拿到本项目的另一个人，按本文一步一步从零跑通训练并拿到画图数据。'))
    body.append(_para('前置条件：Linux + NVIDIA GPU（建议 48G 显存，32G 需调参）+ CUDA 12.1 driver + conda。'))

    body.append(_para('第 0 步　解压项目', bold=True, size=24))
    body.append(_para('unzip PandemicLLM-claude-clean.zip && cd PandemicLLM-claude-clean', mono=True))

    body.append(_para('第 1 步　装环境（约 30 分钟）', bold=True, size=24))
    body.append(_para('1) 建 conda 环境并激活：'))
    body.append(_para('conda create -n PLLM-C-tf43 python=3.10 -y && conda activate PLLM-C-tf43', mono=True))
    body.append(_para('2) 先装 GPU 版 torch（顺序不能反，PyPI 默认是 CPU 版）：'))
    body.append(_para('pip install torch==2.1.0 torchvision==0.16.0 torchaudio==2.1.0 --index-url https://download.pytorch.org/whl/cu121', mono=True))
    body.append(_para('3) 装其余依赖：'))
    body.append(_para('pip install -r requirements_PLLM-C-tf43-clean.txt', mono=True))
    body.append(_para('4) 验证 GPU 版 torch（输出 True 才能继续）：'))
    body.append(_para('python -c "import torch, transformers; print(torch.cuda.is_available(), transformers.__version__)"', mono=True))

    body.append(_para('第 2 步　改 2 处配置', bold=True, size=24))
    body.append(_table([
        ['文件', '位置', '改成什么'],
        ['configs/main.yaml', 'path.hf_local: /root/autodl-fs/models/', '本机模型权重存放目录（绝对路径，末尾带 /）。不存在就 mkdir -p 创建'],
        ['configs/user/env.yaml', 'HF_ACCESS_TOKEN', '你自己的 HF token（huggingface.co/settings/tokens 创建）。公开模型可留空，gated 模型（gemma2/llama 系）必须填且先在 HF 网页接受许可'],
    ]))
    body.append(_para('不用 wandb 的话其余配置一律不动。'))

    body.append(_para('第 3 步　2 步冒烟验证（第一次必做，约 10 分钟）', bold=True, size=24))
    body.append(_para('把训练模板里的 <模型键> 换成要用的模型、total_steps=2、eval_freq=1、save_model=False 后运行（前台直接跑，方便看输出）。通过标志：'))
    body.append(_para('· 日志出现 train/step 与 train/loss', space_after=20))
    body.append(_para('· 结尾出现 Saved results to output/local/CovidLLM/<目录>/...csv 与 Finished train_covid_llm', space_after=20))

    body.append(_para('第 4 步　正式训练', bold=True, size=24))
    body.append(_para('训练模板（在 src/scripts 目录下执行）：'))
    body.append(_para(CMD_TEMPLATE, mono=True))
    body.append(_para('后台运行（推荐）：'))
    body.append(_para('nohup python run_covid_llm_sft.py ...（同上参数） > ../train_<模型>_<目标>_<步数>.log 2>&1 &', mono=True))
    body.append(_para('监控：tail -f ../train_<你的日志名>.log', mono=True))
    body.append(_para('完成标志：日志出现 Saved results 与 Finished train_covid_llm。'))
    body.append(_para('参数怎么换：'))
    body.append(_table([
        ['想换什么', '改哪行', '取值'],
        ['模型', 'llm_base_model=', 'qwen2-7b / qwen2-7b-instruct / mistral-7b / openllama-7b / yi-6b / gemma2-9b-it（本机权重在 hf_local 目录，未下载的会自动下载）'],
        ['预测目标', 'target=', 't1（1 周趋势）/ t3（3 周趋势）'],
        ['步数', 'total_steps=', '301（快速摸底约 50 分钟）/ 1001（正式约 2.5 小时）'],
        ['种子', 'seed=', '2024 / 2023 / 2025（多种子实验）'],
        ['开 LoRA', '加一行 lora.r=16 + 改 lr=1e-4', '冻结模式变微调模式'],
        ['显存不够', 'eq_batch_size=', '4 → 2'],
        ['云端看曲线', 'use_wandb=', 'False → True（需先配 WANDB_API_KEY）'],
    ]))

    body.append(_para('第 5 步　生成画图数据（约 1 分钟）', bold=True, size=24))
    body.append(_para('python analyze_results.py output/local/CovidLLM/<最新run目录>', mono=True))
    body.append(_para('run 目录内生成 analysis/ 文件夹（10 个 CSV/JSON），加上 <别名>.csv 与 metrics_history.jsonl，即可用 Excel/Python 画图。各文件含义见《输出画图数据文件说明.docx》。'))

    body.append(_para('常见问题', bold=True, size=24))
    body.append(_table([
        ['症状', '处理'],
        ['CUDA out of memory', '确认 use_deepspeed=True；仍 OOM 改 eq_batch_size=2'],
        ['Ninja is required', 'conda install ninja 后重新激活环境再跑'],
        ['deepspeed 编译失败', 'export CUDA_HOME=/usr/local/cuda-12.1（按实际路径）后重装 deepspeed'],
        ['模型下载 401/403', '用自己 token；gated 模型先在 HF 网页接受许可；国内保留 env.yaml 的 HF_ENDPOINT 镜像行'],
        ['评估从不出现', 'total_steps 必须大于 eval_freq'],
        ['val 指标不涨/全预测一个类', '属已知配方问题（见 docs/data_card.md 与项目主页说明），可尝试 lora.r=16 + lr=1e-4'],
    ]))

    body.append(_para('配套文档：《项目部署启动说明.docx》（配置修改详解）《输出画图数据文件说明.docx》（结果文件对照）INSTALL_PLLM-C.md（环境安装补充）docs/data_card.md（数据说明）'))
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
