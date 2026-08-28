"""
make_deploy_guide.py — 生成《项目部署启动说明.docx》（纯标准库，无需 python-docx）。

用法:
    cd PandemicLLM-claude/src/scripts
    /root/miniconda3/envs/PLLM-C/bin/python make_deploy_guide.py

维护方式:
    部署清单变化时更新下方 SECTIONS 列表，重跑本脚本重新生成。
"""
import os
import zipfile
import html

root_path = os.path.abspath(os.path.dirname(__file__)).split('src')[0]
OUT_DOCX = f'{root_path}项目部署启动说明.docx'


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


def build_document():
    body = []
    body.append(_para('项目部署启动说明（解压后到能跑训练）', bold=True, size=32, space_after=120))
    body.append(_para('适用：PandemicLLM-claude-clean.zip 解压到新机器后的完整启动流程。'))
    body.append(_para('安装环境步骤见包内 INSTALL_PLLM-C.md；本文只列「必须修改/检查」的配置项。'))

    body.append(_para('一、必须修改的文件（3 个）', bold=True, size=24))
    body.append(_table([
        ['文件', '要改的地方', '怎么改'],
        ['configs/main.yaml',
         'path.hf_local: /root/autodl-fs/models/',
         '改成新机器上模型权重目录（绝对路径，末尾带 /）。此目录用于存放各模型的下载权重'],
        ['configs/user/env.yaml',
         'HF_ACCESS_TOKEN',
         '换成你自己的 HF token（https://huggingface.co/settings/tokens）。下载 gated 模型（gemma2/llama 等）必需，公开模型可留空'],
        ['configs/user/env.yaml',
         'WANDB_API_KEY / wandb_entity',
         '用 wandb 监控才需要：换成你的 key 和账号名；不用 wandb 则忽略'],
    ]))

    body.append(_para('二、按环境选改的文件', bold=True, size=24))
    body.append(_table([
        ['文件', '条件', '怎么改'],
        ['configs/user/env.yaml → HF_ENDPOINT',
         '国内机器',
         '保留 https://hf-mirror.com（镜像加速）；海外机器可删除该行'],
        ['src/scripts/run_all_6_tf43.sh',
         'conda 不在 /root/miniconda3',
         '改两处：PY=/root/miniconda3/envs/PLLM-C-tf43/bin/python 与 export PATH=/root/miniconda3/envs/PLLM/bin:$PATH，按新机器 conda 实际路径改'],
        ['训练命令里的 eq_batch_size',
         '显存 <48G',
         '4 改成 2（仍 OOM 则再配合 use_int4=True）'],
        ['CUDA_HOME',
         'deepspeed 编译报错时',
         'export CUDA_HOME=/usr/local/cuda-12.1（按实际安装路径）'],
    ]))

    body.append(_para('三、不需要改的（包内已就绪）', bold=True, size=24))
    body.append(_para('· data/covid19_processed.pkl —— 训练数据已打包，data_file=covid19_processed.pkl 直接可用', space_after=20))
    body.append(_para('· covid19_合并.xlsx + data/preprocess_covid19.py —— 原始数据与预处理脚本齐全，无需重跑（重跑也只会生成同样的 pkl）', space_after=20))
    body.append(_para('· configs/ 其余文件（模型注册表 llm_meta_data.yaml、训练参数 covid_llm.yaml、prompt 等）—— 与实验代码配套，勿动', space_after=20))
    body.append(_para('· 模型权重不在 zip 内（体积 13-28G/个）：训练时按 llm_base_model 键自动从 HF 下载到 hf_local 目录（走镜像）；也可预先手动下载', space_after=20))

    body.append(_para('四、启动顺序（5 步）', bold=True, size=24))
    body.append(_para('1. 按 INSTALL_PLLM-C.md 建环境（conda create → torch cu121 → requirements clean）', mono=False, space_after=20))
    body.append(_para('2. 修改上文「一、必须修改」的 2-3 处配置', space_after=20))
    body.append(_para('3. conda activate PLLM-C-tf43 && cd 项目目录/src/scripts', mono=True, space_after=20))
    body.append(_para('4. 复制训练指令模板（见《快速开始指南.docx》第 4 步），改 llm_base_model / target / total_steps 后运行', space_after=20))
    body.append(_para('5. 第一次跑建议用 total_steps=2 冒烟验证（加载→训练→评估→CSV 全通过），再上正式训练', space_after=20))

    body.append(_para('五、启动验证清单', bold=True, size=24))
    body.append(_table([
        ['检查项', '通过标志'],
        ['torch 是 GPU 版', 'python -c "import torch; print(torch.cuda.is_available())" 输出 True'],
        ['transformers 版本', 'python -c "import transformers; print(transformers.__version__)" 输出 4.46.3（跑 gemma2 必须；其他模型 4.40 也可）'],
        ['权重目录存在', 'ls 新机器上 hf_local 目录；首次训练自动下载'],
        ['2 步冒烟', '日志出现 train/step、Finished train_covid_llm、Saved results ... .csv'],
        ['ninja 可用', 'which ninja 有输出（否则 DeepSpeed CPUAdam 报错）'],
    ]))

    body.append(_para('配套文档：《快速开始指南.docx》（从零到跑通完整流程）《模型测试状态记录.docx》（模型可用性）《输出画图数据文件说明.docx》（结果文件）INSTALL_PLLM-C.md（环境安装）'))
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
