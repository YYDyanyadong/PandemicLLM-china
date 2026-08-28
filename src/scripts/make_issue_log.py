"""
make_issue_log.py — 生成《训练问题记录.docx》（纯标准库，无需 python-docx）。

用法:
    cd PandemicLLM-claude/src/scripts
    /root/miniconda3/envs/PLLM-C/bin/python make_issue_log.py

维护方式:
    每次实验分析之后，在下方 ISSUES 列表中追加新条目（dict），重跑本脚本即可
    重新生成整个 Word 文档；同目录 docs/training_issue_log.md 为可读版镜像。
"""
import os
import sys
import zipfile
import html

root_path = os.path.abspath(os.path.dirname(__file__)).split('src')[0]
OUT_DOCX = f'{root_path}训练问题记录.docx'

# ============================================================================
# 问题条目：每次分析后在这里追加。字段：
#   no/date/category/severity/status/title/symptom/cause/fix/related
#   status 取值: 已修复 | 已解决 | 待处理 | 未解决(核心)
# ============================================================================
ISSUES = [
    dict(no=1, date='2026-08-13', category='数据', severity='高', status='已修复',
         title='by_time 划分实为按省份切分（伪时间切分）',
         symptom='train/val/test 时间范围完全相同（2020-01-26~2022-11-13），train≈前24省、test≈后5省',
         cause='preprocess_covid19.py 先按[省份, 周起始日期]排序，再按行序取前70%',
         fix='改为按输入周日期切分（截止 2022-01-23 / 2022-06-19），train/val/test = 3570/714/714，34 省全在',
         related='data/preprocess_covid19.py；docs/data_card.md'),
    dict(no=2, date='2026-08-13', category='协议', severity='高', status='已修复',
         title='训练期间反复评估 test（信息泄漏）',
         symptom='每个 eval 周期同时评估 val、test_with_variant、test_without_variant',
         cause='run_covid_llm_sft.py 训练循环直接评估三个集合',
         fix='训练期只评 val 选模；best-on-val checkpoint 保存/恢复；test 结束后只测一次',
         related='src/scripts/run_covid_llm_sft.py；src/covid_llm/agent.py'),
    dict(no=3, date='2026-08-13', category='工程', severity='高', status='已解决',
         title='CUDA OOM（48GB 显存不足）',
         symptom='第一步 optimizer.step 报 OutOfMemoryError（47.2/47.4 GiB）',
         cause='不开 DeepSpeed 时：qwen2-7b 15.2 万词表 embedding 可训练参数 ~2GB，Adam 状态 ~8.7GB + 反向激活值超限',
         fix='必须 use_deepspeed=True（ZeRO-2 + 优化器 CPU offload + 激活分区）',
         related='训练命令模板；docs/train_tutorial.md'),
    dict(no=4, date='2026-08-13', category='工程', severity='低', status='已解决',
         title='ninja 报错（DeepSpeed 编译算子失败）',
         symptom='RuntimeError: Ninja is required to load C++ extensions',
         cause='直接调用 env 的 python 二进制时 PATH 中没有环境 bin 目录',
         fix='先 conda activate PLLM-C（init_env_variables 也会自动修复 PATH）',
         related='docs/train_tutorial.md 常见问题'),
    dict(no=5, date='2026-08-13', category='代码', severity='中', status='已修复',
         title='评估 off-by-one：total_steps == eval_freq 时评估永不触发',
         symptom='31 步冒烟测试全程 0 次 val 评估',
         cause='训练循环只在 current_step % eval_freq == 0 时评估，但循环到 total_steps-1 就 break',
         fix='保持 total_steps > eval_freq（冒烟用 31/30；正式 1001/50）',
         related='src/scripts/run_covid_llm_sft.py'),
    dict(no=6, date='2026-08-14', category='代码', severity='高', status='已修复',
         title='LoRA adapter 被 frozen_llm 一起冻结（静默失效）',
         symptom='开启 LoRA 时 adapter 参数 requires_grad=False，不参与训练',
         cause='model.py 先挂 LoRA 再全量冻结，未保留 adapter',
         fix='冻结逻辑保留含 "lora" 的参数可训练，并打印可训练参数计数（实测 10.1M）',
         related='src/covid_llm/model.py'),
    dict(no=7, date='2026-08-14', category='文案', severity='中', status='已修复',
         title='prompt 文案与实际目标不符（hospitalization vs 新增确诊）',
         symptom='模型收到的指令为 "forecasts trend of hospitalization"，而中国数据目标是新增确诊趋势',
         cause='prompts.yaml 的 t1/t3 描述沿用美国版文案（c1/c3 中国版定义后从未被引用）',
         fix='t1/t3 改为 "trend of new confirmed cases ..."（原版文案保留在注释中）',
         related='configs/prompt/prompts.yaml'),
    dict(no=8, date='2026-08-14', category='指标', severity='中', status='已修复',
         title='评估指标不足，Acc 会掩盖类别坍缩',
         symptom='只有 acc/mse/wmse/bs，模型全预测多数类仍显示 41-80% acc',
         cause='原框架 metrics.py 缺现代指标',
         fix='新增 Macro-F1 / Balanced Accuracy / 每类召回 / RPS / ECE / 序数 MAE / 严重跨级错误率；analyze_results.py 同步产出',
         related='src/covid_llm/metrics.py；src/scripts/analyze_results.py'),
    dict(no=9, date='2026-08-14', category='数据', severity='中', status='已确认（实验调整）',
         title='变异株字段近乎常量，变异株消融无意义',
         symptom='2019-nCoV 列 98% 为 SARS-COV-2（仅 3 个唯一值）；疫苗种类 53% 同一组合+31% 无',
         cause='数据本身全国统一字段，无省级差异',
         fix='E5 消融清单去掉变异株，保留时序/政策/地区静态；疫苗信号较粗需注明',
         related='covid19_合并.xlsx；实验清单 E5'),
    dict(no=10, date='2026-08-14', category='兼容性', severity='高', status='待处理',
         title='transformers 4.40.0 与部分目标模型不兼容',
         symptom='Qwen2.5 / Llama-3.1 / Gemma2 / InternLM2.5 需 transformers ≥4.42/4.43',
         cause='PLLM-C 锁定 4.40.0（Qwen2 最低要求），升级有连带风险',
         fix='待决策：升级 transformers 并回归验证，或先用 4.40 兼容模型（Llama-3-8B 等）',
         related='configs/llm/llm_meta_data.yaml（已标注各组兼容性）'),
    dict(no=11, date='2026-08-14', category='实验设计', severity='高', status='待决策',
         title='base 与 instruct 模型混用且框架无 chat template',
         symptom='实验清单中 LLaMA2-7B 为 base、其余为 Instruct，比较不公平',
         cause='项目 conv_template=no_conv，无聊天模板处理',
         fix='待决策：全 base 或全 instruct（后者需补 chat template 支持）',
         related='configs/model/covid_llm.yaml；实验清单 2.1'),
    dict(no=12, date='2026-08-14', category='网络', severity='中', status='已解决',
         title='HuggingFace 直连被墙，模型下载卡死',
         symptom='snapshot_download 无限挂起，curl huggingface.co 无响应',
         cause='国内网络无法直连 HF',
         fix='env.yaml 配置 HF_ENDPOINT=https://hf-mirror.com，按需下载自动走镜像',
         related='configs/user/env.yaml'),
    dict(no=13, date='2026-08-14', category='网络', severity='低', status='已解决',
         title='Mistral 下载中途断连（分片 3 IncompleteRead）',
         symptom='ChunkedEncodingError: Connection broken，15G 下载中断于分片 3',
         cause='镜像网络抖动',
         fix='重跑 snapshot_download 利用 .incomplete 断点续传完成',
         related='/root/autodl-fs/models/mistral-7b'),
    dict(no=14, date='2026-08-14', category='运行', severity='中', status='已解决',
         title='训练 939/1001 步被会话断开中断',
         symptom='后台任务随会话退出被终止，无报错，缺最终 test 评估与 CSV',
         cause='后台 shell 随 Claude 会话 teardown 被停止',
         fix='重跑完整 1001 步完成；用户手动运行时用 nohup/tee 不受影响',
         related='train_E1_qwen2-7b_t1_1001.log'),
    dict(no=15, date='2026-08-15', category='模型行为', severity='严重', status='未解决(核心)',
         title='模型坍缩到多数类：完整训练后仍未学到时间外推',
         symptom='1001 步完整训练：val_acc 56.4%（=val 多数类占比）从 step50 起全程持平；test_acc 47.1%、balanced_acc 20.0%（=随机）、macro_f1 0.128；预测分布 100% SUBSTANTIAL DECREASING；train loss→0.02 严重过拟合',
         cause='待分析：冻结主体+只训 embedding/GRU 适应能力不足；±10/20 标签 62% 多数类诱导 CE 损失摆烂；训练期(2020-2022.1)与测试期(2022H2)分布漂移大',
         fix='候选方案：①LoRA(r=16,lr=1e-4) 对照；②类别加权/重采样；③标签阈值或预测目标再定义（绝对变化量）；④提示词/训练协议再设计',
         related='output/local/CovidLLM/Aug15-0:24-62415f82-t1-base_splits-1e-05'),
    dict(no=16, date='2026-08-15', category='训练效率', severity='中', status='已确认',
         title='val 指标第 50 步即收敛，长步数无效',
         symptom='301 步与 1001 步结果等价（val 无提升，train 持续过拟合）',
         cause='当前配方下模型很快学到"预测多数类"这一最优策略',
         fix='后续摸底/消融实验用 total_steps=301（约 50 分钟/次）省算力',
         related='metrics_history.jsonl 对比'),
    dict(no=17, date='2026-08-19', category='环境兼容', severity='中', status='已解决',
         title='Gemma2 兼容性三连：架构不识别 → decode 单 int → 4.43 cache bug',
         symptom='①transformers 4.40.0 加载 gemma2 报 KeyError: gemma2（架构不存在）；'
                '②升 4.43.4 后 model.py:339 tokenizer.decode(单个int) 报 TypeError（Gemma fast tokenizer 严格）；'
                '③再报 _update_causal_mask 张量维度不匹配（4.43 的 Gemma2+use_cache 已知 bug）',
         cause='Gemma2 架构需 transformers≥4.42；fast tokenizer 与 llama/qwen 容忍度不同；4.43 的 Gemma2 cache 实现有缺陷',
         fix='三步解决：①新建 PLLM-C-tf43 环境（克隆 PLLM-C）装 transformers 4.46.3；'
             '②model.py:339 改 decode([id])（对全部模型无害）；③4.46.3 自带 cache 修复。'
             'PLLM-C 原环境 4.40.0 全程未动，qwen2/mistral/openllama/yi 不受影响',
         related='smoke_gemma2-9b-it_tf43.log；PLLM-C-tf43 环境'),
]

# ============================================================================
# 以下为 docx 生成逻辑，通常无需修改
# ============================================================================

def esc(s):
    return html.escape(str(s), quote=False)


def _para(text, bold=False, color=None, size=None, space_after=60):
    rpr = ''
    if bold:
        rpr += '<w:b/>'
    if size:
        rpr += f'<w:sz w:val="{size}"/><w:szCs w:val="{size}"/>'
    runs = f'<w:r><w:rPr>{rpr}</w:rPr><w:t xml:space="preserve">{esc(text)}</w:t></w:r>'
    return (f'<w:p><w:pPr><w:spacing w:after="{space_after}"/></w:pPr>'
            + runs + '</w:p>')


def _table(rows):
    border = ('<w:tblBorders>'
              + ''.join(f'<w:{edge} w:val="single" w:sz="4" w:space="0" w:color="999999"/>'
                        for edge in ['top', 'left', 'bottom', 'right', 'insideH', 'insideV'])
              + '</w:tblBorders>')
    xml = [f'<w:tbl><w:tblPr><w:tblW w:w="0" w:type="auto"/>{border}</w:tblPr>']
    for r_i, row in enumerate(rows):
        xml.append('<w:tr>')
        for c_i, cell in enumerate(row):
            width = 1700 if c_i == 0 else 7700
            xml.append('<w:tc><w:tcPr><w:tcW w:w="%d" w:type="dxa"/></w:tcPr>' % width)
            xml.append(_para(cell, bold=(c_i == 0), space_after=20))
            xml.append('</w:tc>')
        xml.append('</w:tr>')
    xml.append('</w:tbl>')
    return ''.join(xml)


def build_document():
    body = []
    body.append(_para('PandemicLLM-claude 训练问题记录', bold=True, size=28, space_after=120))
    body.append(_para('项目：/root/autodl-tmp/PandemicLLM-claude（中国省级 COVID 数据 · 大模型趋势预测）'))
    body.append(_para('维护方式：每次实验分析后追加条目，由 src/scripts/make_issue_log.py 重新生成本文档。'
                      '状态含义：已修复=代码/配置已改；已解决=通过操作解决；待处理/待决策=方案已定未执行或需拍板；未解决(核心)=需要研究。'))
    body.append(_para(''))
    for it in ISSUES:
        body.append(_para(f"【{it['no']}】{it['title']}", bold=True, space_after=40))
        body.append(_table([
            ['日期', it['date']],
            ['分类 / 严重程度 / 状态', f"{it['category']} / {it['severity']} / {it['status']}"],
            ['问题现象', it['symptom']],
            ['原因分析', it['cause']],
            ['处理 / 方案', it['fix']],
            ['关联', it['related']],
        ]))
        body.append(_para(''))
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
    print(f'✅ 已生成: {OUT_DOCX}（共 {len(ISSUES)} 条问题记录）')


if __name__ == '__main__':
    main()
