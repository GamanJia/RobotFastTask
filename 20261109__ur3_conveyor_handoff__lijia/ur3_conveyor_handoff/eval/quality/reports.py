"""Static report and locally downloaded review JSON; no server or source writes."""
from __future__ import annotations
import csv
import html
import json
import os
from pathlib import Path
from urllib.parse import quote

from quality.common import dump


def write_report(result,output):
    rows=result['episodes'];fields=result['policy']['manual_fields']
    template={'format':'ur3_manual_review_v1','episodes':[{'uid':r['uid'],'source_fingerprint':r.get('source_fingerprint'),
        'reviewer':(r.get('review_record') or {}).get('reviewer',''),
        'reviewed_at':(r.get('review_record') or {}).get('reviewed_at',''),
        'checks':{k:r.get('manual',{}).get(k) for k in fields},
        'notes':(r.get('review_record') or {}).get('notes','')}
        for r in rows if r.get('source_fingerprint')]}
    dump(output/'review_template.json',template)
    columns=['uid','split','episode_index','status','integrity_status','objective_quality_status','training_eligible',
        'final_body_coverage','on_belt_fraction','below_3cm_fraction','done_s','trimmed_tail_s','longest_both_arm_stall_s',
        'review_status','errors','quality_failures','warnings']
    with (output/'episodes.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=columns,extrasaction='ignore');writer.writeheader()
        for row in rows:
            writer.writerow({k:json.dumps(row[k],ensure_ascii=False) if isinstance(row.get(k),(list,dict)) else row.get(k) for k in columns})
    def link(path):return html.escape(quote(os.path.relpath(path,output),safe='/'))
    cards=[]
    for row in rows:
        uid=row['uid'];parts=[f'<details id="{html.escape(uid)}"><summary>{html.escape(uid)} · {html.escape(row["status"])} · body {row.get("final_body_coverage","?")}</summary>',
            '<pre>'+html.escape(json.dumps({k:row.get(k) for k in ['source','integrity_status','objective_quality_status','quality_failures','errors','warnings','trimmed_tail_s','attachment','joint_closure_proxy']},ensure_ascii=False,indent=2))+'</pre>']
        for camera,media in row.get('videos',{}).items():
            selected=media.get('preview_frame_range')
            caption=f'原片；所选范围为第 {selected[0]}–{selected[1]} 帧（从0起），缩略图对应所选首末帧' if selected else '本次训练/评测片段'
            parts.append(f'<h4>{html.escape(camera)}：{caption}</h4>')
            prefix=media.get('preview_prefix')
            if prefix:
                parts.append(f'<img width="320" src="{link(prefix+"_first.jpg")}" alt="首帧"><img width="320" src="{link(prefix+"_last.jpg")}" alt="末帧">')
            parts.append(f'<video controls preload="none" width="480" src="{link(media["path"])}"></video>')
            raw=row.get('raw_videos',{}).get(camera)
            if raw and raw['path']!=media['path']:parts.append(f'<p><a href="{link(raw["path"])}">对应专家原片（可比较被裁掉的末段）</a></p>')
        if row.get('source_fingerprint'):
            parts.append('<fieldset><legend>人工观察：未知项保持未复核</legend>')
            labels={'physical_grasp_left':'左手确实夹住衣物','physical_grasp_right':'右手确实夹住衣物',
                    'stable_handoff':'交接稳定','endpoint_flat':'本片段末帧衣物已展开','endpoint_settled':'本片段末尾衣物已落稳'}
            for key in fields:
                current=row.get('manual',{}).get(key)
                options=''.join(f'<option value="{v}"'+(' selected' if current is target else '')+f'>{name}</option>'
                    for v,target,name in [('unknown',None,'未复核'),('true',True,'确认是'),('false',False,'确认否')])
                parts.append(f'<label>{html.escape(labels.get(key,key))} <select data-uid="{html.escape(uid)}" data-check="{key}">{options}</select></label><br>')
            notes=html.escape((row.get('review_record') or {}).get('notes',''),quote=True)
            parts.append(f'<label>备注 <input data-note="{html.escape(uid)}" value="{notes}" size="70"></label></fieldset>')
        parts.append('</details>');cards.append(''.join(parts))
    overview={k:v for k,v in result.items() if k not in ['episodes','input_files','policy']}
    instructions='''验收结果写在本报告目录，源数据保持只读。先查看模型输入片段的末帧，再对照专家原片；不要只按原片最终覆盖率判断裁剪片段合格。
attachment、关节反算闭合和实际夹住分别记录。没有接触或人工证据时，实际夹持仍为未知。
low_fraction 仅表示点高于带面不足3cm；on_belt_fraction 的原始定义只检查带宽方向和最低高度，二者都不是独立的接触/落稳证明。
完整解码检查 PTS、帧数、尺寸和源关节/指令时钟；不能单凭计数证明录像像素内容没有被错配。
下载人工复核JSON只会保存到浏览器下载目录，不会修改服务器数据。复核后用 --reviews 指向该文件并使用新的 --output 重跑。'''
    data=json.dumps(template,ensure_ascii=False).replace('<','\\u003c')
    script='''<script>
const review=JSON.parse(document.getElementById('review-data').textContent);
function exportReview(){
 const reviewer=document.getElementById('reviewer').value.trim();
 if(!reviewer){alert('请填写复核人');return;}
 for(const row of review.episodes){
  const oldChecks=JSON.stringify(row.checks),oldNotes=row.notes;
  let touched=false;
  document.querySelectorAll('select[data-uid]').forEach(el=>{if(el.dataset.uid===row.uid){
   row.checks[el.dataset.check]=el.value==='unknown'?null:el.value==='true';
   touched=touched||el.value!=='unknown';}});
  const note=[...document.querySelectorAll('[data-note]')].find(el=>el.dataset.note===row.uid);
  row.notes=note?note.value:'';
  if(touched&&(oldChecks!==JSON.stringify(row.checks)||oldNotes!==row.notes||!row.reviewer)){
   row.reviewer=reviewer;row.reviewed_at=new Date().toISOString();}
 }
 const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(review,null,2)],{type:'application/json'}));
 a.download='manual_review.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000);
}
</script>'''
    page='<!doctype html><meta charset="utf-8"><title>数据与评测验收</title><style>body{max-width:1250px;margin:30px auto;padding:0 20px;font:16px/1.7 sans-serif}pre{white-space:pre-wrap}details{border:1px solid #ccc;padding:12px;margin:12px 0}summary{cursor:pointer}label{display:inline-block;margin:4px}video{max-width:100%}</style>'
    page+='<h1>数据与评测离线验收</h1><pre>'+html.escape(instructions)+'</pre><p><a href="episodes.csv">逐条CSV</a> · <a href="results.json">完整JSON</a> · <a href="review_template.json">复核模板</a></p>'
    page+='<pre>'+html.escape(json.dumps(overview,ensure_ascii=False,indent=2))+'</pre>'
    page+='<p><label>复核人 <input id="reviewer"></label><button onclick="exportReview()">下载复核JSON</button></p>'+''.join(cards)
    page+='<script type="application/json" id="review-data">'+data+'</script>'+script
    (output/'index.html').write_text(page)
