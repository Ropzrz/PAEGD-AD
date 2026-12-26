"""Add concrete post-evaluation interpretation; archive original report; no scientific rule change."""
from pathlib import Path
import sys
R=Path('/data/zhurunze/TACO_Reproduction');B=R/'experiments/view_allocation_20261030';sys.path.insert(0,str(R/'experiments/ue_feedback_20261030/code'))
from feedback_common import load,save,sha
completion=load(B/'completion_status.json');run=Path(completion['run_dir']);report=Path(completion['report']);assert sha(report)==completion['report_sha256'];decision=load(run/'decision.json');assert not decision['balance_supported'];archive=run/'report_initial_draft.md';assert not archive.exists();archive.write_bytes(report.read_bytes());before=sha(report)
addition='''
本轮具体结论：梯度份额已由近景主导改为三视角各约1/3，但中景的保守收益相对起点/等权D仅0.023615/0.004714，远景仅0.010948/0.009122，V/S均未达到事前实质门槛0.03。中远不是完全没有响应，但小幅下降不足以支持“收益已扩展到中远”。近景J/N主置信度重复极差分别0.045681/0.024348，超过e=.01；最坏重复对照下N相对J退化0.026528也超限。近景平均值虽有改善，不能覆盖这些失败。

因此，在本次4步、原纹理边界和唯一有界归一化规则下，更新分配修正不足以获得预声明的跨距离可靠收益。诊断证明存在分配不均，但不能把真实中远不足唯一归因于权重；本轮未执行单视角UE分支，也不能据此断言中远自身真实方向无效。按负结果分支结束，不搜索其他权重/机制、不扩大攻击强度。正式车辆和区域检测仍存在，新增抑制/清除均0/3。
'''
text=report.read_text(encoding='utf-8');token='## D组合诊断与唯一机制';assert token in text;text=text.replace(token,addition+'\n'+token,1);report.write_text(text,encoding='utf-8');after=sha(report)
goal=load(B/'evidence/goal_completion_audit.json');assert goal['report_sha256']==before;goal['report_sha256']=after;goal['report_refinement_provenance']=str(run/'report_revision.json');save(B/'evidence/goal_completion_audit.json',goal);completion['report_sha256']=after;completion['goal_audit_sha256']=sha(B/'evidence/goal_completion_audit.json');save(B/'completion_status.json',completion)
save(run/'report_revision.json',{'status':'concrete_interpretation_added_without_changing_protocol_data_or_decision','source_sha256':sha(__file__),'previous_report':str(archive),'previous_report_sha256':before,'report':str(report),'report_sha256':after,'decision_sha256':sha(run/'decision.json'),'allocation_audit_sha256':sha(run/'allocation_audit.json')});print(after)
