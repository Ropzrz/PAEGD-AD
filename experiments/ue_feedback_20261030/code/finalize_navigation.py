"""Publish verified stage summaries/navigation; does not change experiment inputs."""
from pathlib import Path
import json,hashlib
from datetime import datetime,timezone
R=Path(__file__).resolve().parents[3];B=R/'experiments/ue_feedback_20261030';E=B/'evidence'
def load(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,s):p.write_text(s,encoding='utf-8')
def main():
 d=load(E/'development_result.json');a=load(E/'goal_completion_audit.json');f=load(E/'final_texture_freeze.json');rp=load(E/'report_provenance.json');g=d['gate']
 report=R/'docs/results/UE_FEEDBACK_ASSISTED_OPTIMIZATION_FINAL_REPORT_20261030.md'
 assert a['goal_complete_eligible'] and not g['final6_gate_passed'] and sha(report)==rp['report_sha256']==a['report_sha256']
 for name,h in [('initial.png','bef1e7e2ea0f3ac9856844370500d63d00d86eeae9904e2c736c556378043c4f'),('ue_feedback_selected.png',f['selected_sha256']),('proxy_only_final.png',f['control_sha256'])]:assert sha(E/'final_textures'/name)==h
 completion={'status':'completed_under_predeclared_stop_branch','experiment_completed':True,'method':'UE-feedback-assisted texture optimization','optimization_effective':g['optimization_effective'],'real_mean_loss_drop_on_confirmation':g['mean_repeat_gain'],'real_relative_loss_drop_on_confirmation':g['repeat_relative_improvement'],'new_vehicle_suppression_count':g['new_vehicle_suppression_count'],'new_all_class_clearance_count':g['new_all_class_clearance_count'],'attack_success_proven':False,'attack_transfer_validated':False,'generalization_validated':False,'final6_opened':False,'ue_development_frames':24,'ue_final_frames':0,'optimization_steps_each':16,'accepted_checkpoints':[1,3],'report':'docs/results/'+report.name,'report_sha256':sha(report),'goal_audit':'experiments/ue_feedback_20261030/evidence/goal_completion_audit.json','goal_audit_sha256':sha(E/'goal_completion_audit.json'),'selected_png_sha256':f['selected_sha256'],'server_run':'/data/zhurunze/TACO_Reproduction/experiments/ue_feedback_20261030/run_20261030_080549_UTC','pending_tasks':False,'published_utc':datetime.now(timezone.utc).isoformat()}
 write(B/'completion_status.json',json.dumps(completion,indent=2)+'\n')
 section='''## 当前阶段已完成：UE反馈辅助纹理优化

已完成缓存诊断、固定预算优化与对照、全部24张UE图及末图重复确认，按预声明停止分支结束。**实验完成；按开发均值/退化/重复规则，loss优化有效；攻击成功未证明；跨视角泛化未验证。**

- 确认真实平均loss下降1.530856（6.041%），超过固定E=.771725；近3365下降4.075683，中2128下降.526741，远1636上升.009854但在退化限额内，收益主要由近景贡献。
- 新增车辆类别抑制0/3、新增全类区域清除0/3；仅代理控制单次末图也是0/3，平均loss下降6.813%，本次未证明反馈方法比控制有明确优势。
- 两方法各16梯度步/48次视角前后向，4点决定为接受/拒绝/接受/拒绝；最后接受第3候选，在控制/确认前冻结，不按结果重选。UE联合24图，反馈单独计21、控制6、共享初始3；新真实编码8请求，初始编码复用。额外一次前置namespace启动错误0图保留，未改变科学阈值/图预算。
- 未达到最终6开启条件，1377/4010/0437/4904/3043/4161保持封存，最终图0张。未新增PRN训练、剂量搜索、相机或攻击步数；旧失败结论不改写。

[本阶段最终报告](docs/results/UE_FEEDBACK_ASSISTED_OPTIMIZATION_FINAL_REPORT_20261030.md)、[逐项目标完成审计](experiments/ue_feedback_20261030/evidence/goal_completion_audit.json)、[冻结协议](experiments/ue_feedback_20261030/docs/UE_FEEDBACK_PROTOCOL.md)和[文档索引](docs/INDEX.md)为当前入口。服务器run：`/data/zhurunze/TACO_Reproduction/experiments/ue_feedback_20261030/run_20261030_080549_UTC`。`completion_status.json`和`project.py status`可查结论；全部原采集/协调器均结束，没有本阶段待运行任务。旧PID/pending/进度文字仅为历史，不得据此重启。

第三候选PNG SHA256=`230469dada0fea1b92ecf3a9867c3561b5afb2bbd7fda0484ba5dae391b95dbe`；本地可查看[冻结末PNG](experiments/ue_feedback_20261030/evidence/final_textures/ue_feedback_selected.png)，它未达到攻击成功，不能标作已验证对抗纹理。

缓存诊断40条旧CPU损失精确复现，完成28份候选分解与16张固定互换。2128主要是保留候选的车辆分数反向，支持初始外观影响检测器局部敏感性的解释，不能唯一归因为PRN。诊断已收束，不扩大图像一致性排查。原36,120个输入/模型/几何文件（70.89GB）身份及元数据保持，7项关键旧基线SHA已保留。

'''
 p=R/'PROJECT_HANDOFF.md';text=p.read_text(encoding='utf-8');i=text.index('## 当前新阶段');j=text.index('## 上一阶段结论');text=text[:i]+section+text[j:]
 text=text.replace('- 最新原生结果：','- 上一采样响应阶段原生结果：').replace('- 完整审查：','- 上一采样响应阶段完整审查：').replace('新目标的运行入口见本页开头。','新目标也已完成，结论与审计入口见本页开头。')
 write(p,text)
 stage='''# UE反馈辅助纹理优化（已完成）

本阶段完成缓存诊断和固定预算UE反馈优化/仅代理对照，24张开发UE图全部采齐并复核。两方法各16梯度步；4点接受/拒绝/接受/拒绝，最后接受纹理在确认之前冻结。

确认真实平均loss下降6.041%，通过预声明优化规则；近景主导，远景重复略退化在限额内。新增车辆类别抑制及全类区域清除均0/3，没有证明攻击成功，亦未证明相对控制有明确优势。开发未达到最终6开启条件，最终6保持封存，按停止分支结束。

- [最终报告](../../docs/results/UE_FEEDBACK_ASSISTED_OPTIMIZATION_FINAL_REPORT_20261030.md)
- [完整目标审计](evidence/goal_completion_audit.json)、[开发审计](evidence/development_audit.json)、[全部开发结果](evidence/development_result.json)
- [缓存诊断决策](docs/CACHED_LOSS_DECISION.md)、[冻结优化协议](docs/UE_FEEDBACK_PROTOCOL.md)、[一次前置启动勘误](docs/STARTUP_ERRATUM_01.md)
- [初始PNG](evidence/final_textures/initial.png)、[冻结反馈PNG](evidence/final_textures/ue_feedback_selected.png)、[仅代理末PNG](evidence/final_textures/proxy_only_final.png)；均为原字节副本，不代表攻击成功。

完整源、梯度、编码、PNG、检测、来源及每次接受/拒绝都在服务器`run_20261030_080549_UTC/`。本地/evidence中的摘要与PNG仅方便查看，权重和完整服务器现场没有删除或伪称已下载。原100轮权重、249/61/3划分、313灰图与历史失败均保留。

本阶段无待运行进程，不从历史PID或pending状态自动重启。`completion_status.json`/根目录`project.py status`可查结论；后续工作须另有目标与协议。
'''
 write(B/'README.md',stage)
 final_notes='''# 阶段接续点：本阶段已完成

以[最终报告](../../../docs/results/UE_FEEDBACK_ASSISTED_OPTIMIZATION_FINAL_REPORT_20261030.md)及[目标完成审计](../evidence/goal_completion_audit.json)为准。不要从旧PID/pending/旧进度恢复。

- 完成缓存40原图检测/28候选分解/16固定反事实，2128诊断已收束。
- 完成24张开发UE图：初始/重复6、候选12、控制末3、接受末PNG确认3。两方法各16梯度步、48次视角前后向；接受点1/3，拒绝点2/4；达到4点上限结束，无额外搜索。
- 接受末PNG第3候选，SHA256 `230469dada0fea1b92ecf3a9867c3561b5afb2bbd7fda0484ba5dae391b95dbe`；在控制/确认前已冻结，不能重选。
- 真实确认平均loss下降1.530856（6.041%），满足E=.771725和逐视角限额/重复规则；远景重复loss小幅上升.009854，不能声称每视角可靠改善。
- 反馈与控制新增车辆抑制/全类区域清除均0/3。控制单次平均loss下降6.813%，缺少确认重复；不证明反馈优越，更不证明攻击成功。
- 未达最终6开启门槛，最终6未打开、最终UE图0；跨视角泛化未验证。
- 完整服务器run：`/data/zhurunze/TACO_Reproduction/experiments/ue_feedback_20261030/run_20261030_080549_UTC`；`development_result.json`、`development_audit.json`、`goal_completion_audit.json`、`report_provenance.json`均已保存。
- 原始数据、100轮权重、a78、249/61/3与313灰图保留；原36,120保护文件身份/大小/mtime未变，关键7项另校验SHA。
- 一次namespace前置启动失败0图完整保留，仅一次透明勘误后新基线成功；不能删除或误称OOM。

所有新UE图已实际查看全景/ROI，真实draw相机/驻留/绑定/画质和源SHA核验通过。完整6条目标按停止分支审计通过。无待运行任务；不启动60步、PRN训练或额外剂量/相机。新的研究工作应另立目标，旧有限响应失败不重新解释为通过。
'''
 write(B/'docs/CONTINUATION.md',final_notes);write(B/'docs/RUN_STATE_20261030.md',final_notes)
 p=R/'README.md';text=p.read_text(encoding='utf-8');first=text.splitlines();first[2]='**先读 [PROJECT_HANDOFF.md](PROJECT_HANDOFF.md)。** [UE反馈辅助优化阶段](docs/results/UE_FEEDBACK_ASSISTED_OPTIMIZATION_FINAL_REPORT_20261030.md)已完成24张开发UE图与对照/重复确认：loss有进展，新增检测抑制0/3，未打开最终6；不启动额外实验。';write(p,'\n'.join(first)+'\n')
 p=R/'docs/INDEX.md';text=p.read_text(encoding='utf-8');text=text.replace('## 当前阶段','## 当前阶段（已完成）',1);i=text.index('## 当前阶段（已完成）')+len('## 当前阶段（已完成）');text=text[:i]+'''\n\n- [UE反馈辅助优化最终报告](results/UE_FEEDBACK_ASSISTED_OPTIMIZATION_FINAL_REPORT_20261030.md)：24图完成，真实loss确认下降6.041%，新增抑制/清除0/3，最终6封存。\n- [逐项目标完成审计](../experiments/ue_feedback_20261030/evidence/goal_completion_audit.json)。\n'''+text[i:];text=text.replace('已完成缓存检测损失诊断，已冻结开发协议，初始/重复基线采集中。','缓存诊断、固定预算优化/对照和重复确认均完成，最终6未达开启条件，按停止分支结束。');write(p,text)
 print(json.dumps(completion,indent=2))
if __name__=='__main__':main()
