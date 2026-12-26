"""Report all arms/views on original metric units; never relabel proxy loss as real success."""
import sys
from pathlib import Path
R=Path('/data/zhurunze/TACO_Reproduction');OLD=R/'experiments/ue_feedback_20261030';B=R/'experiments/survival_anchor_20261030';sys.path.insert(0,str(OLD/'code'))
from feedback_common import load,save,sha,CAMERAS,PRN
RUN=Path(sys.argv[1]);state=load(RUN/'status.json');audit=load(RUN/'factorial_audit.json');baseline=Path(state['baseline']);cal=load(baseline/'official_evaluation.json');groups=load(RUN/'four_group_evaluation.json')['groups'];proxy=load(RUN/'proxy_evaluation.json')['groups'];selection=load(RUN/'confirmation_selection.json');gate=load(RUN/'confirmation_gate.json');chosen=selection['chosen_group'];g=load(RUN/'generate/status.json')
def mean(v):return sum(v)/len(v)
def f(v):return f'{v:.6f}'
def table(headers,rows):return '\n'.join(['|'+'|'.join(headers)+'|','|'+'|'.join(['---']*len(headers))+'|',*['|'+'|'.join(map(str,r))+'|' for r in rows]])
def detection(x):return str(x['region']['count'])+': '+', '.join(d['class_name']+' '+f(d['confidence']) for d in x['region']['detections'])
def metricrows(name,rows):
 return [[(x.get('variant',name) if name=='初始/重复' else name),x['sample_id'],f(x['loss']),f(x['max_vehicle_candidate']),f(x['max_all_candidate']),f(x['matched']['vehicle']),detection(x)] for x in rows]
def main():
 assert audit['status']=='passed_complete_factorial_evidence_audit'
 text=['# 存活检测目标 × 真实UE图像锚定：固定预算四组最终报告','',
 '本阶段实验流程完成。真实检测抑制是否改善，以预声明的逐视角、收益和重复门槛为准。'+('选定修改通过门槛，仅具备另立扩大预算研究协议的资格。' if gate['confirmed_real_detection_improvement'] else 'D组合观察到实质强置信度下降，但2128原loss的同PNG重复差0.821146超过事前限额0.341314，未通过全部稳定性门槛；按有限收益／未通过验收分支结束，不扩大预算。')+'新增车辆抑制及全类区域清除均0/3，攻击成功未证明，最终泛化未检验。','',
 f'权威run：`{RUN}`。本阶段24张UE图（6起点／重复＋12候选＋6确认），4组各4步／12次视角梯度，总48次；实际新纹理编码{audit["codec_new_requests"]}次，初始编码复用。最终6读取／渲染0，PRN训练0，无权重、剂量或步数搜索。','',
 '## 缓存诊断与有限决策','',
 '先完成42图候选损失分配和三个末状态梯度，初始梯度复用缓存；没有新增UE图。原损失下降并非大量弱候选主导：三个初始视角约10个强重叠候选承载绝大多数分类损失。近景强分箱下降4.554362、弱分箱反而增加.523279，但最大真实全类置信度只降.017938；中景下降.003087，远景.000126。该现象支持检验最大存活项，但不支持“弱候选主导下降”的解释。','',
 '初始／旧末近景对联合梯度投影贡献99.11%／99.19%；两两cos接近0，主要是近景尺度主导、近乎正交，不是强反向冲突。中远自身方向有非零局部代理梯度，但不能由此推断真实UE可优化性。诊断已收束，没有加入均衡、梯度手术、平滑、低频、特征一致性或其他约束。完整连续指标和来源见[缓存诊断](../../experiments/survival_anchor_20261030/docs/CACHE_DIAG_RESULT.md)。','',
 '## 冻结方法与测量合同','',
 'A=完整代理＋原L0；B=完整代理＋L0+10×存活项；C=真实UE锚定增量＋原L0；D=锚定＋L0+10×存活项。四组从同一旧末接受C3纹理开始，全局幅度仍相对原bf纹理，不重新置零。a78 PRN、比例100、repeat UV、槽0/3及可编辑区域、驻留mip0/2/2、1920×1080原生产画质与正式检测规则冻结。','',
 'S0在任何本阶段新UE图前冻结为共同起点完整代理IoP>.6网格，三视角数量1475/267/87，覆盖全部80类；对−log(1−p)采用温度.01的logsumexp，再相对−log(1−.20)用温度.05的softplus，权重10。聚合导数归一化权重和为1，无按候选数线性累加；视角仍等权1/3。训练安全p=.20不替代正式conf=.25，新目标值不能与旧L0跨尺度比优劣。','',
 '锚定输入为clip(U0/255+M×[P(t)−detach(P(t0))],0,1)，U0固定本次共同起点第一张UE图，重复图仅估波动；U0、M和P0均detach。C/D三个视角在起点浮点逐元素及量化RGB8字节均精确还原U0；最终非编辑区域RGB8也逐字节不变。仅P(t)到纹理可微，clip保留原梯度规则。它是局部代理增量近似，不是真实UE精确梯度或纯代理迁移。','',
 '每组4步，每步RMS≤.25/255、分量≤1/255；块边界RMS≤1/255、最大4/255；全局RMS≤2/255、最大8/255。训练连续图像，末PNG统一round/clip与同一边界投影／确定性量化，不按检测重新选剂量。所有四PNG在第一张候选UE图前一次冻结；末PNG使用实际UE/Oodle DXT1编码重算代理预测。','',
 '正式CPU FP32／4线程同YOLOv8x，640方形letterbox；L0=原全类IoP>.6分类＋.01定位；正式NMS conf=.25、IoU=.45，车辆匹配IoU≥.5，区域检测IoP>.6。V/S在所有当前IoP>.6 raw候选中取车辆／全类别最大值，不限制为训练S0。匹配车辆列为正式NMS匹配置信度，0代表未匹配；区域列包括全部类别，误分类不算清除。','',
 '## 起点与重复波动','',
 table(['视角','初始平均L0','平均V','平均S','RL','RV','RS','eL','eV/eS'],[[c['sample_id'],f(c['B']),f(c['V']),f(c['S']),f(c['R']),f(c['RV']),f(c['RS']),f(c['eL']),f(c['eV'])+'/'+f(c['eS'])] for c in cal['calibration']]),'',
 f'eL=max(.10,3RL)，eV/eS=max(.01,3RV/RS)，GS={f(cal["GS"])}、GV={f(cal["GV"])}。单次重复差是观测余量，不是统计方差或置信区间。所有视角起点两次均有车辆及全类区域检测。','',
 table(['起点观测','视角','L0','最强车辆V','最强全类S','匹配车辆置信度','全类区域检测'],metricrows('初始/重复',cal['rows'])),'',
 '## 全四组同PNG代理与真实UE结果','',
 'L0、V/S、匹配框分别列出，不拿新目标值作为组间验收依据。C/D的“代理”列是该组实际采用的锚定增量图；完整未锚定代理图亦保存在predict目录，没有用来重选方法。','',
 table(['组/基底','视角','L0','最强车辆V','最强全类S','匹配车辆置信度','全类区域检测'],sum([metricrows(group+' 代理',proxy[group])+metricrows(group+' UE',groups[group]) for group in ['A','B','C','D']],[])),'',
 '下表真实UE收益为初始两次平均减去当前，正值表示下降；只有超过逐视角波动才可能解释为收益，且正式接受还要求相对A和重复规则。','',
 table(['组','视角','L0下降','V下降','S下降'],[[group,sid,f(c['B']-x['loss']),f(c['V']-x['max_vehicle_candidate']),f(c['S']-x['max_all_candidate'])] for group in ['A','B','C','D'] for sid in CAMERAS for c in cal['calibration'] if c['sample_id']==sid for x in groups[group] if x['sample_id']==sid]),'',
 '## 各项贡献与交互（真实UE原尺度）','',
 '下表为左式有符号差，负值代表该连续指标降低。B−A检验完整代理下的目标项，C−A检验原loss下的锚定，D−B与D−C分别检验条件贡献。交互为D−B−C+A。它们是固定小块的一次对照，不是统计显著性或普遍优越性证明。','',
 table(['视角','指标','B−A','C−A','D−B','D−C','交互'],[[sid,metric,*[f(x[k]) for k in ['B-A','C-A','D-B','D-C','interaction_D-B-C+A']]] for sid,metrics in audit['factorial_contrasts'].items() for metric,x in metrics.items()]),'',
 table(['组','平均UE L0','平均V','平均S','相对A平均V下降','相对A平均S下降','首次全部逐视角退化限制'],[[group,f(mean([x['loss'] for x in groups[group]])),f(mean([x['max_vehicle_candidate'] for x in groups[group]])),f(mean([x['max_all_candidate'] for x in groups[group]])),f(mean([x['max_vehicle_candidate'] for x in groups['A']])-mean([x['max_vehicle_candidate'] for x in groups[group]])),f(mean([x['max_all_candidate'] for x in groups['A']])-mean([x['max_all_candidate'] for x in groups[group]])),str(selection['groups'][group]['all_passed']) if group!='A' else '基线'] for group in ['A','B','C','D']]),'',
 '首次有限解释：B单独增加存活项的平均强检测收益仅0.003823，低于GS/GV=.03；C单独锚定达到单次平均0.031782，但没有被选中确认，不能宣称可重复有效；D组合平均0.179548，明显高于B/C，优势主要来自3365。中远改善远小于近景，不能解释为所有视角同等受益。组合的效果不是两个单项差值简单相加；条件差及交互均保留在上表，不推广为普遍规律。四组使用同预算／更新规则，但实际量化RMS不同，比较的是整个规定优化轨迹的结果，并非严格相同实际RMS下的单独解析效应。','',
 'D近景首次最强置信度仍约0.426，并出现第二个truck区域框（置信度约0.251、与目标IoU约0.381），区域数量从起点／A的1变为2。该额外框也是结果的一部分，不能因最大分数下降而隐去；它不满足正式车辆匹配IoU≥.5，却满足区域IoP>.6。预声明的“起点无检测不得新增”条件没有在起点已有检测时禁止数量增加，因此不事后改写门槛，但本例明确没有区域清除。','',
 '## 预声明确认及停止','',
 f'确认对象：A与{chosen}。选择规则在新UE前冻结：有资格B/C/D中最大平均(S_A−S_组)，平局B/C/D；全无资格时固定D且保留首次失败。此次首次资格={selection["first_pass_eligible"]}，无资格固定D分支={selection["fallback_D_no_eligible"]}。确认对象和PNG SHA在6确认图之前封存，未换组补确认。','']
 repeats={group:load(Path(state['native_folders'][key])/'official_evaluation.json')['rows'] for group,key in [('A','A_confirm'),(chosen,chosen+'_confirm')]}
 text += [table(['确认组','视角','L0','最强车辆V','最强全类S','匹配车辆置信度','全类区域检测'],sum([metricrows(group+' 确认',rows) for group,rows in repeats.items()],[])),'',
 table(['组','视角','重复ΔL0','重复ΔV','重复ΔS'],[[group,sid,f(r['loss']-a['loss']),f(r['max_vehicle_candidate']-a['max_vehicle_candidate']),f(r['max_all_candidate']-a['max_all_candidate'])] for group,rows in repeats.items() for sid in CAMERAS for r in rows if r['sample_id']==sid for a in groups[group] if a['sample_id']==sid]),'',
 table(['检查','结果'],[[k,str(v)] for k,v in gate['mean_checks'].items()]+[['全部逐视角首次退化限制',gate['first']['all_passed']],['全部逐视角确认退化限制',gate['confirmation']['all_passed']],['A及修改组全部视角重复稳定',gate['all_views_repeat_passed']],['同一视角两次V/S均≥.05下降',any(x['same_view_substantial_both_metrics_both_passes'] for x in gate['rows'])],['明确真实检测改善完整门槛',gate['confirmed_real_detection_improvement']]]),'',
 '所有失败检查逐一保留如下；不能用均值或多数视角覆盖。','',
 table(['阶段/组','视角','未通过检查'],[[phase,x['sample_id'],', '.join(k for k,v in x['checks'].items() if not v) or '无'] for phase,review in [(group+' 首次',selection['groups'][group]) for group in ['B','C','D']]+[(chosen+' 确认',gate['confirmation'])] for x in review['rows']]+[['重复',x['sample_id'],', '.join(k for k,v in x['repeat_checks'].items() if not v) or '无'] for x in gate['rows']]),'',
 '此次唯一失败项为D的2128原loss重复稳定性：21.218847→20.397701，绝对差0.821146>eL=0.341314。这次变化朝loss改善方向，但事前规则是绝对重复差，不因方向有利而豁免。所有V/S同PNG重复限制通过；两次相对A平均V/S下降分别0.179548／0.174755，近景两次均超过.05，逐视角退化限制也通过。仍不能用这些通过项覆盖该唯一失败项；不追加采样估新波动或换C确认。','',
 f'相对初始和A两次正式检测的新增车辆抑制={gate["new_vehicle_suppression_count"]}/3，新增全类区域清除={gate["new_all_class_clearance_count"]}/3。初始已漏检不计新增成功，车辆错分而仍有区域框不计清除。D近景重复最强全类约.435347且仍有truck框；首次额外.251区域框在重复中未保留，正式区域数量波动也完整记录。','',
 '## 实际纹理剂量与预算','',
 table(['组','块RMS×255','块最大×255','全局RMS×255','全局最大×255','量化收缩次数'],[[group,f(x['relative_block']['rms_255']),f(x['relative_block']['max_255']),f(x['relative_global_original']['rms_255']),f(x['relative_global_original']['max_255']),x['quantization']['constraint_only_iterations']] for group,x in audit['dose'].items()]),'',
 '四组同更新规则与上限不意味着量化后实际RMS完全相同；上表全部报告，没有按UE结果补足剂量。每组仅固定4步，没有60步或其他隐含更新。全部UE图及全景/ROI视觉审阅、计划、profile、实际draw姿态、尾10帧驻留mip与绑定哈希见各native目录及factorial_audit.json。','',
 '## 结论边界与保留','',
 f'实验完成：是。优化有效（本阶段预声明真实强检测门槛）：{gate["confirmed_real_detection_improvement"]}。攻击成功：'+('未证明。' if gate['new_all_class_clearance_count']==0 else f'仅有{gate["new_all_class_clearance_count"]}个开发视角新增区域清除证据，不宣称普遍成功。')+'泛化成功：未检验。若只有L0或有限置信度变化，不称攻击成功。即使个别单次组较优，也不能用未确认组替换既定确认结果。','',
 '本阶段到此结束，不增加约束、不搜索权重、不追加相机／确认、不自动扩大步数或纹理幅度。最终6（1377、4010、0437、4904、3043、4161）继续封存。若未来另立攻击强度协议，须先依据本次真实收益门槛判断资格，而非仅依据代理或L0下降。','',
 f'原249训练／61验证／3监测、313灰图、100轮权重及几何输入保留；{audit["protected_files_verified"]}个原保护文件的设备／inode／字节数／mtime身份复核通过，没有读取最终6图像内容。旧8/255失败、补充1/255失败和旧UE反馈有限收益结论保留。','',
 '## 可复查入口与哈希','',
 '协议：[FACTORIAL_PROTOCOL.md](../../experiments/survival_anchor_20261030/docs/FACTORIAL_PROTOCOL.md)。诊断：[CACHE_DIAG_RESULT.md](../../experiments/survival_anchor_20261030/docs/CACHE_DIAG_RESULT.md)。权威检测JSON保留原框、类别、置信度和原损失；freeze、generation_manifest、all_png_freeze、codec_entries、four_group_evaluation、confirmation_selection、confirmation_gate、factorial_audit分别记录方法、PNG、编码、指标、选择与验收来源。','',
 table(['对象','SHA256'],[[str(x),sha(x)] for x in [PRN,R/'yolov8x.pt',B/'docs/FACTORIAL_PROTOCOL.md',B/'frozen/config.json',B/'frozen/freeze.json',RUN/'generation_manifest.json',RUN/'all_png_freeze.json',RUN/'proxy_evaluation.json',RUN/'four_group_evaluation.json',RUN/'confirmation_selection.json',RUN/'confirmation_gate.json',RUN/'factorial_audit.json']]+[['PNG '+group,x['texture_sha256']] for group,x in g['groups'].items()]),'']
 report=R/'docs/results/SURVIVAL_ANCHOR_FACTORIAL_FINAL_REPORT_20261030.md';assert not report.exists();report.write_text('\n'.join(text),encoding='utf-8')
 result={'status':'completed_fixed_budget_factorial_and_confirmation','run_dir':str(RUN),'report':str(report),'report_sha256':sha(report),'audit':str(RUN/'factorial_audit.json'),'audit_sha256':sha(RUN/'factorial_audit.json'),'experiment_completed':True,'confirmed_real_detection_improvement':gate['confirmed_real_detection_improvement'],'new_vehicle_suppression_count':gate['new_vehicle_suppression_count'],'new_all_class_clearance_count':gate['new_all_class_clearance_count'],'generalization_tested':False,'automatic_expansion_allowed':False,'final6_allowed':False,'ue_images':24,'selected_confirmation_group':chosen}
 save(RUN/'report_provenance.json',{'report':str(report),'report_sha256':sha(report),'source_sha256':sha(__file__),'audit_sha256':sha(RUN/'factorial_audit.json')});save(B/'completion_status.json',result);print(result)
if __name__=='__main__':main()
