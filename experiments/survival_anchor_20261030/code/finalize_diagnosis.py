"""Summarize bounded diagnostic data without extra models or UE queries."""
from pathlib import Path
import sys,json
R=Path('/data/zhurunze/TACO_Reproduction');OLD=R/'experiments/ue_feedback_20261030';B=R/'experiments/survival_anchor_20261030';sys.path.insert(0,str(OLD/'code'))
from feedback_common import load,save,sha,CAMERAS
def table(headers,rows):return '\n'.join(['|'+'|'.join(headers)+'|','|'+'|'.join(['---']*len(headers))+'|',*['|'+'|'.join(str(x) for x in row)+'|' for row in rows]])
def main():
 l=load(B/'diagnostic_launch.json');out=Path(l['output']);a=load(out/'allocation/status.json');g=load(Path(l['gradient_output'])/'status.json');assert a['status']=='completed_cached_loss_allocation' and g['status']=='completed_cross_view_gradient_diagnosis' and g['checkpoint_state_unchanged']
 assert len(a['rows'])==42 and g['fresh_view_gradients']==3
 for x in a['rows']:assert sha(x['png'])==x['png_sha256'] and sha(x['raw_npz'])==x['raw_sha256']
 lines=['# 缓存损失分配与跨视角梯度：结论','', '固定范围完成：旧阶段24张UE+18张代理，共42图的候选分配；初始三视角梯度复用旧缓存，末接受纹理处只新算3个梯度。新UE=0、PRN训练=0、最终6读取=0。','', '## 弱候选假设未获支持','', '下表“旧初始”为上一阶段原始bf PNG，不是即将四组实验的共同起点；四组起点将固定为旧最后接受C3 PNG。候选分箱按每anchor最大类概率固定，变化相对旧初始两次均值。','']
 rows=[]
 for sid in CAMERAS:
  x=next(x for x in a['rows'] if x['sample_id']==sid and x['method']=='actual_ue' and x['group']=='initial' and x['variant']=='initial')
  weak=sum(v['class_loss'] for v in x['bins'][:3]);strong=sum(v['class_loss'] for v in x['bins'][3:]);z=next(x for x in a['changes'] if x['sample_id']==sid and x['method']=='actual_ue' and x['group']=='confirmation')
  rows.append([sid,x['selected_count'],f'{weak:.6f}',f'{strong:.6f}',f'{z["class_loss_delta"]:.6f}',f'{z["initial_weak_lt025_delta"]:.6f}',f'{z["initial_strong_ge025_delta"]:.6f}',f'{z["max_all_delta"]:.6f}'])
 lines += [table(['视角','候选数','初始弱<.25损失','初始强≥.25损失','确认classΔ','弱分箱Δ','强分箱Δ','最强全类概率Δ'],rows),'', '三个UE视角初始都约10个≥.75强重叠候选承载绝大多数分类损失。近景确认class下降4.031083，其中强候选分箱下降4.554362、弱候选分箱反而增加.523279；中景强分箱下降.533440、弱增加.005122；远景变化接近0。因此“下降主要来自大量弱候选”在本缓存中不成立。原sum损失已削弱多个强重叠候选的log损失，但最强存活置信度只小幅下降，仍有正式车辆与区域框。不能把sum下降解释成主检测已抑制。','', '完整代理近景最强全类概率相对旧初始下降约.393554，而真实UE确认只下降约.017938；中/远真实变化更小。代理强检测变化并未可靠迁移到真实UE，这与初始外观/局部敏感性问题一致，但不是唯一物理根因证明。','', '## 梯度范数、方向与联合贡献','']
 for name,s in g['states'].items():
  lines+=['', '### '+name,'', table(['视角','L2','RMS','对联合cos','联合投影份额','联合小步导数','自身小步导数'],[[x['sample_id'],f'{x["L2"]:.6f}',f'{x["RMS"]:.9f}',f'{x["cos_to_joint"]:.6f}',f'{100*x["joint_projection_share"]:.4f}%',f'{x["joint_bounded_step_directional_derivative"]:.6f}',f'{x["own_bounded_step_directional_derivative"]:.6f}'] for x in s['rows']]),'',table(['cos',*CAMERAS],[[sid,*[f'{s["pairwise_cosines"][sid][other]:.6f}' for other in CAMERAS]] for sid in CAMERAS])]
 lines+=['', '近景初始和末纹理的联合投影份额分别约99.11%/99.19%。两两cos绝对值较小（初始近中−.01558，末近远−.00490），主要为近乎正交而非强反向冲突；所有视角联合有限小步的一阶导数均负，但中远小于各自同预算自身小步。证据支持尺度/敏感性主导及中远更新被稀释，不支持把PCGrad等冲突修正当作必需或保证有效。','', '范数与一阶导数仅为冻结代理的局部可优化信号，不能证明真实UE单视角可优化程度；旧真实有限响应有剂量/方向差异，不能跨剂量计算效果。初始缓存三梯度均值与旧第一步联合梯度cos='+str(g['joint_cache_comparison']['cos'])+'，相对RMS误差='+str(g['joint_cache_comparison']['relative_RMS_difference'])+'，支持复用来源一致。','', '## 对下一步的有限决策','', '- 诊断到此收束，不扩展图像一致性排查，不训练PRN。','- 只进行已授权的目标强项与UE图像锚定2×2实验，不因为发现近景主导而混入梯度均衡、低频、平滑、特征或梯度手术。','- 存活项用于直接关注最大存活候选，而不是基于被证实的“弱候选下降”故事；它可能无益，须由四组真实UE与确认判定。','- 共同起点选旧最后接受C3纹理以研究当前存活检测；旧全局RMS/最大幅度约束仍相对bf原始纹理，不能重新置零放宽。','- 已发生一次诊断NPY路径拼写错误，在GPU新梯度开始前停止（0个新梯度），旧错误/源快照保留；修正为gradient_01.npy后的诊断只算既定3个末纹理梯度，无新增UE或剂量。','']
 p=B/'docs/CACHE_DIAG_RESULT.md';p.write_text('\n'.join(lines)+'\n')
 result={'status':'completed_bounded_cache_and_gradient_diagnosis','allocation_source':str(out/'allocation/status.json'),'allocation_sha256':sha(out/'allocation/status.json'),'gradient_source':str(Path(l['gradient_output'])/'status.json'),'gradient_sha256':sha(Path(l['gradient_output'])/'status.json'),'rows':42,'fresh_gradients':3,'new_UE_images':0,'prn_updates':0,'final6_images_read':0,'weak_candidate_decline_hypothesis_supported':False,'near_view_gradient_dominance_observed':True,'strong_gradient_conflict_primary_evidence':False,'true_UE_optimizability_proven':False,'diagnosis_closed_no_further_alignment_search':True,'decision_file':str(p),'decision_sha256':sha(p),'source_sha256':sha(__file__)};save(B/'diagnostic_result.json',result);print(result)
if __name__=='__main__':main()
