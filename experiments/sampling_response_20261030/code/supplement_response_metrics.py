"""Frozen-protocol finite-response metrics. No inference, fitting or attack launch."""
import numpy as np

def compare_delta(actual,proxy,mask):
    a=np.asarray(actual,dtype=np.float64);b=np.asarray(proxy,dtype=np.float64);m=np.asarray(mask,dtype=bool)
    if a.shape!=b.shape or a.ndim!=3 or a.shape[-1]!=3 or a.shape[:2]!=m.shape or not m.any():
        raise ValueError('Expected same RGB image shape and nonempty interior mask')
    a=a[m].ravel();b=b[m].ravel()
    if not np.isfinite(a).all() or not np.isfinite(b).all():raise ValueError('Nonfinite image response')
    aa=float(a@a);bb=float(b@b);ab=float(a@b)
    return {'actual_rms':float(np.sqrt(aa/a.size)),'proxy_rms':float(np.sqrt(bb/b.size)),
        'amplitude_ratio':float(np.sqrt(bb/max(aa,1e-20))),
        'cosine':float(ab/max(np.sqrt(aa*bb),1e-20)),
        'relative_l2_error':float(np.linalg.norm(a-b)/max(np.sqrt(aa),1e-10)),
        'signal_degenerate':bool(aa<=1e-20 or bb<=1e-20),'interior_pixels':int(m.sum())}

def direction_gate(*,corrected,baseline,distance_group,repeat_rms,actual_loss_delta,proxy_loss_delta,repeat_loss_delta,direction):
    """Only values/thresholds from SAMPLING_DRAW_RESPONSE_PROTOCOL_20261030.md."""
    if distance_group not in ['near','middle','far'] or direction not in ['descent','ascent']:raise ValueError('Unknown frozen stratum/direction')
    numbers=[repeat_rms,actual_loss_delta,proxy_loss_delta,repeat_loss_delta,*[v[k] for v in [corrected,baseline] for k in ['actual_rms','cosine','relative_l2_error']]]
    if not np.isfinite(numbers).all() or repeat_rms<0:raise ValueError('Nonfinite or negative repeat RMS')
    image_margin=max(3*repeat_rms,1/255);loss_margin=max(3*abs(repeat_loss_delta),.1)
    checks={'actual_signal_above_repeat_and_byte':corrected['actual_rms']>image_margin,
        'nondegenerate_response':not corrected['signal_degenerate'],
        'cosine_at_least_point70':corrected['cosine']>=.70,
        'relative_l2_at_most_point80':corrected['relative_l2_error']<=.80}
    if distance_group=='near':
        checks.update(near_cosine_noninferior=corrected['cosine']>=baseline['cosine']-.05,
            near_error_noninferior=corrected['relative_l2_error']<=baseline['relative_l2_error']+.10)
    else:
        checks.update(relative_l2_reduced_at_least20percent=corrected['relative_l2_error']<=.8*baseline['relative_l2_error'],
            cosine_improved_at_least_point10=corrected['cosine']>=baseline['cosine']+.10)
    if direction=='descent':
        checks.update(proxy_finite_descent=proxy_loss_delta<-.1,ue_finite_descent_beyond_repeat=actual_loss_delta< -loss_margin)
    else:
        checks.update(proxy_finite_ascent=proxy_loss_delta>.1,ue_finite_ascent_beyond_repeat=actual_loss_delta>loss_margin)
    # Convert NumPy comparison scalars explicitly; retain complete continuous values.
    checks={k:bool(v) for k,v in checks.items()}
    return {'direction':direction,'distance_group':distance_group,'corrected':corrected,'baseline':baseline,
        'repeat_image_rms':float(repeat_rms),'repeat_loss_delta':float(repeat_loss_delta),
        'signal_margin':float(image_margin),'loss_margin':float(loss_margin),
        'actual_loss_delta':float(actual_loss_delta),'proxy_loss_delta':float(proxy_loss_delta),
        'checks':checks,'numeric_pass':all(checks.values())}

def independent_gate(rows):
    expected={('3365','near'),('2128','middle'),('1636','far')}
    keys=[(x['sample_id'],x['distance_group'],x['direction']) for x in rows]
    required={(sid,g,d) for sid,g in expected for d in ['descent','ascent']}
    if len(keys)!=6 or len(set(keys))!=6 or set(keys)!=required:raise ValueError('Need exactly six fixed independent camera-direction rows; no substitutions or averages')
    return {'all_six_independent_numeric_checks_passed':all(x['numeric_pass'] for x in rows),
        'actual_visual_and_provenance_review_still_required':True,
        'attack_expansion_gate_accepted':False}
