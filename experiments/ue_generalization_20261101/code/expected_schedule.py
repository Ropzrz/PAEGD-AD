"""Exact372 native job order implied by the frozen protocol and coordinator."""


def expected(split):
    train, valid, test = split['training'], split['validation'], split['test']
    extra = split['training_additional20']
    groups = [('training_bf_r1', extra, 'BF_train_r1'), ('training_I_r1', extra, 'I_train_r1'),
              ('training_I_r2', list(reversed(extra)), 'I_train_r2'),
              ('validation_bf_r1', valid, 'BF_val_r1'), ('validation_I_r1', valid, 'I_val_r1'),
              ('validation_I_r2', list(reversed(valid)), 'I_val_r2'), ('validation_bf_r2', list(reversed(valid)), 'BF_val_r2')]
    groups += [('checkpoint_%d_native' % i, train + valid, 'C%d' % (i * 640)) for i in range(1, 5)]
    groups += [('validation_confirmation', list(reversed(valid)), 'selected_val_confirm'),
               ('test16_gray', test, 'gray_test'), ('test16_I_r1', test, 'I_test_r1'),
               ('test16_BF_r1', test, 'BF_test_r1'), ('test16_F_r1', test, 'F_test_r1'),
               ('test16_F_r2', list(reversed(test)), 'F_test_r2'),
               ('test16_BF_r2', list(reversed(test)), 'BF_test_r2'),
               ('test16_I_r2', list(reversed(test)), 'I_test_r2')]
    rows = [{'group': group, 'sample_id': sid, 'condition': condition, 'label': sid + '_' + condition}
            for group, ids, condition in groups for sid in ids]
    assert len(rows) == 372 and len({(r['group'], r['label']) for r in rows}) == 372
    return rows
