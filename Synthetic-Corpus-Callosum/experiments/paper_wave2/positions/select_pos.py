import random

def choose(arm, stable, valid, key):
    pool = stable if arm in 'ABF' else valid
    if arm in 'FG':
        return pool
    if arm in 'AC':
        return pool[-16:]
    # 同一窗口共用随机次序。D 嵌套于 E，B 只过滤非稳定位置。
    order = valid.copy()
    random.Random('811/'+str(key)).shuffle(order)
    if arm == 'B':
        allowed = set(stable)
        order = [i for i in order if i in allowed]
    return sorted(order[:64 if arm == 'E' else 16])

def masks(ids, plan, eos):
    valid = [i for i, t in enumerate(ids) if t != eos]
    stable = [int(b) for _, b in plan.pairs]
    assert len(plan.at_b)==len(ids) and sorted(set(stable))==stable and set(stable)<=set(valid)
    return stable,valid
